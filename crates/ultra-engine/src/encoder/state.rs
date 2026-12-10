//! Encoder precision selector (`Precision`), KV/conv `GroupCache`, and streaming `EncState`.

use super::View;
use crate::EngineError;
use crate::kernels;
use crate::model::Model;

/// Execution precision of the linear layers (attention, norms and the depthwise conv stay fp32).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Precision {
    F32,
    Int8,
}

impl Precision {
    pub fn parse(s: &str) -> Result<Self, EngineError> {
        match s {
            "fp32" => Ok(Self::F32),
            "int8" => Ok(Self::Int8),
            o => Err(EngineError::Unsupported(format!("precision {o}"))),
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "fp32",
            Self::Int8 => "int8",
        }
    }
}

/// Attention and depthwise-convolution caches of one rate group: the 25 Hz blocks (all
/// blocks of a dense model; lower + final blocks of a multirate model) or the 12.5 Hz
/// middle blocks of a multirate model.
#[derive(Debug, Clone)]
pub struct GroupCache {
    /// Valid attention cache entries (saturates at `left`).
    pub kv_len: usize,
    /// Attention history and chunk length at this group's rate.
    pub left: usize,
    pub chunk: usize,
    /// Ring slots per layer and head: `left + max_chunks * chunk`.
    pub ring: usize,
    /// Whether this cache stores K/V symmetrically quantised in int8 (~3.5x smaller per stream).
    pub kv_int8: bool,
    /// Keys `[layer][head][ring / 8][dh][8]` (8-key tiles, `kernels::kt_index`) and values
    /// `[layer][head][ring][dh]`; empty when `kv_int8` is true.
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    /// Int8 K/V ring buffers `[layer][head][ring][dh]` and per-(layer, head, slot) scales
    /// `[layer][head][ring]`; empty when `kv_int8` is false.
    pub k_q: Vec<i8>,
    pub k_s: Vec<f32>,
    pub v_q: Vec<i8>,
    pub v_s: Vec<f32>,
    /// `[layer][kernel-1][d]`, oldest first.
    pub conv: Vec<f32>,
}

impl GroupCache {
    fn new(
        m: &Model,
        layers: usize,
        left: usize,
        chunk: usize,
        max_chunks: usize,
        kv_int8: bool,
    ) -> Self {
        let a = &m.arch;
        // At least left + one step of keys; a whole number of 8-key tiles.
        let ring = (left + chunk * max_chunks.max(1)).next_multiple_of(kernels::KT_TILE);
        let kv = layers * a.heads * ring * a.dh;
        let slots = layers * a.heads * ring;
        Self {
            kv_len: 0,
            left,
            chunk,
            ring,
            kv_int8,
            k: if kv_int8 { Vec::new() } else { vec![0.0; kv] },
            v: if kv_int8 { Vec::new() } else { vec![0.0; kv] },
            k_q: if kv_int8 { vec![0i8; kv] } else { Vec::new() },
            k_s: if kv_int8 {
                vec![0.0; slots]
            } else {
                Vec::new()
            },
            v_q: if kv_int8 { vec![0i8; kv] } else { Vec::new() },
            v_s: if kv_int8 {
                vec![0.0; slots]
            } else {
                Vec::new()
            },
            conv: vec![0.0; layers * (a.kernel - 1) * a.d],
        }
    }

    fn retained_bytes(&self) -> usize {
        4 * (self.k.capacity()
            + self.v.capacity()
            + self.k_s.capacity()
            + self.v_s.capacity()
            + self.conv.capacity())
            + self.k_q.capacity()
            + self.v_q.capacity()
    }
}

/// Per-stream encoder caches. The 25 Hz group (every block of a dense model; lower + final
/// blocks of a multirate model) is stored inline with the field names of the dense layout;
/// a multirate model adds the 12.5 Hz middle group in `gmid`.
#[derive(Debug, Clone)]
pub struct EncState {
    /// Absolute index of the next 25 Hz encoder frame (FeatureRing cursor).
    pub t: usize,
    /// Frame index at which encoder caches were last reset (`0` when endpoint-reset is off).
    pub rope_origin: usize,
    /// Valid 25 Hz attention cache entries (saturates at `left`).
    pub kv_len: usize,
    /// 25 Hz ring slots per layer and head (a multiple of 8, at least left + one step).
    pub ring: usize,
    /// Whether this stream stores K/V quantised in int8 (~3.5x smaller per stream).
    pub kv_int8: bool,
    /// 25 Hz keys `[layer][head][ring / 8][dh][8]`, values `[layer][head][ring][dh]`,
    /// depthwise history `[layer][kernel-1][d]` (see [`GroupCache`]).
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub k_q: Vec<i8>,
    pub k_s: Vec<f32>,
    pub v_q: Vec<i8>,
    pub v_s: Vec<f32>,
    pub conv: Vec<f32>,
    pub(super) left: usize,
    chunk: usize,
    /// Multirate only: the 12.5 Hz middle blocks.
    pub gmid: Option<GroupCache>,
    /// Cached last stem layer-1 output row (`[f1][stem_ch]`) for overlap reuse across
    /// consecutive chunks (`c1_prev_t == Some(t)` skips recomputing row `r = 0`, 0-ULP exact).
    pub(super) c1_prev: Vec<f32>,
    pub(super) c1_prev_t: Option<usize>,
}

impl EncState {
    /// Configured left-context attention window for the 25 Hz group.
    pub fn left(&self) -> usize {
        self.left
    }

    /// Caches for steps of up to `max_chunks` chunks (fp32 K/V cache).
    pub fn new(m: &Model, max_chunks: usize) -> Self {
        Self::new_with_kv(m, max_chunks, false)
    }

    /// Caches for steps of up to `max_chunks` chunks with optional int8 K/V compression.
    pub fn new_with_kv(m: &Model, max_chunks: usize, kv_int8: bool) -> Self {
        Self::new_with_kv_and_chunk(m, max_chunks, kv_int8, m.arch.chunk)
    }

    /// Caches for steps of up to `max_chunks` chunks with optional int8 K/V compression and
    /// an explicit start-up chunk length (`chunk` 25 Hz frames; `chunk / 2` at 12.5 Hz for
    /// multirate models).
    pub fn new_with_kv_and_chunk(
        m: &Model,
        max_chunks: usize,
        kv_int8: bool,
        chunk: usize,
    ) -> Self {
        let a = &m.arch;
        let g = GroupCache::new(m, a.lower + a.fin, a.left, chunk, max_chunks, kv_int8);
        Self {
            t: 0,
            rope_origin: 0,
            kv_len: 0,
            ring: g.ring,
            kv_int8,
            k: g.k,
            v: g.v,
            k_q: g.k_q,
            k_s: g.k_s,
            v_q: g.v_q,
            v_s: g.v_s,
            conv: g.conv,
            left: g.left,
            chunk: g.chunk,
            gmid: (a.mid > 0)
                .then(|| GroupCache::new(m, a.mid, a.left / 2, chunk / 2, max_chunks, kv_int8)),
            c1_prev: vec![0.0; a.f1 * a.stem_ch],
            c1_prev_t: None,
        }
    }

    /// Most frames one step may carry (cache capacity).
    pub fn max_step_frames(&self) -> usize {
        (self.ring - self.left) / self.chunk * self.chunk
    }

    /// Bytes held by every cache buffer (both rate groups + stem overlap row).
    pub fn retained_bytes(&self) -> usize {
        let g = self.gmid.as_ref().map_or(0, GroupCache::retained_bytes);
        4 * (self.k.capacity()
            + self.v.capacity()
            + self.k_s.capacity()
            + self.v_s.capacity()
            + self.conv.capacity()
            + self.c1_prev.capacity())
            + self.k_q.capacity()
            + self.v_q.capacity()
            + g
    }

    /// Relative 25 Hz frame position since the last endpoint cache reset (`t` when never reset).
    #[inline]
    pub fn rel_t(&self) -> usize {
        self.t - self.rope_origin
    }

    /// Clear encoder KV, depthwise-conv, and stem overlap caches and restart RoPE positions at 0,
    /// keeping `self.t` aligned with the stream's `FeatureRing` cursor.
    pub fn reset_caches(&mut self) {
        self.rope_origin = self.t;
        self.kv_len = 0;
        self.conv.fill(0.0);
        self.c1_prev_t = None;
        if let Some(g) = &mut self.gmid {
            g.kv_len = 0;
            g.conv.fill(0.0);
        }
    }

    pub(super) fn view25(&mut self, n: usize) -> View<'_> {
        View {
            pos: self.rel_t(),
            n,
            kv_len: self.kv_len,
            left: self.left,
            chunk: self.chunk,
            ring: self.ring,
            kv_int8: self.kv_int8,
            k: &mut self.k,
            v: &mut self.v,
            k_q: &mut self.k_q,
            k_s: &mut self.k_s,
            v_q: &mut self.v_q,
            v_s: &mut self.v_s,
            conv: &mut self.conv,
        }
    }
}

impl GroupCache {
    pub(super) fn view(&mut self, pos: usize, n: usize) -> View<'_> {
        View {
            pos,
            n,
            kv_len: self.kv_len,
            left: self.left,
            chunk: self.chunk,
            ring: self.ring,
            kv_int8: self.kv_int8,
            k: &mut self.k,
            v: &mut self.v,
            k_q: &mut self.k_q,
            k_s: &mut self.k_s,
            v_q: &mut self.v_q,
            v_s: &mut self.v_s,
            conv: &mut self.conv,
        }
    }
}
