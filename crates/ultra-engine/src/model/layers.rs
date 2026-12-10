//! The model's quantisable linear layers: enumeration, ids and int8 quantisation.

use super::{Linear, Model};
use crate::quant::{PackedI8, WeightRule};
use crate::EngineError;

/// The stem layers `train.qat.apply_int8_stem` trains as int8 GEMMs.
pub const QAT_STEM_KINDS: [&str; 2] = ["stem_c2", "stem_out"];

/// `model_config.qat_stem` from arch.json: absent or `"none"` -> false, `"int8"` -> true.
pub(super) fn qat_stem_int8(v: Option<&str>) -> Result<bool, EngineError> {
    match v {
        None | Some("none") => Ok(false),
        Some("int8") => Ok(true),
        Some(o) => Err(EngineError::Unsupported(format!("qat_stem {o}"))),
    }
}

impl Model {
    /// Pack int8 copies (per-output-channel scales) of every encoder and joiner linear layer.
    pub fn quantize_int8(&mut self) {
        self.quantize_int8_where(|_, _| true);
    }

    /// Pack int8 copies of the layers for which `keep(kind, block)` is true (ablations);
    /// the others stay fp32 in the int8 engine.
    pub fn quantize_int8_where(&mut self, keep: impl Fn(&str, Option<usize>) -> bool) {
        let qat = self.arch.qat_stem_int8;
        for (kind, blk, l) in self.linears_mut() {
            if !l.has_fp32() {
                continue; // prepared int8 layer: its packing comes from the artifact
            }
            if qat && QAT_STEM_KINDS.contains(&kind) {
                continue; // trained int8: packed once by apply_qat_stem, always kept
            }
            l.q = keep(kind, blk).then(|| PackedI8::from_packed_f32(&l.f));
        }
        self.refresh_blank_cert_i8();
    }

    /// Per-channel int8-pack only the layers of `kinds` that have fp32 weights and no packing
    /// yet (e.g. the stem / joiner `fp32_kinds` of a W4-QAT export); every existing packing,
    /// W4 included, is left untouched. Returns the number of layers packed.
    pub fn quantize_int8_missing(&mut self, kinds: &[String]) -> usize {
        let mut n = 0;
        for (kind, _, l) in self.linears_mut() {
            if l.q.is_none() && l.has_fp32() && kinds.iter().any(|k| k == kind) {
                l.q = Some(PackedI8::from_packed_f32(&l.f));
                n += 1;
            }
        }
        self.refresh_blank_cert_i8();
        n
    }

    /// Build or refresh the exact Cauchy-Schwarz blank certificate for the int8 joiner layer.
    pub(super) fn refresh_blank_cert_i8(&mut self) {
        self.blank_cert_i8 = self
            .joiner_out
            .q
            .as_ref()
            .and_then(|q| super::BlankCert::from_packed_i8(q, self.arch.blank));
    }

    /// Zero-retrain algebraic pre-norm folding (`X2 S2b`): folds each block's pre-norm
    /// LayerNorm `(g, b)` into its downstream linear layer (`ff1_w1`, `qkv`, `pw1`, `ff2_w1`)
    /// whenever fp32 weights are resident, setting `g = 1.0`, `b = 0.0` (and re-packing int8
    /// weights if already quantised). Returns the number of folded pairs.
    pub fn fold_prenorm(&mut self) -> usize {
        let mut folded = 0usize;
        for blk in &mut self.blocks {
            let pairs = [
                (&mut blk.ff1_norm, &mut blk.ff1_w1),
                (&mut blk.att_norm, &mut blk.qkv),
                (&mut blk.conv_norm, &mut blk.pw1),
                (&mut blk.ff2_norm, &mut blk.ff2_w1),
            ];
            for (nm, lin) in pairs {
                if !lin.has_fp32() || lin.qat_i8 || lin.t.is_some() {
                    continue;
                }
                lin.f.fold_input_affine(&nm.g, &nm.b);
                nm.g.fill(1.0);
                nm.b.fill(0.0);
                if lin.q.is_some() {
                    lin.q = Some(PackedI8::from_packed_f32(&lin.f));
                }
                folded += 1;
            }
        }
        folded
    }

    /// For a checkpoint whose stem was trained int8 (`qat_stem = "int8"`), pack stem conv 2
    /// and the projection with the trainer's weight rule and run them int8 in every
    /// precision (the fp32 engine is then "fp32 except the int8-trained stem", as trained).
    /// A prepared artifact must already hold them (its writer used this packing).
    pub(super) fn apply_qat_stem(&mut self) -> Result<(), EngineError> {
        if !self.arch.qat_stem_int8 {
            return Ok(());
        }
        for (kind, _, l) in self.linears_mut() {
            if !QAT_STEM_KINDS.contains(&kind) {
                continue;
            }
            if l.has_fp32() {
                l.q = Some(PackedI8::from_packed_f32_with(&l.f, WeightRule::Trainer));
            } else if l.q.is_none() {
                return Err(EngineError::Integrity(format!(
                    "int8-trained {kind} has neither fp32 nor prepared int8 weights"
                )));
            }
            l.qat_i8 = true;
        }
        Ok(())
    }

    /// Post-training int8 for layers of the given kinds that are still fp32 (e.g. the stem
    /// of an R4 ternary model, kept fp32 by its training recipe). A NEW numerical candidate,
    /// off by default; returns how many layers were quantised.
    pub fn quantize_fp32_kinds_int8(&mut self, kinds: &[&str]) -> usize {
        let mut n = 0;
        for (kind, _, l) in self.linears_mut() {
            if kinds.contains(&kind) && l.q.is_none() && l.has_fp32() {
                l.q = Some(PackedI8::from_packed_f32(&l.f));
                n += 1;
            }
        }
        n
    }

    /// v6 W1 PTQ screen: round-to-nearest W4 from the resident int8 codes (`w = q8 * s`) for
    /// every int8 layer whose kind passes `keep`, skipping layers whose K is not a multiple of
    /// 8 and int8-trained (`qat_i8`) or ternary layers. The int8 packing is replaced by the
    /// W4 oracle so all paths agree. A NEW numerical candidate, off by default; returns the
    /// number of layers converted.
    pub fn quantize_int8_to_w4_rtn(&mut self, keep: &dyn Fn(&str) -> bool) -> usize {
        let mut n = 0;
        for (kind, _, l) in self.linears_mut() {
            let Some(q) = l.q.as_ref() else { continue };
            if !keep(kind) || l.qat_i8 || l.t.is_some() || !q.k().is_multiple_of(8) {
                continue;
            }
            let (rows, k) = (q.n(), q.k());
            let w: Vec<f32> = (0..rows * k).map(|i| q.dequant(i / k, i % k)).collect();
            let bias = q.bias[..rows].to_vec();
            if let Ok(w4) = crate::quant::PackedW4::quantize_rtn(&w, rows, k, Some(&bias)) {
                l.q = Some(w4.to_packed_i8());
                l.w4 = Some(w4);
                n += 1;
            }
        }
        self.refresh_blank_cert_i8();
        n
    }

    /// Release the weight bytes nothing will read once W4 twins exist (RSS):
    /// - x86 (AVX2 / VNNI): W4 wins at every row count, so each W4 layer's int8 oracle keeps
    ///   only scales, sums and bias ("hollow") and always runs W4.
    /// - aarch64 with i8mm and both `mm` packings: W4 (`mm4`) serves M <= 2 and int8 (`mm`)
    ///   M >= 3, so the int8 `data` and the W4 K2 nibbles are released.
    ///
    /// - `all_rows` (aarch64): W4 serves every row count and the int8 `mm` goes too (for a
    ///   model with CPU headroom, e.g. the final pass: M >= 4 W4 is ~0.77x of int8 there).
    ///
    /// Results are unchanged (every path is bit-identical). Call after every load-time
    /// transform, and never for an act7 engine. Returns the bytes released.
    pub fn slim_w4_oracles(&mut self, isa: crate::kernels::Isa, all_rows: bool) -> usize {
        use crate::kernels::Isa;
        let mut freed = 0;
        for (_, _, l) in self.linears_mut() {
            let (Some(w4), Some(q)) = (l.w4.as_mut(), l.q.as_mut()) else {
                continue;
            };
            let before = q.data.len() + q.mm.len() + 4 * q.qsum.len() + w4.data.len();
            match isa {
                Isa::Avx2Fma | Isa::Avx512Vnni => q.release_codes(false),
                Isa::Neon if all_rows => {
                    q.release_codes(false);
                    w4.release_k2();
                }
                Isa::Neon if !q.mm.is_empty() && !w4.mm4.is_empty() => {
                    q.release_codes(true);
                    w4.release_k2();
                }
                _ => continue,
            }
            freed += before - (q.data.len() + q.mm.len() + 4 * q.qsum.len() + w4.data.len());
        }
        freed
    }

    /// Resident GEMM weight bytes: `[int8 data, int8 mm, W4 K2, W4 mm4, fp32]` (diagnostics).
    pub fn gemm_weight_bytes(&self) -> [usize; 5] {
        let mut b = [0usize; 5];
        for (_, _, l) in self.linears_named() {
            if let Some(q) = &l.q {
                b[0] += q.data.len();
                b[1] += q.mm.len();
            }
            if let Some(w) = &l.w4 {
                b[2] += w.data.len();
                b[3] += w.mm4.len();
            }
            if l.has_fp32() {
                b[4] += 4 * l.f.data.len();
            }
        }
        b
    }

    /// Drop the W4 kernel packings, keeping their int8 oracles (bit-exactness control).
    pub fn drop_w4_kernels(&mut self) {
        for (_, _, l) in self.linears_mut() {
            l.w4 = None;
        }
    }

    /// Read-only view of the quantisable layers with kind and block, in `linears_mut` order.
    pub fn linears_named(&self) -> Vec<(&'static str, Option<usize>, &Linear)> {
        let mut v = vec![
            ("stem_c2", None, &self.c2),
            ("stem_out", None, &self.stem_out),
        ];
        for (i, b) in self.blocks.iter().enumerate() {
            let s = Some(i);
            v.extend([
                ("ff1_w1", s, &b.ff1_w1),
                ("ff1_w2", s, &b.ff1_w2),
                ("qkv", s, &b.qkv),
                ("att_out", s, &b.att_out),
                ("pw1", s, &b.pw1),
                ("pw2", s, &b.pw2),
                ("ff2_w1", s, &b.ff2_w1),
                ("ff2_w2", s, &b.ff2_w2),
            ]);
        }
        if let Some(p) = &self.pair {
            v.push(("pair", None, p));
        }
        if let Some(r) = &self.restore {
            v.push(("restore", None, r));
        }
        v.push(("enc_proj", None, &self.enc_proj));
        v.push(("joiner_out", None, &self.joiner_out));
        v
    }

    fn linears_ref(&self) -> Vec<&Linear> {
        self.linears_named()
            .into_iter()
            .map(|(_, _, l)| l)
            .collect()
    }

    /// Stable id of a quantisable layer of this model (for cross-thread job descriptions).
    pub fn linear_id(&self, l: &Linear) -> Option<usize> {
        self.linears_ref().iter().position(|x| std::ptr::eq(*x, l))
    }

    /// Id of the layer whose int8 packing is `p` (pointer identity).
    pub fn packed_id(&self, p: &PackedI8) -> Option<usize> {
        self.linears_ref()
            .iter()
            .position(|x| x.q.as_ref().is_some_and(|q| std::ptr::eq(q, p)))
    }

    /// The layer with id `id` (see [`Model::linear_id`]).
    pub fn linear_at(&self, id: usize) -> Option<&Linear> {
        self.linears_ref().get(id).copied()
    }

    /// Every quantisable linear layer with its kind and block index.
    pub fn linears_mut(&mut self) -> Vec<(&'static str, Option<usize>, &mut Linear)> {
        let mut v: Vec<(&'static str, Option<usize>, &mut Linear)> = vec![
            ("stem_c2", None, &mut self.c2),
            ("stem_out", None, &mut self.stem_out),
        ];
        for (i, b) in self.blocks.iter_mut().enumerate() {
            let s = Some(i);
            v.extend([
                ("ff1_w1", s, &mut b.ff1_w1),
                ("ff1_w2", s, &mut b.ff1_w2),
                ("qkv", s, &mut b.qkv),
                ("att_out", s, &mut b.att_out),
                ("pw1", s, &mut b.pw1),
                ("pw2", s, &mut b.pw2),
                ("ff2_w1", s, &mut b.ff2_w1),
                ("ff2_w2", s, &mut b.ff2_w2),
            ]);
        }
        if let Some(p) = self.pair.as_mut() {
            v.push(("pair", None, p));
        }
        if let Some(r) = self.restore.as_mut() {
            v.push(("restore", None, r));
        }
        v.push(("enc_proj", None, &mut self.enc_proj));
        v.push(("joiner_out", None, &mut self.joiner_out));
        v
    }
}
