//! Tensor unpacking and weight-packing constructor (`Model::from_tensors`).

use std::path::Path;
use std::sync::Arc;

use ultra_frontend::TrainerMelConfig;
use ultra_gp::TokenTable;

use super::arch_json::bounded;
use super::{Arch, BlankCert, Block, Linear, LoadedAssetsIdentity, Model, Norm, PredCache};
use crate::safetensors::LazyTensors;
use crate::EngineError;

impl Model {
    pub(super) fn from_tensors(
        arch: Arch,
        st: &LazyTensors,
        root: &Path,
        mel_cfg: Arc<TrainerMelConfig>,
        tokens: Arc<TokenTable>,
        int8_only: &dyn Fn(&str) -> bool,
        live_only: bool,
    ) -> Result<Self, EngineError> {
        let a = &arch;
        let (d, ch, ffn) = (a.d, a.stem_ch, a.ffn);
        let lin = |name: &str, n: usize, k: usize| -> Result<Linear, EngineError> {
            let b = st.f32(&format!("{name}.bias"), &[n])?;
            if int8_only(name) {
                return Ok(Linear::int8_only(n, k, &b));
            }
            let w = st.f32(&format!("{name}.weight"), &[n, k])?;
            Ok(Linear::new(&w, n, k, Some(&b)))
        };
        let norm = |name: &str| -> Result<Norm, EngineError> {
            Ok(Norm {
                g: st.f32(&format!("{name}.weight"), &[d])?,
                b: st.f32(&format!("{name}.bias"), &[d])?,
            })
        };
        // Stem layer 1: (ch, 1, 3, 3) -> [ch][9].
        let c1 = st.f32("encoder.stem.c1.weight", &[ch, 1, 3, 3])?;
        let mut c1_w = vec![0.0f32; 9 * ch];
        for c in 0..ch {
            for t in 0..9 {
                c1_w[t * ch + c] = c1[c * 9 + t];
            }
        }
        let c1_b = st.f32("encoder.stem.c1.bias", &[ch])?;
        // Stem layer 2: (ch_out, ch_in, 3, 3) -> rows ch_out, K index (kh*3+kw)*ch + c_in.
        let c2_b = st.f32("encoder.stem.c2.bias", &[ch])?;
        let c2 = if int8_only("encoder.stem.c2") {
            Linear::int8_only(ch, 9 * ch, &c2_b)
        } else {
            let w2 = st.f32("encoder.stem.c2.weight", &[ch, ch, 3, 3])?;
            let mut w2p = vec![0.0f32; ch * 9 * ch];
            for o in 0..ch {
                for i in 0..ch {
                    for t in 0..9 {
                        w2p[o * 9 * ch + t * ch + i] = w2[(o * ch + i) * 9 + t];
                    }
                }
            }
            Linear::new(&w2p, ch, 9 * ch, Some(&c2_b))
        };
        // Stem projection: K index c * f2 + f in torch; f * ch + c here.
        let kin = ch * a.f2;
        let so_b = st.f32("encoder.stem.out.bias", &[d])?;
        let stem_out = if int8_only("encoder.stem.out") {
            Linear::int8_only(d, kin, &so_b)
        } else {
            let wo = st.f32("encoder.stem.out.weight", &[d, kin])?;
            let mut wop = vec![0.0f32; d * kin];
            for o in 0..d {
                for c in 0..ch {
                    for f in 0..a.f2 {
                        wop[o * kin + f * ch + c] = wo[o * kin + c * a.f2 + f];
                    }
                }
            }
            Linear::new(&wop, d, kin, Some(&so_b))
        };
        let mut blocks = Vec::with_capacity(a.n_blocks);
        let names = (0..a.lower)
            .map(|i| format!("encoder.blocks.{i}"))
            .chain((0..a.mid).map(|i| format!("encoder.mid_blocks.{i}")))
            .chain((0..a.fin).map(|i| format!("encoder.final_blocks.{i}")));
        for p in names {
            let dw = st.f32(&format!("{p}.conv.dw.weight"), &[d, 1, a.kernel])?;
            let mut dw_w = vec![0.0f32; a.kernel * d];
            for c in 0..d {
                for t in 0..a.kernel {
                    dw_w[t * d + c] = dw[c * a.kernel + t];
                }
            }
            blocks.push(Block {
                ff1_norm: norm(&format!("{p}.ff1.norm"))?,
                ff1_w1: lin(&format!("{p}.ff1.w1"), ffn, d)?,
                ff1_w2: lin(&format!("{p}.ff1.w2"), d, ffn)?,
                att_norm: norm(&format!("{p}.att.norm"))?,
                qkv: lin(&format!("{p}.att.qkv"), 3 * d, d)?,
                att_out: lin(&format!("{p}.att.out"), d, d)?,
                conv_norm: norm(&format!("{p}.conv.norm"))?,
                pw1: lin(&format!("{p}.conv.pw1"), 2 * d, d)?,
                dw_w,
                dw_b: st.f32(&format!("{p}.conv.dw.bias"), &[d])?,
                dnorm: norm(&format!("{p}.conv.dnorm"))?,
                pw2: lin(&format!("{p}.conv.pw2"), d, d)?,
                ff2_norm: norm(&format!("{p}.ff2.norm"))?,
                ff2_w1: lin(&format!("{p}.ff2.w1"), ffn, d)?,
                ff2_w2: lin(&format!("{p}.ff2.w2"), d, ffn)?,
                post_norm: if a.post_block_norm {
                    Some(norm(&format!("{p}.norm"))?)
                } else {
                    None
                },
            });
        }
        let final_norm = if a.post_block_norm {
            None
        } else {
            Some(norm("encoder.final_norm")?)
        };
        let rope_inv = st.f32("engine.rope_inv_freq", &[a.dh / 2])?;
        let (pair, restore) = if a.mid > 0 {
            (
                Some(lin("encoder.pair", d, 2 * d)?),
                Some(lin("encoder.restore", 2 * d, d)?),
            )
        } else {
            (None, None)
        };
        let emb_raw = st.f32("predictor.emb.weight", &[a.vocab, a.pred_emb])?;
        let pred_in = a.ctx_init.len() * a.pred_emb;
        let pred_w = st.f32("predictor.proj.weight", &[a.joiner, pred_in])?;
        let pred_b = st.f32("predictor.proj.bias", &[a.joiner])?;
        let pred_cache = (a.vocab <= 1024 && a.ctx_init.len() == 2).then(|| {
            let (v, e, jn) = (a.vocab, a.pred_emb, a.joiner);
            let mut h0 = vec![0.0f32; v * jn];
            let mut h1 = vec![0.0f32; v * jn];
            for tok in 0..v {
                let er = &emb_raw[tok * e..(tok + 1) * e];
                for j in 0..jn {
                    let wr = &pred_w[j * 2 * e..(j + 1) * 2 * e];
                    let mut s0 = f64::from(pred_b[j]);
                    let mut s1 = 0.0f64;
                    for kk in 0..e {
                        let ev = f64::from(er[kk]);
                        s0 += f64::from(wr[kk]) * ev;
                        s1 += f64::from(wr[e + kk]) * ev;
                    }
                    h0[tok * jn + j] = s0 as f32;
                    h1[tok * jn + j] = s1 as f32;
                }
            }
            PredCache { h0, h1 }
        });
        let (emb, pred_proj) = if live_only && pred_cache.is_some() {
            drop(emb_raw);
            drop(pred_w);
            drop(pred_b);
            (Vec::new(), Linear::int8_only(1, 1, &[0.0]))
        } else {
            let proj = Linear::new(&pred_w, a.joiner, pred_in, Some(&pred_b));
            (emb_raw, proj)
        };
        let joiner_b = st.f32("joiner.out.bias", &[a.vocab])?;
        let (joiner_out, blank_cert_f32) = if int8_only("joiner.out") {
            (Linear::int8_only(a.vocab, a.joiner, &joiner_b), None)
        } else {
            let joiner_w = st.f32("joiner.out.weight", &[a.vocab, a.joiner])?;
            let cert = BlankCert::from_row_major(&joiner_w, &joiner_b, a.vocab, a.joiner, a.blank);
            (
                Linear::new(&joiner_w, a.vocab, a.joiner, Some(&joiner_b)),
                cert,
            )
        };
        let ctc_head =
            if !live_only && st.contains("ctc_head.weight") && st.contains("ctc_head.bias") {
                let b_shape = st.shape("ctc_head.bias").unwrap_or(&[]);
                if b_shape.len() != 1 || b_shape[0] < 2 {
                    return Err(EngineError::Shape(format!(
                        "ctc_head.bias: invalid shape {b_shape:?}"
                    )));
                }
                let cv = b_shape[0];
                bounded("ctc_vocab", cv, 1 << 20)?;
                let cw = st.f32("ctc_head.weight", &[cv, d])?;
                let cb = st.f32("ctc_head.bias", &[cv])?;
                Some(Linear::new(&cw, cv, d, Some(&cb)))
            } else {
                None
            };
        Ok(Self {
            pair,
            restore,
            c1_w,
            c1_b,
            c2,
            stem_out,
            blocks,
            final_norm,
            enc_proj: lin("joiner.enc_proj", a.joiner, d)?,
            emb,
            pred_proj,
            pred_cache,
            joiner_out,
            ctc_head,
            phone_head: None,
            blank_cert_f32,
            blank_cert_i8: None,
            rope_inv,
            mel_cfg,
            tokens,
            assets: LoadedAssetsIdentity::default(),
            int8_prepared: None,
            root: root.to_path_buf(),
            arch,
        })
    }
}
