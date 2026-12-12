//! H313 research arm (`isosyll transcribe --mode live --live-rerank FIT`): rerank the live
//! beam's final n-best at the end of each file with the frozen H261 content-word reranker.
//!
//! This is the H305/H318 "endpoint H261" path. It reuses the final pass's files from the model
//! bundle (`lm/t2.utfr` L2R Transformer, `lm/final.ulm` for the M5 feature,
//! `final/content-lexicon.json`) with a live-TRAIN weight fit given on the command line. The
//! selection matches the H318 replay:
//! 1. candidates are the beam hypotheses sorted by fused beam score;
//! 2. `CommitContentReranker::score_batch` routes on the top-1 minus top-2 gap (the fit's `skip`)
//!    and returns fused scores, or the beam scores unchanged when not routed;
//! 3. hypotheses with identical word sequences are merged by `logaddexp` and the best group wins
//!    (ties go to the earlier candidate).
//!
//! Without the flag the live path is unchanged.

use std::path::Path;

use ultra_engine::commit::{aggregate_duplicate_hyps, CommitContentReranker};
use ultra_engine::{Engine, EngineStream, NgramLm, TfRescorer, TfWorkspace};

use crate::decode::e2s;
use crate::model::ModelDir;

pub struct LiveReranker {
    content: CommitContentReranker,
    l2r: TfRescorer,
    lm: NgramLm,
    ws: TfWorkspace,
}

impl LiveReranker {
    /// Load the live fit `fit` plus the bundle's lexicon, L2R Transformer and final M5 LM.
    pub fn load(dir: &ModelDir, fit: &Path) -> Result<Self, String> {
        let lexicon = dir.content_lexicon();
        let content = CommitContentReranker::from_files(fit, &lexicon)
            .map_err(|e| format!("{} / {}: {e}", fit.display(), lexicon.display()))?;
        let t2 = dir.final_rescorer();
        let l2r = TfRescorer::load(&t2).map_err(|e| format!("{}: {e}", t2.display()))?;
        content
            .validate_model(&l2r)
            .map_err(|e| format!("{}: {e}", t2.display()))?;
        let lm_path = dir.final_lm();
        let lm = NgramLm::load(&lm_path).map_err(|e| format!("{}: {e}", lm_path.display()))?;
        let mut ws = TfWorkspace::default();
        ws.set_act7(false);
        Ok(Self {
            content,
            l2r,
            lm,
            ws,
        })
    }

    /// The reranked transcript of a finished stream, or `None` when the beam has fewer than two
    /// hypotheses (the caller keeps the engine's top-1).
    pub fn select(
        &mut self,
        engine: &Engine,
        stream: &EngineStream,
    ) -> Result<Option<String>, String> {
        let Some(beam) = &stream.dec.beam else {
            return Ok(None);
        };
        if beam.hyps.len() < 2 {
            return Ok(None);
        }
        let mut hyps: Vec<_> = beam.hyps.iter().collect();
        hyps.sort_by(|a, b| b.score.total_cmp(&a.score));
        let candidates: Vec<(&[u32], f32)> = hyps
            .iter()
            .map(|h| (&h.tokens[h.ctx_start..], h.score))
            .collect();
        let scores = self
            .content
            .score_batch(&self.l2r, engine.isa, &self.lm, &candidates, &mut self.ws)
            .map_err(e2s)?;
        let texts: Vec<(String, f32)> = hyps
            .iter()
            .zip(scores)
            .map(|(h, s)| {
                let ids: Vec<i64> = h.tokens.iter().map(|&t| i64::from(t)).collect();
                (engine.model.tokens.decode_ids(&ids), s)
            })
            .collect();
        Ok(pick(aggregate_duplicate_hyps(&texts)))
    }
}

/// Highest merged score; ties go to the group whose first candidate ranked earlier.
fn pick(merged: Vec<(Vec<String>, String, f32, usize)>) -> Option<String> {
    merged
        .into_iter()
        .max_by(|a, b| a.2.total_cmp(&b.2).then_with(|| b.3.cmp(&a.3)))
        .map(|(_, text, _, _)| text)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn g(words: &str, score: f32, first: usize) -> (Vec<String>, String, f32, usize) {
        (
            words.split_whitespace().map(str::to_owned).collect(),
            words.to_owned(),
            score,
            first,
        )
    }

    #[test]
    fn pick_takes_the_best_merged_group() {
        let merged = vec![g("A B", -2.0, 0), g("A C", -1.0, 1)];
        assert_eq!(pick(merged).as_deref(), Some("A C"));
    }

    #[test]
    fn pick_breaks_ties_toward_the_earlier_candidate() {
        let merged = vec![g("A B", -1.0, 0), g("A C", -1.0, 1)];
        assert_eq!(pick(merged).as_deref(), Some("A B"));
    }

    #[test]
    fn duplicate_texts_pool_their_mass_before_the_pick() {
        // Two segmentations of "A C" (each e^-1.2) outweigh one "A B" (e^-1.0).
        let merged = aggregate_duplicate_hyps(&[
            ("A B".into(), -1.0),
            ("A C".into(), -1.2),
            ("A  C".into(), -1.2),
        ]);
        assert_eq!(pick(merged).as_deref(), Some("A C"));
    }

    #[test]
    fn missing_files_are_named() {
        let td = tempfile::tempdir().expect("tempdir");
        let dir = ModelDir {
            root: td.path().to_path_buf(),
        };
        let err = LiveReranker::load(&dir, &td.path().join("fit.json"))
            .err()
            .expect("no files");
        assert!(err.contains("fit.json"), "{err}");
    }
}
