//! Counterbalanced comparison and promotion of output-identical preserved candidates.

use serde_json::json;
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;

use super::candidates::Candidate;
use super::config::Config;
use super::fixtures::Fixtures;
use super::provenance::common_clean_source;
use super::stats::{geometric_mean, improves, median};
use super::toolchain::PinnedToolchain;
use super::workload::workload;
use super::{err, hash_bytes, hash_file, write_json, Result, MODES};

/// Each complete block of `count` repetitions puts every candidate in every position.
/// Alternate blocks reverse their rotations; individual repetitions never mix the two rules.
fn candidate_order(repetition: usize, count: usize) -> Vec<usize> {
    if count == 0 {
        return Vec::new();
    }
    let mut order: Vec<_> = (0..count).collect();
    order.rotate_left(repetition % count);
    if (repetition / count) % 2 == 1 {
        order.reverse();
    }
    order
}

pub(super) fn compare(
    c: &Config,
    fixtures: &Fixtures,
    candidates: &[Candidate],
    expected: &BTreeMap<String, Vec<u8>>,
) -> Result<()> {
    let source_commit = common_clean_source(
        candidates.iter().map(|candidate| &candidate.binary),
        &PinnedToolchain::resolve(&c.repo)?,
    )?;
    let mut samples = vec![vec![Vec::new(); 3]; candidates.len()];
    let mut log = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(c.artifacts.join("comparison.jsonl"))
        .map_err(err)?;
    // Warm model/filesystem/code pages without including warmup in the recorded five repeats.
    for candidate in candidates {
        for mode in MODES {
            workload(
                c,
                &candidate.binary,
                mode,
                &fixtures.comparison,
                &c.artifacts.join("warmup").join(&candidate.name).join(mode),
                Some(&expected[mode]),
                None,
                false,
            )?;
        }
    }
    for repetition in 0..5 {
        for index in candidate_order(repetition, candidates.len()) {
            let candidate = &candidates[index];
            for offset in 0..3 {
                let mode_index = (offset + repetition) % 3;
                let mode = MODES[mode_index];
                println!("repeat {}/5 {} {mode}", repetition + 1, candidate.name);
                let stem = c
                    .artifacts
                    .join("runs")
                    .join(format!("repeat-{repetition}"))
                    .join(&candidate.name)
                    .join(mode);
                let (m, text) = workload(
                    c,
                    &candidate.binary,
                    mode,
                    &fixtures.comparison,
                    &stem,
                    Some(&expected[mode]),
                    None,
                    false,
                )?;
                if !m.cpu_s.is_finite() || m.cpu_s <= 0.0 {
                    return Err(
                        "process CPU measurement unavailable; cannot choose tuning winner".into(),
                    );
                }
                samples[index][mode_index].push(m.cpu_s);
                writeln!(log,"{}",json!({"candidate":candidate.name,"mode":mode,"repetition":repetition,"transcript_sha256":hash_bytes(&text),"parity":true,"measurement":m.json()})).map_err(err)?;
                log.flush().map_err(err)?;
            }
        }
    }
    let medians: Vec<Vec<f64>> = samples
        .iter()
        .map(|modes| modes.iter().map(|values| median(values)).collect())
        .collect();
    let mut winner = 0;
    let mut decisions = Vec::new();
    for index in 1..candidates.len() {
        let promoted = improves(&medians[winner], &medians[index])
            && medians[index]
                .iter()
                .zip(&medians[0])
                .all(|(new, baseline)| *new <= baseline * 1.05);
        decisions.push(json!({"incumbent":candidates[winner].name,"challenger":candidates[index].name,"promoted":promoted,
            "geometric_mean_cpu_ratio":geometric_mean(&medians[index])/geometric_mean(&medians[winner]),
            "mode_cpu_ratios":medians[index].iter().zip(&medians[winner]).map(|(a,b)|a/b).collect::<Vec<_>>() }));
        if promoted {
            winner = index;
        }
    }
    let chosen = &candidates[winner];
    let directory = c.artifacts.join("winner");
    fs::create_dir_all(&directory).map_err(err)?;
    fs::copy(&chosen.binary, directory.join("isosyll")).map_err(err)?;
    let summary = json!({"exploratory":true,"publishable_receipt":null,"winner":chosen.name,"winner_binary":directory.join("isosyll"),
        "winner_sha256":hash_file(&directory.join("isosyll"))?,"modes":MODES,"repetitions":5,"all_transcripts_identical":true,
        "candidate_order_protocol":"latin-rotations-then-reversed-blocks/v1",
        "source_commit":source_commit,"source_dirty":false,
        "candidate_orders":(0..5).map(|repetition|candidate_order(repetition,candidates.len()).into_iter().map(|index|candidates[index].name.as_str()).collect::<Vec<_>>()).collect::<Vec<_>>(),
        "criterion":"at least 3% lower geometric mean process CPU; no mode more than 5% slower; retain simpler incumbent otherwise",
        "timing_scope":"complete CLI process including model load","median_process_cpu_s":candidates.iter().zip(&medians).map(|(c,m)|json!({"candidate":c.name,"cpu_s_by_mode":m})).collect::<Vec<_>>(),
        "decisions":decisions,"observed_threads":null,"cap_hits":null,"chunk_percentiles":null,"watts":null,"joules":null});
    write_json(&c.artifacts.join("summary.json"), &summary)?;
    println!(
        "exploratory winning build: {} ({})",
        chosen.name,
        directory.join("isosyll").display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn each_candidate_occupies_every_position_in_each_complete_block() {
        for count in 2..=6 {
            for block in 0..2 {
                let mut positions = vec![BTreeSet::new(); count];
                for repetition in block * count..(block + 1) * count {
                    let order = candidate_order(repetition, count);
                    assert_eq!(
                        order.iter().copied().collect::<BTreeSet<_>>(),
                        (0..count).collect()
                    );
                    for (position, candidate) in order.into_iter().enumerate() {
                        positions[candidate].insert(position);
                    }
                }
                for occupied in positions {
                    assert_eq!(occupied, (0..count).collect());
                }
            }
        }
    }

    #[test]
    fn rotations_are_reversed_only_in_alternate_complete_blocks() {
        assert_eq!(candidate_order(0, 4), [0, 1, 2, 3]);
        assert_eq!(candidate_order(1, 4), [1, 2, 3, 0]);
        assert_eq!(candidate_order(2, 4), [2, 3, 0, 1]);
        assert_eq!(candidate_order(3, 4), [3, 0, 1, 2]);
        for count in 2..=6 {
            for offset in 0..count {
                let mut expected = candidate_order(offset, count);
                expected.reverse();
                assert_eq!(candidate_order(count + offset, count), expected);
                assert_eq!(
                    candidate_order(2 * count + offset, count),
                    candidate_order(offset, count)
                );
            }
        }
        assert!(candidate_order(0, 0).is_empty());
        assert_eq!(candidate_order(9, 1), [0]);
    }
}
