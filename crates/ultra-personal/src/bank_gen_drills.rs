//! Active error-driven personal drill synthesizer (`Tier 4: ErrorDrill`).
//! Weaves live missed/misheard words and their acoustic confusion neighbors into fresh,
//! natural single-breath sentences, always restricted to `DataSplit::Train`.
#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use crate::rate::RateBucket;

const CONFUSION_NEIGHBORS: &[(&str, &str)] = &[
    ("fifteen", "fifty"),
    ("thirteen", "thirty"),
    ("fourteen", "forty"),
    ("sixteen", "sixty"),
    ("seventeen", "seventy"),
    ("eighteen", "eighty"),
    ("nineteen", "ninety"),
    ("can", "cannot"),
    ("ship", "chip"),
    ("thin", "fin"),
    ("then", "than"),
    ("there", "their"),
    ("merge", "purge"),
    ("branch", "bench"),
    ("frame", "flame"),
    ("lock", "log"),
    ("pack", "back"),
    ("coat", "goat"),
    ("feel", "fill"),
    ("pull", "pool"),
    ("run", "rung"),
    ("test", "text"),
    ("pass", "path"),
    ("patch", "batch"),
    ("cache", "crash"),
    ("live", "life"),
    ("read", "red"),
    ("write", "right"),
    ("wait", "weight"),
    ("hear", "here"),
    ("two", "too"),
    ("fast", "past"),
    ("voice", "choice"),
    ("train", "drain"),
    ("sleep", "sheep"),
    ("clean", "clear"),
];

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn find_neighbor(word: &str) -> Option<&'static str> {
    for &(a, b) in CONFUSION_NEIGHBORS {
        if word.eq_ignore_ascii_case(a) {
            return Some(b);
        }
        if word.eq_ignore_ascii_case(b) {
            return Some(a);
        }
    }
    None
}

fn is_drillable_word(w: &str) -> bool {
    let len = w.chars().count();
    (2..=20).contains(&len) && w.chars().all(|c| c.is_ascii_alphabetic() || c == '\'')
}

/// Synthesize a natural `Tier 4: ErrorDrill` prompt targeting the hottest missed words.
/// Returns `None` if `error_word_heat` has no eligible missed words yet.
pub fn gen_error_drill_prompt(
    rng: &mut u64,
    error_word_heat: &BTreeMap<String, f32>,
    rate: RateBucket,
) -> Option<(String, String, String)> {
    let mut hot: Vec<(&str, f32)> = error_word_heat
        .iter()
        .filter(|(w, heat)| **heat > 0.0 && is_drillable_word(w))
        .map(|(w, h)| (w.as_str(), *h))
        .collect();
    if hot.is_empty() {
        return None;
    }
    hot.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    let top_n = hot.len().min(8);
    let primary = hot[(next_u64(rng) as usize) % top_n].0;
    let secondary = if hot.len() >= 2 {
        let idx = (next_u64(rng) as usize) % top_n;
        let cand = hot[idx].0;
        if cand != primary {
            Some(cand)
        } else {
            hot.iter().find(|(w, _)| *w != primary).map(|(w, _)| *w)
        }
    } else {
        None
    };

    let tail = if rate == RateBucket::Turbo {
        " during the fast voice check"
    } else {
        ""
    };

    if let Some(neighbor) = find_neighbor(primary) {
        let pattern = (next_u64(rng) as usize) % 4;
        let s = match pattern {
            0 => format!("Did you clearly say {primary} instead of {neighbor} on that line{tail}?"),
            1 => {
                format!("Keep {primary} sharp and separate from {neighbor} at natural speed{tail}.")
            }
            2 => format!("Compare {primary} directly against {neighbor} before moving on{tail}."),
            _ => format!("Please pronounce {primary} once and then say {neighbor} clearly{tail}."),
        };
        return Some((s.clone(), s, format!("drill_pair_{primary}_{neighbor}")));
    }

    if let Some(sec) = secondary {
        let pattern = (next_u64(rng) as usize) % 4;
        let s = match pattern {
            0 => format!("Remember to say {primary} and {sec} clearly in one smooth breath{tail}."),
            1 => format!("Did the transcript capture both {primary} and {sec} accurately{tail}?"),
            2 => format!("Keep {primary} distinct while transitioning quickly into {sec}{tail}."),
            _ => format!("Check how cleanly {primary} sounds right beside {sec} today{tail}."),
        };
        return Some((s.clone(), s, format!("drill_duo_{primary}_{sec}")));
    }

    let pattern = (next_u64(rng) as usize) % 4;
    let s = match pattern {
        0 => format!("Say the word {primary} clearly in the middle of this sentence{tail}."),
        1 => format!("Did the microphone catch {primary} without clipping or blur{tail}?"),
        2 => format!("Keep {primary} crisp even when reading at a brisk steady pace{tail}."),
        _ => format!("Read {primary} naturally so the model adapts to your exact voice{tail}."),
    };
    Some((s.clone(), s, format!("drill_solo_{primary}")))
}
