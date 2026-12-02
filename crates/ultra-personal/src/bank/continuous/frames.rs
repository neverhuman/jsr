//! Frozen version-one grammatical structures and mixed-radix ordering.
use super::phrases::*;
use super::scenes::*;
use super::technical::*;
use super::vocabulary::*;
use super::{slot, GENERATOR_CAPACITY};

pub(super) const FAMILIES: [&str; 16] = [
    "transfer-request",
    "schedule-question",
    "work-plan",
    "everyday-description",
    "option-comparison",
    "explanation-request",
    "negative-precaution",
    "technical-status",
    "everyday-preference",
    "conditional-plan",
    "reason-question",
    "either-choice",
    "delegated-request",
    "opinion-question",
    "technical-expectation",
    "after-event-plan",
];

pub(super) const COUNTS: [u64; 16] = [
    8 * 32 * 32 * 32,
    8 * 32 * 16 * 32,
    8 * 32 * 32 * 32,
    32 * 32 * 32 * 16,
    8 * 32 * 16 * 32,
    8 * 32 * 32 * 32,
    8 * 32 * 32,
    4 * 16 * 32 * 16,
    8 * 32 * 32,
    16 * 8 * 32 * 32,
    2 * 32 * 32 * 16,
    8 * 32 * 31,
    4 * 32 * 32 * 32,
    8 * 32 * 32,
    16 * 8 * 32 * 16,
    32 * 8 * 32 * 32,
];

fn sentence(parts: &[&str], question: bool) -> String {
    format!("{}{}", parts.join(" "), if question { '?' } else { '.' })
}

fn question(lead: &str) -> bool {
    matches!(
        lead.split_whitespace().next(),
        Some(
            "Can"
                | "Can't"
                | "Could"
                | "Would"
                | "Will"
                | "Should"
                | "Shouldn't"
                | "Shall"
                | "Do"
                | "What"
                | "What's"
                | "How"
                | "Have"
        )
    )
}

pub(super) fn sentence_at(ordinal: u64) -> Option<(String, &'static str)> {
    if ordinal >= GENERATOR_CAPACITY {
        return None;
    }
    let frame = (ordinal % 16) as usize;
    let round = ordinal / 16;
    let count = COUNTS[frame];
    if round >= count {
        return None;
    }
    // Coprime to every frozen frame capacity, including the choice frame's 31.
    let mut i = (round * 104_729 + 123_457) % count;
    let text = match frame {
        0 => {
            let lead = slot(&REQUEST_LEADS, &mut i);
            sentence(
                &[
                    lead,
                    slot(&TRANSFERS, &mut i),
                    slot(&RECIPIENTS, &mut i),
                    slot(&FUTURE_TIMES, &mut i),
                ],
                question(lead),
            )
        }
        1 => sentence(
            &[
                slot(&QUESTION_LEADS, &mut i),
                slot(&EVENTS, &mut i),
                slot(&VENUES, &mut i),
                slot(&FUTURE_TIMES, &mut i),
            ],
            true,
        ),
        2 => sentence(
            &[
                slot(&PLAN_LEADS, &mut i),
                slot(&WORK_ACTIONS, &mut i),
                slot(&AUDIENCES, &mut i),
                slot(&FUTURE_TIMES, &mut i),
            ],
            false,
        ),
        3 => sentence(
            &[
                slot(&PEOPLE, &mut i),
                slot(&PREDICATES, &mut i),
                slot(&PLACES, &mut i),
                slot(&PAST_TIMES, &mut i),
            ],
            false,
        ),
        4 => {
            let lead = slot(&COMPARE_LEADS, &mut i);
            sentence(
                &[
                    lead,
                    slot(&COMPARISONS, &mut i),
                    slot(&CRITERIA, &mut i),
                    slot(&FUTURE_TIMES, &mut i),
                ],
                question(lead),
            )
        }
        5 => {
            let lead = slot(&EXPLAIN_LEADS, &mut i);
            sentence(
                &[
                    lead,
                    slot(&TOPICS, &mut i),
                    slot(&RECIPIENTS, &mut i),
                    slot(&FUTURE_TIMES, &mut i),
                ],
                question(lead),
            )
        }
        6 => sentence(
            &[
                slot(&NEGATIVE_LEADS, &mut i),
                slot(&PRECAUTIONS, &mut i),
                slot(&CONDITIONS, &mut i),
            ],
            false,
        ),
        7 => sentence(
            &[
                slot(&STATUS_LEADS, &mut i),
                slot(&COMPONENTS, &mut i),
                slot(&STATUSES, &mut i),
                slot(&TECH_CONTEXTS, &mut i),
            ],
            false,
        ),
        8 => sentence(
            &[
                slot(&PREFERENCE_LEADS, &mut i),
                slot(&EVERYDAY_ACTIONS, &mut i),
                slot(&FUTURE_TIMES, &mut i),
            ],
            false,
        ),
        9 => {
            let condition = slot(&IF_CONDITIONS, &mut i);
            let lead = slot(&CONDITIONAL_LEADS, &mut i);
            let action = slot(&WORK_ACTIONS, &mut i);
            let when = slot(&FUTURE_TIMES, &mut i);
            format!("If {condition}, {lead} {action} {when}.")
        }
        10 => {
            let auxiliary = slot(&["did", "didn't"], &mut i);
            let person = slot(&PEOPLE, &mut i).to_ascii_lowercase();
            sentence(
                &[
                    "Why",
                    auxiliary,
                    &person,
                    slot(&WORK_ACTIONS, &mut i),
                    slot(&PAST_TIMES, &mut i),
                ],
                true,
            )
        }
        11 => {
            const LEADS: [&str; 8] = [
                "Would you rather",
                "Should we",
                "Would you prefer to",
                "Do you want to",
                "Would you like to",
                "Shall we",
                "Can we",
                "Could we",
            ];
            let lead = slot(&LEADS, &mut i);
            let first = (i % 32) as usize;
            i /= 32;
            let other = (first + 1 + (i % 31) as usize) % 32;
            sentence(
                &[lead, WORK_ACTIONS[first], "or", WORK_ACTIONS[other]],
                true,
            )
        }
        12 => {
            let lead = slot(&DESIRE_LEADS, &mut i);
            let person = slot(&PEOPLE, &mut i).to_ascii_lowercase();
            sentence(
                &[
                    lead,
                    &person,
                    "to",
                    slot(&WORK_ACTIONS, &mut i),
                    slot(&FUTURE_TIMES, &mut i),
                ],
                false,
            )
        }
        13 => sentence(
            &[
                slot(&OPINION_LEADS, &mut i),
                slot(&COMPARISONS, &mut i),
                slot(&AUDIENCES, &mut i),
            ],
            true,
        ),
        14 => sentence(
            &[
                "The",
                slot(&COMPONENTS, &mut i),
                slot(&MODALS, &mut i),
                slot(&TECH_ACTIONS, &mut i),
                slot(&TECH_CONTEXTS, &mut i),
            ],
            false,
        ),
        15 => {
            let event = slot(&EVENTS, &mut i);
            let lead = slot(&PLAN_LEADS, &mut i);
            let lead = if lead.starts_with('I') {
                lead.to_owned()
            } else {
                lead.to_ascii_lowercase()
            };
            let action = slot(&WORK_ACTIONS, &mut i);
            let audience = slot(&AUDIENCES, &mut i);
            format!("After {event}, {lead} {action} {audience}.")
        }
        _ => unreachable!("frame is an ordinal remainder"),
    };
    Some((text, FAMILIES[frame]))
}
