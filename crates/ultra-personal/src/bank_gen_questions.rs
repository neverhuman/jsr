//! Natural rising-intonation yes/no and `wh-` conversational question generator.
//! Uses 2-3 word semantic slots so consecutive prompts avoid 6-gram overlap while reading naturally.
#![forbid(unsafe_code)]

use crate::rate::RateBucket;

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn pick<'a>(rng: &mut u64, items: &'a [&'a str]) -> &'a str {
    let idx = (next_u64(rng) as usize) % items.len();
    items[idx]
}

fn turbo_when(rng: &mut u64, rate: RateBucket) -> &'static str {
    if rate != RateBucket::Turbo {
        return "";
    }
    pick(
        rng,
        &[
            " before noon",
            " right now",
            " after lunch",
            " this evening",
            " before leaving",
            " on Tuesday",
            " before rain",
            " after coffee",
        ],
    )
}

/// Generate natural conversational questions (>20M combinations, zero static 6-gram spans).
pub fn gen_question_prompt(rng: &mut u64, rate: RateBucket) -> (String, String, String) {
    let tail = turbo_when(rng, rate);
    match (next_u64(rng) as usize) % 5 {
        0 => {
            let aux = pick(
                rng,
                &["Did", "Could", "Would", "Should", "Can", "Will", "Might"],
            );
            let who = pick(
                rng,
                &[
                    "you", "we", "they", "Sarah", "David", "Maya", "Alex", "Jordan",
                ],
            );
            let verb = pick(
                rng,
                &[
                    "pack", "check", "bring", "grab", "move", "label", "clean", "charge", "rinse",
                    "fold", "find", "return", "borrow", "open",
                ],
            );
            let adj = pick(
                rng,
                &[
                    "spare", "blue", "silver", "linen", "quiet", "warm", "green", "folded",
                    "fresh", "small", "wooden", "extra", "brass", "heavy",
                ],
            );
            let item = pick(
                rng,
                &[
                    "charger", "folder", "thermos", "notebook", "headset", "blanket", "cable",
                    "umbrella", "teapot", "toolbox", "battery", "jacket", "lantern", "camera",
                ],
            );
            let prep = pick(rng, &["before", "after", "during", "around", "near"]);
            let when = pick(
                rng,
                &[
                    "breakfast",
                    "lunch",
                    "dinner",
                    "sunset",
                    "the meeting",
                    "the flight",
                    "the hike",
                    "the train",
                    "the call",
                    "the drive",
                ],
            );
            let s = format!("{aux} {who} {verb} the {adj} {item} {prep} {when}{tail}?");
            (s.clone(), s, format!("q0_{verb}_{item}_{when}"))
        }
        1 => {
            let lead = pick(
                rng,
                &[
                    "Where did",
                    "Why did",
                    "When did",
                    "How did",
                    "Who saw",
                    "Which room has",
                ],
            );
            let who = if lead.starts_with("Who") || lead.starts_with("Which") {
                ""
            } else {
                pick(
                    rng,
                    &[" you", " we", " they", " she", " he", " Sam", " Priya"],
                )
            };
            let act = if lead.starts_with("Who") || lead.starts_with("Which") {
                ""
            } else {
                pick(
                    rng,
                    &[
                        " leave", " put", " place", " drop", " store", " hide", " carry", " spot",
                    ],
                )
            };
            let adj = pick(
                rng,
                &[
                    "old", "red", "brass", "glass", "cedar", "woven", "compact", "bright",
                    "leather", "steel", "ceramic", "yellow",
                ],
            );
            let obj = pick(
                rng,
                &[
                    "key ring",
                    "wrench",
                    "trail map",
                    "coffee mill",
                    "microphone",
                    "canvas bag",
                    "reading lamp",
                    "water bottle",
                    "tape measure",
                    "sketch pad",
                ],
            );
            let prep = pick(rng, &["beside", "inside", "under", "near", "behind", "by"]);
            let loc = pick(
                rng,
                &[
                    "the pantry",
                    "the desk",
                    "the porch",
                    "the closet",
                    "the shelf",
                    "the counter",
                    "the hallway",
                    "the bench",
                    "the window",
                    "the entry",
                ],
            );
            let s = format!("{lead}{who}{act} the {adj} {obj} {prep} {loc}{tail}?");
            (s.clone(), s, format!("q1_{obj}_{loc}"))
        }
        2 => {
            let aux = pick(rng, &["Should", "Could", "Would", "Can", "Will"]);
            let who = pick(
                rng,
                &["we", "you", "they", "Sarah", "David", "Maya", "the crew"],
            );
            let v1 = pick(
                rng,
                &[
                    "take", "try", "book", "visit", "walk", "check", "order", "cook", "test",
                    "pick",
                ],
            );
            let o1 = pick(
                rng,
                &[
                    "the ferry",
                    "the trail",
                    "the bakery",
                    "iced tea",
                    "early train",
                    "studio mic",
                    "side road",
                    "warm soup",
                    "green path",
                    "quiet room",
                ],
            );
            let v2 = pick(
                rng,
                &[
                    "drive", "wait", "stop", "switch", "grab", "catch", "keep", "save", "meet",
                    "stay",
                ],
            );
            let o2 = pick(
                rng,
                &[
                    "by coast",
                    "until dusk",
                    "at market",
                    "to headset",
                    "hot coffee",
                    "late bus",
                    "near harbor",
                    "past noon",
                    "in town",
                    "till Friday",
                ],
            );
            let s = format!("{aux} {who} {v1} {o1} or {v2} {o2}{tail}?");
            (s.clone(), s, format!("q2_{v1}_{o1}_{o2}"))
        }
        3 => {
            let q = pick(
                rng,
                &[
                    "How fast can",
                    "How well does",
                    "How soon will",
                    "How often should",
                    "Why would",
                ],
            );
            let subj = pick(
                rng,
                &[
                    "the team",
                    "your mic",
                    "that train",
                    "the oven",
                    "this script",
                    "the ferry",
                    "that route",
                    "the filter",
                ],
            );
            let verb = pick(
                rng,
                &[
                    "warm up", "finish", "reach", "handle", "clear", "update", "sync", "verify",
                    "process", "deliver",
                ],
            );
            let obj = pick(
                rng,
                &[
                    "morning traffic",
                    "the audio queue",
                    "quiet pauses",
                    "weekly notes",
                    "fresh bread",
                    "the harbor run",
                    "background noise",
                    "long recordings",
                    "the daily backup",
                    "shared calendars",
                ],
            );
            let place = pick(
                rng,
                &[
                    "today",
                    "this week",
                    "at home",
                    "in transit",
                    "on battery",
                    "under load",
                    "without lag",
                    "on schedule",
                ],
            );
            let s = format!("{q} {subj} {verb} {obj} {place}{tail}?");
            (s.clone(), s, format!("q3_{subj}_{verb}_{obj}"))
        }
        _ => {
            let lead = pick(
                rng,
                &[
                    "Can you tell if",
                    "Do you know whether",
                    "Did anyone check if",
                    "Could we verify whether",
                    "Did she confirm if",
                ],
            );
            let subj = pick(
                rng,
                &[
                    "the ferry",
                    "the bakery",
                    "the studio",
                    "the package",
                    "the headset",
                    "the train",
                    "the market",
                    "the library",
                    "the porch",
                    "the bridge",
                ],
            );
            let state = pick(
                rng,
                &[
                    "is open",
                    "runs early",
                    "arrived safely",
                    "stays quiet",
                    "clears quickly",
                    "works cleanly",
                    "opens soon",
                    "closes late",
                    "holds steady",
                    "looks dry",
                ],
            );
            let when = pick(
                rng,
                &[
                    "this morning",
                    "before dusk",
                    "past noon",
                    "on Saturday",
                    "after rain",
                    "right now",
                    "all evening",
                    "before Monday",
                ],
            );
            let s = format!("{lead} {subj} {state} {when}{tail}?");
            (s.clone(), s, format!("q4_{subj}_{state}_{when}"))
        }
    }
}
