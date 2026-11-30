//! Compositional lexicons for everyday core scenes, minimal pairs, fast contractions,
//! and engineering/dictation prompts with short variable slots to avoid 6-gram collisions.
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

fn turbo_tail(rng: &mut u64, rate: RateBucket) -> &'static str {
    if rate != RateBucket::Turbo {
        return "";
    }
    pick(
        rng,
        &[
            " before sunrise",
            " after lunch",
            " near dusk",
            " on Tuesday",
            " this evening",
            " before noon",
        ],
    )
}

/// Everyday descriptive & narrative sentences (>1M unique zero-6-gram-collision combinations).
pub fn gen_everyday_prompt(rng: &mut u64, rate: RateBucket) -> (String, String, String) {
    let tail = turbo_tail(rng, rate);
    let adj = pick(
        rng,
        &[
            "Crisp", "Warm", "Quiet", "Bright", "Smooth", "Heavy", "Golden", "Fresh", "Cool",
            "Gentle", "Steady", "Silver", "Narrow", "Damp", "Clear", "Tall", "Light", "Pale",
        ],
    );
    let subj = pick(
        rng,
        &[
            "mist", "breeze", "rain", "light", "smoke", "water", "dust", "wind", "air", "fog",
            "snow", "tide", "clouds", "leaves", "sparks", "bells",
        ],
    );
    let verb = pick(
        rng,
        &[
            "drifted", "settled", "rolled", "swept", "lingered", "moved", "echoed", "glided",
            "curled", "tumbled", "lapped", "shifted", "spread", "passed",
        ],
    );
    let adv = pick(
        rng,
        &[
            "slowly", "softly", "quietly", "cleanly", "gently", "steadily", "smoothly", "briskly",
            "calmly", "swiftly",
        ],
    );
    let prep = pick(
        rng,
        &[
            "across", "over", "past", "through", "beside", "along", "around", "near",
        ],
    );
    let adj2 = pick(
        rng,
        &[
            "wooden",
            "brick",
            "granite",
            "mossy",
            "empty",
            "narrow",
            "shallow",
            "tall",
            "old",
            "sunlit",
            "painted",
            "stone",
            "weathered",
            "cedar",
        ],
    );
    let place = pick(
        rng,
        &[
            "pier",
            "courtyard",
            "ridge",
            "fence",
            "platform",
            "lane",
            "stream",
            "valley",
            "foundry",
            "path",
            "landing",
            "chimney",
            "harbor",
            "bridge",
            "garden",
            "meadow",
        ],
    );
    let s = format!("{adj} {subj} {verb} {adv} {prep} the {adj2} {place}{tail}.");
    (s.clone(), s, format!("core_{subj}_{verb}_{place}"))
}

/// Acoustic minimal-pair contrasts targeting fricatives, stop voicing, liquids, nasals, and vowels.
pub fn gen_minimal_pair_prompt(rng: &mut u64, rate: RateBucket) -> (String, String, String) {
    const PAIRS: &[(&str, &str, &str)] = &[
        ("s_sh", "sip", "ship"),
        ("sh_ch", "ship", "chip"),
        ("ch_sh", "cheap", "sheep"),
        ("s_z", "sink", "zinc"),
        ("th_f", "thin", "fin"),
        ("th_s", "think", "sink"),
        ("v_w", "vest", "west"),
        ("v_f", "vine", "fine"),
        ("p_b", "pack", "back"),
        ("p_b2", "pat", "bat"),
        ("t_d", "time", "dime"),
        ("t_d2", "train", "drain"),
        ("k_g", "coat", "goat"),
        ("k_g2", "cold", "gold"),
        ("r_l", "right", "light"),
        ("r_l2", "frame", "flame"),
        ("r_w", "ring", "wing"),
        ("n_ng", "run", "rung"),
        ("n_ng2", "win", "wing"),
        ("m_n", "map", "nap"),
        ("ee_ih", "feel", "fill"),
        ("ee_ih2", "peak", "pick"),
        ("oo_uh", "pool", "pull"),
        ("oo_uh2", "fool", "full"),
        ("ae_eh", "pan", "pen"),
        ("ae_eh2", "bad", "bed"),
        ("ch_j", "cheer", "jeer"),
        ("f_p", "fast", "past"),
        ("d_th", "day", "they"),
        ("st_sk", "stack", "mask"),
    ];
    let (tag, a, b) = PAIRS[(next_u64(rng) as usize) % PAIRS.len()];
    let lead = pick(
        rng,
        &[
            "Compare",
            "Separate",
            "Pronounce",
            "Keep",
            "Contrast",
            "Notice",
            "Check",
            "Speak",
        ],
    );
    let mid = pick(
        rng,
        &[
            "clearly beside",
            "sharply against",
            "right before",
            "distinct from",
            "next to",
            "instead of",
        ],
    );
    let ctx = pick(
        rng,
        &[
            "in quick speech",
            "on this mic",
            "at brisk pace",
            "without blur",
            "in one breath",
            "on every take",
            "during review",
            "at steady speed",
        ],
    );
    let end = pick(
        rng,
        &[
            "today",
            "right now",
            "for training",
            "very cleanly",
            "with ease",
            "each time",
        ],
    );
    let tail = turbo_tail(rng, rate);
    let s = format!("{lead} {a} {mid} {b} {ctx} {end}{tail}.");
    (s.clone(), s, format!("mp_{tag}_{lead}_{ctx}"))
}

/// Fast-speech contractions, negations & function-word clusters with exact spoken expansions.
pub fn gen_contraction_prompt(rng: &mut u64, rate: RateBucket) -> (String, String, String) {
    const STARTERS: &[(&str, &str, &str)] = &[
        ("idve", "I'd've thought", "I would have thought"),
        ("shouldntve", "We shouldn't've", "We should not have"),
        ("wouldntve", "She wouldn't've", "She would not have"),
        ("couldve", "They could've", "They could have"),
        ("wont", "He won't", "He will not"),
        ("dont", "Don't forget", "Do not forget"),
        ("theyve", "They've already", "They have already"),
        ("youll", "You'll see", "You will see"),
        ("im", "I'm ready", "I am ready"),
        ("isnt", "Isn't it", "Is not it"),
        ("havent", "We haven't", "We have not"),
        ("cant", "We can't", "We can not"),
    ];
    let (tag, disp_s, spok_s) = STARTERS[(next_u64(rng) as usize) % STARTERS.len()];
    let tail = turbo_tail(rng, rate);
    let (mid_d, mid_s) = match tag {
        "idve" => pick_pair(
            rng,
            &[
                ("they're done with", "they are done with"),
                ("we're ready for", "we are ready for"),
                ("it's clear on", "it is clear on"),
                ("he's back from", "he is back from"),
                ("she's finished", "she is finished"),
            ],
        ),
        "shouldntve" | "wouldntve" | "couldve" | "theyve" | "havent" => pick_pair(
            rng,
            &[
                ("skipped", "skipped"),
                ("checked", "checked"),
                ("finished", "finished"),
                ("tested", "tested"),
                ("merged", "merged"),
                ("logged", "logged"),
                ("saved", "saved"),
                ("packed", "packed"),
            ],
        ),
        "wont" | "cant" => pick_pair(
            rng,
            &[
                ("ship", "ship"),
                ("start", "start"),
                ("merge", "merge"),
                ("leave", "leave"),
                ("pause", "pause"),
                ("rush", "rush"),
                ("drop", "drop"),
            ],
        ),
        "dont" => pick_pair(
            rng,
            &[
                ("to verify", "to verify"),
                ("to check", "to check"),
                ("to save", "to save"),
                ("to close", "to close"),
                ("to review", "to review"),
            ],
        ),
        "youll" => pick_pair(
            rng,
            &[
                ("it's faster on", "it is faster on"),
                ("it's clearer in", "it is clearer in"),
                ("we're smoother on", "we are smoother on"),
                ("they're ready for", "they are ready for"),
            ],
        ),
        "im" => pick_pair(
            rng,
            &[
                ("to test", "to test"),
                ("to push", "to push"),
                ("to read", "to read"),
                ("to audit", "to audit"),
                ("to ship", "to ship"),
            ],
        ),
        _ => pick_pair(
            rng,
            &[
                ("clear that we're finishing", "clear that we are finishing"),
                ("true that they're testing", "true that they are testing"),
                ("odd that it's skipping", "odd that it is skipping"),
                ("nice that he's checking", "nice that he is checking"),
            ],
        ),
    };
    let adj = pick(
        rng,
        &[
            "final", "quiet", "latest", "local", "clean", "evening", "quick", "fresh", "daily",
            "extra",
        ],
    );
    let obj = pick(
        rng,
        &[
            "branch",
            "build",
            "profile",
            "audio take",
            "summary",
            "schedule",
            "release",
            "benchmark",
            "check",
            "session",
        ],
    );
    let when = pick(
        rng,
        &[
            "before lunch",
            "right now",
            "before noon",
            "this evening",
            "after coffee",
            "before Friday",
            "on time",
            "without lag",
        ],
    );
    let punct = if tag == "isnt" { "?" } else { "." };
    let disp = format!("{disp_s} {mid_d} the {adj} {obj} {when}{tail}{punct}");
    let spoken = format!("{spok_s} {mid_s} the {adj} {obj} {when}{tail}{punct}");
    (disp, spoken, format!("contr_{tag}_{obj}_{when}"))
}

fn pick_pair<'a>(rng: &mut u64, items: &'a [(&'a str, &'a str)]) -> (&'a str, &'a str) {
    let idx = (next_u64(rng) as usize) % items.len();
    items[idx]
}

/// Engineering, CLI, git, Rust/Python & natural voice-dictation workflows.
pub fn gen_tech_prompt(rng: &mut u64, rate: RateBucket) -> (String, String, String) {
    let tail = turbo_tail(rng, rate);
    let verb = pick(
        rng,
        &[
            "Rebase",
            "Merge",
            "Verify",
            "Inspect",
            "Benchmark",
            "Profile",
            "Export",
            "Rebuild",
            "Format",
            "Audit",
            "Review",
            "Tag",
            "Package",
            "Sync",
        ],
    );
    let adj = pick(
        rng,
        &[
            "feature",
            "streaming",
            "personal",
            "quantized",
            "release",
            "audio",
            "terminal",
            "kernel",
            "strict",
            "static",
            "compact",
            "cached",
        ],
    );
    let obj = pick(
        rng,
        &[
            "branch",
            "decoder",
            "profile",
            "checkpoint",
            "archive",
            "buffer",
            "renderer",
            "dispatch",
            "suite",
            "scheduler",
            "snapshot",
            "manifest",
        ],
    );
    let prep = pick(rng, &["before", "after", "while", "without"]);
    let clause = match prep {
        "without" => pick(
            rng,
            &[
                "breaking tests",
                "dropping audio",
                "clipping speech",
                "holding locks",
                "extra noise",
                "stale caches",
            ],
        ),
        _ => pick(
            rng,
            &[
                "pushing main",
                "running clippy",
                "opening review",
                "starting training",
                "building mac",
                "finishing smoke",
                "logging status",
                "saving receipts",
            ],
        ),
    };
    let loc = pick(
        rng,
        &[
            "on Linux",
            "on Mac",
            "in CI",
            "locally",
            "this morning",
            "tonight",
            "right away",
            "cleanly",
        ],
    );
    let s = format!("{verb} the {adj} {obj} {prep} {clause} {loc}{tail}.");
    (s.clone(), s, format!("tech_{verb}_{obj}_{clause}"))
}
