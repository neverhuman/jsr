//! Procedural English spoken-number normalizer and numeric/date/version prompt generator.
//! Produces decoupled `(display_text, spoken_text)` pairs so ASR alignment matches natural speech.
#![forbid(unsafe_code)]

use crate::rate::RateBucket;

const ONES: [&str; 20] = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];

const TENS: [&str; 10] = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];

/// Convert a non-negative integer (`0..=999_999`) into unambiguous spoken English words.
pub fn number_to_words(n: u64) -> String {
    if n < 20 {
        return ONES[n as usize].to_owned();
    }
    if n < 100 {
        let t = TENS[(n / 10) as usize];
        let r = n % 10;
        return if r == 0 {
            t.to_owned()
        } else {
            format!("{t} {}", ONES[r as usize])
        };
    }
    if n < 1_000 {
        let h = ONES[(n / 100) as usize];
        let r = n % 100;
        return if r == 0 {
            format!("{h} hundred")
        } else {
            format!("{h} hundred {}", number_to_words(r))
        };
    }
    if n < 1_000_000 {
        let k = number_to_words(n / 1_000);
        let r = n % 1_000;
        return if r == 0 {
            format!("{k} thousand")
        } else {
            format!("{k} thousand {}", number_to_words(r))
        };
    }
    digits_to_words(&n.to_string())
}

/// Spell a digit string digit-by-digit (e.g. `"503"` -> `"five zero three"`).
pub fn digits_to_words(s: &str) -> String {
    let mut parts = Vec::new();
    for ch in s.chars() {
        if let Some(d) = ch.to_digit(10) {
            parts.push(ONES[d as usize]);
        }
    }
    parts.join(" ")
}

/// Convert a day-of-month ordinal (`1..=31`) into spoken English (`"first"`, `"fourteenth"`).
pub fn ordinal_to_words(n: u32) -> String {
    match n {
        1 => "first".into(),
        2 => "second".into(),
        3 => "third".into(),
        4 => "fourth".into(),
        5 => "fifth".into(),
        6 => "sixth".into(),
        7 => "seventh".into(),
        8 => "eighth".into(),
        9 => "ninth".into(),
        10 => "tenth".into(),
        11 => "eleventh".into(),
        12 => "twelfth".into(),
        13 => "thirteenth".into(),
        14 => "fourteenth".into(),
        15 => "fifteenth".into(),
        16 => "sixteenth".into(),
        17 => "seventeenth".into(),
        18 => "eighteenth".into(),
        19 => "nineteenth".into(),
        20 => "twentieth".into(),
        21..=29 => format!("twenty {}", ordinal_to_words(n - 20)),
        30 => "thirtieth".into(),
        31 => "thirty first".into(),
        _ => number_to_words(u64::from(n)),
    }
}

/// Format an ordinal suffix for display (`1 -> "1st"`, `14 -> "14th"`).
fn display_ordinal(n: u32) -> String {
    let suffix = match n % 100 {
        11..=13 => "th",
        _ => match n % 10 {
            1 => "st",
            2 => "nd",
            3 => "rd",
            _ => "th",
        },
    };
    format!("{n}{suffix}")
}

/// Format a clock time `(hour 1..=12, min 0..=59)` into spoken words.
pub fn time_to_words(hour: u32, min: u32, meridiem: &str) -> String {
    let h = number_to_words(u64::from(hour));
    let m_part = if min == 0 {
        "o clock".to_owned()
    } else if min < 10 {
        format!("oh {}", number_to_words(u64::from(min)))
    } else {
        number_to_words(u64::from(min))
    };
    let ap = if meridiem.eq_ignore_ascii_case("AM") {
        "A M"
    } else {
        "P M"
    };
    format!("{h} {m_part} {ap}")
}

/// Expand standalone integers and simple decimals inside imported plain-text sentences so
/// personal markdown/notes containing numbers remain usable as Tier-3 prompts.
pub fn expand_inline_numbers(text: &str) -> String {
    let mut out = Vec::new();
    for tok in text.split_whitespace() {
        let trimmed = tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '.' && c != '%');
        if trimmed.is_empty() || !trimmed.chars().any(|c| c.is_ascii_digit()) {
            out.push(tok.to_owned());
            continue;
        }
        let is_pct = trimmed.ends_with('%');
        let core = trimmed.strip_suffix('%').unwrap_or(trimmed);
        if let Ok(n) = core.parse::<u64>() {
            if n <= 999_999 {
                let mut spoken = number_to_words(n);
                if is_pct {
                    spoken.push_str(" percent");
                }
                out.push(spoken);
                continue;
            }
        }
        if let Some((a, b)) = core.split_once('.') {
            if !a.is_empty()
                && !b.is_empty()
                && a.chars().all(|c| c.is_ascii_digit())
                && b.chars().all(|c| c.is_ascii_digit())
            {
                if let Ok(whole) = a.parse::<u64>() {
                    if whole <= 999_999 && b.len() <= 3 {
                        let mut spoken =
                            format!("{} point {}", number_to_words(whole), digits_to_words(b));
                        if is_pct {
                            spoken.push_str(" percent");
                        }
                        out.push(spoken);
                        continue;
                    }
                }
            }
        }
        out.push(tok.to_owned());
    }
    out.join(" ")
}

fn pick<'a>(rng: &mut u64, items: &'a [&'a str]) -> &'a str {
    let idx = (next_u64(rng) as usize) % items.len();
    items[idx]
}

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Synthesize a realistic numeric/version/date/time/currency prompt with exact spoken form.
/// Returns `(display_text, spoken_text, family_stem)`.
pub fn gen_number_prompt(rng: &mut u64, rate: RateBucket) -> (String, String, String) {
    let turbo_tail = if rate == RateBucket::Turbo {
        pick(
            rng,
            &[
                " before the afternoon sync",
                " for the weekly status report",
                " before pushing the final tag",
            ],
        )
    } else {
        ""
    };

    let kind = (next_u64(rng) as usize) % 6;
    match kind {
        // 0: Teen vs. -ty acoustic contrast questions (classic ASR failure mode)
        0 => {
            const PAIRS: [(u64, u64); 7] = [
                (13, 30),
                (14, 40),
                (15, 50),
                (16, 60),
                (17, 70),
                (18, 80),
                (19, 90),
            ];
            let (a, b) = PAIRS[(next_u64(rng) as usize) % PAIRS.len()];
            let unit = pick(
                rng,
                &[
                    "frames",
                    "seconds",
                    "milliseconds",
                    "workers",
                    "samples",
                    "minutes",
                    "batches",
                    "boxes",
                ],
            );
            let ctx = pick(
                rng,
                &[
                    "Did you say",
                    "Should we budget",
                    "Did the benchmark log",
                    "Are we targeting",
                    "Did the invoice list",
                ],
            );
            let disp = format!("{ctx} {a} {unit} or {b} {unit}{turbo_tail}?");
            let spoken = format!(
                "{ctx} {} {unit} or {} {unit}{turbo_tail}?",
                number_to_words(a),
                number_to_words(b)
            );
            (disp, spoken, format!("num_teenty_{a}_{b}_{unit}"))
        }
        // 1: Semantic version & release deployment
        1 => {
            let maj = 1 + (next_u64(rng) % 9);
            let min = next_u64(rng) % 15;
            let pat = next_u64(rng) % 12;
            let action = pick(
                rng,
                &[
                    "Deploy",
                    "Tag",
                    "Verify",
                    "Rollback",
                    "Promote",
                    "Benchmark",
                    "Package",
                ],
            );
            let env = pick(
                rng,
                &[
                    "staging",
                    "production",
                    "canary",
                    "the test bench",
                    "the Mac laptop",
                    "the Linux host",
                ],
            );
            let day = pick(
                rng,
                &["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"],
            );
            let disp =
                format!("{action} version {maj}.{min}.{pat} to {env} before {day}{turbo_tail}.");
            let spoken = format!(
                "{action} version {} point {} point {} to {env} before {day}{turbo_tail}.",
                number_to_words(maj),
                number_to_words(min),
                number_to_words(pat)
            );
            (disp, spoken, format!("num_semver_{action}_{env}"))
        }
        // 2: Clock times & scheduling questions
        2 => {
            let h1 = 1 + (next_u64(rng) % 11) as u32;
            let m1 = [0, 5, 10, 15, 20, 30, 45][(next_u64(rng) as usize) % 7];
            let ap1 = if (8..=11).contains(&h1) { "AM" } else { "PM" };
            let event = pick(
                rng,
                &[
                    "the design review",
                    "the standup call",
                    "the hardware test",
                    "the release check",
                    "the dentist appointment",
                    "the airport pickup",
                ],
            );
            let day = pick(
                rng,
                &["tomorrow", "Thursday", "Friday", "Monday", "Wednesday"],
            );
            let lead = pick(
                rng,
                &[
                    "Can we schedule",
                    "Did you move",
                    "Please confirm",
                    "Should we start",
                ],
            );
            let q = if lead.starts_with("Please") { "." } else { "?" };
            let disp = format!("{lead} {event} for {h1}:{m1:02} {ap1} on {day}{turbo_tail}{q}");
            let spoken = format!(
                "{lead} {event} for {} on {day}{turbo_tail}{q}",
                time_to_words(h1, m1, ap1)
            );
            (disp, spoken, format!("num_time_{event}_{day}"))
        }
        // 3: Dates & dollar amounts
        3 => {
            let dollars = 120 + (next_u64(rng) % 8800);
            let month = pick(
                rng,
                &[
                    "January",
                    "February",
                    "March",
                    "April",
                    "May",
                    "June",
                    "July",
                    "August",
                    "September",
                    "October",
                    "November",
                    "December",
                ],
            );
            let day = 1 + (next_u64(rng) % 28) as u32;
            let item = pick(
                rng,
                &[
                    "The hardware invoice",
                    "The cloud bill",
                    "The travel receipt",
                    "The studio order",
                    "The equipment quote",
                ],
            );
            let disp = format!(
                "{item} totaled ${dollars} on {month} {}{turbo_tail}.",
                display_ordinal(day)
            );
            let spoken = format!(
                "{item} totaled {} dollars on {month} {}{turbo_tail}.",
                number_to_words(dollars),
                ordinal_to_words(day)
            );
            (disp, spoken, format!("num_invoice_{month}_{item}"))
        }
        // 4: Percentages & acoustic metrics
        4 => {
            let w1 = 72 + (next_u64(rng) % 25);
            let f1 = next_u64(rng) % 10;
            let w2 = (w1 + 1 + (next_u64(rng) % 4)).min(99);
            let f2 = next_u64(rng) % 10;
            let metric = pick(
                rng,
                &[
                    "Recall",
                    "Accuracy",
                    "Coverage",
                    "Battery health",
                    "Cache hit rate",
                    "Speaker match",
                ],
            );
            let cause = pick(
                rng,
                &[
                    "after the fine tune",
                    "on the held out set",
                    "with the new filter",
                    "during the evening run",
                    "after calibrating the mic",
                ],
            );
            let disp =
                format!("{metric} climbed from {w1}.{f1}% to {w2}.{f2}% {cause}{turbo_tail}.");
            let spoken = format!(
                "{metric} climbed from {} point {} percent to {} point {} percent {cause}{turbo_tail}.",
                number_to_words(w1),
                number_to_words(f1),
                number_to_words(w2),
                number_to_words(f2)
            );
            (disp, spoken, format!("num_pct_{metric}_{cause}"))
        }
        // 5: HTTP codes, ports, sample rates & latency budgets
        _ => {
            let code = [200, 204, 404, 429, 500, 502, 503, 504][(next_u64(rng) as usize) % 8];
            let secs = 3 + (next_u64(rng) % 45);
            let ms = 12 + (next_u64(rng) % 85);
            let sub = (next_u64(rng) as usize) % 2;
            if sub == 0 {
                let svc = pick(
                    rng,
                    &[
                        "the gateway",
                        "the proxy",
                        "the upload endpoint",
                        "the worker node",
                        "the auth service",
                    ],
                );
                let disp =
                    format!("Why did {svc} return HTTP {code} for {secs} seconds{turbo_tail}?");
                let spoken = format!(
                    "Why did {svc} return H T T P {} for {} seconds{turbo_tail}?",
                    digits_to_words(&code.to_string()),
                    number_to_words(secs)
                );
                (disp, spoken, format!("num_http_{code}_{svc}"))
            } else {
                let target = pick(
                    rng,
                    &[
                        "Keep render latency",
                        "Hold decoder latency",
                        "Keep audio jitter",
                        "Hold endpoint delay",
                    ],
                );
                let disp =
                    format!("{target} under {ms} milliseconds at 16000 hertz mono{turbo_tail}.");
                let spoken = format!(
                    "{target} under {} milliseconds at sixteen thousand hertz mono{turbo_tail}.",
                    number_to_words(ms)
                );
                (disp, spoken, format!("num_latency_{target}"))
            }
        }
    }
}
