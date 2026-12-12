//! `isosyll`: pure-Rust streaming speech recognition with the v4.2.0 release decoders.

mod args;
mod audio;
mod decode;
mod live_rerank;
mod model;
mod monitor;
mod personal;
mod personal_eval;
mod segment;
mod sleep;
mod stream;
mod tui;

use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use args::{Command, HelpTopic, Mode, StreamArgs, TranscribeArgs};
use decode::{FinalDecoder, LiveDecoder, PACKET_SAMPLES};
use model::{ModelDir, ResolveEnv};
use serde_json::json;
use stream::{SegEvent, Segmenter};
use ultra_frontend::read_audio_16k_mono;

const MAIN_HELP: &str = "\
isosyll - streaming speech recognition on one CPU core (pure Rust, INT8 safetensors model)

USAGE:
    isosyll transcribe <AUDIO>... [--mode final|live] [--json] [--model DIR] [--threads N] [--rms-norm]
    isosyll stream <AUDIO> [--model DIR] [--speed X]
    isosyll tui [AUDIO] [--model DIR] [--power auto|eco|performance] [--train]
    isosyll personal <profiles|bank-import|snapshot|snapshot-verify|snapshot-import|evaluate> [OPTIONS]
    isosyll model verify [--model DIR]
    isosyll build-info
    isosyll --version | -V
    isosyll --help | -h

Run `isosyll <command> --help` for details.

The model directory is taken from --model, then $ISOSYLL_MODEL, then
<exe dir>/../share/isosyll/model, then $HOME/.local/share/isosyll/model.
";

const TRANSCRIBE_HELP: &str = "\
isosyll transcribe - transcribe audio files

USAGE:
    isosyll transcribe <AUDIO>... [OPTIONS]

OPTIONS:
    --mode final|live   final (default): endpoint-committed text, highest accuracy.
                        live: low-latency streaming text.
    --json              one JSON object per file: file, text, mode, audio_s, wall_s
    --model DIR         model directory (see `isosyll --help` for the search order)
    --threads N         matrix-multiply threads (default 1, the measured setting)
    --rms-norm          final mode only: whole-segment RMS gain before the commit pass
    --vocab FILE        opt-in phrase bias list (one phrase per line, optional TAB bonus)
    --vocab-bonus F     default log-prob bonus for --vocab entries (default 1.25)
    --session-bias      opt-in session lexical memory across utterances in one invocation
    --session-bias-bonus F  log-prob bonus for recurring session words (default 0.75)
    --blank-penalty F   opt-in per-frame blank penalty (default: live 0.24, final 0.0)
    --no-live-rerank    live mode: keep the beam's top-1 instead of reranking each file's final
                        n-best (the default when the model ships lm/live-content-fit.json; also
                        off with --session-bias)
    --live-rerank FILE  live mode: rerank with this content-reranker fit instead of the model's
    -h, --help          show this help

Output is one line of text per file, prefixed with `<path>TAB` when several files are given.
Input: WAV (16-bit PCM, any sample rate, mono or stereo; resampled to 16 kHz mono)
or raw 16 kHz 16-bit little-endian PCM (.pcm, .s16le).
Final mode on audio up to 40 s uses a single commit pass. Longer audio is cut at the quietest
point 20-30 s into each piece, each piece is committed separately, and the texts are joined with
a space. Live mode has no length limit.
";

const STREAM_HELP: &str = "\
isosyll stream - replay an audio file as a live stream

USAGE:
    isosyll stream <AUDIO> [OPTIONS]

OPTIONS:
    --model DIR   model directory
    --speed X     replay speed (default 1.0 = real time; 0 = as fast as possible)
    -h, --help    show this help

Live partial text updates on one line of stderr (only when stderr is a terminal).
Each final committed segment is printed as a line on stdout.
";

const MODEL_HELP: &str = "\
isosyll model - model bundle tools

USAGE:
    isosyll model verify [--model DIR]

`verify` checks the sha256 of every file listed in <model>/MANIFEST
(lines: \"<sha256>  <relpath>\"). Exit code 1 on any mismatch.
";

const BUILD_INFO_HELP: &str = "\
isosyll build-info - print embedded compiler, target, flags, LTO, PGO and source identity as JSON

USAGE:
    isosyll build-info

Includes the running executable's SHA-256. No model or terminal is required.
";

const PERSONAL_HELP: &str = "\
isosyll personal - microphone-locked personal self-training datasets & multi-rate snapshots

USAGE:
    isosyll personal profiles [--personal-dir DIR] [--json]
    isosyll personal live-status --profile ID [--personal-dir DIR] [--json]
    isosyll personal live-reconcile --profile ID [--teacher-min-mean 0.90] [--teacher-min-token 0.55] [--dry-run] [--json]
    isosyll personal bank-import --profile ID <FILE>... [--max-sentences N] [--personal-dir DIR]
    isosyll personal snapshot --profile ID [--id SNAP_ID] [--portable-out FRESH_DIR] [--json] [--personal-dir DIR]
    isosyll personal snapshot-verify DIR
    isosyll personal snapshot-import DIR --out FRESH_DIR
    isosyll personal evaluate --snapshot DIR --baseline MODEL [--candidate MODEL] --out FRESH_DIR
    isosyll personal model-activate --profile ID --evaluation DIR [--rate all|normal|fast|turbo]
    isosyll personal model-deactivate --profile ID [--rate all|normal|fast|turbo]

Profiles are isolated per microphone hardware & acoustic signature under
$ISOSYLL_PERSONAL_DIR (default: XDG data dir / macOS Application Support).
Portable snapshots copy verified WAVs and provenance; imports require a new destination.
Without --portable-out, snapshots are retained under <personal-dir>/datasets/<profile>/<id>.
Raw recordings, withdrawn WAVs and existing snapshots are retained; no automatic cleanup runs.
Evaluation uses the dev partition and live decoder, with private intended-prompt WER receipts.
Undo after a durable save withdraws that take from future snapshots. Existing files remain retained.
";

const TUI_HELP: &str = "\
isosyll tui - interactive microphone ASR (macOS/Linux) or timed audio replay

USAGE:
    isosyll tui [AUDIO] [OPTIONS]

OPTIONS:
    --model DIR         pin an explicit verified model; bypass microphone routing
    --baseline-model DIR fallback when no microphone model is registered
    --personal-model auto|off  exact-microphone model selection (default auto)
    --no-personal-model use the fallback baseline; disable microphone routing
    --device ID         stable microphone ID from --list-devices; conflicts with AUDIO
    --list-devices      list input devices without opening the TUI
    --train             start F7 Self-Train: two separate reads per prompt (opt-in capture)
    --learn             force-enable passive F1 Cockpit Live Learn even on file replay (on by default for live mics; [L] toggles, [d] snippets/low-conf/diffs, [D] models)
    --no-learn          disable automatic Live Learn snippet capture on live microphones
    --teacher-model ID  offline teacher alias for --learn (default: thewhisper-large-v3-turbo)
    --teacher-models-dir DIR override teacher weights root ($JSR_TEACHER_MODELS_DIR; must stay outside git)
    --no-auto-pull      do not auto-download missing teacher SafeTensors weights when --learn starts
    --allow-noncommercial allow non-commercial personal teacher models (e.g., oruk-fourier-2b)
    --voice-control     enable Voice Pilot TUI driving (default: off; --voice-control=off|pilot|wake; V cycles)
    --voice-macros PATH custom voice_macros.toml for single-word paths, tours & aliases (W init, R reload)
    --profile ID|auto   microphone training profile ID (default auto by device signature)
    --rate BUCKET       read-rate target: normal|fast|turbo|all (default normal)
    --undo-window-ms MS default-save undo grace window in ms (1000..15000, default 4000)
    --personal-dir DIR  override personal profile storage root ($ISOSYLL_PERSONAL_DIR)
    --visuals LEVEL     0..5 or stealth|crisp|studio|xray|lens|cinema (default studio)
    --showcase          full-width FLOW timeline, Cinema tier, Ocean colors, no auto-night
    --true-color        force RGB color for capable terminals (useful over SSH)
    --theme NAME        obsidian|ember|phosphor|paper|high-contrast (default obsidian)
    --colormap NAME     inferno|viridis|plasma|ocean|icefire (default inferno)
    --sweep             start spectral waterfall in low-bandwidth ECG sweep mode
    --no-ambient        disable automatic Night Ambient mode after 20s of silence
    --reduced-motion    disable animations and Cinema cell FX
    --power MODE        auto (tier/governor cadence, default), eco, or performance; display only
    --phonemes on|off   real-time acoustic ARPAbet phonemes under text (default off for lowest power; Shift+P toggles live)
    --sleep auto|off    speech-triggered ASR sleep (default auto)
    --history auto|off  automatic resource metrics history (default auto)
    --threads N         inference matrix threads (default 1)
    --no-color          monochrome display (also honors NO_COLOR)
    --output PATH       save all successful final segments; create a new text file
    --diagnostics PATH  save process metrics and session accounting; create a new file
    -h, --help          show this help

AUDIO: PCM16 WAV (mono/stereo, resampled) or raw 16kHz .pcm/.s16le.
No AUDIO selects the default microphone. Requires a terminal on stdin/stdout.
Keys: [/] or 0-5 visual level, v visual settings, V Voice Pilot, F1-F7/Tab views, F9 FLOW showcase, +/- timeline zoom, t Self-Train pane,
T theme, C colormap, w scroll/sweep, b braille/blocks, a auto-governor, s spectrum,
y copy, Space freeze, p pause, PgDn older/PgUp newer, g newest, m resources, n night, ? help, q finish.
In F7 Self-Train: matches above 30% auto-accept after the utterance.
Read each prompt twice; both clips are kept separately before advancing.
u/Bksp undo and go back, k/Enter keep, r redo, j/Right skip, f cycle rate, d mic info, +/- hangover.
Resource metrics save automatically; --history off disables disk history. No audio/text is saved
unless --output or F7 Self-Train is explicitly enabled.
TUI final refinement follows `stream` (root live model, c16/B16), distinct from
`transcribe --mode final` (separate final acoustic model, c32/B48 + reranking).
";

enum Failure {
    Runtime(String),
    Usage(String),
}

impl From<String> for Failure {
    fn from(s: String) -> Self {
        Failure::Runtime(s)
    }
}

fn resolve_model(flag: Option<&Path>) -> Result<ModelDir, String> {
    let dir = model::resolve(flag, &ResolveEnv::from_process())?;
    Ok(dir)
}

fn read_pcm(path: &Path) -> Result<Vec<i16>, String> {
    read_audio_16k_mono(path).map_err(|e| format!("{}: {e}", path.display()))
}

/// Live reranker fit: `--live-rerank FILE`, else the bundle's `lm/live-content-fit.json` when present.
/// Off for final mode, with `--no-live-rerank`, and with `--session-bias` (combination unmeasured).
fn live_rerank_fit(a: &TranscribeArgs, dir: &ModelDir) -> Option<PathBuf> {
    if a.mode != Mode::Live || a.no_live_rerank || a.session_bias {
        return None;
    }
    a.live_rerank.clone().or_else(|| {
        let fit = dir.live_content_fit();
        fit.is_file().then_some(fit)
    })
}

fn transcribe(a: &TranscribeArgs) -> Result<(), Failure> {
    let dir = resolve_model(a.model.as_deref())?;
    let live_fit = live_rerank_fit(a, &dir);
    let needed = match a.mode {
        Mode::Final => dir.final_files(),
        Mode::Live => {
            let mut v = vec![dir.live_lm()];
            if let Some(fit) = &live_fit {
                v.push(fit.clone());
                v.extend(dir.live_rerank_files());
            }
            v
        }
    };
    for p in &needed {
        model::require_file(p)?;
    }
    enum Dec {
        Final(Box<FinalDecoder>),
        Live(Box<LiveDecoder>),
    }
    let mut dec = match a.mode {
        Mode::Final => Dec::Final(Box::new(match a.blank_penalty {
            Some(p) => FinalDecoder::with_blank_penalty(&dir, a.threads, a.rms_norm, p)?,
            None => FinalDecoder::new(&dir, a.threads, a.rms_norm)?,
        })),
        Mode::Live => {
            let mut d = match a.blank_penalty {
                Some(p) => LiveDecoder::with_blank_penalty(&dir, a.threads, p)?,
                None => LiveDecoder::new(&dir, a.threads)?,
            };
            d.set_phonemes_enabled(a.phonemes == args::AutoOff::Auto);
            if let Some(fit) = &live_fit {
                d.set_reranker(Some(live_rerank::LiveReranker::load(&dir, fit)?));
            }
            Dec::Live(Box::new(d))
        }
    };
    let static_phrases: Vec<(String, f32)> = if let Some(vpath) = &a.vocab {
        ultra_engine::ContextBiasTrie::parse_vocab_file(vpath, a.vocab_bonus)
            .map_err(|e| e.to_string())?
    } else {
        Vec::new()
    };
    if !static_phrases.is_empty() {
        let model = match &dec {
            Dec::Final(d) => d.model(),
            Dec::Live(d) => d.model(),
        };
        let trie = ultra_engine::ContextBiasTrie::from_phrases(model, &static_phrases)
            .map_err(|e| e.to_string())?;
        if !trie.is_empty() {
            let arc = std::sync::Arc::new(trie);
            match &mut dec {
                Dec::Final(d) => d.set_context_bias(Some(arc)),
                Dec::Live(d) => d.set_context_bias(Some(arc)),
            }
        }
    }
    let mut session_mem = if a.session_bias {
        Some(
            ultra_engine::commit::SessionLexicalMemory::new(
                ultra_engine::commit::SessionLexicalConfig {
                    enabled: true,
                    bias_bonus: a.session_bias_bonus,
                    ..Default::default()
                },
            )
            .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let mut last_session_map = std::collections::BTreeMap::new();
    let stdout = std::io::stdout();
    for f in &a.files {
        let pcm = read_pcm(f)?;
        let t0 = Instant::now();
        let (text, phones) = match &mut dec {
            Dec::Final(d) => (d.decode(&pcm)?, String::new()),
            Dec::Live(d) => d.decode_with_phones(&pcm)?,
        };
        if let Some(mem) = &mut session_mem {
            mem.observe_committed_segment(&text, None, true);
            let cur_map = mem.bias_map();
            if cur_map != last_session_map {
                let mut merged = static_phrases.clone();
                merged.extend(cur_map.iter().map(|(k, &v)| (k.clone(), v)));
                last_session_map = cur_map;
                let model = match &dec {
                    Dec::Final(d) => d.model(),
                    Dec::Live(d) => d.model(),
                };
                let trie = ultra_engine::ContextBiasTrie::from_phrases(model, &merged)
                    .map_err(|e| e.to_string())?;
                let opt = (!trie.is_empty()).then(|| std::sync::Arc::new(trie));
                match &mut dec {
                    Dec::Final(d) => d.set_context_bias(opt),
                    Dec::Live(d) => d.set_context_bias(opt),
                }
            }
        }
        let wall_s = t0.elapsed().as_secs_f64();
        let audio_s = pcm.len() as f64 / 16_000.0;
        let line = if a.json {
            if phones.is_empty() {
                json!({"file": f.display().to_string(), "text": text, "mode": a.mode.as_str(),
                       "audio_s": audio_s, "wall_s": wall_s})
                .to_string()
            } else {
                json!({"file": f.display().to_string(), "text": text, "phones": phones,
                       "mode": a.mode.as_str(), "audio_s": audio_s, "wall_s": wall_s})
                .to_string()
            }
        } else if a.files.len() > 1 {
            format!("{}\t{text}", f.display())
        } else {
            text
        };
        let mut out = stdout.lock();
        writeln!(out, "{line}")
            .and_then(|()| out.flush())
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn stream(a: &StreamArgs) -> Result<(), Failure> {
    let dir = resolve_model(a.model.as_deref())?;
    model::require_file(&dir.live_lm())?;
    model::require_file(&dir.final_lm())?;
    let pcm = read_pcm(&a.file)?;
    let mut seg = Segmenter::new(&dir, 1, false)?;
    let tty = std::io::stderr().is_terminal();
    let start = Instant::now();
    let show = |evs: Vec<SegEvent>| -> Result<(), String> {
        for ev in evs {
            match ev {
                SegEvent::Partial(t) => {
                    if tty {
                        eprint!("\r\x1b[K{t}");
                        let _ = std::io::stderr().flush();
                    }
                }
                SegEvent::Segment(t) => {
                    if tty {
                        eprint!("\r\x1b[K");
                    }
                    let mut out = std::io::stdout().lock();
                    writeln!(out, "{t}")
                        .and_then(|()| out.flush())
                        .map_err(|e| e.to_string())?;
                }
            }
        }
        Ok(())
    };
    for (i, pkt) in pcm.chunks(PACKET_SAMPLES).enumerate() {
        if a.speed > 0.0 {
            // A packet is available once its last sample has been "spoken".
            let due = ((i * PACKET_SAMPLES + pkt.len()) as f64 / 16_000.0) / a.speed;
            let wait = due - start.elapsed().as_secs_f64();
            if wait > 0.0 {
                std::thread::sleep(Duration::try_from_secs_f64(wait).unwrap_or(Duration::ZERO));
            }
        }
        show(seg.push(pkt)?)?;
    }
    show(seg.finish()?)?;
    if tty {
        eprint!("\r\x1b[K");
    }
    Ok(())
}

fn verify(model_flag: Option<&Path>) -> Result<bool, Failure> {
    let dir = resolve_model(model_flag)?;
    let (ok, bad) = model::verify(&dir, |status, path| println!("{status}  {path}"))?;
    println!("{ok} ok, {bad} failed");
    Ok(bad == 0)
}

fn run(cmd: Command) -> Result<bool, Failure> {
    match cmd {
        Command::Help(t) => {
            print!(
                "{}",
                match t {
                    HelpTopic::Main => MAIN_HELP,
                    HelpTopic::Transcribe => TRANSCRIBE_HELP,
                    HelpTopic::Stream => STREAM_HELP,
                    HelpTopic::Tui => TUI_HELP,
                    HelpTopic::Model => MODEL_HELP,
                    HelpTopic::Personal => PERSONAL_HELP,
                    HelpTopic::BuildInfo => BUILD_INFO_HELP,
                }
            );
            Ok(true)
        }
        Command::Version => {
            let dir = model::resolve(None, &ResolveEnv::from_process()).ok();
            println!("{}", model::version_line(dir.as_ref()));
            Ok(true)
        }
        Command::BuildInfo => {
            println!(
                "{}",
                json!({"schema":"isosyll.build-info/v1",
                "build":ultra_engine::run_info::build_identity(),
                "executable_sha256":ultra_engine::run_info::exe_sha256(),
                "package_version":env!("CARGO_PKG_VERSION")})
            );
            Ok(true)
        }
        Command::Transcribe(a) => transcribe(&a).map(|()| true),
        Command::Stream(a) => stream(&a).map(|()| true),
        Command::Tui(a) => {
            if !a.list_devices
                && (!std::io::stdin().is_terminal() || !std::io::stdout().is_terminal())
            {
                return Err(Failure::Usage("tui requires terminal stdin and stdout; launch it in a terminal, or use `isosyll stream AUDIO` / `isosyll transcribe AUDIO` for redirected output".into()));
            }
            tui::run(&a).map_err(Failure::from)
        }
        Command::ModelVerify { model } => verify(model.as_deref()),
        Command::Personal(cmd) => personal::run(&cmd).map(|()| true).map_err(Failure::from),
    }
}

/// macOS keeps freed large malloc blocks resident in a per-process cache; the model and LM
/// loaders free ~200 MB of such buffers, which then stay in RSS for the whole session
/// (measured on M3 Ultra, final mode: 656 -> 454 MB, CPU unchanged). libmalloc reads
/// `MallocLargeCache` only at process start, so set it and re-exec once. A value the user
/// set is respected; if the exec fails the process simply continues.
///
/// Scoped to final-mode `transcribe`: in live mode, TUI and stream the cache saves only ~3% of
/// footprint and disabling it cost ~0.9% process energy (M3 Ultra, 6 paired blocks, 730 files),
/// so those paths keep the default allocator behaviour.
#[cfg(target_os = "macos")]
fn macos_disable_large_cache(cmd: &Command) {
    use std::os::unix::process::CommandExt;
    if !matches!(cmd, Command::Transcribe(a) if a.mode == Mode::Final) {
        return;
    }
    if std::env::var_os("MallocLargeCache").is_some() {
        return;
    }
    let Ok(exe) = std::env::current_exe() else {
        return;
    };
    // SAFETY: single-threaded at this point (main has only parsed arguments); no other thread
    // reads the environment concurrently.
    unsafe { std::env::set_var("MallocLargeCache", "0") };
    let mut argv = std::env::args_os();
    let arg0 = argv.next().unwrap_or_else(|| exe.clone().into_os_string());
    let err = std::process::Command::new(&exe)
        .arg0(arg0)
        .args(argv)
        .exec();
    eprintln!("note: re-exec without the macOS large malloc cache failed ({err}); continuing");
}

/// glibc raises its mmap threshold each time a large block is freed, so later per-utterance
/// buffers come from the heap, fragment it and stay resident. Pinning the threshold at
/// 128 KiB (which also stops the dynamic raise) returns large buffers to the OS on free.
/// Measured on x86-64, final mode, 40 panel files: peak RSS 413 -> 396 MB (shipped model),
/// 417 -> 386 MB (S-20 W4), CPU unchanged; transcripts are unaffected (allocation only).
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn glibc_pin_mmap_threshold() {
    // SAFETY: first statement of main, before any other thread exists; mallopt only
    // changes the allocator's policy for future allocations.
    unsafe {
        libc::mallopt(libc::M_MMAP_THRESHOLD, 128 * 1024);
    }
}

fn main() -> ExitCode {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    glibc_pin_mmap_threshold();
    let cmd = match args::parse(std::env::args().skip(1)) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}\nrun `isosyll --help` for usage");
            return ExitCode::from(2);
        }
    };
    #[cfg(target_os = "macos")]
    macos_disable_large_cache(&cmd);
    match run(cmd) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(Failure::Runtime(e)) => {
            eprintln!("error: {e}");
            ExitCode::from(1)
        }
        Err(Failure::Usage(e)) => {
            eprintln!("error: {e}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod live_rerank_default_tests {
    use super::*;

    fn args(cmd: &str) -> TranscribeArgs {
        match args::parse(cmd.split_whitespace().map(String::from)) {
            Ok(args::Command::Transcribe(t)) => t,
            other => panic!("{cmd}: {other:?}"),
        }
    }

    #[test]
    fn bundle_fit_turns_live_reranking_on_by_default() {
        let td = tempfile::tempdir().expect("tempdir");
        let dir = ModelDir {
            root: td.path().to_path_buf(),
        };
        // Older bundle without the fit: unchanged top-1 path.
        assert_eq!(
            live_rerank_fit(&args("transcribe --mode live a.wav"), &dir),
            None
        );
        std::fs::create_dir_all(td.path().join("lm")).expect("lm dir");
        std::fs::write(dir.live_content_fit(), "{}").expect("fit");
        let fit = Some(dir.live_content_fit());
        assert_eq!(
            live_rerank_fit(&args("transcribe --mode live a.wav"), &dir),
            fit
        );
        assert_eq!(
            live_rerank_fit(&args("transcribe --mode live --no-live-rerank a.wav"), &dir),
            None
        );
        assert_eq!(
            live_rerank_fit(&args("transcribe --mode live --session-bias a.wav"), &dir),
            None
        );
        assert_eq!(
            live_rerank_fit(&args("transcribe --mode final a.wav"), &dir),
            None
        );
        assert_eq!(
            live_rerank_fit(
                &args("transcribe --mode live --live-rerank x.json a.wav"),
                &dir
            ),
            Some(PathBuf::from("x.json"))
        );
    }
}
