//! Hand-written argument parsing for the `isosyll` CLI.

use crate::personal::PersonalCmd;
use crate::tui::scheduler::PowerMode;
use crate::tui::theme::{ColormapKind, ThemeKind};
use crate::tui::tiers::{VisualTier, WaterfallMode};
use crate::tui::voice::VoiceMode;
use std::path::PathBuf;
use ultra_personal::RateBucket;

/// Decoding mode for `transcribe`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Endpoint-committed final text (`ultra-engine-commit` release decoder).
    Final,
    /// Low-latency streaming text (`ultra-cold-wav` `r1-engine-int8` release decoder).
    Live,
}

impl Mode {
    pub fn as_str(self) -> &'static str {
        match self {
            Mode::Final => "final",
            Mode::Live => "live",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TranscribeArgs {
    pub files: Vec<PathBuf>,
    pub mode: Mode,
    pub json: bool,
    pub model: Option<PathBuf>,
    pub threads: usize,
    pub rms_norm: bool,
    pub phonemes: AutoOff,
    pub vocab: Option<PathBuf>,
    pub vocab_bonus: f32,
    pub session_bias: bool,
    pub session_bias_bonus: f32,
    /// Opt-in override of the per-frame blank penalty (live default 0.24, final 0.0).
    pub blank_penalty: Option<f32>,
    /// Live-mode n-best reranker fit override (`--live-rerank FILE`, research H313).
    pub live_rerank: Option<PathBuf>,
    /// `--no-live-rerank`: keep the live beam's top-1 even when the bundle ships a live fit.
    pub no_live_rerank: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StreamArgs {
    pub file: PathBuf,
    pub model: Option<PathBuf>,
    pub speed: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TuiArgs {
    pub file: Option<PathBuf>,
    pub model: Option<PathBuf>,
    pub baseline_model: Option<PathBuf>,
    pub personal_model: AutoOff,
    pub device: Option<String>,
    pub list_devices: bool,
    pub power: PowerMode,
    pub visuals: VisualTier,
    pub showcase: bool,
    pub true_color: bool,
    pub theme: ThemeKind,
    pub colormap: ColormapKind,
    pub waterfall: WaterfallMode,
    pub no_ambient: bool,
    pub reduced_motion: bool,
    pub threads: usize,
    pub no_color: bool,
    pub output: Option<PathBuf>,
    pub diagnostics: Option<PathBuf>,
    pub sleep: AutoOff,
    pub history: AutoOff,
    pub train: bool,
    pub profile: Option<String>,
    pub rate: RateBucket,
    pub undo_window_ms: Option<u64>,
    pub personal_dir: Option<PathBuf>,
    pub voice_control: VoiceMode,
    pub voice_macros: Option<PathBuf>,
    pub learn: bool,
    pub no_learn: bool,
    pub teacher_model: Option<String>,
    pub teacher_models_dir: Option<PathBuf>,
    pub no_auto_pull: bool,
    pub allow_noncommercial: bool,
    pub phonemes: bool,
}

/// Automatic subsystem policy. This does not affect the synchronous stream command.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum AutoOff {
    #[default]
    Auto,
    Off,
}

impl AutoOff {
    fn parse(flag: &str, value: &str) -> Result<Self, String> {
        match value {
            "auto" => Ok(Self::Auto),
            "off" => Ok(Self::Off),
            _ => Err(format!("{flag} must be auto or off (got '{value}')")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HelpTopic {
    Main,
    Transcribe,
    Stream,
    Tui,
    Model,
    Personal,
    BuildInfo,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Command {
    Help(HelpTopic),
    Version,
    BuildInfo,
    Transcribe(TranscribeArgs),
    Stream(StreamArgs),
    Tui(Box<TuiArgs>),
    ModelVerify { model: Option<PathBuf> },
    Personal(PersonalCmd),
}

struct Cursor {
    items: Vec<String>,
    pos: usize,
}

impl Cursor {
    fn next(&mut self) -> Option<String> {
        let v = self.items.get(self.pos).cloned();
        self.pos += 1;
        v
    }
    fn value(&mut self, flag: &str) -> Result<String, String> {
        self.next().ok_or_else(|| format!("{flag} needs a value"))
    }
}

/// Split `--flag=value` into `("--flag", Some("value"))`.
fn split_eq(arg: &str) -> (String, Option<String>) {
    if arg.starts_with("--") {
        if let Some((k, v)) = arg.split_once('=') {
            return (k.to_owned(), Some(v.to_owned()));
        }
    }
    (arg.to_owned(), None)
}

fn is_help(a: &str) -> bool {
    a == "--help" || a == "-h"
}

/// Parse `argv[1..]`. Errors are usage errors (exit code 2).
pub fn parse<I: IntoIterator<Item = String>>(argv: I) -> Result<Command, String> {
    let mut c = Cursor {
        items: argv.into_iter().collect(),
        pos: 0,
    };
    let Some(first) = c.next() else {
        return Ok(Command::Help(HelpTopic::Main));
    };
    match first.as_str() {
        "--help" | "-h" | "help" => Ok(Command::Help(HelpTopic::Main)),
        "--version" | "-V" => Ok(Command::Version),
        "build-info" => match c.next() {
            None => Ok(Command::BuildInfo),
            Some(arg) if is_help(&arg) && c.next().is_none() => {
                Ok(Command::Help(HelpTopic::BuildInfo))
            }
            Some(arg) => Err(format!("build-info takes no arguments (got '{arg}')")),
        },
        "transcribe" => parse_transcribe(&mut c),
        "stream" => parse_stream(&mut c),
        "tui" => parse_tui(&mut c),
        "model" => parse_model(&mut c),
        "personal" => parse_personal(&mut c),
        other => Err(format!("unknown command '{other}'")),
    }
}

fn parse_tui(c: &mut Cursor) -> Result<Command, String> {
    let mut a = TuiArgs {
        file: None,
        model: None,
        baseline_model: None,
        personal_model: AutoOff::Auto,
        device: None,
        list_devices: false,
        power: PowerMode::Auto,
        visuals: VisualTier::default(),
        showcase: false,
        true_color: false,
        theme: ThemeKind::default(),
        colormap: ColormapKind::default(),
        waterfall: WaterfallMode::default(),
        no_ambient: false,
        reduced_motion: false,
        threads: 1,
        no_color: false,
        output: None,
        diagnostics: None,
        sleep: AutoOff::Auto,
        history: AutoOff::Auto,
        train: false,
        profile: None,
        rate: RateBucket::Normal,
        undo_window_ms: None,
        personal_dir: None,
        voice_control: VoiceMode::Off,
        voice_macros: None,
        learn: false,
        no_learn: false,
        teacher_model: None,
        teacher_models_dir: None,
        no_auto_pull: false,
        allow_noncommercial: false,
        phonemes: false,
    };
    let mut files_only = false;
    while let Some(raw) = c.next() {
        if !files_only && is_help(&raw) {
            return Ok(Command::Help(HelpTopic::Tui));
        }
        let (flag, inline) = split_eq(&raw);
        let val = |c: &mut Cursor| inline.clone().map(Ok).unwrap_or_else(|| c.value(&flag));
        if files_only {
            if a.file.replace(PathBuf::from(raw)).is_some() {
                return Err("tui takes at most one audio file".into());
            }
            continue;
        }
        match flag.as_str() {
            "--" => files_only = true,
            "--model" => a.model = Some(PathBuf::from(val(c)?)),
            "--baseline-model" => a.baseline_model = Some(PathBuf::from(val(c)?)),
            "--personal-model" => a.personal_model = AutoOff::parse(&flag, &val(c)?)?,
            "--device" => a.device = Some(val(c)?),
            "--power" => a.power = val(c)?.parse()?,
            "--visuals" => a.visuals = val(c)?.parse()?,
            "--theme" => a.theme = val(c)?.parse()?,
            "--colormap" => a.colormap = val(c)?.parse()?,
            "--sleep" => a.sleep = AutoOff::parse(&flag, &val(c)?)?,
            "--history" => a.history = AutoOff::parse(&flag, &val(c)?)?,
            "--threads" => {
                a.threads = val(c)?
                    .parse()
                    .map_err(|_| "--threads must be a positive integer")?;
                if a.threads == 0 {
                    return Err("--threads must be positive".into());
                }
            }
            "--output" => a.output = Some(PathBuf::from(val(c)?)),
            "--diagnostics" => a.diagnostics = Some(PathBuf::from(val(c)?)),
            "--profile" => a.profile = Some(val(c)?),
            "--rate" => a.rate = val(c)?.parse()?,
            "--personal-dir" => a.personal_dir = Some(PathBuf::from(val(c)?)),
            "--undo-window-ms" => {
                let v = val(c)?;
                let ms: u64 = v
                    .parse()
                    .map_err(|_| format!("--undo-window-ms: invalid value '{v}'"))?;
                if !(1_000..=15_000).contains(&ms) {
                    return Err("--undo-window-ms must be between 1000 and 15000".into());
                }
                a.undo_window_ms = Some(ms);
            }
            "--voice-control" | "--voice" => {
                a.voice_control = match inline {
                    Some(v) => v.parse()?,
                    None => VoiceMode::Pilot,
                };
            }
            "--voice-macros" => a.voice_macros = Some(PathBuf::from(val(c)?)),
            "--teacher-model" => a.teacher_model = Some(val(c)?),
            "--teacher-models-dir" => a.teacher_models_dir = Some(PathBuf::from(val(c)?)),
            "--phonemes" => {
                a.phonemes = match inline {
                    Some(v) => match v.as_str() {
                        "on" | "true" | "1" => true,
                        "off" | "false" | "0" => false,
                        other => {
                            return Err(format!("--phonemes must be on or off (got '{other}')"))
                        }
                    },
                    None => match c.items.get(c.pos).map(String::as_str) {
                        Some("on" | "true" | "1") => {
                            c.next();
                            true
                        }
                        Some("off" | "false" | "0") => {
                            c.next();
                            false
                        }
                        _ => true,
                    },
                };
            }
            "--no-phonemes" => {
                if inline.is_some() {
                    return Err("--no-phonemes takes no value".into());
                }
                a.phonemes = false;
            }
            "--no-color"
            | "--list-devices"
            | "--sweep"
            | "--no-ambient"
            | "--reduced-motion"
            | "--no-personal-model"
            | "--train"
            | "--showcase"
            | "--true-color"
            | "--learn"
            | "--no-learn"
            | "--no-auto-pull"
            | "--allow-noncommercial" => {
                if inline.is_some() {
                    return Err(format!("{flag} takes no value"));
                }
                match flag.as_str() {
                    "--no-color" => a.no_color = true,
                    "--no-personal-model" => a.personal_model = AutoOff::Off,
                    "--list-devices" => a.list_devices = true,
                    "--sweep" => a.waterfall = WaterfallMode::Sweep,
                    "--no-ambient" => a.no_ambient = true,
                    "--reduced-motion" => a.reduced_motion = true,
                    "--train" => a.train = true,
                    "--showcase" => a.showcase = true,
                    "--true-color" => a.true_color = true,
                    "--learn" => a.learn = true,
                    "--no-learn" => a.no_learn = true,
                    "--no-auto-pull" => a.no_auto_pull = true,
                    "--allow-noncommercial" => a.allow_noncommercial = true,
                    _ => {}
                }
            }
            f if f.starts_with('-') => return Err(format!("unknown option '{f}'")),
            _ => {
                if a.file.replace(PathBuf::from(raw)).is_some() {
                    return Err("tui takes at most one audio file".into());
                }
            }
        }
    }
    if a.file.is_some() && a.device.is_some() {
        return Err("file input conflicts with --device".into());
    }
    if a.list_devices && (a.file.is_some() || a.device.is_some()) {
        return Err("--list-devices cannot be combined with an input source".into());
    }
    if a.output.is_some() && a.output == a.diagnostics {
        return Err("--output and --diagnostics need different paths".into());
    }
    Ok(Command::Tui(Box::new(a)))
}

fn parse_transcribe(c: &mut Cursor) -> Result<Command, String> {
    let mut a = TranscribeArgs {
        files: Vec::new(),
        mode: Mode::Final,
        json: false,
        model: None,
        threads: 1,
        rms_norm: false,
        phonemes: AutoOff::Auto,
        vocab: None,
        vocab_bonus: 1.25,
        session_bias: false,
        session_bias_bonus: 0.75,
        blank_penalty: None,
        live_rerank: None,
        no_live_rerank: false,
    };
    let mut only_files = false;
    while let Some(raw) = c.next() {
        if only_files {
            a.files.push(PathBuf::from(raw));
            continue;
        }
        if is_help(&raw) {
            return Ok(Command::Help(HelpTopic::Transcribe));
        }
        let (flag, inline) = split_eq(&raw);
        let val = |c: &mut Cursor| match inline.clone() {
            Some(v) => Ok(v),
            None => c.value(&flag),
        };
        match flag.as_str() {
            "--" => only_files = true,
            "--mode" => {
                a.mode = match val(c)?.as_str() {
                    "final" => Mode::Final,
                    "live" => Mode::Live,
                    other => {
                        return Err(format!("--mode must be 'final' or 'live' (got '{other}')"))
                    }
                }
            }
            "--json" => a.json = true,
            "--rms-norm" => a.rms_norm = true,
            "--phonemes" => {
                a.phonemes = match val(c)?.as_str() {
                    "auto" | "on" => AutoOff::Auto,
                    "off" => AutoOff::Off,
                    other => {
                        return Err(format!(
                            "--phonemes must be auto, on, or off (got '{other}')"
                        ))
                    }
                }
            }
            "--no-phonemes" => a.phonemes = AutoOff::Off,
            "--model" => a.model = Some(PathBuf::from(val(c)?)),
            "--vocab" => a.vocab = Some(PathBuf::from(val(c)?)),
            "--vocab-bonus" => {
                let v = val(c)?;
                a.vocab_bonus = v
                    .parse::<f32>()
                    .map_err(|_| format!("--vocab-bonus: invalid value '{v}'"))?;
                if !a.vocab_bonus.is_finite() || a.vocab_bonus < 0.0 {
                    return Err("--vocab-bonus must be a finite number >= 0".into());
                }
            }
            "--session-bias" => a.session_bias = true,
            "--session-bias-bonus" => {
                let v = val(c)?;
                a.session_bias_bonus = v
                    .parse::<f32>()
                    .map_err(|_| format!("--session-bias-bonus: invalid value '{v}'"))?;
                if !a.session_bias_bonus.is_finite() || a.session_bias_bonus < 0.0 {
                    return Err("--session-bias-bonus must be a finite number >= 0".into());
                }
            }
            "--blank-penalty" => {
                let v = val(c)?;
                let p = v
                    .parse::<f32>()
                    .map_err(|_| format!("--blank-penalty: invalid value '{v}'"))?;
                if !p.is_finite() || p < 0.0 {
                    return Err("--blank-penalty must be a finite number >= 0".into());
                }
                a.blank_penalty = Some(p);
            }
            "--live-rerank" => a.live_rerank = Some(PathBuf::from(val(c)?)),
            "--no-live-rerank" => a.no_live_rerank = true,
            "--threads" => {
                let v = val(c)?;
                a.threads = v
                    .parse::<usize>()
                    .map_err(|_| format!("--threads: invalid value '{v}'"))?;
                if a.threads == 0 {
                    return Err("--threads must be positive".into());
                }
            }
            f if f.starts_with('-') && f.len() > 1 => return Err(format!("unknown option '{f}'")),
            _ => a.files.push(PathBuf::from(raw)),
        }
    }
    if a.files.is_empty() {
        return Err("transcribe needs at least one audio file".into());
    }
    if a.rms_norm && a.mode == Mode::Live {
        return Err("--rms-norm applies to --mode final only".into());
    }
    if a.live_rerank.is_some() && a.mode != Mode::Live {
        return Err("--live-rerank applies to --mode live only".into());
    }
    if a.live_rerank.is_some() && a.session_bias {
        return Err("--live-rerank cannot be combined with --session-bias".into());
    }
    if a.live_rerank.is_some() && a.no_live_rerank {
        return Err("--live-rerank and --no-live-rerank are mutually exclusive".into());
    }
    Ok(Command::Transcribe(a))
}

fn parse_stream(c: &mut Cursor) -> Result<Command, String> {
    let (mut file, mut model, mut speed) = (None::<PathBuf>, None, 1.0f64);
    while let Some(raw) = c.next() {
        if is_help(&raw) {
            return Ok(Command::Help(HelpTopic::Stream));
        }
        let (flag, inline) = split_eq(&raw);
        let val = |c: &mut Cursor| match inline.clone() {
            Some(v) => Ok(v),
            None => c.value(&flag),
        };
        match flag.as_str() {
            "--model" => model = Some(PathBuf::from(val(c)?)),
            "--speed" => {
                let v = val(c)?;
                speed = v
                    .parse::<f64>()
                    .map_err(|_| format!("--speed: invalid value '{v}'"))?;
                if !speed.is_finite()
                    || speed < 0.0
                    || (speed > 0.0 && speed < 0.01)
                    || speed > 1000.0
                {
                    return Err(
                        "--speed must be 0 (as fast as possible) or between 0.01 and 1000".into(),
                    );
                }
            }
            f if f.starts_with('-') && f.len() > 1 => return Err(format!("unknown option '{f}'")),
            _ => {
                if file.replace(PathBuf::from(raw)).is_some() {
                    return Err("stream takes exactly one audio file".into());
                }
            }
        }
    }
    let file = file.ok_or("stream needs an audio file")?;
    Ok(Command::Stream(StreamArgs { file, model, speed }))
}

fn parse_model(c: &mut Cursor) -> Result<Command, String> {
    let Some(sub) = c.next() else {
        return Ok(Command::Help(HelpTopic::Model));
    };
    if is_help(&sub) {
        return Ok(Command::Help(HelpTopic::Model));
    }
    if sub != "verify" {
        return Err(format!("unknown model subcommand '{sub}'"));
    }
    let mut model = None;
    while let Some(raw) = c.next() {
        if is_help(&raw) {
            return Ok(Command::Help(HelpTopic::Model));
        }
        let (flag, inline) = split_eq(&raw);
        match flag.as_str() {
            "--model" => {
                let v = match inline {
                    Some(v) => v,
                    None => c.value("--model")?,
                };
                model = Some(PathBuf::from(v));
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
    }
    Ok(Command::ModelVerify { model })
}

fn parse_personal(c: &mut Cursor) -> Result<Command, String> {
    let rest: Vec<String> = std::iter::from_fn(|| c.next()).collect();
    match crate::personal::parse_args(&rest)? {
        Some(cmd) => Ok(Command::Personal(cmd)),
        None => Ok(Command::Help(HelpTopic::Personal)),
    }
}

#[cfg(test)]
#[path = "args_tests.rs"]
mod tests;
