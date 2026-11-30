//! Exact-child timing and bounded resource supervision for the host tuning harness.

use serde_json::{json, Value};
use std::fs::{self, File};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use ultra_engine::run_info;

use super::{err, write_json, Config, Result};

#[derive(Clone)]
pub(super) struct Measurement {
    pub(super) wall_s: f64,
    pub(super) cpu_s: f64,
    pub(super) peak_rss_bytes: Option<u64>,
    pub(super) observations: Vec<Value>,
}

impl Measurement {
    pub(super) fn json(&self) -> Value {
        json!({"wall_s":self.wall_s,"process_cpu_s":self.cpu_s,"peak_rss_bytes":self.peak_rss_bytes,
            "observations":self.observations,"timing_scope":"complete CLI process including model load",
            "exploratory":true,"publishable_receipt":null,"observed_threads":null,"cap_hits":null,
            "chunk_percentiles":null,"watts":null,"joules":null})
    }
}

fn command_text(command: &Command) -> String {
    format!(
        "{:?} {:?}",
        command.get_program(),
        command.get_args().collect::<Vec<_>>()
    )
}

fn metrics_json(pid: u32, elapsed: f64) -> Value {
    run_info::process_metrics_for_pid(pid).map_or_else(
        || {
            json!({"elapsed_s":elapsed,"process_cpu_s":null,"rss_bytes":null,
            "package_idle_wakeups":null,"interrupt_wakeups":null})
        },
        |m| {
            json!({"elapsed_s":elapsed,"process_cpu_s":m.cpu_s,"rss_bytes":m.rss_bytes,
            "package_idle_wakeups":m.package_idle_wakeups,"interrupt_wakeups":m.interrupt_wakeups})
        },
    )
}

/// wait4 measures this exact child; one-second supervision never adds polling delay to wall time.
pub(super) fn execute(
    c: &Config,
    command: &mut Command,
    stem: &Path,
    observe: bool,
) -> Result<Measurement> {
    c.guard()?;
    fs::create_dir_all(stem.parent().ok_or("missing log parent")?).map_err(err)?;
    fs::write(stem.with_extension("command.txt"), command_text(command)).map_err(err)?;
    command
        .stdout(Stdio::from(
            File::create(stem.with_extension("stdout")).map_err(err)?,
        ))
        .stderr(Stdio::from(
            File::create(stem.with_extension("stderr")).map_err(err)?,
        ))
        .stdin(Stdio::null());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    let start = Instant::now();
    let child = command.spawn().map_err(err)?;
    let pid = child.id();
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    std::thread::spawn(move || {
        #[cfg(unix)]
        let result = {
            let _child = child;
            let mut status = 0;
            let mut usage = libc::rusage::default();
            loop {
                // SAFETY: PID belongs to our child and both output pointers are valid. No
                // other thread waits on this child. A process group isolates budget cancellation.
                let rc = unsafe { libc::wait4(pid as i32, &mut status, 0, &mut usage) };
                if rc < 0 {
                    let error = std::io::Error::last_os_error();
                    if error.kind() == std::io::ErrorKind::Interrupted {
                        continue;
                    }
                    break Err(error.to_string());
                }
                let u = usage;
                let seconds = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 * 1e-6;
                let rss = u64::try_from(u.ru_maxrss).ok().map(|v| {
                    if cfg!(target_os = "macos") {
                        v
                    } else {
                        v * 1024
                    }
                });
                let ok = libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0;
                break Ok((
                    ok,
                    status,
                    start.elapsed().as_secs_f64(),
                    seconds(u.ru_utime) + seconds(u.ru_stime),
                    rss,
                ));
            }
        };
        #[cfg(not(unix))]
        let result: Result<(bool, i32, f64, f64, Option<u64>)> = {
            let mut child = child;
            child.wait().map_err(err).map(|s| {
                (
                    s.success(),
                    s.code().unwrap_or(-1),
                    start.elapsed().as_secs_f64(),
                    f64::NAN,
                    None,
                )
            })
        };
        let _ = tx.send(result);
    });
    let mut observations = Vec::new();
    if observe {
        observations.push(metrics_json(pid, 0.0));
    }
    let result = loop {
        match rx.recv_timeout(Duration::from_secs(1)) {
            Ok(result) => break result?,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                if observe {
                    observations.push(metrics_json(pid, start.elapsed().as_secs_f64()));
                }
                if let Err(reason) = c.guard() {
                    #[cfg(unix)]
                    // SAFETY: only the isolated process group created above is terminated.
                    unsafe {
                        libc::kill(-(pid as i32), libc::SIGKILL);
                    }
                    let _ = rx.recv_timeout(Duration::from_secs(5));
                    return Err(reason);
                }
            }
            Err(e) => return Err(e.to_string()),
        }
    };
    let measurement = Measurement {
        wall_s: result.2,
        cpu_s: result.3,
        peak_rss_bytes: result.4,
        observations,
    };
    write_json(
        &stem.with_extension("measurement.json"),
        &measurement.json(),
    )?;
    if !result.0 {
        return Err(format!(
            "command failed wait_status={}; see {}",
            result.1,
            stem.with_extension("stderr").display()
        ));
    }
    c.guard()?;
    Ok(measurement)
}
