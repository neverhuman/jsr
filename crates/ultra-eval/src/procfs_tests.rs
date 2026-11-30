use super::*;

#[test]
fn parses_stat_with_hostile_comm() {
    let line = "4242 (a b) (c)) S 7 4242 4242 0 -1 4194304 100 0 0 0 \
                11 22 33 44 20 0 5 0 99999 1000 10 18446744073709551615";
    let s = parse_stat(line).unwrap();
    assert_eq!(s.pid, 4242);
    assert_eq!(s.ppid, 7);
    assert_eq!((s.utime, s.stime, s.cutime, s.cstime), (11, 22, 33, 44));
    assert_eq!(s.num_threads, 5);
    assert_eq!(s.starttime, 99999);
    assert!(parse_stat("garbage").is_none());
}

#[test]
fn parses_kb_fields() {
    let t = "Name:\tx\nVmHWM:\t  2048 kB\nVmRSS:\t1024 kB\n";
    assert_eq!(parse_kb_field(t, "VmHWM"), Some(2048 * 1024));
    assert_eq!(parse_kb_field(t, "VmRSS"), Some(1024 * 1024));
    assert_eq!(parse_kb_field(t, "Pss"), None);
}

#[test]
fn self_is_readable() {
    let me = std::process::id() as i32;
    let s = read_stat(me).unwrap();
    assert_eq!(s.pid, me);
    assert!(read_status_bytes(me, "VmHWM").unwrap() > 0);
    assert!(task_count(me).unwrap() >= 1);
    assert!(clk_tck() >= 1);
}

#[test]
fn sampler_sees_a_burning_child_and_its_threads() {
    use std::io::{BufRead, BufReader, Write};
    use std::process::{Command, Stdio};

    // Touch 4 MiB before the first sample. Keep the shell alive at both sample boundaries.
    let mut child = Command::new("sh")
        .args([
            "-c",
            r#"
                payload=x
                i=0
                while [ "$i" -lt 22 ]; do payload=$payload$payload; i=$((i+1)); done
                printf 'ready\n'
                read -r signal || exit 1
                i=0
                while [ "$i" -lt 400000 ]; do i=$((i+1)); done
                printf 'done\n'
                read -r signal || :
            "#,
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    let mut output = BufReader::new(child.stdout.take().unwrap());
    let mut line = String::new();
    output.read_line(&mut line).unwrap();
    assert_eq!(line, "ready\n");

    let mut t = TreeSampler::new(child.id() as i32);
    let before = t.sample();
    writeln!(input, "burn").unwrap();
    line.clear();
    output.read_line(&mut line).unwrap();
    assert_eq!(line, "done\n");
    let after = t.sample();
    drop(input);
    assert!(child.wait().unwrap().success());

    let s = t.summary();
    assert_eq!(s.samples, 2);
    assert!(s.max_threads >= 1);
    assert!(s.peak_rss_bytes > 0);
    assert!(
        after.cpu_seconds_user + after.cpu_seconds_sys
            > before.cpu_seconds_user + before.cpu_seconds_sys,
        "{before:?} -> {after:?}"
    );
}

#[test]
fn sampler_of_sleeping_child_reports_no_cpu() {
    let mut child = std::process::Command::new("sleep")
        .arg("0.5")
        .spawn()
        .unwrap();
    let mut t = TreeSampler::new(child.id() as i32);
    for _ in 0..5 {
        t.sample();
        std::thread::sleep(Duration::from_millis(50));
    }
    child.wait().unwrap();
    let s = t.summary();
    assert!(s.cpu_seconds_user + s.cpu_seconds_sys < 0.05, "{s:?}");
}
