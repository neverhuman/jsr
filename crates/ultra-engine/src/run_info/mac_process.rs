//! Public Darwin rusage V6 ABI. No privileged process or machine-energy collector.
//!
//! Layout: Apple SDK sys/resource.h, rusage_info_v6. Energy semantics:
//! https://github.com/apple-oss-distributions/xnu/blob/main/osfmk/kern/recount.h
//! (`ru_energy_nj`: CPU energy in nanojoules). Billed/serviced energy is deliberately unused.

use nix::libc;

use super::ProcessMetrics;

const RUSAGE_INFO_V6: i32 = 6;

#[repr(C)]
#[derive(Default)]
struct RusageInfoV6 {
    v2: libc::rusage_info_v2,
    /// V3 through V5 extension: QoS through P-core cycles, in public ABI order.
    v3_v5: [u64; 22],
    energy_nj: u64,
    penergy_nj: u64,
    secure_time: [u64; 2],
    neural_footprint: [u64; 3],
    reserved: [u64; 9],
}

fn cpu_ns(user: u64, system: u64) -> Option<u64> {
    static TIMEBASE: std::sync::OnceLock<Option<(u32, u32)>> = std::sync::OnceLock::new();
    let (numer, denom) = (*TIMEBASE.get_or_init(|| {
        let mut timebase = mach2::mach_time::mach_timebase_info::default();
        // SAFETY: the OS receives a complete, aligned writable output structure.
        if unsafe { mach2::mach_time::mach_timebase_info(&mut timebase) } != 0 {
            return None;
        }
        (timebase.numer != 0 && timebase.denom != 0).then_some((timebase.numer, timebase.denom))
    }))?;
    let ns = (u128::from(user) + u128::from(system)) * u128::from(numer) / u128::from(denom);
    u64::try_from(ns).ok()
}

fn threads(pid: i32) -> Option<u32> {
    let mut info = libc::proc_taskinfo::default();
    let size = i32::try_from(std::mem::size_of_val(&info)).ok()?;
    // SAFETY: PROC_PIDTASKINFO selects this complete aligned proc_taskinfo buffer.
    let bytes = unsafe {
        libc::proc_pidinfo(
            pid,
            libc::PROC_PIDTASKINFO,
            0,
            (&mut info as *mut libc::proc_taskinfo).cast(),
            size,
        )
    };
    (bytes == size)
        .then(|| u32::try_from(info.pti_threadnum).ok())
        .flatten()
}

pub(super) fn read(pid: u32) -> Option<ProcessMetrics> {
    let pid = i32::try_from(pid).ok()?;
    let mut v6 = RusageInfoV6::default();
    // SAFETY: flavor 6 writes the public 464-byte V6 layout, isolated and tested below.
    let v6_ok = unsafe {
        libc::proc_pid_rusage(pid, RUSAGE_INFO_V6, (&mut v6 as *mut RusageInfoV6).cast()) == 0
    };
    let (usage, energy_nj, source) = if v6_ok {
        (v6.v2, Some(v6.energy_nj), "macOS proc_pid_rusage V6")
    } else {
        let mut v2 = libc::rusage_info_v2::default();
        // SAFETY: flavor 2 selects exactly this libc-defined complete structure.
        if unsafe {
            libc::proc_pid_rusage(
                pid,
                libc::RUSAGE_INFO_V2,
                (&mut v2 as *mut libc::rusage_info_v2).cast(),
            )
        } != 0
        {
            return None;
        }
        (v2, None, "macOS proc_pid_rusage V2")
    };
    let cpu_ns = cpu_ns(usage.ri_user_time, usage.ri_system_time)?;
    Some(ProcessMetrics {
        cpu_s: cpu_ns as f64 * 1e-9,
        cpu_ns,
        energy_nj,
        rss_bytes: Some(usage.ri_resident_size),
        physical_footprint_bytes: Some(usage.ri_phys_footprint),
        threads: threads(pid),
        logical_cpus: std::thread::available_parallelism().ok().map(usize::from),
        source,
        package_idle_wakeups: Some(usage.ri_pkg_idle_wkups),
        interrupt_wakeups: Some(usage.ri_interrupt_wkups),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn public_v6_layout_and_v2_prefix_match_sdk() {
        assert_eq!(std::mem::size_of::<RusageInfoV6>(), 464);
        assert_eq!(std::mem::offset_of!(RusageInfoV6, energy_nj), 336);
        assert_eq!(std::mem::offset_of!(RusageInfoV6, penergy_nj), 344);
        assert_eq!(std::mem::offset_of!(RusageInfoV6, v2), 0);
        assert_eq!(std::mem::size_of::<libc::rusage_info_v2>(), 160);
        let mut v6 = RusageInfoV6::default();
        v6.v2.ri_user_time = 123;
        v6.v2.ri_resident_size = 456;
        let prefix: &libc::rusage_info_v2 = &v6.v2;
        assert_eq!(prefix.ri_user_time, 123);
        assert_eq!(prefix.ri_resident_size, 456);
    }
}
