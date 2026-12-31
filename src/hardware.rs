use std::net::UdpSocket;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::process::Command;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

const SUBPROCESS_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Debug, Clone, Default)]
pub struct GpuInfo {
    pub index: u32,
    pub name: String,
    pub used_mib: u32,
    pub free_mib: u32,
    pub total_mib: u32,
}

impl GpuInfo {
    pub fn usage_fraction(&self) -> f32 {
        if self.total_mib == 0 {
            0.0
        } else {
            (self.used_mib as f32 / self.total_mib as f32).clamp(0.0, 1.0)
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RamInfo {
    pub used_mib: u64,
    pub free_mib: u64,
    pub total_mib: u64,
}

impl RamInfo {
    pub fn usage_fraction(&self) -> f32 {
        if self.total_mib == 0 {
            0.0
        } else {
            (self.used_mib as f32 / self.total_mib as f32).clamp(0.0, 1.0)
        }
    }
}

/// Capabilities probed once per `llama-server` binary via `--help`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlamaCapabilities {
    pub probed: bool,
    pub supports_mcp_config: bool,
    pub supports_webui_config_file: bool,
    pub supports_fit: bool,
    pub supports_ncmoe: bool,
    pub supports_spec_type: bool,
    pub supports_api_key: bool,
    pub supports_embedding: bool,
    pub supports_reranking: bool,
    pub supports_no_jinja: bool,
    pub supports_kv_unified: bool,
    pub supports_slot_save_path: bool,
    pub supports_prio: bool,
    pub supports_cpu_mask: bool,
    pub supports_numa: bool,
    pub supports_no_kv_offload: bool,
}

impl Default for LlamaCapabilities {
    fn default() -> Self {
        Self {
            probed: false,
            supports_mcp_config: false,
            supports_webui_config_file: true,
            supports_fit: true,
            supports_ncmoe: true,
            supports_spec_type: true,
            supports_api_key: true,
            supports_embedding: true,
            supports_reranking: true,
            supports_no_jinja: true,
            supports_kv_unified: false,
            supports_slot_save_path: true,
            supports_prio: true,
            supports_cpu_mask: true,
            supports_numa: true,
            supports_no_kv_offload: true,
        }
    }
}

/// Resolve an executable path that may be either an explicit filesystem path or a bare command name on `PATH`.
pub fn resolve_executable(path: &Path) -> Option<PathBuf> {
    if path.as_os_str().is_empty() {
        return None;
    }
    // Explicit path (contains a directory separator or drive prefix)
    if path.parent().is_some_and(|p| !p.as_os_str().is_empty()) {
        return path.is_file().then(|| path.to_path_buf());
    }
    if path.is_file() {
        return Some(path.to_path_buf());
    }
    // Search PATH
    let path_var = std::env::var_os("PATH")?;
    let name = path.to_string_lossy();
    #[cfg_attr(not(windows), allow(unused_mut))]
    let mut candidates = vec![name.to_string()];
    #[cfg(windows)]
    if !name.to_ascii_lowercase().ends_with(".exe") {
        candidates.push(format!("{name}.exe"));
    }
    for dir in std::env::split_paths(&path_var) {
        for cand in &candidates {
            let full = dir.join(cand);
            if full.is_file() {
                return Some(full);
            }
        }
    }
    None
}

/// Return the parent directory of a resolved executable only when it is non-empty and exists.
pub fn executable_dir(resolved: &Path) -> Option<&Path> {
    resolved
        .parent()
        .filter(|d| !d.as_os_str().is_empty() && d.is_dir())
}

/// Locate `llama-bench(.exe)` via explicit override, sibling of `llama-server`, or `PATH`.
pub fn find_sibling_llama_bench(
    llama_server_exe: &Path,
    explicit_override: Option<&Path>,
) -> Option<PathBuf> {
    let bench_name = if cfg!(windows) {
        "llama-bench.exe"
    } else {
        "llama-bench"
    };
    if let Some(ov) = explicit_override {
        if let Some(resolved) = resolve_executable(ov) {
            return Some(resolved);
        }
    }
    if let Some(srv) = resolve_executable(llama_server_exe) {
        if let Some(dir) = executable_dir(&srv) {
            let sibling = dir.join(bench_name);
            if sibling.is_file() {
                return Some(sibling);
            }
        }
    }
    resolve_executable(Path::new(bench_name))
}

/// Detect the host's primary non-loopback LAN IPv4 address without sending any packets.
pub fn local_lan_ip() -> Option<String> {
    let sock = UdpSocket::bind("0.0.0.0:0").ok()?;
    sock.connect("8.8.8.8:80").ok()?;
    let ip = sock.local_addr().ok()?.ip();
    if ip.is_loopback() || ip.is_unspecified() {
        None
    } else {
        Some(ip.to_string())
    }
}

pub fn parse_capabilities_from_help(help_text: &str) -> LlamaCapabilities {
    let low = help_text.to_ascii_lowercase();
    LlamaCapabilities {
        probed: true,
        supports_mcp_config: low.contains("--mcp-servers-config"),
        supports_webui_config_file: low.contains("--webui-config-file")
            || low.contains("--ui-config-file"),
        supports_fit: low.contains("-fit") || low.contains("--fit"),
        supports_ncmoe: low.contains("-ncmoe") || low.contains("--n-cpu-moe"),
        supports_spec_type: low.contains("--spec-type"),
        supports_api_key: low.contains("--api-key"),
        supports_embedding: low.contains("--embedding"),
        supports_reranking: low.contains("--reranking") || low.contains("--rerank"),
        supports_no_jinja: low.contains("--no-jinja"),
        supports_kv_unified: low.contains("--kv-unified"),
        supports_slot_save_path: low.contains("--slot-save-path"),
        supports_prio: low.contains("--prio"),
        supports_cpu_mask: low.contains("--cpu-mask"),
        supports_numa: low.contains("--numa"),
        supports_no_kv_offload: low.contains("--no-kv-offload") || low.contains("-nkvo"),
    }
}

/// Probe a `llama-server` binary's supported CLI flags via `--help` with a strict 5s timeout.
pub async fn probe_llama_capabilities(llama_exe: &Path) -> LlamaCapabilities {
    let Some(resolved) = resolve_executable(llama_exe) else {
        return LlamaCapabilities::default();
    };
    let mut cmd = Command::new(&resolved);
    cmd.arg("--help");
    if let Some(dir) = executable_dir(&resolved) {
        cmd.current_dir(dir);
        apply_shared_lib_env_tokio(&mut cmd, dir);
    }
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let Ok(Ok(out)) = tokio::time::timeout(SUBPROCESS_TIMEOUT, cmd.output()).await else {
        return LlamaCapabilities::default();
    };
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    if combined.trim().is_empty() {
        return LlamaCapabilities::default();
    }
    parse_capabilities_from_help(&combined)
}

#[cfg(windows)]
pub fn query_system_ram() -> Option<RamInfo> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    unsafe {
        let mut status: MEMORYSTATUSEX = std::mem::zeroed();
        status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        if GlobalMemoryStatusEx(&mut status) == 0 {
            return None;
        }
        let total_mib = status.ullTotalPhys / (1024 * 1024);
        let free_mib = status.ullAvailPhys / (1024 * 1024);
        let used_mib = total_mib.saturating_sub(free_mib);
        Some(RamInfo {
            used_mib,
            free_mib,
            total_mib,
        })
    }
}

#[cfg(target_os = "linux")]
pub fn query_system_ram() -> Option<RamInfo> {
    let raw = std::fs::read_to_string("/proc/meminfo").ok()?;
    let mut total_kb: Option<u64> = None;
    let mut avail_kb: Option<u64> = None;
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kb = rest.split_whitespace().next().and_then(|s| s.parse().ok());
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kb = rest.split_whitespace().next().and_then(|s| s.parse().ok());
        }
    }
    let total_mib = total_kb? / 1024;
    let free_mib = avail_kb? / 1024;
    let used_mib = total_mib.saturating_sub(free_mib);
    Some(RamInfo {
        used_mib,
        free_mib,
        total_mib,
    })
}

#[cfg(target_os = "macos")]
pub fn query_system_ram() -> Option<RamInfo> {
    let total_out = std::process::Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()?;
    let total_bytes: u64 = String::from_utf8_lossy(&total_out.stdout)
        .trim()
        .parse()
        .ok()?;
    let vm_out = std::process::Command::new("vm_stat").output().ok()?;
    let vm_text = String::from_utf8_lossy(&vm_out.stdout);
    let page_size: u64 = vm_text
        .lines()
        .next()
        .and_then(|l| l.split("page size of ").nth(1))
        .and_then(|r| r.split_whitespace().next())
        .and_then(|n| n.parse().ok())
        .unwrap_or(16384);
    let mut free_pages: u64 = 0;
    for line in vm_text.lines() {
        if line.starts_with("Pages free:")
            || line.starts_with("Pages inactive:")
            || line.starts_with("Pages speculative:")
        {
            if let Some(val) = line.split(':').nth(1) {
                let n = val.trim().trim_end_matches('.').parse::<u64>().unwrap_or(0);
                free_pages = free_pages.saturating_add(n);
            }
        }
    }
    let total_mib = total_bytes / (1024 * 1024);
    let free_mib = (free_pages.saturating_mul(page_size)) / (1024 * 1024);
    let used_mib = total_mib.saturating_sub(free_mib);
    Some(RamInfo {
        used_mib,
        free_mib,
        total_mib,
    })
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
pub fn query_system_ram() -> Option<RamInfo> {
    None
}

/// Async-safe wrapper for `query_system_ram` so blocking OS calls never starve Tokio workers.
pub async fn query_system_ram_async() -> Option<RamInfo> {
    tokio::task::spawn_blocking(query_system_ram)
        .await
        .ok()
        .flatten()
}

/// Open an HTTP/HTTPS URL in the user's default web browser across Windows, macOS, and Linux.
pub fn open_in_browser(url: &str) -> Result<(), String> {
    let trimmed = url.trim();
    if !(trimmed.starts_with("http://") || trimmed.starts_with("https://")) {
        return Err("Refusing to open non-HTTP URL".to_string());
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        std::process::Command::new("cmd")
            .args(["/C", "start", "", trimmed])
            .creation_flags(CREATE_NO_WINDOW)
            .spawn()
            .map_err(|e| format!("Failed to open browser: {e}"))?;
        return Ok(());
    }
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("open")
            .arg(trimmed)
            .spawn()
            .map_err(|e| format!("Failed to open browser: {e}"))?;
        return Ok(());
    }
    #[cfg(target_os = "linux")]
    {
        std::process::Command::new("xdg-open")
            .arg(trimmed)
            .spawn()
            .map_err(|e| format!("Failed to open browser: {e}"))?;
        return Ok(());
    }
    #[allow(unreachable_code)]
    Err("Unsupported OS".to_string())
}

async fn query_nvidia_gpus() -> Vec<GpuInfo> {
    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=index,name,memory.used,memory.free,memory.total",
        "--format=csv,noheader,nounits",
    ]);
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let Ok(Ok(out)) = tokio::time::timeout(SUBPROCESS_TIMEOUT, cmd.output()).await else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut gpus = Vec::new();
    for line in text.lines() {
        let parts: Vec<&str> = line.trim().split(',').map(|s| s.trim()).collect();
        if parts.len() < 5 {
            continue;
        }
        let (Ok(index), Ok(used_mib), Ok(free_mib), Ok(total_mib)) = (
            parts[0].parse(),
            parts[2].parse(),
            parts[3].parse(),
            parts[4].parse(),
        ) else {
            continue;
        };
        gpus.push(GpuInfo {
            index,
            name: parts[1].to_string(),
            used_mib,
            free_mib,
            total_mib,
        });
    }
    gpus
}

/// Detect Linux AMD discrete GPUs directly from `/sys/class/drm/card*/device/mem_info_vram_*`.
#[cfg(target_os = "linux")]
fn query_linux_amd_sysfs_gpus() -> Vec<GpuInfo> {
    let Ok(entries) = std::fs::read_dir("/sys/class/drm") else {
        return Vec::new();
    };
    let mut gpus = Vec::new();
    let mut idx = 0u32;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }
        let dev = entry.path().join("device");
        let total_raw = std::fs::read_to_string(dev.join("mem_info_vram_total")).ok();
        let used_raw = std::fs::read_to_string(dev.join("mem_info_vram_used")).ok();
        let (Some(t_str), Some(u_str)) = (total_raw, used_raw) else {
            continue;
        };
        let Ok(total_bytes) = t_str.trim().parse::<u64>() else {
            continue;
        };
        let used_bytes = u_str.trim().parse::<u64>().unwrap_or(0);
        if total_bytes < 256 * 1024 * 1024 {
            continue;
        }
        let total_mib = (total_bytes / (1024 * 1024)) as u32;
        let used_mib = (used_bytes / (1024 * 1024)) as u32;
        let free_mib = total_mib.saturating_sub(used_mib);
        gpus.push(GpuInfo {
            index: idx,
            name: format!("AMD GPU ({name})"),
            used_mib,
            free_mib,
            total_mib,
        });
        idx += 1;
    }
    gpus
}

/// Detect Apple Silicon unified memory budget (~75% of physical RAM) as a Metal GPU entry.
#[cfg(target_os = "macos")]
async fn query_macos_metal_gpu() -> Vec<GpuInfo> {
    if std::env::consts::ARCH != "aarch64" {
        return Vec::new();
    }
    let Some(ram) = query_system_ram_async().await else {
        return Vec::new();
    };
    let total_mib = ((ram.total_mib * 3) / 4).min(u32::MAX as u64) as u32;
    let free_mib = ((ram.free_mib * 3) / 4).min(total_mib as u64) as u32;
    let used_mib = total_mib.saturating_sub(free_mib);
    vec![GpuInfo {
        index: 0,
        name: "Apple Metal (Unified)".to_string(),
        used_mib,
        free_mib,
        total_mib,
    }]
}

/// Parse VRAM numbers from `llama-server --list-devices` output lines, e.g.:
/// `Vulkan0: AMD Radeon RX 7900 XTX (24560 MiB, 23800 MiB free)`
pub fn parse_vram_from_list_devices(devices: &[String]) -> Vec<GpuInfo> {
    let mut gpus = Vec::new();
    for (idx, line) in devices.iter().enumerate() {
        let Some(open_paren) = line.rfind('(') else {
            continue;
        };
        let Some(close_paren) = line.rfind(')') else {
            continue;
        };
        if close_paren <= open_paren {
            continue;
        }
        let name_part = line[..open_paren].trim();
        let inner = &line[open_paren + 1..close_paren];
        let mut total_mib: Option<u32> = None;
        let mut free_mib: Option<u32> = None;
        for seg in inner.split(',') {
            let s = seg.trim().to_ascii_lowercase();
            let num = s
                .split_whitespace()
                .next()
                .and_then(|tok| tok.parse::<u32>().ok());
            if let Some(val) = num {
                if s.contains("free") {
                    free_mib = Some(val);
                } else if s.contains("mib") && total_mib.is_none() {
                    total_mib = Some(val);
                }
            }
        }
        if let Some(total) = total_mib {
            let free = free_mib.unwrap_or(total);
            let used = total.saturating_sub(free);
            gpus.push(GpuInfo {
                index: idx as u32,
                name: name_part.to_string(),
                used_mib: used,
                free_mib: free,
                total_mib: total,
            });
        }
    }
    gpus
}

/// Query live GPU VRAM across NVIDIA (`nvidia-smi`), Linux AMD (`/sys/class/drm`), and Apple Silicon Metal.
pub async fn query_gpus() -> Vec<GpuInfo> {
    let nv = query_nvidia_gpus().await;
    if !nv.is_empty() {
        return nv;
    }
    #[cfg(target_os = "linux")]
    {
        let amd = tokio::task::spawn_blocking(query_linux_amd_sysfs_gpus)
            .await
            .unwrap_or_default();
        if !amd.is_empty() {
            return amd;
        }
    }
    #[cfg(target_os = "macos")]
    {
        let metal = query_macos_metal_gpu().await;
        if !metal.is_empty() {
            return metal;
        }
    }
    Vec::new()
}

pub async fn query_gpu_vram() -> Option<GpuInfo> {
    let gpus = query_gpus().await;
    aggregate_gpu_vram(&gpus)
}

pub fn aggregate_gpu_vram(gpus: &[GpuInfo]) -> Option<GpuInfo> {
    if gpus.is_empty() {
        return None;
    }
    if gpus.len() == 1 {
        return Some(gpus[0].clone());
    }
    let used_mib: u32 = gpus.iter().map(|g| g.used_mib).sum();
    let free_mib: u32 = gpus.iter().map(|g| g.free_mib).sum();
    let total_mib: u32 = gpus.iter().map(|g| g.total_mib).sum();
    Some(GpuInfo {
        index: 0,
        name: format!("{} GPUs", gpus.len()),
        used_mib,
        free_mib,
        total_mib,
    })
}

pub async fn list_llama_devices(llama_exe: &Path) -> Result<Vec<String>, String> {
    let Some(resolved) = resolve_executable(llama_exe) else {
        return Err(format!("llama-server not found: {}", llama_exe.display()));
    };
    let mut cmd = Command::new(&resolved);
    cmd.arg("--list-devices");
    if let Some(dir) = executable_dir(&resolved) {
        cmd.current_dir(dir);
        apply_shared_lib_env_tokio(&mut cmd, dir);
    }
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let out = tokio::time::timeout(SUBPROCESS_TIMEOUT, cmd.output())
        .await
        .map_err(|_| "Timed out running llama-server --list-devices (5s)".to_string())?
        .map_err(|e| format!("Failed to run --list-devices: {e}"))?;
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let devices: Vec<String> = combined
        .lines()
        .map(|l| l.trim())
        .filter(|l| {
            l.starts_with("CUDA")
                || l.starts_with("Vulkan")
                || l.starts_with("ROCm")
                || l.starts_with("Metal")
                || l.starts_with("SYCL")
        })
        .map(|l| l.to_string())
        .collect();
    Ok(devices)
}

pub fn apply_shared_lib_env_tokio(cmd: &mut Command, dir: &Path) {
    #[cfg(target_os = "linux")]
    {
        let existing = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
        let val = if existing.is_empty() {
            dir.to_string_lossy().to_string()
        } else {
            format!("{}:{existing}", dir.display())
        };
        cmd.env("LD_LIBRARY_PATH", val);
    }
    #[cfg(target_os = "macos")]
    {
        let existing = std::env::var("DYLD_LIBRARY_PATH").unwrap_or_default();
        let val = if existing.is_empty() {
            dir.to_string_lossy().to_string()
        } else {
            format!("{}:{existing}", dir.display())
        };
        cmd.env("DYLD_LIBRARY_PATH", val);
    }
    #[cfg(windows)]
    let _ = (cmd, dir);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuTopology {
    pub logical_cores: u32,
    pub physical_cores: u32,
    pub recommended_gen_threads: i32,
    pub recommended_batch_threads: i32,
}

impl Default for CpuTopology {
    fn default() -> Self {
        let logical = std::thread::available_parallelism()
            .map(|n| n.get() as u32)
            .unwrap_or(4);
        let physical = if logical >= 8 { logical / 2 } else { logical }.max(1);
        Self {
            logical_cores: logical,
            physical_cores: physical,
            recommended_gen_threads: physical as i32,
            recommended_batch_threads: physical.max(logical.saturating_sub(1)) as i32,
        }
    }
}

/// Detect physical / performance CPU core count for optimal `-t` / `-tb` hybrid offload threading.
pub fn query_cpu_topology() -> CpuTopology {
    let logical = std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(4);

    #[cfg(target_os = "linux")]
    let physical = {
        use std::collections::HashSet;
        let mut pairs: HashSet<(String, String)> = HashSet::new();
        if let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu") {
            for e in entries.flatten() {
                let name = e.file_name().to_string_lossy().to_string();
                if let Some(rest) = name.strip_prefix("cpu") {
                    if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
                        let topo = e.path().join("topology");
                        let pkg = std::fs::read_to_string(topo.join("physical_package_id"))
                            .unwrap_or_default()
                            .trim()
                            .to_string();
                        let core = std::fs::read_to_string(topo.join("core_id"))
                            .unwrap_or_default()
                            .trim()
                            .to_string();
                        if !core.is_empty() {
                            pairs.insert((pkg, core));
                        }
                    }
                }
            }
        }
        if pairs.is_empty() {
            if logical >= 8 { logical / 2 } else { logical }.max(1)
        } else {
            pairs.len() as u32
        }
    };

    #[cfg(target_os = "macos")]
    let physical = {
        let p_cores = std::process::Command::new("sysctl")
            .args(["-n", "hw.perflevel0.physicalcpu"])
            .output()
            .ok()
            .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse::<u32>().ok())
            .filter(|&v| v > 0);
        p_cores
            .or_else(|| {
                std::process::Command::new("sysctl")
                    .args(["-n", "hw.physicalcpu"])
                    .output()
                    .ok()
                    .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse::<u32>().ok())
                    .filter(|&v| v > 0)
            })
            .unwrap_or_else(|| if logical >= 8 { logical / 2 } else { logical }.max(1))
    };

    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    let physical = if logical >= 8 { logical / 2 } else { logical }.max(1);

    let gen_t = physical.max(1) as i32;
    let batch_t = physical.max(logical.saturating_sub(1)).max(1) as i32;
    CpuTopology {
        logical_cores: logical,
        physical_cores: physical,
        recommended_gen_threads: gen_t,
        recommended_batch_threads: batch_t,
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DiskIoSample {
    pub read_bytes_total: u64,
    pub write_bytes_total: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DiskIoRates {
    pub read_mb_s: f32,
    pub write_mb_s: f32,
}

impl DiskIoRates {
    pub fn from_delta(prev: DiskIoSample, curr: DiskIoSample, elapsed_secs: f32) -> Self {
        let dt = elapsed_secs.max(0.05);
        let dr = curr.read_bytes_total.saturating_sub(prev.read_bytes_total) as f32;
        let dw = curr.write_bytes_total.saturating_sub(prev.write_bytes_total) as f32;
        Self {
            read_mb_s: (dr / (1024.0 * 1024.0)) / dt,
            write_mb_s: (dw / (1024.0 * 1024.0)) / dt,
        }
    }
}

/// Parse Linux `/proc/diskstats` summing sectors read/written across physical block devices (`nvme*n*`, `sd*`, `vd*`).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub fn parse_linux_diskstats_sectors(raw: &str) -> DiskIoSample {
    let mut read_sectors: u64 = 0;
    let mut write_sectors: u64 = 0;
    for line in raw.lines() {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() < 10 {
            continue;
        }
        let dev = cols[2];
        let is_whole_disk = (dev.starts_with("nvme") && dev.contains('n') && !dev.contains('p'))
            || (dev.starts_with("sd") && dev.len() == 3)
            || (dev.starts_with("vd") && dev.len() == 3);
        if !is_whole_disk {
            continue;
        }
        if let (Ok(r), Ok(w)) = (cols[5].parse::<u64>(), cols[9].parse::<u64>()) {
            read_sectors = read_sectors.saturating_add(r);
            write_sectors = write_sectors.saturating_add(w);
        }
    }
    DiskIoSample {
        read_bytes_total: read_sectors.saturating_mul(512),
        write_bytes_total: write_sectors.saturating_mul(512),
    }
}

pub fn query_disk_io_counters() -> Option<DiskIoSample> {
    #[cfg(target_os = "linux")]
    {
        let raw = std::fs::read_to_string("/proc/diskstats").ok()?;
        return Some(parse_linux_diskstats_sectors(&raw));
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum StorageKind {
    NvmeOrSsd,
    RotationalHdd,
    NetworkOrRemovable,
    Unknown,
}

impl StorageKind {
    pub fn is_slow(self) -> bool {
        matches!(self, Self::RotationalHdd | Self::NetworkOrRemovable)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::NvmeOrSsd => "NVMe / SSD",
            Self::RotationalHdd => "Rotational HDD",
            Self::NetworkOrRemovable => "Network / External Drive",
            Self::Unknown => "Local Storage",
        }
    }
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub fn classify_mount_fstype(fstype: &str) -> Option<StorageKind> {
    let lower = fstype.trim().to_ascii_lowercase();
    if lower == "nfs"
        || lower == "nfs4"
        || lower == "cifs"
        || lower.starts_with("smb")
        || lower == "fuse.sshfs"
    {
        Some(StorageKind::NetworkOrRemovable)
    } else {
        None
    }
}

/// Detect whether `path` resides on a fast NVMe/SSD, a slow rotational HDD, or a network/external mount.
pub fn detect_storage_kind(path: &Path) -> StorageKind {
    let s = path.to_string_lossy();
    if s.starts_with("\\\\") || s.starts_with("//") {
        return StorageKind::NetworkOrRemovable;
    }
    #[cfg(target_os = "macos")]
    {
        if s.starts_with("/Volumes/") {
            return StorageKind::NetworkOrRemovable;
        }
        return StorageKind::NvmeOrSsd;
    }
    #[cfg(target_os = "linux")]
    {
        let probe_path = if path.exists() {
            path.to_path_buf()
        } else if let Some(p) = path.parent() {
            p.to_path_buf()
        } else {
            return StorageKind::Unknown;
        };
        let canon_target = std::fs::canonicalize(&probe_path).unwrap_or(probe_path);
        let target_str = canon_target.to_string_lossy();

        // Check /proc/mounts for network filesystems (longest mount-point match; excludes WSL 9p/drvfs)
        if let Ok(mounts) = std::fs::read_to_string("/proc/mounts") {
            let mut best_len = 0usize;
            let mut best_fstype: Option<String> = None;
            for line in mounts.lines() {
                let cols: Vec<&str> = line.split_whitespace().collect();
                if cols.len() >= 3 {
                    let mp = cols[1].replace("\\040", " ");
                    if target_str.starts_with(&mp) && mp.len() >= best_len {
                        best_len = mp.len();
                        best_fstype = Some(cols[2].to_string());
                    }
                }
            }
            if let Some(fs) = best_fstype {
                if let Some(kind) = classify_mount_fstype(&fs) {
                    return kind;
                }
            }
        }

        // Resolve st_dev -> /sys/dev/block/<maj>:<min> -> canonicalize -> check queue/rotational on device or parent
        use std::os::unix::fs::MetadataExt;
        if let Ok(meta) = std::fs::metadata(&canon_target) {
            let dev = meta.dev();
            let maj = ((dev >> 8) & 0xfff) | ((dev >> 32) & !0xfff);
            let min = (dev & 0xff) | ((dev >> 12) & !0xff);
            let sys_dev = PathBuf::from(format!("/sys/dev/block/{maj}:{min}"));
            if let Ok(canon_sys) = std::fs::canonicalize(&sys_dev) {
                for cand in [
                    canon_sys.join("queue/rotational"),
                    canon_sys
                        .parent()
                        .map(|p| p.join("queue/rotational"))
                        .unwrap_or_default(),
                ] {
                    if let Ok(raw) = std::fs::read_to_string(&cand) {
                        return match raw.trim() {
                            "0" => StorageKind::NvmeOrSsd,
                            "1" => StorageKind::RotationalHdd,
                            _ => StorageKind::Unknown,
                        };
                    }
                }
            }
        }
        StorageKind::Unknown
    }
    #[cfg(windows)]
    {
        let _ = path;
        StorageKind::Unknown
    }
}

/// Query resident set size (RSS) in MiB for a running `llama-server` PID.
pub fn query_process_rss_mib(pid: u32) -> Option<u64> {
    if pid == 0 {
        return None;
    }
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
                return Some(kb / 1024);
            }
        }
        return None;
    }
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("ps")
            .args(["-p", &pid.to_string(), "-o", "rss="])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let kb: u64 = String::from_utf8_lossy(&out.stdout).trim().parse().ok()?;
        return Some(kb / 1024);
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let _ = pid;
        None
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ModelPlacement {
    pub vram_mib: u64,
    pub ram_mib: u64,
    pub ssd_mib: u64,
    pub total_model_mib: u64,
    pub is_live: bool,
}

fn parse_mib_after_equals(line: &str) -> Option<u64> {
    let after_eq = line.split('=').nth(1)?;
    let num_str = after_eq.trim().split_whitespace().next()?;
    let val: f64 = num_str.parse().ok()?;
    if val >= 0.0 {
        Some(val.round() as u64)
    } else {
        None
    }
}

/// Parse `llama-server` log buffer allocation lines into exact VRAM / RAM / SSD placement.
/// Clamps `ram_mib` to `cpu_mapped_mib` so CUDA/Vulkan driver RSS never falsely shows as "Model in RAM"
/// on a 100% Full-GPU run.
pub fn parse_model_memory_breakdown(
    log_lines: impl Iterator<Item = impl AsRef<str>>,
    model_size_bytes: u64,
    process_rss_mib: Option<u64>,
) -> ModelPlacement {
    let total_model_mib = model_size_bytes / (1024 * 1024);
    let mut gpu_model_mib: u64 = 0;
    let mut gpu_kv_mib: u64 = 0;
    let mut gpu_compute_mib: u64 = 0;
    let mut cpu_model_mib: u64 = 0;
    let mut saw_any = false;

    for raw in log_lines {
        let low = raw.as_ref().to_ascii_lowercase();
        if let Some(mib) = parse_mib_after_equals(&low) {
            if low.contains("model buffer size") {
                saw_any = true;
                if low.contains("cpu") {
                    cpu_model_mib = cpu_model_mib.saturating_add(mib);
                } else if low.contains("cuda")
                    || low.contains("vulkan")
                    || low.contains("metal")
                    || low.contains("rocm")
                    || low.contains("sycl")
                {
                    gpu_model_mib = gpu_model_mib.saturating_add(mib);
                }
            } else if low.contains("kv buffer size") && !low.contains("cpu") {
                gpu_kv_mib = gpu_kv_mib.saturating_add(mib);
            } else if low.contains("compute buffer size") && !low.contains("cpu") {
                gpu_compute_mib = gpu_compute_mib.saturating_add(mib);
            }
        }
    }

    if !saw_any {
        return ModelPlacement {
            vram_mib: 0,
            ram_mib: 0,
            ssd_mib: total_model_mib,
            total_model_mib,
            is_live: false,
        };
    }

    // Clamp resident RAM strictly to reported CPU model buffer so driver RSS doesn't inflate RAM share.
    let ram_mib = if cpu_model_mib == 0 {
        0
    } else if let Some(rss) = process_rss_mib {
        rss.min(cpu_model_mib)
    } else {
        cpu_model_mib
    };

    let ssd_mib = if cpu_model_mib == 0 && total_model_mib > 0 && gpu_model_mib > 0 {
        0
    } else {
        total_model_mib.saturating_sub(gpu_model_mib.saturating_add(ram_mib))
    };

    ModelPlacement {
        vram_mib: gpu_model_mib
            .saturating_add(gpu_kv_mib)
            .saturating_add(gpu_compute_mib),
        ram_mib,
        ssd_mib,
        total_model_mib,
        is_live: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn system_ram_query_returns_positive_total() {
        let ram = query_system_ram().expect("query_system_ram should succeed on supported OS");
        assert!(ram.total_mib > 0);
        assert!(ram.used_mib <= ram.total_mib);
    }

    #[test]
    fn cpu_topology_returns_positive_cores() {
        let topo = query_cpu_topology();
        assert!(topo.logical_cores >= 1);
        assert!(topo.physical_cores >= 1);
        assert!(topo.recommended_gen_threads >= 1);
    }

    #[test]
    fn parses_capabilities_from_help_text() {
        let help = "usage: llama-server [options]\n  --webui-config-file FNAME\n  -fit, --fit on|off\n  -ncmoe N\n  --api-key KEY\n  --embedding\n  --reranking\n  --no-jinja\n  --kv-unified\n  --slot-save-path DIR\n  --prio N\n  --cpu-mask MASK\n  --numa TYPE\n  --no-kv-offload\n";
        let caps = parse_capabilities_from_help(help);
        assert!(caps.probed);
        assert!(!caps.supports_mcp_config);
        assert!(caps.supports_webui_config_file);
        assert!(caps.supports_fit);
        assert!(caps.supports_ncmoe);
        assert!(caps.supports_api_key);
        assert!(caps.supports_embedding);
        assert!(caps.supports_reranking);
        assert!(caps.supports_no_jinja);
        assert!(caps.supports_kv_unified);
        assert!(caps.supports_slot_save_path);
        assert!(caps.supports_prio);
        assert!(caps.supports_cpu_mask);
        assert!(caps.supports_numa);
        assert!(caps.supports_no_kv_offload);
    }

    #[test]
    fn parses_linux_diskstats_physical_devices_only() {
        let raw = " 259       0 nvme0n1 100 0 2048 0 50 0 1024 0 0 0 0\n 259       1 nvme0n1p1 100 0 2048 0 50 0 1024 0 0 0 0\n   8       0 sda 10 0 100 0 5 0 200 0 0 0 0\n   8       1 sda1 10 0 100 0 5 0 200 0 0 0 0\n";
        let s = parse_linux_diskstats_sectors(raw);
        assert_eq!(s.read_bytes_total, (2048 + 100) * 512);
        assert_eq!(s.write_bytes_total, (1024 + 200) * 512);
    }

    #[test]
    fn parses_model_memory_breakdown_full_gpu_and_hybrid() {
        // Full GPU: driver RSS (900 MiB) must NOT falsely report as RAM offload
        let full_gpu_logs = [
            "load_tensors: CUDA0 model buffer size =  4800.00 MiB",
            "llama_kv_cache_init: CUDA0 KV buffer size =   768.00 MiB",
            "llama_context: CUDA0 compute buffer size =   256.00 MiB",
        ];
        let full = parse_model_memory_breakdown(
            full_gpu_logs.iter(),
            5 * 1024 * 1024 * 1024,
            Some(900),
        );
        assert!(full.is_live);
        assert_eq!(full.ram_mib, 0);
        assert_eq!(full.ssd_mib, 0);
        assert_eq!(full.vram_mib, 4800 + 768 + 256);

        // Hybrid Offload with cold SSD tail
        let hybrid_logs = [
            "load_tensors: CUDA0 model buffer size =  3500.00 MiB",
            "load_tensors: CPU_Mapped model buffer size = 10000.00 MiB",
            "llama_kv_cache_init: CUDA0 KV buffer size =   512.00 MiB",
        ];
        let hyb = parse_model_memory_breakdown(
            hybrid_logs.iter(),
            16 * 1024 * 1024 * 1024,
            Some(8000),
        );
        assert_eq!(hyb.vram_mib, 3500 + 512);
        assert_eq!(hyb.ram_mib, 8000);
        assert_eq!(hyb.ssd_mib, 16384 - 3500 - 8000);
    }

    #[test]
    fn parses_vram_from_list_devices_lines() {
        let lines = vec![
            "Vulkan0: AMD Radeon RX 7900 XTX (24560 MiB, 23800 MiB free)".to_string(),
            "Metal: Apple M3 Max (49152 MiB, 42000 MiB free)".to_string(),
        ];
        let gpus = parse_vram_from_list_devices(&lines);
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0].total_mib, 24560);
        assert_eq!(gpus[0].free_mib, 23800);
        assert_eq!(gpus[0].used_mib, 760);
        assert_eq!(gpus[1].total_mib, 49152);
    }

    #[test]
    fn resolve_executable_finds_common_command_on_path() {
        #[cfg(unix)]
        let found = resolve_executable(Path::new("sh"));
        #[cfg(windows)]
        let found = resolve_executable(Path::new("cmd"));
        assert!(found.is_some());
        assert!(resolve_executable(Path::new("definitely_not_a_real_binary_xyz_999")).is_none());
    }

    #[test]
    fn classifies_network_and_local_storage_paths() {
        assert_eq!(
            classify_mount_fstype("nfs4"),
            Some(StorageKind::NetworkOrRemovable)
        );
        assert_eq!(
            classify_mount_fstype("cifs"),
            Some(StorageKind::NetworkOrRemovable)
        );
        assert_eq!(
            classify_mount_fstype("fuse.sshfs"),
            Some(StorageKind::NetworkOrRemovable)
        );
        // WSL 9p / drvfs and local ext4 should not be flagged as network storage
        assert_eq!(classify_mount_fstype("9p"), None);
        assert_eq!(classify_mount_fstype("ext4"), None);
        assert_eq!(
            detect_storage_kind(Path::new("\\\\nas\\models\\qwen.gguf")),
            StorageKind::NetworkOrRemovable
        );
        assert!(StorageKind::RotationalHdd.is_slow());
        assert!(!StorageKind::NvmeOrSsd.is_slow());
    }
}
