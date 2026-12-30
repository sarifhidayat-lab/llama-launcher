use std::path::Path;
use tokio::process::Command;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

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
    // Parse dynamic page size from line 1: "Mach Virtual Memory Statistics: (page size of 16384 bytes)"
    let page_size: u64 = vm_text
        .lines()
        .next()
        .and_then(|l| l.split("page size of ").nth(1))
        .and_then(|r| r.split_whitespace().next())
        .and_then(|n| n.parse().ok())
        .unwrap_or(16384);
    let mut free_pages: u64 = 0;
    for line in vm_text.lines() {
        if line.starts_with("Pages free:") || line.starts_with("Pages inactive:") || line.starts_with("Pages speculative:") {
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

pub async fn query_gpus() -> Vec<GpuInfo> {
    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=index,name,memory.used,memory.free,memory.total",
        "--format=csv,noheader,nounits",
    ]);
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let Ok(out) = cmd.output().await else {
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
    if !llama_exe.exists() {
        return Err(format!("llama-server not found: {}", llama_exe.display()));
    }
    let mut cmd = Command::new(llama_exe);
    cmd.arg("--list-devices");
    if let Some(dir) = llama_exe.parent() {
        cmd.current_dir(dir);
        apply_shared_lib_env_tokio(&mut cmd, dir);
    }
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let out = cmd
        .output()
        .await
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn system_ram_query_returns_positive_total() {
        let ram = query_system_ram().expect("query_system_ram should succeed on supported OS");
        assert!(ram.total_mib > 0);
        assert!(ram.used_mib <= ram.total_mib);
    }
}
