use crate::gguf::GgufMetadata;
use crate::hardware::{self, ModelPlacement};
use crate::hf::{usable_ram_mib, HostSpec};
use crate::model::{MagnitudeParams, RuntimeBackend, ServerMode};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::time::Duration;

pub const MAGNITUDE_PORT: u16 = 10100;
/// Magnitude's first load of a model profiles/compiles chip-specific kernels and can take 2-5 min.
pub const MAGNITUDE_LOAD_TIMEOUT_SECS: u64 = 300;
pub const MAGNITUDE_MIN_ACTIVE_VRAM_MIB: u32 = 6144;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

pub fn magnitude_binary_name() -> &'static str {
    if cfg!(windows) {
        "magnitude.exe"
    } else {
        "magnitude"
    }
}

pub fn magnitude_engine_candidates() -> &'static [&'static str] {
    if cfg!(windows) {
        &["magnitude-service.exe", "magnitude-acn.exe"]
    } else {
        &["magnitude-service", "magnitude-acn"]
    }
}

/// Detect Magnitude CLI binary: configured override -> managed `binaries/magnitude-*` -> default user install -> PATH.
pub fn detect_magnitude_binary(configured: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = configured {
        if let Some(res) = hardware::resolve_executable(p) {
            return Some(res);
        }
    }

    // Check managed binaries directory (`binaries/magnitude-*/`)
    let bins_dir = crate::store::app_data_dir().join("binaries");
    if let Ok(entries) = std::fs::read_dir(&bins_dir) {
        let mut mag_dirs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_dir()
                    && p.file_name()
                        .and_then(|s| s.to_str())
                        .is_some_and(|n| n.to_ascii_lowercase().starts_with("magnitude-"))
            })
            .collect();
        mag_dirs.sort();
        mag_dirs.reverse();
        for dir in mag_dirs {
            if let Some(found) = find_file_recursive(&dir, magnitude_binary_name(), 0) {
                return Some(found);
            }
        }
    }

    // Standard user-local installs
    let home = std::env::var("USERPROFILE")
        .or_else(|_| std::env::var("HOME"))
        .ok()
        .map(PathBuf::from);
    if let Some(ref h) = home {
        let unix_bin = h.join(".magnitude").join("bin").join(magnitude_binary_name());
        if unix_bin.is_file() {
            return Some(unix_bin);
        }
    }
    #[cfg(windows)]
    if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
        let win_bin = PathBuf::from(local_app)
            .join("Programs")
            .join("Magnitude CLI")
            .join("magnitude.exe");
        if win_bin.is_file() {
            return Some(win_bin);
        }
    }

    hardware::resolve_executable(Path::new(magnitude_binary_name()))
}

/// Find sibling `magnitude-service(.exe)` or `magnitude-acn(.exe)` engine binary near the CLI binary.
pub fn find_sibling_magnitude_engine(cli_exe: &Path) -> Option<PathBuf> {
    let dir = cli_exe.parent()?;
    for target in magnitude_engine_candidates() {
        let direct = dir.join(target);
        if direct.is_file() {
            return Some(direct);
        }
        let in_bin = dir.join("bin").join(target);
        if in_bin.is_file() {
            return Some(in_bin);
        }
    }
    // Check parent root (e.g. if CLI is inside `bin/magnitude`)
    if let Some(parent) = dir.parent() {
        for target in magnitude_engine_candidates() {
            if let Some(found) = find_file_recursive(parent, target, 0) {
                return Some(found);
            }
        }
    }
    None
}

fn find_file_recursive(dir: &Path, target_name: &str, depth: usize) -> Option<PathBuf> {
    if depth > 4 {
        return None;
    }
    let entries = std::fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file() {
            if p.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.eq_ignore_ascii_case(target_name))
            {
                return Some(p);
            }
        } else if p.is_dir() {
            if let Some(found) = find_file_recursive(&p, target_name, depth + 1) {
                return Some(found);
            }
        }
    }
    None
}

#[derive(Debug, Clone, Default)]
pub struct MagnitudeCapabilities {
    pub installed: bool,
    pub engine_present: bool,
    pub version: Option<String>,
    pub supported_families: Vec<String>,
    pub serve_running: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedRuntime {
    /// Always `LlamaServer` or `Magnitude` (never `Auto`).
    pub backend: RuntimeBackend,
    pub reason: String,
    pub suggest_install_magnitude: bool,
}

/// Estimate the minimum VRAM (MiB) required to keep an MoE model's active experts + 32K KV cache resident.
pub fn estimated_active_vram_floor_mib(active_params_b: Option<f32>) -> u32 {
    active_params_b
        .map(|a| (a * 665.0).round() as u32 + 1024)
        .unwrap_or(MAGNITUDE_MIN_ACTIVE_VRAM_MIB)
        .max(MAGNITUDE_MIN_ACTIVE_VRAM_MIB)
}

/// Infer active parameter count (billions) from `GgufMetadata` when available.
pub fn infer_active_params_from_meta(meta: Option<&GgufMetadata>, model_name: &str) -> Option<f32> {
    // First try explicit name suffix like `Qwen4-35B-A3B`
    let (lbl, _) = crate::hf::parse_model_params(model_name);
    if let Some(active) = crate::hf::parse_active_params_billions(lbl.as_deref()) {
        return Some(active);
    }
    let m = meta?;
    if !m.is_moe() {
        return None;
    }
    // Fallback heuristic for sparse MoE when active param count isn't in filename: ~12% active
    m.expert_count.and_then(|total| {
        let used = m.expert_used_count.unwrap_or(2).max(1) as f32;
        if total > 0 {
            let ratio = (used / total as f32).clamp(0.03, 0.5);
            let (_, total_b) = crate::hf::parse_model_params(model_name);
            total_b.map(|b| (b * ratio).max(1.5))
        } else {
            None
        }
    })
}

/// Check if a model architecture/name matches Magnitude's probed supported families.
/// If `families` is empty (e.g. older CLI or probe failed), allow cautiously so users can still try.
pub fn is_family_supported(arch: Option<&str>, model_name: &str, families: &[String]) -> bool {
    if families.is_empty() {
        return true;
    }
    let arch_low = arch.unwrap_or("").to_ascii_lowercase();
    let name_low = model_name.to_ascii_lowercase();
    families.iter().any(|fam| {
        let f = fam.to_ascii_lowercase();
        !f.is_empty()
            && ((!arch_low.is_empty() && (arch_low.contains(&f) || f.contains(&arch_low)))
                || name_low.contains(&f))
    })
}

/// Core Runtime Auto-Selector deciding between `LlamaServer` and `Magnitude`.
pub fn resolve_runtime_backend(
    requested: RuntimeBackend,
    server_mode: ServerMode,
    meta: Option<&GgufMetadata>,
    model_name: &str,
    model_size_bytes: u64,
    host: HostSpec,
    mag_caps: &MagnitudeCapabilities,
) -> ResolvedRuntime {
    if server_mode != ServerMode::Chat {
        return ResolvedRuntime {
            backend: RuntimeBackend::LlamaServer,
            reason: "Embedding/Reranking requires llama-server".to_string(),
            suggest_install_magnitude: false,
        };
    }

    match requested {
        RuntimeBackend::LlamaServer => {
            return ResolvedRuntime {
                backend: RuntimeBackend::LlamaServer,
                reason: "Pinned to llama-server".to_string(),
                suggest_install_magnitude: false,
            };
        }
        RuntimeBackend::Magnitude => {
            if mag_caps.installed && mag_caps.engine_present {
                return ResolvedRuntime {
                    backend: RuntimeBackend::Magnitude,
                    reason: "Pinned to Magnitude CLI".to_string(),
                    suggest_install_magnitude: false,
                };
            }
            return ResolvedRuntime {
                backend: RuntimeBackend::LlamaServer,
                reason: "Magnitude CLI not installed — falling back to llama-server".to_string(),
                suggest_install_magnitude: true,
            };
        }
        RuntimeBackend::Auto => {}
    }

    let is_moe = meta.is_some_and(|m| m.is_moe());
    let est_needed_bytes = (model_size_bytes as f64) * 1.15;
    let vram_budget_bytes = (host.vram_mib as f64) * 1024.0 * 1024.0 * 0.85;
    let ram_budget_bytes = (usable_ram_mib(host.ram_mib) as f64) * 1024.0 * 1024.0;
    let spills_to_ssd =
        host.vram_mib > 0 && host.ram_mib > 0 && est_needed_bytes > (vram_budget_bytes + ram_budget_bytes);

    if is_moe && spills_to_ssd {
        let active_b = infer_active_params_from_meta(meta, model_name);
        let floor_mib = estimated_active_vram_floor_mib(active_b);
        if host.vram_mib < floor_mib {
            return ResolvedRuntime {
                backend: RuntimeBackend::LlamaServer,
                reason: format!(
                    "MoE exceeds VRAM + RAM, and active experts + 32K KV (~{:.1} GB) exceed VRAM ({:.1} GB)",
                    floor_mib as f64 / 1024.0,
                    host.vram_mib as f64 / 1024.0
                ),
                suggest_install_magnitude: false,
            };
        }
        let arch = meta.map(|m| m.architecture.as_str());
        let family_ok = is_family_supported(arch, model_name, &mag_caps.supported_families);
        if mag_caps.installed && mag_caps.engine_present && family_ok {
            return ResolvedRuntime {
                backend: RuntimeBackend::Magnitude,
                reason: "Auto: MoE exceeds VRAM + RAM — using Magnitude SSD expert streaming"
                    .to_string(),
                suggest_install_magnitude: false,
            };
        }
        if !mag_caps.installed || !mag_caps.engine_present {
            return ResolvedRuntime {
                backend: RuntimeBackend::LlamaServer,
                reason: "MoE exceeds VRAM + RAM; install Magnitude CLI for SSD expert streaming"
                    .to_string(),
                suggest_install_magnitude: true,
            };
        }
        return ResolvedRuntime {
            backend: RuntimeBackend::LlamaServer,
            reason: "Auto: MoE family not advertised by Magnitude — using llama-server".to_string(),
            suggest_install_magnitude: false,
        };
    }

    ResolvedRuntime {
        backend: RuntimeBackend::LlamaServer,
        reason: if is_moe {
            "Auto: MoE fits VRAM + RAM — using llama-server (-ncmoe)".to_string()
        } else {
            "Auto: fits VRAM / Hybrid Offload in llama-server".to_string()
        },
        suggest_install_magnitude: false,
    }
}

/// Ensure `"autoDownloadUpdates": false` is present in `~/.magnitude/config.json` (only if unset)
/// so `magnitude serve` does not unexpectedly restart behind `llama-launcher`.
pub fn ensure_auto_update_disabled() -> Result<(), String> {
    let home = std::env::var("USERPROFILE")
        .or_else(|_| std::env::var("HOME"))
        .map_err(|_| "Could not determine home directory".to_string())?;
    let cfg_dir = PathBuf::from(home).join(".magnitude");
    std::fs::create_dir_all(&cfg_dir)
        .map_err(|e| format!("Failed creating {}: {e}", cfg_dir.display()))?;
    let cfg_path = cfg_dir.join("config.json");
    let mut val: Value = if cfg_path.exists() {
        let raw = std::fs::read_to_string(&cfg_path).unwrap_or_default();
        serde_json::from_str(&raw).unwrap_or_else(|_| serde_json::json!({}))
    } else {
        serde_json::json!({})
    };
    if let Some(obj) = val.as_object_mut() {
        if !obj.contains_key("autoDownloadUpdates") {
            obj.insert("autoDownloadUpdates".to_string(), Value::Bool(false));
            let text = serde_json::to_string_pretty(&val)
                .map_err(|e| format!("JSON encode error: {e}"))?;
            std::fs::write(&cfg_path, text)
                .map_err(|e| format!("Failed writing {}: {e}", cfg_path.display()))?;
        }
    }
    Ok(())
}

pub fn has_auto_update_disabled_config() -> bool {
    let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) else {
        return false;
    };
    let cfg_path = PathBuf::from(home).join(".magnitude").join("config.json");
    let Ok(raw) = std::fs::read_to_string(cfg_path) else {
        return false;
    };
    serde_json::from_str::<Value>(&raw)
        .ok()
        .and_then(|v| v.get("autoDownloadUpdates").and_then(|b| b.as_bool()))
        == Some(false)
}

pub async fn run_cli_capture(exe: &Path, args: &[&str], timeout_secs: u64) -> Result<String, String> {
    let mut cmd = tokio::process::Command::new(exe);
    cmd.args(args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    if let Some(dir) = hardware::executable_dir(exe) {
        cmd.current_dir(dir);
    }
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let out = tokio::time::timeout(Duration::from_secs(timeout_secs), cmd.output())
        .await
        .map_err(|_| format!("magnitude {} timed out after {timeout_secs}s", args.join(" ")))?
        .map_err(|e| format!("Failed running magnitude {}: {e}", args.join(" ")))?;
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    if !out.status.success() {
        let msg = if stderr.trim().is_empty() {
            stdout.trim()
        } else {
            stderr.trim()
        };
        return Err(format!("magnitude {} failed: {msg}", args.join(" ")));
    }
    Ok(stdout)
}

pub async fn probe_magnitude_http(http: &reqwest::Client) -> bool {
    let url = format!("http://127.0.0.1:{MAGNITUDE_PORT}/inference/v1/models");
    matches!(
        http.get(&url).timeout(Duration::from_secs(2)).send().await,
        Ok(r) if r.status().is_success()
    )
}

pub async fn probe_magnitude(exe: Option<&Path>) -> MagnitudeCapabilities {
    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
        .unwrap_or_default();
    let serve_running = probe_magnitude_http(&http).await;

    let Some(exe) = exe.and_then(|p| hardware::resolve_executable(p)) else {
        return MagnitudeCapabilities {
            installed: false,
            engine_present: false,
            version: None,
            supported_families: Vec::new(),
            serve_running,
        };
    };

    let engine_present = find_sibling_magnitude_engine(&exe).is_some();
    let version = run_cli_capture(&exe, &["--version"], 5)
        .await
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let supported_families = if serve_running {
        run_cli_capture(&exe, &["models", "families", "--json"], 5)
            .await
            .ok()
            .map(|s| parse_families_json(&s))
            .unwrap_or_default()
    } else {
        Vec::new()
    };

    MagnitudeCapabilities {
        installed: true,
        engine_present,
        version,
        supported_families,
        serve_running,
    }
}

pub fn parse_families_json(raw: &str) -> Vec<String> {
    let Ok(val) = serde_json::from_str::<Value>(raw) else {
        return Vec::new();
    };
    let arr = if let Some(a) = val.as_array() {
        Some(a)
    } else {
        val.get("families").and_then(|v| v.as_array())
    };
    let Some(arr) = arr else {
        return Vec::new();
    };
    arr.iter()
        .filter_map(|item| {
            item.as_str()
                .or_else(|| item.get("id").and_then(|v| v.as_str()))
                .or_else(|| item.get("name").and_then(|v| v.as_str()))
                .map(|s| s.trim().to_string())
        })
        .filter(|s| !s.is_empty())
        .collect()
}

/// Resolve Magnitude model ID in strict priority order:
/// 1) explicit `override_id`
/// 2) canonicalized full file path match in `models list --json`
/// 3) exact shard-1 / filename match (error if ambiguous)
pub fn match_magnitude_model_id(
    models_json: &str,
    gguf_path: &Path,
    override_id: &str,
) -> Result<String, String> {
    let ov = override_id.trim();
    if !ov.is_empty() {
        return Ok(ov.to_string());
    }
    let val: Value = serde_json::from_str(models_json)
        .map_err(|e| format!("Invalid magnitude models list JSON: {e}"))?;
    let arr = val
        .as_array()
        .or_else(|| val.get("models").and_then(|v| v.as_array()))
        .or_else(|| val.get("data").and_then(|v| v.as_array()))
        .ok_or_else(|| "Unexpected magnitude models list JSON shape".to_string())?;

    let target_canon = std::fs::canonicalize(gguf_path).ok();
    let target_name = gguf_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    let mut path_hits = Vec::new();
    let mut name_hits = Vec::new();

    for entry in arr {
        let Some(id) = entry.get("id").and_then(|v| v.as_str()) else {
            continue;
        };
        let path_str = entry
            .get("path")
            .or_else(|| entry.get("file"))
            .or_else(|| entry.get("filePath"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if !path_str.is_empty() {
            let entry_path = Path::new(path_str);
            if entry_path == gguf_path {
                path_hits.push(id.to_string());
                continue;
            }
            if let (Some(tc), Ok(ec)) = (&target_canon, std::fs::canonicalize(entry_path)) {
                if tc == &ec {
                    path_hits.push(id.to_string());
                    continue;
                }
            }
            if let Some(en) = entry_path.file_name().and_then(|s| s.to_str()) {
                if !target_name.is_empty() && en.eq_ignore_ascii_case(&target_name) {
                    name_hits.push(id.to_string());
                    continue;
                }
            }
        }
        if !target_name.is_empty() && id.to_ascii_lowercase().ends_with(&target_name) {
            name_hits.push(id.to_string());
        }
    }

    if path_hits.len() == 1 {
        return Ok(path_hits.remove(0));
    }
    if path_hits.len() > 1 {
        return Err(format!(
            "Multiple Magnitude models matched path {}: {}",
            gguf_path.display(),
            path_hits.join(", ")
        ));
    }
    if name_hits.len() == 1 {
        return Ok(name_hits.remove(0));
    }
    if name_hits.len() > 1 {
        return Err(format!(
            "Ambiguous Magnitude model match for '{target_name}' ({}). Set Model ID override in Profile Editor.",
            name_hits.join(", ")
        ));
    }
    Err(format!(
        "Model '{}' was not discovered by Magnitude. Ensure its folder is added and it is a supported family.",
        gguf_path.display()
    ))
}

/// Parse Magnitude's `models show <id> --json` or `status --json` placement into `ModelPlacement`.
pub fn parse_magnitude_placement_json(raw: &str, fallback_total_mib: u64) -> Option<ModelPlacement> {
    let val: Value = serde_json::from_str(raw).ok()?;
    let placement = val
        .get("placement")
        .or_else(|| val.get("activeModel").and_then(|m| m.get("placement")))
        .or_else(|| val.get("memory"))
        .unwrap_or(&val);

    let read_mib = |keys: &[&str]| -> Option<u64> {
        for k in keys {
            if let Some(bytes) = placement.get(*k).and_then(|v| v.as_u64()) {
                return Some(if k.contains("Bytes") || k.contains("bytes") {
                    bytes / (1024 * 1024)
                } else {
                    bytes
                });
            }
        }
        None
    };

    let vram = read_mib(&["gpuBytes", "vramBytes", "gpu_bytes", "vram_bytes", "vramMib", "vram_mib"]);
    let ram = read_mib(&["ramBytes", "hostBytes", "ram_bytes", "host_bytes", "ramMib", "ram_mib"]);
    let ssd = read_mib(&["diskBytes", "ssdBytes", "disk_bytes", "ssd_bytes", "ssdMib", "disk_mib"]);

    if vram.is_none() && ram.is_none() && ssd.is_none() {
        return None;
    }

    let v = vram.unwrap_or(0);
    let r = ram.unwrap_or(0);
    let s = ssd.unwrap_or(0);
    let sum = v.saturating_add(r).saturating_add(s);
    let total = sum.max(fallback_total_mib);

    Some(ModelPlacement {
        vram_mib: v,
        ram_mib: r,
        ssd_mib: s,
        total_model_mib: total,
        is_live: true,
    })
}

pub async fn ensure_folder_registered(exe: &Path, dir: &Path) -> Result<(), String> {
    let dir_s = dir.to_string_lossy().to_string();
    let _ = run_cli_capture(exe, &["models", "folders", "add", &dir_s], 15).await;
    Ok(())
}

pub async fn resolve_magnitude_model_id(
    exe: &Path,
    gguf_path: &Path,
    override_id: &str,
) -> Result<String, String> {
    if !override_id.trim().is_empty() {
        return Ok(override_id.trim().to_string());
    }
    let raw = run_cli_capture(exe, &["models", "list", "--json"], 15).await?;
    match_magnitude_model_id(&raw, gguf_path, override_id)
}

/// Compute conservative host-scaled (vram_reserve, ram_reserve) strings for Magnitude CLI.
pub fn compute_auto_reserves(host: HostSpec) -> (String, String) {
    let vram_res = if host.vram_mib == 0 {
        String::new()
    } else if host.vram_mib <= 6144 {
        "512M".to_string()
    } else if host.vram_mib <= 8192 {
        "1G".to_string()
    } else if host.vram_mib <= 16384 {
        "1.5G".to_string()
    } else {
        "2G".to_string()
    };

    let ram_res = if host.ram_mib == 0 {
        String::new()
    } else if host.ram_mib <= 16384 {
        "4G".to_string()
    } else if host.ram_mib <= 32768 {
        "5G".to_string()
    } else {
        "6G".to_string()
    };

    (vram_res, ram_res)
}

pub async fn apply_memory_and_model_settings_with_host(
    exe: &Path,
    model_id: &str,
    mp: &MagnitudeParams,
    host: HostSpec,
) -> Result<(), String> {
    // Reset global memory caps first so blank vram_max/ram_max never inherit a previous profile's limits.
    let _ = run_cli_capture(exe, &["memory", "reset"], 10).await;

    let (auto_vram_res, auto_ram_res) = compute_auto_reserves(host);
    let eff_vram_res = if mp.vram_reserve.trim().is_empty() {
        auto_vram_res.as_str()
    } else {
        mp.vram_reserve.trim()
    };
    let eff_ram_res = if mp.ram_reserve.trim().is_empty() {
        auto_ram_res.as_str()
    } else {
        mp.ram_reserve.trim()
    };

    let mut mem_args = vec!["memory", "set"];
    let mut owned: Vec<String> = Vec::new();
    for (flag, val) in [
        ("--vram-max", mp.vram_max.trim()),
        ("--vram-reserve", eff_vram_res),
        ("--ram-max", mp.ram_max.trim()),
        ("--ram-reserve", eff_ram_res),
    ] {
        if !val.is_empty() {
            owned.push(flag.to_string());
            owned.push(val.to_string());
        }
    }
    if !owned.is_empty() {
        for s in &owned {
            mem_args.push(s.as_str());
        }
        let _ = run_cli_capture(exe, &mem_args, 15).await;
    }

    let ctx = mp.context.trim();
    if !ctx.is_empty() {
        let _ = run_cli_capture(exe, &["models", "context", model_id, ctx], 15).await;
    }
    let drafter = mp.drafter.trim();
    if !drafter.is_empty() {
        let _ = run_cli_capture(exe, &["models", "drafter", model_id, drafter], 15).await;
    }
    Ok(())
}

pub async fn load_model(exe: &Path, model_id: &str) -> Result<(), String> {
    run_cli_capture(exe, &["models", "load", model_id], MAGNITUDE_LOAD_TIMEOUT_SECS)
        .await
        .map(|_| ())
}

pub async fn stop_model(exe: &Path, model_id: Option<&str>) -> Result<(), String> {
    let res = match model_id {
        Some(id) if !id.trim().is_empty() => run_cli_capture(exe, &["models", "stop", id], 20).await,
        _ => run_cli_capture(exe, &["models", "stop"], 20).await,
    };
    res.map(|_| ())
}

/// Clear global Magnitude VRAM/RAM reserve limits so GPU memory is unreserved after stopping/exiting.
pub async fn reset_memory_settings(exe: &Path) {
    let mut cmd = tokio::process::Command::new(exe);
    cmd.args(["memory", "reset"])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);
    let _ = tokio::time::timeout(Duration::from_secs(5), cmd.status()).await;
}

/// Synchronous version of `reset_memory_settings` for blocking stop/exit paths.
pub fn reset_memory_settings_sync(exe: &Path) {
    let mut cmd = std::process::Command::new(exe);
    cmd.args(["memory", "reset"])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let _ = cmd.spawn().map(|mut c| {
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while std::time::Instant::now() < deadline {
            if matches!(c.try_wait(), Ok(Some(_))) {
                break;
            }
            std::thread::sleep(Duration::from_millis(40));
        }
        let _ = c.kill();
        let _ = c.wait();
    });
}

pub async fn query_live_placement(
    exe: &Path,
    model_id: Option<&str>,
    fallback_total_mib: u64,
) -> Option<ModelPlacement> {
    if let Ok(raw) = run_cli_capture(exe, &["status", "--json"], 4).await {
        if let Some(p) = parse_magnitude_placement_json(&raw, fallback_total_mib) {
            return Some(p);
        }
    }
    if let Some(id) = model_id {
        if let Ok(raw) = run_cli_capture(exe, &["models", "show", id, "--json"], 5).await {
            return parse_magnitude_placement_json(&raw, fallback_total_mib);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn moe_meta() -> GgufMetadata {
        GgufMetadata {
            architecture: "qwen4moe".to_string(),
            block_count: Some(40),
            expert_count: Some(128),
            expert_used_count: Some(8),
            ..Default::default()
        }
    }

    fn dense_meta() -> GgufMetadata {
        GgufMetadata {
            architecture: "llama".to_string(),
            block_count: Some(32),
            ..Default::default()
        }
    }

    fn caps_installed() -> MagnitudeCapabilities {
        MagnitudeCapabilities {
            installed: true,
            engine_present: true,
            version: Some("0.3.59".to_string()),
            supported_families: vec!["qwen4".to_string(), "deepseek".to_string()],
            serve_running: false,
        }
    }

    #[test]
    fn auto_selector_covers_all_model_and_host_scenarios() {
        let gib = 1024u64 * 1024 * 1024;
        let host_6_16 = HostSpec {
            vram_mib: 6144,
            ram_mib: 16384,
        };
        let host_8_32 = HostSpec {
            vram_mib: 8192,
            ram_mib: 32768,
        };
        let moe = moe_meta();
        let dense = dense_meta();
        let installed = caps_installed();
        let missing = MagnitudeCapabilities::default();

        // 1. Embedding/Reranking always stays on llama-server
        let r = resolve_runtime_backend(
            RuntimeBackend::Auto,
            ServerMode::Embedding,
            Some(&moe),
            "Qwen4-35B-A3B",
            22 * gib,
            host_6_16,
            &installed,
        );
        assert_eq!(r.backend, RuntimeBackend::LlamaServer);

        // 2. Dense spill stays on llama-server
        let r = resolve_runtime_backend(
            RuntimeBackend::Auto,
            ServerMode::Chat,
            Some(&dense),
            "Llama-30B-Q4",
            22 * gib,
            host_6_16,
            &installed,
        );
        assert_eq!(r.backend, RuntimeBackend::LlamaServer);

        // 3. RAM-fitting MoE (35B-A3B ~19 GiB on 8 GB VRAM + 32 GB RAM) stays on llama-server (-ncmoe)
        let r = resolve_runtime_backend(
            RuntimeBackend::Auto,
            ServerMode::Chat,
            Some(&moe),
            "Qwen4-35B-A3B-Q4",
            19 * gib,
            host_8_32,
            &installed,
        );
        assert_eq!(r.backend, RuntimeBackend::LlamaServer);

        // 4. SSD-spilling MoE passing active-VRAM floor (35B-A3B ~22 GiB on 6 GB VRAM + 16 GB RAM) -> Magnitude
        let r = resolve_runtime_backend(
            RuntimeBackend::Auto,
            ServerMode::Chat,
            Some(&moe),
            "Qwen4-35B-A3B-Q4",
            22 * gib,
            host_6_16,
            &installed,
        );
        assert_eq!(r.backend, RuntimeBackend::Magnitude);
        assert!(!r.suggest_install_magnitude);

        // 5. Same SSD-spilling MoE when Magnitude is missing -> fallback + suggest_install_magnitude
        let r = resolve_runtime_backend(
            RuntimeBackend::Auto,
            ServerMode::Chat,
            Some(&moe),
            "Qwen4-35B-A3B-Q4",
            22 * gib,
            host_6_16,
            &missing,
        );
        assert_eq!(r.backend, RuntimeBackend::LlamaServer);
        assert!(r.suggest_install_magnitude);

        // 6. Huge active-param MoE failing active-VRAM floor on 6 GB VRAM -> does NOT pick Magnitude
        let r = resolve_runtime_backend(
            RuntimeBackend::Auto,
            ServerMode::Chat,
            Some(&moe),
            "DeepSeek-671B-A37B-Q2",
            200 * gib,
            host_6_16,
            &installed,
        );
        assert_eq!(r.backend, RuntimeBackend::LlamaServer);
        assert!(!r.suggest_install_magnitude);
    }

    #[test]
    fn matches_magnitude_model_id_by_override_path_and_filename() {
        let json = r#"{
            "models": [
                {"id": "hf:org/qwen4/Q4_00001-of-00002.gguf", "path": "/models/qwen4/Q4-00001-of-00002.gguf"},
                {"id": "local:other", "path": "/other/model.gguf"}
            ]
        }"#;
        let id_ov = match_magnitude_model_id(json, Path::new("/any.gguf"), "custom:id").unwrap();
        assert_eq!(id_ov, "custom:id");

        let id_path =
            match_magnitude_model_id(json, Path::new("/models/qwen4/Q4-00001-of-00002.gguf"), "")
                .unwrap();
        assert_eq!(id_path, "hf:org/qwen4/Q4_00001-of-00002.gguf");

        let id_name =
            match_magnitude_model_id(json, Path::new("/moved/Q4-00001-of-00002.gguf"), "")
                .unwrap();
        assert_eq!(id_name, "hf:org/qwen4/Q4_00001-of-00002.gguf");
    }

    #[test]
    fn parses_magnitude_placement_json_bytes() {
        let raw = r#"{
            "activeModel": {
                "placement": {
                    "gpuBytes": 6442450944,
                    "ramBytes": 10737418240,
                    "diskBytes": 17179869184
                }
            }
        }"#;
        let p = parse_magnitude_placement_json(raw, 0).expect("should parse");
        assert_eq!(p.vram_mib, 6144);
        assert_eq!(p.ram_mib, 10240);
        assert_eq!(p.ssd_mib, 16384);
        assert_eq!(p.total_model_mib, 32768);
        assert!(p.is_live);
    }

    #[test]
    fn auto_reserves_scale_with_host_vram_and_ram() {
        assert_eq!(
            compute_auto_reserves(HostSpec { vram_mib: 6144, ram_mib: 16384 }),
            ("512M".to_string(), "4G".to_string())
        );
        assert_eq!(
            compute_auto_reserves(HostSpec { vram_mib: 8192, ram_mib: 16384 }),
            ("1G".to_string(), "4G".to_string())
        );
        assert_eq!(
            compute_auto_reserves(HostSpec { vram_mib: 12288, ram_mib: 32768 }),
            ("1.5G".to_string(), "5G".to_string())
        );
        assert_eq!(
            compute_auto_reserves(HostSpec { vram_mib: 24576, ram_mib: 65536 }),
            ("2G".to_string(), "6G".to_string())
        );
    }
}
