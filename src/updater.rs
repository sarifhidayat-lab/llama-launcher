use crate::hardware::apply_shared_lib_env_tokio;
use crate::hf::{self, HfDownloadEvent};
use crate::model::LlamaInstallation;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

const USER_AGENT: &str = "llama-launcher/0.1 (cross-platform)";

#[derive(Debug, Clone)]
pub struct ReleaseAsset {
    pub name: String,
    pub download_url: String,
    pub size_bytes: u64,
    pub backend: String,
}

#[derive(Debug, Clone)]
pub struct LlamaReleaseInfo {
    pub tag_name: String,
    pub html_url: String,
    pub assets: Vec<ReleaseAsset>,
    pub all_assets: Vec<ReleaseAsset>,
}

#[derive(Debug, Clone)]
pub enum DownloadEvent {
    Progress {
        job_id: u64,
        label: String,
        downloaded: u64,
        total: u64,
        speed_bps: f64,
        chunk_ratios: Vec<f32>,
    },
    Status {
        job_id: u64,
        status: String,
    },
    LlamaInstalled {
        job_id: u64,
        installation: LlamaInstallation,
    },
    MagnitudeInstalled {
        job_id: u64,
        path: PathBuf,
    },
    Error {
        job_id: u64,
        error: String,
    },
    Cancelled {
        job_id: u64,
    },
}

pub fn llama_binary_name() -> &'static str {
    if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    }
}

/// Detect local `llama-server` build number from `--version` (e.g. "build 13171") or folder name.
pub async fn detect_local_build(llama_exe: &Path) -> Option<u32> {
    if let Some(resolved) = crate::hardware::resolve_executable(llama_exe) {
        let mut cmd = tokio::process::Command::new(&resolved);
        cmd.arg("--version");
        if let Some(dir) = crate::hardware::executable_dir(&resolved) {
            cmd.current_dir(dir);
            apply_shared_lib_env_tokio(&mut cmd, dir);
        }
        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);

        if let Ok(Ok(out)) =
            tokio::time::timeout(std::time::Duration::from_secs(5), cmd.output()).await
        {
            let text = format!(
                "{}\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            if let Some(b) = parse_build_number_from_version(&text) {
                return Some(b);
            }
        }
    }
    parse_build_number_from_path(llama_exe)
}

pub fn parse_build_number_from_version(text: &str) -> Option<u32> {
    let low = text.to_ascii_lowercase();
    let after = low.split("build ").nth(1)?;
    let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

pub fn parse_build_number_from_path(path: &Path) -> Option<u32> {
    let s = path.to_string_lossy().to_ascii_lowercase();
    s.split(['\\', '/', '-', '_']).find_map(|tok| {
        if tok.starts_with('b') && tok.len() >= 4 && tok[1..].chars().all(|c| c.is_ascii_digit()) {
            tok[1..].parse().ok()
        } else {
            None
        }
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedAssetPattern {
    pub os: String,
    pub variant: String,
    pub arch: String,
}

fn strip_archive_ext(name: &str) -> &str {
    name.strip_suffix(".tar.gz")
        .or_else(|| name.strip_suffix(".tgz"))
        .or_else(|| name.strip_suffix(".zip"))
        .unwrap_or(name)
}

/// Dynamically parse `*-bin-<os>[-<variant...>]-<arch>.<ext>` without hardcoding backend variants.
/// Examples:
/// - `llama-b13813-bin-win-cuda-13.5-x64.zip` -> os="win", variant="cuda-13.5", arch="x64"
/// - `llama-b13813-bin-win-openvino-2026.5.1-x64.zip` -> os="win", variant="openvino-2026.5.1", arch="x64"
/// - `llama-b13813-bin-ubuntu-x64.tar.gz` -> os="ubuntu", variant="cpu", arch="x64"
/// - `llama-b13813-bin-macos-arm64.tar.gz` -> os="macos", variant="metal", arch="arm64"
pub fn parse_asset_pattern(name: &str) -> Option<ParsedAssetPattern> {
    let low = name.to_ascii_lowercase();
    let stem = strip_archive_ext(&low);
    let after_bin = stem.split("-bin-").nth(1)?;
    let parts: Vec<&str> = after_bin.split('-').filter(|s| !s.is_empty()).collect();
    if parts.len() < 2 {
        return None;
    }
    let os = parts[0].to_string();
    let arch = parts[parts.len() - 1].to_string();
    let middle = if parts.len() > 2 {
        parts[1..parts.len() - 1].join("-")
    } else if os == "macos" {
        "metal".to_string()
    } else {
        "cpu".to_string()
    };
    Some(ParsedAssetPattern {
        os,
        variant: middle,
        arch,
    })
}

pub fn infer_backend_from_asset_name(name: &str) -> String {
    parse_asset_pattern(name)
        .map(|p| p.variant)
        .unwrap_or_else(|| "cpu".to_string())
}

/// Filter GitHub release assets for the specified OS (`windows`/`linux`/`macos`) and arch (`x86_64`/`aarch64`)
/// using the structural `llama-*-bin-<os>[-<variant>]-<arch>.<ext>` pattern.
pub fn filter_assets_for_platform(
    all: &[ReleaseAsset],
    target_os: &str,
    target_arch: &str,
) -> Vec<ReleaseAsset> {
    all.iter()
        .filter(|a| {
            let low = a.name.to_ascii_lowercase();
            // Skip companion cudart zips & non-binary archives from primary dropdown
            if !low.starts_with("llama-") || low.contains("cudart") {
                return false;
            }
            if !(low.ends_with(".zip") || low.ends_with(".tar.gz") || low.ends_with(".tgz")) {
                return false;
            }
            let Some(parsed) = parse_asset_pattern(&low) else {
                return false;
            };
            let os_ok = match target_os {
                "windows" => parsed.os == "win" || parsed.os == "windows",
                "linux" => parsed.os == "ubuntu" || parsed.os == "linux",
                "macos" => parsed.os == "macos" || parsed.os == "darwin",
                _ => parsed.os == target_os,
            };
            let arch_ok = match target_arch {
                "x86_64" => parsed.arch == "x64" || parsed.arch == "x86_64",
                "aarch64" => parsed.arch == "arm64" || parsed.arch == "aarch64",
                _ => parsed.arch == target_arch,
            };
            os_ok && arch_ok
        })
        .cloned()
        .collect()
}

/// Find the matching `cudart` companion asset dynamically by matching the `bin-<os>-cuda-<ver>-<arch>` suffix
/// (works for any OS, CUDA version, and CPU architecture without hardcoding).
pub fn find_companion_cudart(
    primary: &ReleaseAsset,
    all_assets: &[ReleaseAsset],
) -> Option<ReleaseAsset> {
    let low = primary.name.to_ascii_lowercase();
    let stem = strip_archive_ext(&low);
    // Extract dynamic `bin-<os>-cuda-<version>-<arch>` tail from primary asset name
    let idx = stem.find("bin-")?;
    let bin_tail = &stem[idx..];
    if !bin_tail.contains("-cuda-") {
        return None;
    }
    all_assets
        .iter()
        .find(|a| {
            let al = a.name.to_ascii_lowercase();
            let a_stem = strip_archive_ext(&al);
            a_stem.starts_with("cudart-") && a_stem.ends_with(bin_tail)
        })
        .cloned()
}

fn parse_release_value(val: &serde_json::Value) -> LlamaReleaseInfo {
    let tag_name = val["tag_name"].as_str().unwrap_or("latest").to_string();
    let html_url = val["html_url"]
        .as_str()
        .unwrap_or("https://github.com/ggml-org/llama.cpp/releases")
        .to_string();

    let mut all_assets = Vec::new();
    if let Some(arr) = val["assets"].as_array() {
        for item in arr {
            let Some(name) = item["name"].as_str() else {
                continue;
            };
            let Some(url) = item["browser_download_url"].as_str() else {
                continue;
            };
            let size_bytes = item["size"].as_u64().unwrap_or(0);
            all_assets.push(ReleaseAsset {
                name: name.to_string(),
                download_url: url.to_string(),
                size_bytes,
                backend: infer_backend_from_asset_name(name),
            });
        }
    }

    let assets = filter_assets_for_platform(
        &all_assets,
        std::env::consts::OS,
        std::env::consts::ARCH,
    );

    LlamaReleaseInfo {
        tag_name,
        html_url,
        assets,
        all_assets,
    }
}

/// Fetch the latest `ggml-org/llama.cpp` release containing prebuilt binaries for this OS/arch.
/// Supports an optional GitHub token (or `GITHUB_TOKEN` env var) and a 10-minute local cache
/// to avoid unauthenticated GitHub API rate limits (60 req/hr).
pub async fn fetch_latest_llama_release(
    github_token: Option<&str>,
    force_refresh: bool,
) -> Result<LlamaReleaseInfo, String> {
    let cache_path = crate::store::app_data_dir().join("github_release_cache.json");
    if !force_refresh {
        if let Ok(meta) = tokio::fs::metadata(&cache_path).await {
            if let Ok(modified) = meta.modified() {
                if modified
                    .elapsed()
                    .is_ok_and(|age| age < std::time::Duration::from_secs(600))
                {
                    if let Ok(raw) = tokio::fs::read_to_string(&cache_path).await {
                        if let Ok(list) = serde_json::from_str::<Vec<serde_json::Value>>(&raw) {
                            if let Some(info) = pick_release_from_list(&list) {
                                return Ok(info);
                            }
                        }
                    }
                }
            }
        }
    }

    let http = reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .timeout(std::time::Duration::from_secs(20))
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;

    let mut req = http.get("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=12");
    let env_tok = std::env::var("GITHUB_TOKEN").ok();
    let effective_tok = github_token
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .or_else(|| env_tok.as_deref().map(|s| s.trim()).filter(|s| !s.is_empty()));
    if let Some(tok) = effective_tok {
        req = req.bearer_auth(tok);
    }

    let resp = req
        .send()
        .await
        .map_err(|e| format!("GitHub request failed: {e}"))?;

    if resp.status().as_u16() == 403 {
        return Err(
            "GitHub API rate limit exceeded (403). Add an optional GitHub Token in Settings or try again later."
                .to_string(),
        );
    }
    if !resp.status().is_success() {
        return Err(format!("GitHub API returned HTTP {}", resp.status()));
    }

    let raw_text = resp
        .text()
        .await
        .map_err(|e| format!("Failed reading GitHub response: {e}"))?;
    let list: Vec<serde_json::Value> =
        serde_json::from_str(&raw_text).map_err(|e| format!("Invalid GitHub JSON: {e}"))?;
    let _ = tokio::fs::write(&cache_path, &raw_text).await;

    pick_release_from_list(&list).ok_or_else(|| "No releases found in ggml-org/llama.cpp".to_string())
}

fn pick_release_from_list(list: &[serde_json::Value]) -> Option<LlamaReleaseInfo> {
    let mut fallback: Option<LlamaReleaseInfo> = None;
    for val in list {
        if val["draft"].as_bool() == Some(true) {
            continue;
        }
        let info = parse_release_value(val);
        if !info.assets.is_empty() {
            return Some(info);
        }
        if fallback.is_none() {
            fallback = Some(info);
        }
    }
    fallback
}

#[allow(clippy::too_many_arguments)]
async fn parallel_download(
    http: &reqwest::Client,
    url: &str,
    dest: &Path,
    auth_token: Option<&str>,
    connections: u8,
    job_id: u64,
    base_offset: u64,
    job_total: u64,
    label: &str,
    cancel: &CancellationToken,
    tx: &mpsc::UnboundedSender<DownloadEvent>,
    repaint: &Arc<dyn Fn() + Send + Sync>,
) -> Result<u64, String> {
    let (hf_tx, mut hf_rx) = mpsc::unbounded_channel::<HfDownloadEvent>();
    let fwd_tx = tx.clone();
    let fwd_repaint = repaint.clone();
    let fwd_handle = tokio::spawn(async move {
        while let Some(ev) = hf_rx.recv().await {
            if let HfDownloadEvent::Progress {
                file_label,
                downloaded,
                total,
                speed_bps,
                chunk_ratios,
                ..
            } = ev
            {
                let _ = fwd_tx.send(DownloadEvent::Progress {
                    job_id,
                    label: file_label,
                    downloaded,
                    total,
                    speed_bps,
                    chunk_ratios,
                });
                fwd_repaint();
            }
        }
    });

    let job_id_str = job_id.to_string();
    let res = hf::download_file_parallel_resumable(
        http,
        url,
        dest,
        auth_token,
        connections,
        base_offset,
        job_total,
        &job_id_str,
        label,
        cancel,
        &hf_tx,
        repaint,
    )
    .await;

    // Always close channel and join bridge task so no task leaks
    drop(hf_tx);
    let _ = fwd_handle.await;

    match res {
        Ok(bytes) => Ok(bytes),
        Err(e) => {
            // Binary downloads do not resume across cancel/error — clean temp artifacts immediately
            let _ = tokio::fs::remove_file(hf::part_file_path(dest)).await;
            let _ = tokio::fs::remove_file(hf::state_file_path(dest)).await;
            if cancel.is_cancelled() || e == "PAUSED" {
                let _ = tokio::fs::remove_file(dest).await;
                Err("CANCELLED".to_string())
            } else {
                Err(e)
            }
        }
    }
}

async fn extract_archive(archive: &Path, dest_dir: &Path) -> Result<(), String> {
    tokio::fs::create_dir_all(dest_dir)
        .await
        .map_err(|e| format!("Create extract dir failed: {e}"))?;

    let name_low = archive
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    #[cfg(windows)]
    {
        if name_low.ends_with(".tar.gz") || name_low.ends_with(".tgz") {
            let tar_exe = std::env::var_os("SystemRoot")
                .map(|root| PathBuf::from(root).join("System32").join("tar.exe"))
                .filter(|p| p.exists())
                .unwrap_or_else(|| PathBuf::from("tar"));
            let mut cmd = tokio::process::Command::new(tar_exe);
            cmd.args(["-xzf"]).arg(archive).arg("-C").arg(dest_dir);
            cmd.creation_flags(CREATE_NO_WINDOW);
            let out = cmd
                .output()
                .await
                .map_err(|e| format!("Failed to run tar: {e}"))?;
            if !out.status.success() {
                return Err(format!(
                    "tar failed: {}",
                    String::from_utf8_lossy(&out.stderr).trim()
                ));
            }
            return Ok(());
        }
        if name_low.ends_with(".zip") {
            let src_esc = archive.to_string_lossy().replace('\'', "''");
            let dst_esc = dest_dir.to_string_lossy().replace('\'', "''");
            let script = format!(
                "Expand-Archive -LiteralPath '{src_esc}' -DestinationPath '{dst_esc}' -Force"
            );
            let mut cmd = tokio::process::Command::new("powershell");
            cmd.args(["-NoProfile", "-NonInteractive", "-Command", &script]);
            cmd.creation_flags(CREATE_NO_WINDOW);
            let out = cmd
                .output()
                .await
                .map_err(|e| format!("Failed to run Expand-Archive: {e}"))?;
            if !out.status.success() {
                return Err(format!(
                    "Expand-Archive failed: {}",
                    String::from_utf8_lossy(&out.stderr).trim()
                ));
            }
            return Ok(());
        }
        return Err(format!("Unsupported archive format on Windows: {name_low}"));
    }

    #[cfg(unix)]
    {
        if name_low.ends_with(".tar.gz") || name_low.ends_with(".tgz") {
            let out = tokio::process::Command::new("tar")
                .args(["-xzf"])
                .arg(archive)
                .arg("-C")
                .arg(dest_dir)
                .output()
                .await
                .map_err(|e| format!("Failed to run tar: {e}"))?;
            if !out.status.success() {
                return Err(format!(
                    "tar failed: {}",
                    String::from_utf8_lossy(&out.stderr).trim()
                ));
            }
            return Ok(());
        }
        if name_low.ends_with(".zip") {
            let out = tokio::process::Command::new("unzip")
                .arg("-o")
                .arg(archive)
                .arg("-d")
                .arg(dest_dir)
                .output()
                .await
                .map_err(|e| format!("Failed to run unzip: {e}"))?;
            if !out.status.success() {
                return Err(format!(
                    "unzip failed: {}",
                    String::from_utf8_lossy(&out.stderr).trim()
                ));
            }
            return Ok(());
        }
        return Err(format!("Unsupported archive format: {name_low}"));
    }
}

fn find_binary_recursive(dir: &Path, target_name: &str, depth: usize) -> Option<PathBuf> {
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
            if let Some(found) = find_binary_recursive(&p, target_name, depth + 1) {
                return Some(found);
            }
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub async fn download_and_install_llama_asset(
    job_id: u64,
    asset: ReleaseAsset,
    companion_cudart: Option<ReleaseAsset>,
    tag: String,
    binaries_root: PathBuf,
    connections: u8,
    cancel: CancellationToken,
    tx: mpsc::UnboundedSender<DownloadEvent>,
    repaint: impl Fn() + Send + Sync + 'static,
) {
    let repaint: Arc<dyn Fn() + Send + Sync> = Arc::new(repaint);
    let http = match reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .connect_timeout(std::time::Duration::from_secs(30))
        .build()
    {
        Ok(c) => c,
        Err(e) => {
            let _ = tx.send(DownloadEvent::Error {
                job_id,
                error: format!("HTTP error: {e}"),
            });
            repaint();
            return;
        }
    };

    let folder_name = format!(
        "llama-{}-{}",
        tag,
        asset.backend.replace(['/', '\\', ' '], "-")
    );
    let dest_dir = binaries_root.join(&folder_name);
    let archive_path = binaries_root.join(&asset.name);
    let job_total = asset
        .size_bytes
        .saturating_add(companion_cudart.as_ref().map(|c| c.size_bytes).unwrap_or(0));

    let _ = tx.send(DownloadEvent::Status {
        job_id,
        status: format!("Downloading {}...", asset.name),
    });
    repaint();

    let first_bytes = match parallel_download(
        &http,
        &asset.download_url,
        &archive_path,
        None,
        connections,
        job_id,
        0,
        job_total,
        &asset.name,
        &cancel,
        &tx,
        &repaint,
    )
    .await
    {
        Ok(b) => b,
        Err(e) => {
            let ev = if e == "CANCELLED" {
                DownloadEvent::Cancelled { job_id }
            } else {
                DownloadEvent::Error { job_id, error: e }
            };
            let _ = tx.send(ev);
            repaint();
            return;
        }
    };

    if cancel.is_cancelled() {
        let _ = tokio::fs::remove_file(&archive_path).await;
        let _ = tx.send(DownloadEvent::Cancelled { job_id });
        repaint();
        return;
    }

    let _ = tx.send(DownloadEvent::Status {
        job_id,
        status: format!("Extracting {}...", asset.name),
    });
    repaint();

    if let Err(e) = extract_archive(&archive_path, &dest_dir).await {
        let _ = tokio::fs::remove_file(&archive_path).await;
        let _ = tx.send(DownloadEvent::Error { job_id, error: e });
        repaint();
        return;
    }
    let _ = tokio::fs::remove_file(&archive_path).await;

    // Auto-download & extract companion Windows CUDA runtime DLLs into the same directory
    if let Some(cudart) = companion_cudart {
        let cudart_path = binaries_root.join(&cudart.name);
        let _ = tx.send(DownloadEvent::Status {
            job_id,
            status: format!("Downloading CUDA runtime {}...", cudart.name),
        });
        repaint();

        if let Err(e) = parallel_download(
            &http,
            &cudart.download_url,
            &cudart_path,
            None,
            connections,
            job_id,
            first_bytes,
            job_total.max(first_bytes + cudart.size_bytes),
            &cudart.name,
            &cancel,
            &tx,
            &repaint,
        )
        .await
        {
            let ev = if e == "CANCELLED" {
                DownloadEvent::Cancelled { job_id }
            } else {
                DownloadEvent::Error {
                    job_id,
                    error: format!("CUDA runtime download failed: {e}"),
                }
            };
            let _ = tx.send(ev);
            repaint();
            return;
        }
        if cancel.is_cancelled() {
            let _ = tokio::fs::remove_file(&cudart_path).await;
            let _ = tx.send(DownloadEvent::Cancelled { job_id });
            repaint();
            return;
        }
        let _ = tx.send(DownloadEvent::Status {
            job_id,
            status: "Extracting CUDA runtime DLLs...".into(),
        });
        repaint();
        if let Err(e) = extract_archive(&cudart_path, &dest_dir).await {
            let _ = tokio::fs::remove_file(&cudart_path).await;
            let _ = tx.send(DownloadEvent::Error {
                job_id,
                error: format!("CUDA runtime extract failed: {e}"),
            });
            repaint();
            return;
        }
        let _ = tokio::fs::remove_file(&cudart_path).await;
    }

    let Some(exe_path) = find_binary_recursive(&dest_dir, llama_binary_name(), 0) else {
        let _ = tx.send(DownloadEvent::Error {
            job_id,
            error: format!("{} not found inside extracted archive", llama_binary_name()),
        });
        repaint();
        return;
    };

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = std::fs::metadata(&exe_path) {
            let mut perms = meta.permissions();
            perms.set_mode(0o755);
            let _ = std::fs::set_permissions(&exe_path, perms);
        }
        let bench_name = if cfg!(windows) {
            "llama-bench.exe"
        } else {
            "llama-bench"
        };
        if let Some(bench_path) = find_binary_recursive(&dest_dir, bench_name, 0) {
            if let Ok(meta) = std::fs::metadata(&bench_path) {
                let mut perms = meta.permissions();
                perms.set_mode(0o755);
                let _ = std::fs::set_permissions(&bench_path, perms);
            }
        }
    }

    let label = format!("{tag} ({})", asset.backend);
    let inst = LlamaInstallation::new(label, exe_path, tag, asset.backend);
    let _ = tx.send(DownloadEvent::LlamaInstalled {
        job_id,
        installation: inst,
    });
    repaint();
}

#[derive(Debug, Clone)]
pub struct MagnitudeReleaseInfo {
    pub tag_name: String,
    pub cli_asset: Option<ReleaseAsset>,
    pub engine_asset: Option<ReleaseAsset>,
}

/// Match `magnitude-cli-<os>-<arch>*.tar.gz|.zip` and `magnitude-acn-<os>-<arch>*.tar.gz|.zip`
/// for the specified OS (`windows`/`linux`/`macos`) and arch (`x86_64`/`aarch64`).
pub fn match_magnitude_assets_for_platform(
    all: &[ReleaseAsset],
    target_os: &str,
    target_arch: &str,
) -> (Option<ReleaseAsset>, Option<ReleaseAsset>) {
    let os_tok = match target_os {
        "macos" => "darwin",
        "windows" => "windows",
        _ => "linux",
    };
    let arch_tok = match target_arch {
        "aarch64" => "arm64",
        _ => "x64",
    };
    let matches_plat = |name: &str, prefix: &str| -> bool {
        let low = name.to_ascii_lowercase();
        let is_arch = low.ends_with(".tar.gz") || low.ends_with(".tgz") || low.ends_with(".zip");
        is_arch && low.starts_with(prefix) && low.contains(os_tok) && low.contains(arch_tok)
    };
    let cli_exact_prefix = format!("magnitude-cli-{os_tok}-");
    let cli = all
        .iter()
        .find(|a| matches_plat(&a.name, &cli_exact_prefix))
        .or_else(|| all.iter().find(|a| matches_plat(&a.name, "magnitude-cli-")))
        .cloned();
    let engine = all
        .iter()
        .find(|a| matches_plat(&a.name, "magnitude-acn-"))
        .cloned();
    (cli, engine)
}

pub async fn fetch_latest_magnitude_release(
    github_token: Option<&str>,
    force_refresh: bool,
) -> Result<MagnitudeReleaseInfo, String> {
    let cache_path = crate::store::app_data_dir().join("magnitude_release_cache.json");
    if !force_refresh {
        if let Ok(meta) = tokio::fs::metadata(&cache_path).await {
            if let Ok(modified) = meta.modified() {
                if modified
                    .elapsed()
                    .is_ok_and(|age| age < std::time::Duration::from_secs(600))
                {
                    if let Ok(raw) = tokio::fs::read_to_string(&cache_path).await {
                        if let Ok(list) = serde_json::from_str::<Vec<serde_json::Value>>(&raw) {
                            if let Some(info) = pick_magnitude_release(&list) {
                                return Ok(info);
                            }
                        }
                    }
                }
            }
        }
    }

    let http = reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .timeout(std::time::Duration::from_secs(20))
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;

    let mut req = http.get("https://api.github.com/repos/magnitudedev/magnitude/releases?per_page=8");
    let env_tok = std::env::var("GITHUB_TOKEN").ok();
    let effective_tok = github_token
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .or_else(|| env_tok.as_deref().map(|s| s.trim()).filter(|s| !s.is_empty()));
    if let Some(tok) = effective_tok {
        req = req.bearer_auth(tok);
    }

    let resp = req
        .send()
        .await
        .map_err(|e| format!("GitHub request failed: {e}"))?;
    if resp.status().as_u16() == 403 {
        return Err(
            "GitHub API rate limit exceeded (403). Add an optional GitHub Token in Settings or try again later."
                .to_string(),
        );
    }
    if !resp.status().is_success() {
        return Err(format!("GitHub API returned HTTP {}", resp.status()));
    }
    let raw_text = resp
        .text()
        .await
        .map_err(|e| format!("Failed reading GitHub response: {e}"))?;
    let list: Vec<serde_json::Value> =
        serde_json::from_str(&raw_text).map_err(|e| format!("Invalid GitHub JSON: {e}"))?;
    let _ = tokio::fs::write(&cache_path, &raw_text).await;
    pick_magnitude_release(&list)
        .ok_or_else(|| "No compatible Magnitude CLI release found for this platform".to_string())
}

fn pick_magnitude_release(list: &[serde_json::Value]) -> Option<MagnitudeReleaseInfo> {
    for val in list {
        if val["draft"].as_bool() == Some(true) {
            continue;
        }
        let tag_name = val["tag_name"].as_str().unwrap_or("latest").to_string();
        let mut all_assets = Vec::new();
        if let Some(arr) = val["assets"].as_array() {
            for item in arr {
                let (Some(name), Some(url)) =
                    (item["name"].as_str(), item["browser_download_url"].as_str())
                else {
                    continue;
                };
                all_assets.push(ReleaseAsset {
                    name: name.to_string(),
                    download_url: url.to_string(),
                    size_bytes: item["size"].as_u64().unwrap_or(0),
                    backend: "magnitude".to_string(),
                });
            }
        }
        let (cli_asset, engine_asset) = match_magnitude_assets_for_platform(
            &all_assets,
            std::env::consts::OS,
            std::env::consts::ARCH,
        );
        if cli_asset.is_some() && engine_asset.is_some() {
            return Some(MagnitudeReleaseInfo {
                tag_name,
                cli_asset,
                engine_asset,
            });
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub async fn download_and_install_magnitude(
    job_id: u64,
    info: MagnitudeReleaseInfo,
    binaries_root: PathBuf,
    connections: u8,
    cancel: CancellationToken,
    tx: mpsc::UnboundedSender<DownloadEvent>,
    repaint: impl Fn() + Send + Sync + 'static,
) {
    let repaint: Arc<dyn Fn() + Send + Sync> = Arc::new(repaint);
    let (Some(cli_asset), Some(engine_asset)) = (info.cli_asset, info.engine_asset) else {
        let _ = tx.send(DownloadEvent::Error {
            job_id,
            error: "Magnitude release is missing CLI or engine archive for this platform."
                .to_string(),
        });
        repaint();
        return;
    };

    let http = match reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .connect_timeout(std::time::Duration::from_secs(30))
        .build()
    {
        Ok(c) => c,
        Err(e) => {
            let _ = tx.send(DownloadEvent::Error {
                job_id,
                error: format!("HTTP error: {e}"),
            });
            repaint();
            return;
        }
    };

    let safe_tag = info.tag_name.replace(['@', '/', '\\', ' '], "-");
    let dest_dir = binaries_root.join(format!("magnitude-{safe_tag}"));
    let job_total = cli_asset.size_bytes.saturating_add(engine_asset.size_bytes);
    let mut base_offset: u64 = 0;

    for asset in [&cli_asset, &engine_asset] {
        let archive_path = binaries_root.join(&asset.name);
        let _ = tx.send(DownloadEvent::Status {
            job_id,
            status: format!("Downloading {}...", asset.name),
        });
        repaint();
        match parallel_download(
            &http,
            &asset.download_url,
            &archive_path,
            None,
            connections,
            job_id,
            base_offset,
            job_total.max(base_offset + asset.size_bytes),
            &asset.name,
            &cancel,
            &tx,
            &repaint,
        )
        .await
        {
            Ok(bytes) => {
                base_offset = base_offset.saturating_add(bytes);
            }
            Err(e) => {
                let ev = if e == "CANCELLED" {
                    DownloadEvent::Cancelled { job_id }
                } else {
                    DownloadEvent::Error { job_id, error: e }
                };
                let _ = tx.send(ev);
                repaint();
                return;
            }
        }
        if cancel.is_cancelled() {
            let _ = tokio::fs::remove_file(&archive_path).await;
            let _ = tx.send(DownloadEvent::Cancelled { job_id });
            repaint();
            return;
        }
        let _ = tx.send(DownloadEvent::Status {
            job_id,
            status: format!("Extracting {}...", asset.name),
        });
        repaint();
        if let Err(e) = extract_archive(&archive_path, &dest_dir).await {
            let _ = tokio::fs::remove_file(&archive_path).await;
            let _ = tx.send(DownloadEvent::Error { job_id, error: e });
            repaint();
            return;
        }
        let _ = tokio::fs::remove_file(&archive_path).await;
    }

    let cli_name = crate::magnitude::magnitude_binary_name();
    let Some(cli_path) = find_binary_recursive(&dest_dir, cli_name, 0) else {
        let _ = tx.send(DownloadEvent::Error {
            job_id,
            error: format!("{cli_name} not found inside extracted archive"),
        });
        repaint();
        return;
    };
    let engine_path = crate::magnitude::magnitude_engine_candidates()
        .iter()
        .find_map(|name| find_binary_recursive(&dest_dir, name, 0));
    if engine_path.is_none() {
        let expected = crate::magnitude::magnitude_engine_candidates().join(" or ");
        let _ = tx.send(DownloadEvent::Error {
            job_id,
            error: format!("{expected} engine binary not found inside extracted archive"),
        });
        repaint();
        return;
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        for p in [Some(&cli_path), engine_path.as_ref()].into_iter().flatten() {
            if let Ok(meta) = std::fs::metadata(p) {
                let mut perms = meta.permissions();
                perms.set_mode(0o755);
                let _ = std::fs::set_permissions(p, perms);
            }
        }
    }

    let _ = crate::magnitude::ensure_auto_update_disabled();

    // Post-extract smoke check to confirm CLI executes cleanly
    let _ = tx.send(DownloadEvent::Status {
        job_id,
        status: "Verifying Magnitude CLI...".into(),
    });
    repaint();
    if let Err(e) = crate::magnitude::run_cli_capture(&cli_path, &["--version"], 5).await {
        let _ = tx.send(DownloadEvent::Error {
            job_id,
            error: format!("Magnitude smoke check failed: {e}"),
        });
        repaint();
        return;
    }

    let _ = tx.send(DownloadEvent::MagnitudeInstalled {
        job_id,
        path: cli_path,
    });
    repaint();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_build_number_from_version_output() {
        let out = "version: 1.1.1-dev (build 13171, commit 88405c1af)\nbuilt with Clang 22.1.8";
        assert_eq!(parse_build_number_from_version(out), Some(13171));
    }

    #[test]
    fn filters_assets_for_windows_linux_macos_and_pairs_cudart() {
        let mk = |name: &str| ReleaseAsset {
            name: name.to_string(),
            download_url: format!("https://example.com/{name}"),
            size_bytes: 100,
            backend: infer_backend_from_asset_name(name),
        };
        let all = vec![
            mk("llama-b13813-bin-win-cuda-13.5-x64.zip"),
            mk("llama-b13813-bin-win-cuda-13.5-arm64.zip"),
            mk("cudart-llama-bin-win-cuda-13.5-arm64.zip"),
            mk("cudart-llama-bin-win-cuda-13.5-x64.zip"),
            mk("llama-b13813-bin-win-vulkan-x64.zip"),
            mk("llama-b13813-bin-ubuntu-cuda-12.8-x64.tar.gz"),
            mk("cudart-llama-b13813-bin-ubuntu-cuda-12.8-x64.tar.gz"),
            mk("llama-b13813-bin-macos-arm64.tar.gz"),
        ];

        let win = filter_assets_for_platform(&all, "windows", "x86_64");
        assert_eq!(win.len(), 2);
        assert_eq!(
            find_companion_cudart(&win[0], &all).unwrap().name,
            "cudart-llama-bin-win-cuda-13.5-x64.zip"
        );
        let win_arm = filter_assets_for_platform(&all, "windows", "aarch64");
        assert_eq!(win_arm.len(), 1);
        assert_eq!(
            find_companion_cudart(&win_arm[0], &all).unwrap().name,
            "cudart-llama-bin-win-cuda-13.5-arm64.zip"
        );

        let lin = filter_assets_for_platform(&all, "linux", "x86_64");
        assert_eq!(lin.len(), 1);
        assert_eq!(
            find_companion_cudart(&lin[0], &all).unwrap().name,
            "cudart-llama-b13813-bin-ubuntu-cuda-12.8-x64.tar.gz"
        );

        let mac = filter_assets_for_platform(&all, "macos", "aarch64");
        assert_eq!(mac.len(), 1);
        assert_eq!(mac[0].backend, "metal");
    }

    #[test]
    fn matches_magnitude_cli_and_engine_assets_by_platform() {
        let mk = |name: &str| ReleaseAsset {
            name: name.to_string(),
            download_url: format!("https://example.com/{name}"),
            size_bytes: 100,
            backend: "magnitude".to_string(),
        };
        let all = vec![
            mk("magnitude-cli-linux-x64-gnu.tar.gz"),
            mk("magnitude-acn-linux-x64-gnu.tar.gz"),
            mk("magnitude-cli-darwin-arm64.tar.gz"),
            mk("magnitude-acn-darwin-arm64.tar.gz"),
            mk("magnitude-cli-windows-x64-msvc.tar.gz"),
            mk("magnitude-acn-windows-x64-msvc.tar.gz"),
        ];
        let (cli, eng) = match_magnitude_assets_for_platform(&all, "linux", "x86_64");
        assert_eq!(cli.unwrap().name, "magnitude-cli-linux-x64-gnu.tar.gz");
        assert_eq!(eng.unwrap().name, "magnitude-acn-linux-x64-gnu.tar.gz");

        let (cli_m, eng_m) = match_magnitude_assets_for_platform(&all, "macos", "aarch64");
        assert_eq!(cli_m.unwrap().name, "magnitude-cli-darwin-arm64.tar.gz");
        assert_eq!(eng_m.unwrap().name, "magnitude-acn-darwin-arm64.tar.gz");

        let (cli_w, eng_w) = match_magnitude_assets_for_platform(&all, "windows", "x86_64");
        assert_eq!(cli_w.unwrap().name, "magnitude-cli-windows-x64-msvc.tar.gz");
        assert_eq!(eng_w.unwrap().name, "magnitude-acn-windows-x64-msvc.tar.gz");
    }
}
