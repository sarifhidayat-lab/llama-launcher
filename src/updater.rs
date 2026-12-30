use crate::hardware::apply_shared_lib_env_tokio;
use crate::model::LlamaInstallation;
use crate::store::parse_split_gguf_stem;
use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};
use tokio::io::AsyncWriteExt;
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
pub struct HfGgufItem {
    pub display_name: String,
    pub files: Vec<HfFileEntry>,
    pub total_bytes: u64,
    pub is_mmproj: bool,
}

#[derive(Debug, Clone)]
pub struct HfFileEntry {
    pub path: String,
    pub size_bytes: u64,
}

#[derive(Debug, Clone)]
pub enum DownloadEvent {
    Progress {
        label: String,
        downloaded: u64,
        total: u64,
    },
    Status(String),
    LlamaInstalled(LlamaInstallation),
    HfFinished {
        dest_dir: PathBuf,
        files_count: usize,
    },
    Error(String),
    Cancelled,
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
    if llama_exe.exists() {
        let mut cmd = tokio::process::Command::new(llama_exe);
        cmd.arg("--version");
        if let Some(dir) = llama_exe.parent() {
            cmd.current_dir(dir);
            apply_shared_lib_env_tokio(&mut cmd, dir);
        }
        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);

        if let Ok(out) = cmd.output().await {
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

pub fn infer_backend_from_asset_name(name: &str) -> String {
    let low = name.to_ascii_lowercase();
    if low.contains("cuda") {
        // Preserve cuda version like cuda-12.4 or cuda-13.5 when present
        if let Some(after) = low.split("cuda-").nth(1) {
            let ver: String = after
                .chars()
                .take_while(|c| c.is_ascii_digit() || *c == '.')
                .collect();
            if !ver.is_empty() {
                return format!("cuda-{ver}");
            }
        }
        "cuda".to_string()
    } else if low.contains("vulkan") {
        "vulkan".to_string()
    } else if low.contains("sycl") {
        "sycl".to_string()
    } else if low.contains("hip") || low.contains("rocm") {
        "rocm".to_string()
    } else if low.contains("macos") || low.contains("metal") {
        "metal".to_string()
    } else if low.contains("opencl") {
        "opencl".to_string()
    } else {
        "cpu".to_string()
    }
}

/// Filter GitHub release assets for the specified OS (`windows`/`linux`/`macos`) and arch (`x86_64`/`aarch64`).
pub fn filter_assets_for_platform(
    all: &[ReleaseAsset],
    target_os: &str,
    target_arch: &str,
) -> Vec<ReleaseAsset> {
    all.iter()
        .filter(|a| {
            let low = a.name.to_ascii_lowercase();
            // Skip companion cudart zips & source/debug archives from primary dropdown
            if !low.starts_with("llama-") || low.contains("cudart") || low.contains("xcframework") {
                return false;
            }
            let is_archive = low.ends_with(".zip") || low.ends_with(".tar.gz");
            if !is_archive {
                return false;
            }
            let os_ok = match target_os {
                "windows" => low.contains("-win-"),
                "linux" => low.contains("-ubuntu-") || low.contains("-linux-"),
                "macos" => low.contains("-macos-"),
                _ => false,
            };
            let arch_ok = match target_arch {
                "x86_64" => low.contains("x64") || low.contains("x86_64"),
                "aarch64" => low.contains("arm64") || low.contains("aarch64"),
                _ => true,
            };
            os_ok && arch_ok
        })
        .cloned()
        .collect()
}

/// Find the matching Windows `cudart-llama-bin-win-cuda-<ver>-x64.zip` companion asset if needed.
pub fn find_companion_cudart(
    primary: &ReleaseAsset,
    all_assets: &[ReleaseAsset],
) -> Option<ReleaseAsset> {
    let low = primary.name.to_ascii_lowercase();
    if !low.contains("-win-cuda-") {
        return None;
    }
    let after = low.split("-win-cuda-").nth(1)?;
    let ver: String = after
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    if ver.is_empty() {
        return None;
    }
    let needle = format!("cudart-llama-bin-win-cuda-{ver}");
    all_assets
        .iter()
        .find(|a| a.name.to_ascii_lowercase().starts_with(&needle))
        .cloned()
}

pub async fn fetch_latest_llama_release() -> Result<LlamaReleaseInfo, String> {
    let http = reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .timeout(std::time::Duration::from_secs(20))
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;

    let resp = http
        .get("https://api.github.com/repos/ggml-org/llama.cpp/releases/latest")
        .send()
        .await
        .map_err(|e| format!("GitHub request failed: {e}"))?;

    if resp.status().as_u16() == 403 {
        return Err("GitHub API rate limit exceeded (403). Try again later.".to_string());
    }
    if !resp.status().is_success() {
        return Err(format!("GitHub API returned HTTP {}", resp.status()));
    }

    let val: serde_json::Value = resp
        .json()
        .await
        .map_err(|e| format!("Invalid GitHub JSON: {e}"))?;
    let tag_name = val["tag_name"]
        .as_str()
        .unwrap_or("latest")
        .to_string();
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

    Ok(LlamaReleaseInfo {
        tag_name,
        html_url,
        assets,
        all_assets,
    })
}

async fn stream_download(
    http: &reqwest::Client,
    url: &str,
    dest: &Path,
    auth_token: Option<&str>,
    label: &str,
    cancel: &CancellationToken,
    tx: &mpsc::UnboundedSender<DownloadEvent>,
    repaint: &(dyn Fn() + Send + Sync),
) -> Result<(), String> {
    if let Some(parent) = dest.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .map_err(|e| format!("Failed to create dir: {e}"))?;
    }
    let part = dest.with_extension("part");
    let mut req = http.get(url);
    if let Some(tok) = auth_token {
        let t = tok.trim();
        if !t.is_empty() {
            req = req.bearer_auth(t);
        }
    }
    let mut resp = req
        .send()
        .await
        .map_err(|e| format!("Download request failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("Download HTTP {}", resp.status()));
    }
    let total = resp.content_length().unwrap_or(0);
    let mut file = tokio::fs::File::create(&part)
        .await
        .map_err(|e| format!("Create file failed: {e}"))?;

    let mut downloaded: u64 = 0;
    let mut last_emit = std::time::Instant::now();

    loop {
        tokio::select! {
            _ = cancel.cancelled() => {
                drop(file);
                let _ = tokio::fs::remove_file(&part).await;
                return Err("CANCELLED".to_string());
            }
            chunk_res = resp.chunk() => {
                match chunk_res {
                    Ok(Some(bytes)) => {
                        file.write_all(&bytes).await.map_err(|e| format!("Write failed: {e}"))?;
                        downloaded += bytes.len() as u64;
                        if last_emit.elapsed().as_millis() >= 120 {
                            last_emit = std::time::Instant::now();
                            let _ = tx.send(DownloadEvent::Progress {
                                label: label.to_string(),
                                downloaded,
                                total,
                            });
                            repaint();
                        }
                    }
                    Ok(None) => break,
                    Err(e) => {
                        drop(file);
                        let _ = tokio::fs::remove_file(&part).await;
                        return Err(format!("Stream error: {e}"));
                    }
                }
            }
        }
    }
    file.flush()
        .await
        .map_err(|e| format!("Flush failed: {e}"))?;
    drop(file);

    let _ = tx.send(DownloadEvent::Progress {
        label: label.to_string(),
        downloaded,
        total: total.max(downloaded),
    });
    repaint();

    tokio::fs::rename(&part, dest)
        .await
        .map_err(|e| format!("Rename failed: {e}"))?;
    Ok(())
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

pub async fn download_and_install_llama_asset(
    asset: ReleaseAsset,
    companion_cudart: Option<ReleaseAsset>,
    tag: String,
    binaries_root: PathBuf,
    cancel: CancellationToken,
    tx: mpsc::UnboundedSender<DownloadEvent>,
    repaint: impl Fn() + Send + Sync + 'static,
) {
    let http = match reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .timeout(std::time::Duration::from_secs(600))
        .build()
    {
        Ok(c) => c,
        Err(e) => {
            let _ = tx.send(DownloadEvent::Error(format!("HTTP error: {e}")));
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

    let _ = tx.send(DownloadEvent::Status(format!("Downloading {}...", asset.name)));
    repaint();

    if let Err(e) = stream_download(
        &http,
        &asset.download_url,
        &archive_path,
        None,
        &asset.name,
        &cancel,
        &tx,
        &repaint,
    )
    .await
    {
        let ev = if e == "CANCELLED" {
            DownloadEvent::Cancelled
        } else {
            DownloadEvent::Error(e)
        };
        let _ = tx.send(ev);
        repaint();
        return;
    }

    let _ = tx.send(DownloadEvent::Status(format!("Extracting {}...", asset.name)));
    repaint();

    if let Err(e) = extract_archive(&archive_path, &dest_dir).await {
        let _ = tokio::fs::remove_file(&archive_path).await;
        let _ = tx.send(DownloadEvent::Error(e));
        repaint();
        return;
    }
    let _ = tokio::fs::remove_file(&archive_path).await;

    // Auto-download & extract companion Windows CUDA runtime DLLs into the same directory
    if let Some(cudart) = companion_cudart {
        let cudart_path = binaries_root.join(&cudart.name);
        let _ = tx.send(DownloadEvent::Status(format!(
            "Downloading CUDA runtime {}...",
            cudart.name
        )));
        repaint();

        if let Err(e) = stream_download(
            &http,
            &cudart.download_url,
            &cudart_path,
            None,
            &cudart.name,
            &cancel,
            &tx,
            &repaint,
        )
        .await
        {
            let ev = if e == "CANCELLED" {
                DownloadEvent::Cancelled
            } else {
                DownloadEvent::Error(format!("CUDA runtime download failed: {e}"))
            };
            let _ = tx.send(ev);
            repaint();
            return;
        }
        let _ = tx.send(DownloadEvent::Status("Extracting CUDA runtime DLLs...".into()));
        repaint();
        if let Err(e) = extract_archive(&cudart_path, &dest_dir).await {
            let _ = tokio::fs::remove_file(&cudart_path).await;
            let _ = tx.send(DownloadEvent::Error(format!("CUDA runtime extract failed: {e}")));
            repaint();
            return;
        }
        let _ = tokio::fs::remove_file(&cudart_path).await;
    }

    let Some(exe_path) = find_binary_recursive(&dest_dir, llama_binary_name(), 0) else {
        let _ = tx.send(DownloadEvent::Error(format!(
            "{} not found inside extracted archive",
            llama_binary_name()
        )));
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
    }

    let label = format!("{tag} ({})", asset.backend);
    let inst = LlamaInstallation::new(label, exe_path, tag, asset.backend);
    let _ = tx.send(DownloadEvent::LlamaInstalled(inst));
    repaint();
}

/// Sanitize a relative path from Hugging Face API (reject `..` and root prefixes).
fn sanitize_rel_path(rel: &str) -> Result<PathBuf, String> {
    let mut clean = PathBuf::new();
    for comp in Path::new(rel).components() {
        match comp {
            Component::Normal(p) => clean.push(p),
            Component::CurDir => {}
            _ => return Err(format!("Unsafe file path in repo: {rel}")),
        }
    }
    if clean.as_os_str().is_empty() {
        return Err("Empty file path".to_string());
    }
    Ok(clean)
}

pub async fn fetch_hf_gguf_files(
    repo_id: &str,
    token: Option<&str>,
) -> Result<Vec<HfGgufItem>, String> {
    let repo = repo_id
        .trim()
        .trim_start_matches("https://huggingface.co/")
        .trim_end_matches('/');
    if !repo.contains('/') {
        return Err("Repo must be in 'owner/model-name' format".to_string());
    }

    let http = reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .timeout(std::time::Duration::from_secs(20))
        .build()
        .map_err(|e| format!("HTTP error: {e}"))?;

    let url = format!("https://huggingface.co/api/models/{repo}/tree/main?recursive=true");
    let mut req = http.get(&url);
    if let Some(tok) = token {
        let t = tok.trim();
        if !t.is_empty() {
            req = req.bearer_auth(t);
        }
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("HF request failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("Hugging Face API returned HTTP {}", resp.status()));
    }

    let arr: Vec<serde_json::Value> = resp
        .json()
        .await
        .map_err(|e| format!("Invalid HF JSON: {e}"))?;

    let mut groups: BTreeMap<String, Vec<HfFileEntry>> = BTreeMap::new();
    for entry in arr {
        if entry["type"].as_str() != Some("file") {
            continue;
        }
        let Some(path) = entry["path"].as_str() else {
            continue;
        };
        if !path.to_ascii_lowercase().ends_with(".gguf") {
            continue;
        }
        // Prefer LFS real size over pointer size
        let size_bytes = entry["lfs"]["size"]
            .as_u64()
            .or_else(|| entry["size"].as_u64())
            .unwrap_or(0);

        let stem = Path::new(path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(path);
        let group_key = if let Some((base, _idx, total)) = parse_split_gguf_stem(stem) {
            format!("{base} ({total} shards)")
        } else {
            path.to_string()
        };
        groups.entry(group_key).or_default().push(HfFileEntry {
            path: path.to_string(),
            size_bytes,
        });
    }

    let mut items = Vec::new();
    for (display_name, mut files) in groups {
        files.sort_by(|a, b| a.path.cmp(&b.path));
        let total_bytes: u64 = files.iter().map(|f| f.size_bytes).sum();
        let is_mmproj = display_name.to_ascii_lowercase().contains("mmproj");
        items.push(HfGgufItem {
            display_name,
            files,
            total_bytes,
            is_mmproj,
        });
    }

    if items.is_empty() {
        return Err(format!("No .gguf files found in '{repo}'"));
    }
    Ok(items)
}

pub async fn download_hf_item(
    repo_id: String,
    item: HfGgufItem,
    models_root: PathBuf,
    token: Option<String>,
    cancel: CancellationToken,
    tx: mpsc::UnboundedSender<DownloadEvent>,
    repaint: impl Fn() + Send + Sync + 'static,
) {
    let repo = repo_id
        .trim()
        .trim_start_matches("https://huggingface.co/")
        .trim_end_matches('/')
        .to_string();
    let repo_dir = match sanitize_rel_path(&repo) {
        Ok(rel) => models_root.join(rel),
        Err(e) => {
            let _ = tx.send(DownloadEvent::Error(e));
            repaint();
            return;
        }
    };

    let http = match reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .timeout(std::time::Duration::from_secs(3600))
        .build()
    {
        Ok(c) => c,
        Err(e) => {
            let _ = tx.send(DownloadEvent::Error(format!("HTTP error: {e}")));
            repaint();
            return;
        }
    };

    let total_files = item.files.len();
    for (i, f) in item.files.iter().enumerate() {
        let rel = match sanitize_rel_path(&f.path) {
            Ok(p) => p,
            Err(e) => {
                let _ = tx.send(DownloadEvent::Error(e));
                repaint();
                return;
            }
        };
        let dest = repo_dir.join(rel);
        let url = format!("https://huggingface.co/{repo}/resolve/main/{}", f.path);
        let lbl = format!("({}/{}) {}", i + 1, total_files, f.path);
        let _ = tx.send(DownloadEvent::Status(format!("Downloading {lbl}...")));
        repaint();

        if let Err(e) = stream_download(
            &http,
            &url,
            &dest,
            token.as_deref(),
            &lbl,
            &cancel,
            &tx,
            &repaint,
        )
        .await
        {
            let ev = if e == "CANCELLED" {
                DownloadEvent::Cancelled
            } else {
                DownloadEvent::Error(e)
            };
            let _ = tx.send(ev);
            repaint();
            return;
        }
    }

    let _ = tx.send(DownloadEvent::HfFinished {
        dest_dir: repo_dir,
        files_count: total_files,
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
            mk("llama-b13200-bin-win-cuda-12.4-x64.zip"),
            mk("cudart-llama-bin-win-cuda-12.4-x64.zip"),
            mk("llama-b13200-bin-win-vulkan-x64.zip"),
            mk("llama-b13200-bin-ubuntu-x64.tar.gz"),
            mk("llama-b13200-bin-macos-arm64.tar.gz"),
        ];

        let win = filter_assets_for_platform(&all, "windows", "x86_64");
        assert_eq!(win.len(), 2);
        let cudart = find_companion_cudart(&win[0], &all);
        assert_eq!(
            cudart.unwrap().name,
            "cudart-llama-bin-win-cuda-12.4-x64.zip"
        );

        let lin = filter_assets_for_platform(&all, "linux", "x86_64");
        assert_eq!(lin.len(), 1);
        assert_eq!(lin[0].name, "llama-b13200-bin-ubuntu-x64.tar.gz");

        let mac = filter_assets_for_platform(&all, "macos", "aarch64");
        assert_eq!(mac.len(), 1);
        assert_eq!(mac[0].backend, "metal");
    }
}
