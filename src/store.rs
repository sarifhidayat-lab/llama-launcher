use crate::model::{
    AppConfig, KvCacheType, LaunchMode, LaunchProfile, LlamaInstallation, ModelEntry,
    ReasoningFormat, RunningRecord, ServerParams, SpecType,
};
use directories::ProjectDirs;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

pub fn app_data_dir() -> PathBuf {
    if let Some(proj) = ProjectDirs::from("com", "local", "llama-launcher") {
        let dir = proj.data_local_dir().to_path_buf();
        let _ = fs::create_dir_all(&dir);
        dir
    } else {
        let dir = PathBuf::from(".llama-launcher");
        let _ = fs::create_dir_all(&dir);
        dir
    }
}

pub fn logs_dir() -> PathBuf {
    let dir = app_data_dir().join("logs");
    let _ = fs::create_dir_all(&dir);
    dir
}

pub fn binaries_dir() -> PathBuf {
    let dir = app_data_dir().join("binaries");
    let _ = fs::create_dir_all(&dir);
    dir
}

pub fn store_path() -> PathBuf {
    app_data_dir().join("store.json")
}

pub fn running_registry_path() -> PathBuf {
    app_data_dir().join("running.json")
}

pub fn downloads_registry_path() -> PathBuf {
    app_data_dir().join("downloads.json")
}

pub fn load_downloads() -> Vec<crate::hf::DownloadJobRecord> {
    let path = downloads_registry_path();
    fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

pub fn save_downloads(jobs: &[crate::hf::DownloadJobRecord]) -> Result<(), String> {
    atomic_write_json(&downloads_registry_path(), &jobs)
}

fn atomic_write_json<T: serde::Serialize>(path: &Path, value: &T) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create_dir_all failed: {e}"))?;
    }
    let tmp = path.with_extension("json.tmp");
    let data = serde_json::to_string_pretty(value).map_err(|e| format!("serialize failed: {e}"))?;
    fs::write(&tmp, data).map_err(|e| format!("write tmp failed: {e}"))?;
    fs::rename(&tmp, path).map_err(|e| format!("rename failed: {e}"))?;
    Ok(())
}

pub fn save_config(cfg: &AppConfig) -> Result<(), String> {
    atomic_write_json(&store_path(), cfg)
}

pub fn load_config() -> AppConfig {
    let path = store_path();
    if let Ok(raw) = fs::read_to_string(&path) {
        if let Ok(mut cfg) = serde_json::from_str::<AppConfig>(&raw) {
            ensure_active_installation_listed(&mut cfg);
            // Migrate any legacy per-profile enabled_skills into global active_skills once
            if cfg.active_skills.is_empty() {
                for m in &cfg.models {
                    for p in &m.profiles {
                        for slug in &p.enabled_skills {
                            if !cfg.active_skills.contains(slug) {
                                cfg.active_skills.push(slug.clone());
                            }
                        }
                    }
                }
            }
            return cfg;
        }
    }
    let seeded = seed_default_config();
    let _ = save_config(&seeded);
    seeded
}

/// Ensure the currently selected `llama_server_path` is present in `llama_installations`.
pub fn ensure_active_installation_listed(cfg: &mut AppConfig) {
    if cfg.llama_server_path.as_os_str().is_empty() {
        return;
    }
    let already = cfg
        .llama_installations
        .iter()
        .any(|i| i.path == cfg.llama_server_path);
    if !already {
        let label = infer_install_label(&cfg.llama_server_path);
        let (tag, backend) = infer_tag_and_backend(&cfg.llama_server_path);
        cfg.llama_installations.push(LlamaInstallation::new(
            label,
            cfg.llama_server_path.clone(),
            tag,
            backend,
        ));
    }
}

pub fn infer_tag_and_backend(path: &Path) -> (String, String) {
    let s = path.to_string_lossy().to_ascii_lowercase();
    let backend = if s.contains("cuda") {
        "cuda"
    } else if s.contains("vulkan") {
        "vulkan"
    } else if s.contains("sycl") {
        "sycl"
    } else if s.contains("rocm") || s.contains("hip") {
        "rocm"
    } else if s.contains("macos") || s.contains("metal") {
        "metal"
    } else {
        "cpu"
    };
    let tag = s
        .split(['\\', '/', '-', '_'])
        .find(|tok| tok.starts_with('b') && tok.len() >= 4 && tok[1..].chars().all(|c| c.is_ascii_digit()))
        .unwrap_or("local")
        .to_string();
    (tag, backend.to_string())
}

pub fn infer_install_label(path: &Path) -> String {
    let (tag, backend) = infer_tag_and_backend(path);
    if let Some(parent_name) = path.parent().and_then(|p| p.file_name()).and_then(|n| n.to_str()) {
        if !parent_name.is_empty() && parent_name != "bin" {
            return format!("{tag} ({parent_name})");
        }
    }
    format!("{tag} ({backend})")
}

pub fn load_running_records() -> Vec<RunningRecord> {
    let path = running_registry_path();
    fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

pub fn save_running_records(records: &[RunningRecord]) -> Result<(), String> {
    atomic_write_json(&running_registry_path(), &records)
}

fn default_opencode_config_path() -> PathBuf {
    if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
        PathBuf::from(home)
            .join(".config")
            .join("opencode")
            .join("opencode.json")
    } else {
        PathBuf::from(".config/opencode/opencode.json")
    }
}

pub fn seed_default_config() -> AppConfig {
    #[cfg(windows)]
    let (llama_server_path, models_dir) = (
        PathBuf::from(r"D:\app\llama-b13171-bin-win-cuda-13.5-x64\llama-server.exe"),
        PathBuf::from(r"D:\llm\llm_model"),
    );
    #[cfg(not(windows))]
    let (llama_server_path, models_dir) = {
        let home = std::env::var("HOME").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from("."));
        (PathBuf::from("llama-server"), home.join("models"))
    };
    let mut cfg = AppConfig {
        llama_server_path,
        llama_installations: Vec::new(),
        models_dir: models_dir.clone(),
        opencode_config_path: default_opencode_config_path(),
        openwebui_url: "http://127.0.0.1:3000".to_string(),
        openwebui_api_key: String::new(),
        hf_token: String::new(),
        hf_parallel_connections: 4,
        active_skills: Vec::new(),
        default_launch_mode: LaunchMode::Detached,
        models: Vec::new(),
        selected_model_id: None,
    };
    ensure_active_installation_listed(&mut cfg);

    if models_dir.exists() {
        scan_models_into(&mut cfg, &models_dir);
    }

    // Enhance starter Qwen4-distill-qwen3.5-9b entry if present with benchmark-proven profiles
    for model in &mut cfg.models {
        let lower = model.gguf_path.to_string_lossy().to_ascii_lowercase();
        if lower.contains("qwen3.5-9b-distill") || lower.contains("qwen4-distill") {
            let mmproj = model
                .active_profile()
                .and_then(|p| p.params.mmproj_path.clone());
            model.name = "Qwen4-Distill Qwen3.5 9B (Q4_K_M)".to_string();
            let mut fast = ServerParams::default();
            fast.alias = "qwen4-distill-qwen3.5-9b".to_string();
            fast.context_size = 65536;
            fast.cache_type_k = KvCacheType::Q4_0;
            fast.cache_type_v = KvCacheType::Q4_0;
            fast.spec_type = SpecType::DraftMtp;
            fast.spec_draft_n_max = 5;
            fast.reasoning_format = ReasoningFormat::Deepseek;
            fast.temp = 0.4;
            fast.mmproj_path = mmproj;

            let mut safe_q8 = fast.clone();
            safe_q8.context_size = 32768;
            safe_q8.cache_type_k = KvCacheType::Q8_0;
            safe_q8.cache_type_v = KvCacheType::Q8_0;
            safe_q8.spec_draft_n_max = 3;

            let p1 = LaunchProfile::new("OpenCode 64K Fast (Q4 KV + MTP-5)", fast);
            let p2 = LaunchProfile::new("Low-VRAM 32K (Q8 KV + MTP-3)", safe_q8);
            model.active_profile_id = Some(p1.id.clone());
            model.profiles = vec![p1, p2];
        }
    }

    cfg.selected_model_id = cfg.models.first().map(|m| m.id.clone());
    cfg
}

/// Detect split GGUF naming pattern `<prefix>-NNNNN-of-MMMMM.gguf`.
/// Returns `Some((base_name, shard_index, total_shards))` when matched.
pub fn parse_split_gguf_stem(stem: &str) -> Option<(String, u32, u32)> {
    // Expect suffix "-NNNNN-of-MMMMM" (e.g. "model-00001-of-00004")
    let (before_of, total_str) = stem.rsplit_once("-of-")?;
    if total_str.len() != 5 || !total_str.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let (base, idx_str) = before_of.rsplit_once('-')?;
    if idx_str.len() != 5 || !idx_str.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let idx: u32 = idx_str.parse().ok()?;
    let total: u32 = total_str.parse().ok()?;
    if total == 0 || idx == 0 || idx > total {
        return None;
    }
    Some((base.to_string(), idx, total))
}

pub fn is_mmproj_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|n| n.to_ascii_lowercase().contains("mmproj"))
}

/// Find a sibling `mmproj*.gguf` file in the same directory as `model_path`.
pub fn find_sibling_mmproj(model_path: &Path, mmproj_files: &[PathBuf]) -> Option<PathBuf> {
    let dir = model_path.parent()?;
    let model_stem = model_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let candidates: Vec<&PathBuf> = mmproj_files
        .iter()
        .filter(|p| p.parent() == Some(dir))
        .collect();
    if candidates.is_empty() {
        return None;
    }
    if candidates.len() == 1 {
        return Some(candidates[0].clone());
    }
    // Prefer an mmproj sharing a prefix/token with the model name
    candidates
        .iter()
        .find(|p| {
            let mm_stem = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let key = model_stem.split(['-', '_']).next().unwrap_or("");
            !key.is_empty() && mm_stem.contains(key)
        })
        .copied()
        .or_else(|| candidates.first().copied())
        .cloned()
}

pub fn scan_models_into(cfg: &mut AppConfig, root: &Path) -> usize {
    let mut all_gguf = Vec::new();
    collect_gguf(root, 0, &mut all_gguf);

    let mut mmproj_files = Vec::new();
    let mut shard_totals: HashMap<(PathBuf, String), u64> = HashMap::new();
    let mut model_candidates: Vec<(PathBuf, String, Option<(PathBuf, String)>)> = Vec::new();

    for path in all_gguf {
        if is_mmproj_file(&path) {
            mmproj_files.push(path);
            continue;
        }
        let stem = path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "Model".to_string());
        let size = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);

        if let Some((base, idx, _total)) = parse_split_gguf_stem(&stem) {
            let dir = path.parent().unwrap_or_else(|| Path::new("")).to_path_buf();
            let key = (dir, base.clone());
            *shard_totals.entry(key.clone()).or_insert(0) += size;
            if idx == 1 {
                model_candidates.push((path, base, Some(key)));
            }
        } else {
            model_candidates.push((path, stem, None));
        }
    }

    let mut added = 0;
    for (path, display_name, shard_key) in model_candidates {
        if cfg.models.iter().any(|m| m.gguf_path == path) {
            continue;
        }
        let size = match shard_key {
            Some(ref key) => shard_totals.get(key).copied().unwrap_or(0),
            None => fs::metadata(&path).map(|m| m.len()).unwrap_or(0),
        };
        let mut entry = ModelEntry::new(display_name, path.clone(), size);
        if let Some(mm) = find_sibling_mmproj(&path, &mmproj_files) {
            if let Some(p) = entry.active_profile_mut() {
                p.params.mmproj_path = Some(mm);
            }
        }
        cfg.models.push(entry);
        added += 1;
    }

    if cfg.selected_model_id.is_none() {
        cfg.selected_model_id = cfg.models.first().map(|m| m.id.clone());
    }
    added
}

fn collect_gguf(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > 4 {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_gguf(&path, depth + 1, out);
        } else if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            out.push(path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_multiple_profiles_per_model() {
        let tmp_dir =
            std::env::temp_dir().join(format!("llama_launcher_test_{}", uuid::Uuid::new_v4()));
        let file = tmp_dir.join("store.json");

        let mut model = ModelEntry::new("TestModel", PathBuf::from("test.gguf"), 1024);
        let mut p2_params = ServerParams::default();
        p2_params.port = 8081;
        p2_params.context_size = 32768;
        model
            .profiles
            .push(LaunchProfile::new("Secondary 32K", p2_params));

        let cfg = AppConfig {
            llama_server_path: PathBuf::from("llama-server.exe"),
            llama_installations: Vec::new(),
            models_dir: PathBuf::from("models"),
            opencode_config_path: PathBuf::from("opencode.json"),
            openwebui_url: String::new(),
            openwebui_api_key: String::new(),
            hf_token: String::new(),
            hf_parallel_connections: 4,
            active_skills: Vec::new(),
            default_launch_mode: LaunchMode::Detached,
            selected_model_id: Some(model.id.clone()),
            models: vec![model],
        };

        atomic_write_json(&file, &cfg).expect("write");
        let loaded: AppConfig =
            serde_json::from_str(&fs::read_to_string(&file).expect("read")).expect("parse");
        assert_eq!(loaded.models.len(), 1);
        assert_eq!(loaded.models[0].profiles.len(), 2);
        assert_eq!(loaded.models[0].profiles[1].params.port, 8081);

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn scanner_dedupes_split_shards_and_pairs_mmproj() {
        let tmp_dir =
            std::env::temp_dir().join(format!("llama_scan_test_{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&tmp_dir).unwrap();

        let s1 = tmp_dir.join("qwen-vl-Q4_K_M-00001-of-00002.gguf");
        let s2 = tmp_dir.join("qwen-vl-Q4_K_M-00002-of-00002.gguf");
        let mm = tmp_dir.join("mmproj-qwen-vl-f16.gguf");
        fs::write(&s1, vec![0u8; 100]).unwrap();
        fs::write(&s2, vec![0u8; 150]).unwrap();
        fs::write(&mm, vec![0u8; 50]).unwrap();

        let mut cfg = AppConfig {
            llama_server_path: PathBuf::from("llama-server.exe"),
            llama_installations: Vec::new(),
            models_dir: tmp_dir.clone(),
            opencode_config_path: tmp_dir.join("opencode.json"),
            openwebui_url: String::new(),
            openwebui_api_key: String::new(),
            hf_token: String::new(),
            hf_parallel_connections: 4,
            active_skills: Vec::new(),
            default_launch_mode: LaunchMode::Detached,
            models: Vec::new(),
            selected_model_id: None,
        };

        let added = scan_models_into(&mut cfg, &tmp_dir);
        assert_eq!(added, 1);
        assert_eq!(cfg.models.len(), 1);
        assert_eq!(cfg.models[0].gguf_path, s1);
        assert_eq!(cfg.models[0].size_bytes, 250);
        assert_eq!(
            cfg.models[0].active_profile().unwrap().params.mmproj_path,
            Some(mm)
        );

        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
