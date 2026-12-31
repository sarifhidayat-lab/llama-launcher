use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use uuid::Uuid;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FlashAttn {
    On,
    Off,
    Auto,
}

impl FlashAttn {
    pub fn as_str(&self) -> &'static str {
        match self {
            FlashAttn::On => "on",
            FlashAttn::Off => "off",
            FlashAttn::Auto => "auto",
        }
    }
    pub const ALL: [FlashAttn; 3] = [FlashAttn::On, FlashAttn::Off, FlashAttn::Auto];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvCacheType {
    F16,
    Q8_0,
    Q4_0,
}

impl KvCacheType {
    pub fn as_str(&self) -> &'static str {
        match self {
            KvCacheType::F16 => "f16",
            KvCacheType::Q8_0 => "q8_0",
            KvCacheType::Q4_0 => "q4_0",
        }
    }
    pub const ALL: [KvCacheType; 3] = [KvCacheType::F16, KvCacheType::Q8_0, KvCacheType::Q4_0];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SplitMode {
    Layer,
    None,
    Row,
    Tensor,
}

impl SplitMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            SplitMode::Layer => "layer",
            SplitMode::None => "none",
            SplitMode::Row => "row",
            SplitMode::Tensor => "tensor",
        }
    }
    pub const ALL: [SplitMode; 4] = [
        SplitMode::Layer,
        SplitMode::None,
        SplitMode::Row,
        SplitMode::Tensor,
    ];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpecType {
    None,
    DraftMtp,
    DraftSimple,
    DraftEagle3,
    NgramSimple,
    NgramMod,
    NgramCache,
}

impl SpecType {
    pub fn as_str(&self) -> &'static str {
        match self {
            SpecType::None => "none",
            SpecType::DraftMtp => "draft-mtp",
            SpecType::DraftSimple => "draft-simple",
            SpecType::DraftEagle3 => "draft-eagle3",
            SpecType::NgramSimple => "ngram-simple",
            SpecType::NgramMod => "ngram-mod",
            SpecType::NgramCache => "ngram-cache",
        }
    }

    pub fn uses_external_draft(&self) -> bool {
        matches!(self, SpecType::DraftSimple | SpecType::DraftEagle3)
    }

    pub fn uses_draft_n_max(&self) -> bool {
        matches!(
            self,
            SpecType::DraftMtp | SpecType::DraftSimple | SpecType::DraftEagle3
        )
    }

    pub const ALL: [SpecType; 7] = [
        SpecType::None,
        SpecType::DraftMtp,
        SpecType::DraftSimple,
        SpecType::DraftEagle3,
        SpecType::NgramSimple,
        SpecType::NgramMod,
        SpecType::NgramCache,
    ];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReasoningFormat {
    None,
    Deepseek,
    Auto,
}

impl ReasoningFormat {
    pub fn as_str(&self) -> &'static str {
        match self {
            ReasoningFormat::None => "none",
            ReasoningFormat::Deepseek => "deepseek",
            ReasoningFormat::Auto => "auto",
        }
    }
    pub const ALL: [ReasoningFormat; 3] = [
        ReasoningFormat::None,
        ReasoningFormat::Deepseek,
        ReasoningFormat::Auto,
    ];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ServerMode {
    #[default]
    Chat,
    Embedding,
    Reranking,
}

impl ServerMode {
    pub fn label(&self) -> &'static str {
        match self {
            ServerMode::Chat => "Chat / Instruct",
            ServerMode::Embedding => "Embedding",
            ServerMode::Reranking => "Reranking",
        }
    }
    pub const ALL: [ServerMode; 3] = [
        ServerMode::Chat,
        ServerMode::Embedding,
        ServerMode::Reranking,
    ];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LaunchMode {
    Detached,
    Managed,
}

impl Default for LaunchMode {
    fn default() -> Self {
        LaunchMode::Detached
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum RuntimeBackend {
    #[default]
    Auto,
    LlamaServer,
    Magnitude,
}

impl RuntimeBackend {
    pub fn label(&self) -> &'static str {
        match self {
            RuntimeBackend::Auto => "Auto",
            RuntimeBackend::LlamaServer => "llama-server",
            RuntimeBackend::Magnitude => "Magnitude",
        }
    }

    pub const ALL: [RuntimeBackend; 3] = [
        RuntimeBackend::Auto,
        RuntimeBackend::LlamaServer,
        RuntimeBackend::Magnitude,
    ];
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct MagnitudeParams {
    /// Optional VRAM cap (e.g. "8G", empty = auto)
    #[serde(default)]
    pub vram_max: String,
    /// Optional VRAM reserve for desktop/OS (e.g. "2G", empty = auto)
    #[serde(default)]
    pub vram_reserve: String,
    /// Optional RAM cap (e.g. "24G", empty = auto)
    #[serde(default)]
    pub ram_max: String,
    /// Optional RAM reserve (e.g. "4G", empty = auto)
    #[serde(default)]
    pub ram_reserve: String,
    /// Context override: "auto" or size like "32k", "64k", "128k" (min 32k)
    #[serde(default)]
    pub context: String,
    /// Drafter mode: "auto", "none", or explicit drafter ID
    #[serde(default)]
    pub drafter: String,
    /// Explicit Magnitude model ID override (empty = auto-discover via `magnitude models list --json`)
    #[serde(default)]
    pub model_id_override: String,
}

fn default_opencode_output_limit() -> u32 {
    16384
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ServerParams {
    pub alias: String,
    pub host: String,
    pub port: u16,
    #[serde(default)]
    pub runtime: RuntimeBackend,
    #[serde(default)]
    pub magnitude: MagnitudeParams,
    #[serde(default)]
    pub server_mode: ServerMode,
    #[serde(default)]
    pub pooling: String,
    #[serde(default)]
    pub api_key: String,
    pub parallel_slots: u32,
    pub jinja: bool,
    pub reasoning_format: ReasoningFormat,
    pub reasoning_budget: Option<i32>,
    #[serde(default = "default_opencode_output_limit")]
    pub opencode_output_limit: u32,

    pub gpu_layers: i32,
    pub context_size: u32,
    pub flash_attn: FlashAttn,
    pub cache_type_k: KvCacheType,
    pub cache_type_v: KvCacheType,
    pub batch_size: u32,
    pub ubatch_size: u32,

    // Memory & prompt caching
    #[serde(default)]
    pub cache_reuse: u32,
    #[serde(default)]
    pub fit_mode: bool,
    #[serde(default)]
    pub kv_unified: bool,
    #[serde(default)]
    pub slot_save_enabled: bool,
    #[serde(default)]
    pub no_kv_offload: bool,
    #[serde(default)]
    pub strict_vram: bool,
    #[serde(default)]
    pub no_mmap: bool,
    #[serde(default)]
    pub mlock: bool,

    // MoE & CPU threading
    #[serde(default)]
    pub n_cpu_moe: Option<u32>,
    #[serde(default)]
    pub override_tensor: String,
    #[serde(default)]
    pub threads: Option<i32>,
    #[serde(default)]
    pub threads_batch: Option<i32>,
    #[serde(default)]
    pub process_priority: i32,
    #[serde(default)]
    pub cpu_mask: String,
    #[serde(default)]
    pub numa_mode: String,

    // Multi-GPU
    #[serde(default)]
    pub devices: String,
    #[serde(default)]
    pub split_mode: Option<SplitMode>,
    #[serde(default)]
    pub tensor_split: String,

    // Multimodal projector
    #[serde(default)]
    pub mmproj_path: Option<PathBuf>,

    // Speculative decoding
    pub spec_type: SpecType,
    pub spec_draft_n_max: u32,
    #[serde(default)]
    pub draft_model_path: Option<PathBuf>,
    #[serde(default)]
    pub draft_gpu_layers: Option<i32>,

    // Sampling
    pub temp: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub presence_penalty: f32,

    pub extra_args: String,
}

impl Default for ServerParams {
    fn default() -> Self {
        Self {
            alias: String::new(),
            host: "127.0.0.1".to_string(),
            port: 8080,
            runtime: RuntimeBackend::Auto,
            magnitude: MagnitudeParams::default(),
            server_mode: ServerMode::Chat,
            pooling: String::new(),
            api_key: String::new(),
            parallel_slots: 1,
            jinja: true,
            reasoning_format: ReasoningFormat::Auto,
            reasoning_budget: None,
            opencode_output_limit: default_opencode_output_limit(),
            gpu_layers: 99,
            context_size: 32768,
            flash_attn: FlashAttn::On,
            cache_type_k: KvCacheType::Q8_0,
            cache_type_v: KvCacheType::Q8_0,
            batch_size: 2048,
            ubatch_size: 512,
            cache_reuse: 0,
            fit_mode: false,
            kv_unified: false,
            slot_save_enabled: false,
            no_kv_offload: false,
            strict_vram: false,
            no_mmap: false,
            mlock: false,
            n_cpu_moe: None,
            override_tensor: String::new(),
            threads: None,
            threads_batch: None,
            process_priority: 0,
            cpu_mask: String::new(),
            numa_mode: String::new(),
            devices: String::new(),
            split_mode: None,
            tensor_split: String::new(),
            mmproj_path: None,
            spec_type: SpecType::None,
            spec_draft_n_max: 5,
            draft_model_path: None,
            draft_gpu_layers: None,
            temp: 0.6,
            top_p: 0.9,
            top_k: 40,
            min_p: 0.05,
            repeat_penalty: 1.0,
            presence_penalty: 0.0,
            extra_args: String::new(),
        }
    }
}

impl ServerParams {
    /// Inline configuration warnings shown in the Profile Editor.
    /// Uses caller-provided path existence flags when available to avoid per-frame `stat()` calls.
    pub fn validation_warnings_with_fs(
        &self,
        mmproj_exists: Option<bool>,
        draft_exists: Option<bool>,
    ) -> Vec<String> {
        let mut warnings = Vec::new();
        if self.flash_attn == FlashAttn::Off && self.cache_type_v != KvCacheType::F16 {
            warnings.push(
                "Quantized V-cache (-ctv) requires Flash Attention (-fa on). Set -fa on or switch -ctv to f16."
                    .to_string(),
            );
        }
        if self.spec_type.uses_external_draft() && self.draft_model_path.is_none() {
            warnings.push(format!(
                "Spec type '{}' requires an external draft model (--spec-draft-model).",
                self.spec_type.as_str()
            ));
        }
        if let Some(ref p) = self.mmproj_path {
            let ok = mmproj_exists.unwrap_or_else(|| p.exists());
            if !ok {
                warnings.push(format!("MMProj file not found: {}", p.display()));
            }
        }
        if let Some(ref p) = self.draft_model_path {
            let ok = draft_exists.unwrap_or_else(|| p.exists());
            if !ok {
                warnings.push(format!("Draft model file not found: {}", p.display()));
            }
        }
        warnings
    }

    #[cfg(test)]
    pub fn validation_warnings(&self) -> Vec<String> {
        self.validation_warnings_with_fs(None, None)
    }

    /// Build exact CLI argument list for `llama-server.exe`.
    pub fn to_cli_args(&self, model_path: &Path) -> Vec<String> {
        let mut args = vec![
            "-m".to_string(),
            model_path.to_string_lossy().to_string(),
        ];

        if !self.alias.trim().is_empty() {
            args.push("--alias".to_string());
            args.push(self.alias.trim().to_string());
        }

        args.extend([
            "-ngl".to_string(),
            self.gpu_layers.to_string(),
            "-c".to_string(),
            self.context_size.to_string(),
            "-np".to_string(),
            self.parallel_slots.to_string(),
            "-fa".to_string(),
            self.flash_attn.as_str().to_string(),
            "-ctk".to_string(),
            self.cache_type_k.as_str().to_string(),
            "-ctv".to_string(),
            self.cache_type_v.as_str().to_string(),
            "-b".to_string(),
            self.batch_size.to_string(),
            "-ub".to_string(),
            self.ubatch_size.to_string(),
        ]);

        if self.cache_reuse > 0 {
            args.push("--cache-reuse".to_string());
            args.push(self.cache_reuse.to_string());
        }
        if self.fit_mode {
            args.push("-fit".to_string());
            args.push("on".to_string());
        }
        if self.kv_unified {
            args.push("--kv-unified".to_string());
        }
        if self.no_kv_offload {
            args.push("--no-kv-offload".to_string());
        }
        if self.no_mmap {
            args.push("--no-mmap".to_string());
        }
        if self.mlock {
            args.push("--mlock".to_string());
        }

        if let Some(ncmoe) = self.n_cpu_moe {
            if ncmoe > 0 {
                args.push("-ncmoe".to_string());
                args.push(ncmoe.to_string());
            }
        }
        if !self.override_tensor.trim().is_empty() {
            args.push("-ot".to_string());
            args.push(self.override_tensor.trim().to_string());
        }
        if let Some(t) = self.threads {
            if t > 0 {
                args.push("-t".to_string());
                args.push(t.to_string());
            }
        }
        if let Some(tb) = self.threads_batch {
            if tb > 0 {
                args.push("-tb".to_string());
                args.push(tb.to_string());
            }
        }
        if self.process_priority > 0 {
            args.push("--prio".to_string());
            args.push(self.process_priority.clamp(0, 3).to_string());
        }
        if !self.cpu_mask.trim().is_empty() {
            args.push("--cpu-mask".to_string());
            args.push(self.cpu_mask.trim().to_string());
        }
        if !self.numa_mode.trim().is_empty() {
            args.push("--numa".to_string());
            args.push(self.numa_mode.trim().to_string());
        }

        if !self.devices.trim().is_empty() {
            args.push("-dev".to_string());
            args.push(self.devices.trim().to_string());
        }
        if let Some(sm) = self.split_mode {
            args.push("-sm".to_string());
            args.push(sm.as_str().to_string());
        }
        if !self.tensor_split.trim().is_empty() {
            args.push("-ts".to_string());
            args.push(self.tensor_split.trim().to_string());
        }

        if let Some(ref mm) = self.mmproj_path {
            if !mm.as_os_str().is_empty() {
                args.push("-mm".to_string());
                args.push(mm.to_string_lossy().to_string());
            }
        }

        if self.spec_type != SpecType::None {
            args.push("--spec-type".to_string());
            args.push(self.spec_type.as_str().to_string());
            if self.spec_type.uses_draft_n_max() {
                args.push("--spec-draft-n-max".to_string());
                args.push(self.spec_draft_n_max.to_string());
            }
            if self.spec_type.uses_external_draft() {
                if let Some(ref dm) = self.draft_model_path {
                    if !dm.as_os_str().is_empty() {
                        args.push("-md".to_string());
                        args.push(dm.to_string_lossy().to_string());
                    }
                }
                if let Some(ngld) = self.draft_gpu_layers {
                    args.push("-ngld".to_string());
                    args.push(ngld.to_string());
                }
            }
        }

        if self.jinja {
            args.push("--jinja".to_string());
        } else {
            args.push("--no-jinja".to_string());
        }

        if self.reasoning_format != ReasoningFormat::None {
            args.push("--reasoning-format".to_string());
            args.push(self.reasoning_format.as_str().to_string());
        }

        if let Some(budget) = self.reasoning_budget {
            args.push("--reasoning-budget".to_string());
            args.push(budget.to_string());
        }

        args.extend([
            "--temp".to_string(),
            format!("{:.2}", self.temp),
            "--top-p".to_string(),
            format!("{:.2}", self.top_p),
            "--top-k".to_string(),
            self.top_k.to_string(),
            "--min-p".to_string(),
            format!("{:.2}", self.min_p),
            "--repeat-penalty".to_string(),
            format!("{:.2}", self.repeat_penalty),
        ]);

        if self.presence_penalty.abs() > 0.001 {
            args.push("--presence-penalty".to_string());
            args.push(format!("{:.2}", self.presence_penalty));
        }

        args.extend([
            "--host".to_string(),
            self.host.trim().to_string(),
            "--port".to_string(),
            self.port.to_string(),
        ]);

        match self.server_mode {
            ServerMode::Chat => {}
            ServerMode::Embedding => {
                args.push("--embedding".to_string());
                if !self.pooling.trim().is_empty() {
                    args.push("--pooling".to_string());
                    args.push(self.pooling.trim().to_string());
                }
            }
            ServerMode::Reranking => {
                args.push("--reranking".to_string());
                let pool = if self.pooling.trim().is_empty() {
                    "rank"
                } else {
                    self.pooling.trim()
                };
                args.push("--pooling".to_string());
                args.push(pool.to_string());
            }
        }

        if !self.api_key.trim().is_empty() {
            args.push("--api-key".to_string());
            args.push(self.api_key.trim().to_string());
        }

        for token in split_extra_args(&self.extra_args) {
            args.push(token);
        }

        args
    }

    pub fn format_command_preview(&self, llama_exe: &Path, model_path: &Path) -> String {
        let mut parts = vec![quote_if_needed(&llama_exe.to_string_lossy())];
        for arg in self.to_cli_args(model_path) {
            parts.push(quote_if_needed(&arg));
        }
        parts.join(" ")
    }

    pub fn to_bat_script(&self, llama_exe: &Path, model_path: &Path, title: &str) -> String {
        let exe_dir = llama_exe
            .parent()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_else(|| ".".to_string());
        let env_line = if self.strict_vram {
            "set GGML_CUDA_ENABLE_UNIFIED_MEMORY=0\r\n"
        } else {
            ""
        };
        let cmd = self.format_command_preview(llama_exe, model_path);
        format!(
            "@echo off\r\ntitle {title}\r\ncd /d \"{exe_dir}\"\r\n{env_line}\r\n{cmd}\r\n\r\necho.\r\necho llama-server exited with code %ERRORLEVEL%.\r\npause\r\n"
        )
    }

    pub fn to_shell_script(&self, llama_exe: &Path, model_path: &Path, title: &str) -> String {
        let exe_dir = llama_exe
            .parent()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_else(|| ".".to_string());
        let env_line = if self.strict_vram {
            "export GGML_CUDA_ENABLE_UNIFIED_MEMORY=0\n"
        } else {
            ""
        };
        let cmd = self.format_command_preview(llama_exe, model_path);
        format!(
            "#!/usr/bin/env bash\n# {title}\nset -euo pipefail\ncd \"{exe_dir}\"\nexport LD_LIBRARY_PATH=\"$PWD:${{LD_LIBRARY_PATH:-}}\"\nexport DYLD_LIBRARY_PATH=\"$PWD:${{DYLD_LIBRARY_PATH:-}}\"\n{env_line}exec {cmd}\n"
        )
    }
}

fn quote_if_needed(s: &str) -> String {
    if s.contains(' ') || s.contains('\t') {
        format!("\"{s}\"")
    } else {
        s.to_string()
    }
}

fn split_extra_args(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    for ch in input.chars() {
        match ch {
            '"' => in_quotes = !in_quotes,
            c if c.is_whitespace() && !in_quotes => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            c => cur.push(c),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkMetrics {
    pub pp_tps: f64,
    pub tg_tps: f64,
    pub ttft_ms: f64,
    pub vram_used_mib: u32,
    pub vram_free_mib: u32,
    pub draft_acc_pct: f64,
    pub wall_s: f64,
    pub timestamp: String,
    #[serde(default)]
    pub prompt_n: u32,
    #[serde(default)]
    pub predicted_n: u32,
    #[serde(default)]
    pub vram_spill_suspected: bool,
    #[serde(default)]
    pub placement_vram_mib: Option<u64>,
    #[serde(default)]
    pub placement_ram_mib: Option<u64>,
    #[serde(default)]
    pub placement_ssd_mib: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LaunchProfile {
    pub id: String,
    pub name: String,
    pub notes: String,
    pub params: ServerParams,
    pub last_bench: Option<BenchmarkMetrics>,
    #[serde(default)]
    pub enabled_skills: Vec<String>,
}

impl LaunchProfile {
    pub fn new(name: impl Into<String>, params: ServerParams) -> Self {
        Self {
            id: Uuid::new_v4().to_string(),
            name: name.into(),
            notes: String::new(),
            params,
            last_bench: None,
            enabled_skills: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelEntry {
    pub id: String,
    pub name: String,
    pub gguf_path: PathBuf,
    pub size_bytes: u64,
    pub profiles: Vec<LaunchProfile>,
    pub active_profile_id: Option<String>,
}

impl ModelEntry {
    pub fn new(name: impl Into<String>, gguf_path: PathBuf, size_bytes: u64) -> Self {
        let name_str = name.into();
        let mut params = ServerParams::default();
        params.alias = sanitize_alias(&name_str);
        let default_profile = LaunchProfile::new("Default (32K Q8 KV)", params);
        let active_id = Some(default_profile.id.clone());
        Self {
            id: Uuid::new_v4().to_string(),
            name: name_str,
            gguf_path,
            size_bytes,
            profiles: vec![default_profile],
            active_profile_id: active_id,
        }
    }

    pub fn active_profile(&self) -> Option<&LaunchProfile> {
        self.active_profile_id
            .as_deref()
            .and_then(|id| self.profiles.iter().find(|p| p.id == id))
            .or_else(|| self.profiles.first())
    }

    pub fn active_profile_mut(&mut self) -> Option<&mut LaunchProfile> {
        let target_id = self
            .active_profile_id
            .clone()
            .or_else(|| self.profiles.first().map(|p| p.id.clone()));
        if let Some(id) = target_id {
            self.profiles.iter_mut().find(|p| p.id == id)
        } else {
            None
        }
    }
}

pub fn sanitize_alias(name: &str) -> String {
    let stem = name.trim_end_matches(".gguf").trim_end_matches(".GGUF");
    let mut out = String::with_capacity(stem.len());
    for ch in stem.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' || ch == '.' {
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push('-');
        }
    }
    out.trim_matches('-').to_string()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlamaInstallation {
    pub id: String,
    pub label: String,
    pub path: PathBuf,
    #[serde(default)]
    pub version_tag: String,
    #[serde(default)]
    pub backend: String,
}

impl LlamaInstallation {
    pub fn new(
        label: impl Into<String>,
        path: PathBuf,
        version_tag: impl Into<String>,
        backend: impl Into<String>,
    ) -> Self {
        Self {
            id: Uuid::new_v4().to_string(),
            label: label.into(),
            path,
            version_tag: version_tag.into(),
            backend: backend.into(),
        }
    }
}

fn default_hf_parallel_connections() -> u8 {
    4
}

fn default_true() -> bool {
    true
}

fn default_router_host() -> String {
    "127.0.0.1".to_string()
}

fn default_router_port() -> u16 {
    8000
}

fn default_router_idle_unload_secs() -> u64 {
    600
}

fn default_router_max_loaded() -> usize {
    1
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RouterConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_router_host")]
    pub host: String,
    #[serde(default = "default_router_port")]
    pub port: u16,
    #[serde(default = "default_router_idle_unload_secs")]
    pub idle_unload_secs: u64,
    #[serde(default)]
    pub api_key: String,
    #[serde(default = "default_router_max_loaded")]
    pub max_loaded_models: usize,
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            host: default_router_host(),
            port: default_router_port(),
            idle_unload_secs: default_router_idle_unload_secs(),
            api_key: String::new(),
            max_loaded_models: default_router_max_loaded(),
        }
    }
}

fn default_monitor_interval_ms() -> u64 {
    2000
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    pub llama_server_path: PathBuf,
    #[serde(default)]
    pub llama_bench_path: Option<PathBuf>,
    #[serde(default)]
    pub magnitude_path: Option<PathBuf>,
    #[serde(default)]
    pub llama_installations: Vec<LlamaInstallation>,
    pub models_dir: PathBuf,
    pub opencode_config_path: PathBuf,
    #[serde(default)]
    pub openwebui_url: String,
    #[serde(default)]
    pub openwebui_api_key: String,
    #[serde(default)]
    pub hf_token: String,
    #[serde(default)]
    pub github_token: String,
    #[serde(default = "default_hf_parallel_connections")]
    pub hf_parallel_connections: u8,
    #[serde(default = "default_true")]
    pub enable_mcp_skills_injection: bool,
    #[serde(default)]
    pub minimize_to_tray: bool,
    #[serde(default)]
    pub skip_prerun_check_on_startup: bool,
    #[serde(default = "default_monitor_interval_ms")]
    pub monitor_interval_ms: u64,
    #[serde(default)]
    pub router: RouterConfig,
    #[serde(default)]
    pub active_skills: Vec<String>,
    #[serde(default)]
    pub default_launch_mode: LaunchMode,
    pub models: Vec<ModelEntry>,
    pub selected_model_id: Option<String>,
}

fn default_running_backend() -> RuntimeBackend {
    RuntimeBackend::LlamaServer
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunningRecord {
    pub pid: u32,
    pub port: u16,
    pub host: String,
    #[serde(default = "default_running_backend")]
    pub backend: RuntimeBackend,
    #[serde(default)]
    pub magnitude_model_id: Option<String>,
    pub model_id: String,
    pub model_name: String,
    pub profile_id: String,
    pub profile_name: String,
    pub alias: String,
    pub mode: LaunchMode,
    pub log_path: PathBuf,
    pub started_at: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_args_generation_includes_all_flags() {
        let mut p = ServerParams::default();
        p.alias = "qwen4-distill-qwen3.5-9b".into();
        p.context_size = 65536;
        p.parallel_slots = 1;
        p.cache_type_k = KvCacheType::Q4_0;
        p.cache_type_v = KvCacheType::Q4_0;
        p.cache_reuse = 256;
        p.fit_mode = true;
        p.no_mmap = true;
        p.mlock = true;
        p.n_cpu_moe = Some(12);
        p.override_tensor = ".ffn_.*_exps.=CPU".into();
        p.threads = Some(8);
        p.threads_batch = Some(12);
        p.devices = "CUDA0,CUDA1".into();
        p.split_mode = Some(SplitMode::Layer);
        p.tensor_split = "1,1".into();
        p.mmproj_path = Some(PathBuf::from(r"D:\models\mmproj-f16.gguf"));
        p.spec_type = SpecType::DraftSimple;
        p.spec_draft_n_max = 5;
        p.draft_model_path = Some(PathBuf::from(r"D:\models\draft.gguf"));
        p.draft_gpu_layers = Some(99);
        p.reasoning_format = ReasoningFormat::Deepseek;
        p.reasoning_budget = Some(512);
        p.extra_args = "--metrics --log-prefix \"my tag\"".into();

        let args = p.to_cli_args(Path::new(r"D:\models\test.gguf"));
        assert!(args.windows(2).any(|w| w == ["-c", "65536"]));
        assert!(args.windows(2).any(|w| w == ["-np", "1"]));
        assert!(args.windows(2).any(|w| w == ["-ctk", "q4_0"]));
        assert!(args.windows(2).any(|w| w == ["-ctv", "q4_0"]));
        assert!(args.windows(2).any(|w| w == ["--cache-reuse", "256"]));
        assert!(args.windows(2).any(|w| w == ["-fit", "on"]));
        assert!(args.contains(&"--no-mmap".to_string()));
        assert!(args.contains(&"--mlock".to_string()));
        assert!(args.windows(2).any(|w| w == ["-ncmoe", "12"]));
        assert!(args.windows(2).any(|w| w == ["-ot", ".ffn_.*_exps.=CPU"]));
        assert!(args.windows(2).any(|w| w == ["-t", "8"]));
        assert!(args.windows(2).any(|w| w == ["-tb", "12"]));
        assert!(args.windows(2).any(|w| w == ["-dev", "CUDA0,CUDA1"]));
        assert!(args.windows(2).any(|w| w == ["-sm", "layer"]));
        assert!(args.windows(2).any(|w| w == ["-ts", "1,1"]));
        assert!(args.windows(2).any(|w| w == ["-mm", r"D:\models\mmproj-f16.gguf"]));
        assert!(args.windows(2).any(|w| w == ["--spec-type", "draft-simple"]));
        assert!(args.windows(2).any(|w| w == ["--spec-draft-n-max", "5"]));
        assert!(args.windows(2).any(|w| w == ["-md", r"D:\models\draft.gguf"]));
        assert!(args.windows(2).any(|w| w == ["-ngld", "99"]));
        assert!(args.windows(2).any(|w| w == ["--reasoning-format", "deepseek"]));
        assert!(args.windows(2).any(|w| w == ["--reasoning-budget", "512"]));
        assert!(args.contains(&"--metrics".to_string()));
        assert!(args.contains(&"my tag".to_string()));
    }

    #[test]
    fn cli_args_omits_spec_when_none() {
        let mut p = ServerParams::default();
        p.spec_type = SpecType::None;
        p.reasoning_format = ReasoningFormat::None;
        let args = p.to_cli_args(Path::new("m.gguf"));
        assert!(!args.contains(&"--spec-type".to_string()));
        assert!(!args.contains(&"--reasoning-format".to_string()));
    }

    #[test]
    fn legacy_server_params_deserialize_with_defaults() {
        let legacy_json = r#"{
            "alias": "legacy",
            "host": "127.0.0.1",
            "port": 8080,
            "parallel_slots": 1,
            "jinja": true,
            "reasoning_format": "Deepseek",
            "reasoning_budget": null,
            "gpu_layers": 99,
            "context_size": 32768,
            "flash_attn": "On",
            "cache_type_k": "Q8_0",
            "cache_type_v": "Q8_0",
            "batch_size": 2048,
            "ubatch_size": 512,
            "spec_type": "None",
            "spec_draft_n_max": 5,
            "temp": 0.4,
            "top_p": 0.9,
            "top_k": 40,
            "min_p": 0.05,
            "repeat_penalty": 1.0,
            "presence_penalty": 0.0,
            "extra_args": ""
        }"#;
        let p: ServerParams = serde_json::from_str(legacy_json).expect("legacy deserialize");
        assert_eq!(p.opencode_output_limit, 16384);
        assert_eq!(p.cache_reuse, 0);
        assert!(!p.no_mmap);
        assert!(p.mmproj_path.is_none());
        assert!(p.n_cpu_moe.is_none());
    }

    #[test]
    fn validation_warnings_detect_fa_ctv_and_missing_draft() {
        let mut p = ServerParams::default();
        p.flash_attn = FlashAttn::Off;
        p.cache_type_v = KvCacheType::Q8_0;
        p.spec_type = SpecType::DraftSimple;
        p.draft_model_path = None;
        let w = p.validation_warnings();
        assert_eq!(w.len(), 2);
    }

    #[test]
    fn tuning_flags_and_strict_vram_exports() {
        let mut p = ServerParams::default();
        p.kv_unified = true;
        p.no_kv_offload = true;
        p.strict_vram = true;
        p.process_priority = 2;
        p.cpu_mask = "0xff".to_string();
        p.numa_mode = "distribute".to_string();
        let args = p.to_cli_args(Path::new("m.gguf"));
        assert!(args.contains(&"--kv-unified".to_string()));
        assert!(args.contains(&"--no-kv-offload".to_string()));
        assert!(args.windows(2).any(|w| w == ["--prio", "2"]));
        assert!(args.windows(2).any(|w| w == ["--cpu-mask", "0xff"]));
        assert!(args.windows(2).any(|w| w == ["--numa", "distribute"]));

        let bat = p.to_bat_script(Path::new("llama-server.exe"), Path::new("m.gguf"), "T");
        let sh = p.to_shell_script(Path::new("llama-server"), Path::new("m.gguf"), "T");
        assert!(bat.contains("set GGML_CUDA_ENABLE_UNIFIED_MEMORY=0"));
        assert!(sh.contains("export GGML_CUDA_ENABLE_UNIFIED_MEMORY=0"));
    }
}
