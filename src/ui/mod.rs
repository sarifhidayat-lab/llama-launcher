pub mod benchmark_view;
pub mod console;
pub mod dock;
pub mod editor;
pub mod hf_view;
pub mod sidebar;
pub mod skills_view;
pub mod theme;

use crate::benchmark::{
    run_benchmark_sweep, score_and_pick_winner, BenchEvent, BenchmarkGrid, BenchmarkRunResult,
};
use crate::gguf::{self, GgufMetadata};
use crate::hardware::{self, GpuInfo, RamInfo};
use crate::hf::{
    self, DownloadJobRecord, DownloadJobStatus, HfCategoryFilter, HfDownloadEvent, HfGgufItem,
    HfModelSummary, HfSortMode,
};
use crate::model::{
    AppConfig, LaunchMode, LaunchProfile, LlamaInstallation, ModelEntry, ServerParams,
};
use crate::opencode;
use crate::server::{
    local_connect_host, push_bounded_logs, InstanceSnapshot, InstanceStatus, ServerEvent,
    SlotTelemetry,
};
use crate::skills::{
    self, InstallTarget, OnlineSkillItem, OnlineSkillSource, SkillEntry, SkillVerificationReport,
};
use crate::store;
use crate::ui::dock::{DockLayout, DockSide, PanelMode, ToolWindowId};
use crate::updater::{self, DownloadEvent, LlamaReleaseInfo};
use eframe::egui;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::runtime::Runtime;
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkspaceView {
    Models,
    Skills,
    Catalog,
    Settings,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppTab {
    Editor,
    Benchmark,
}

#[derive(Debug)]
pub enum AppCommand {
    Launch {
        llama_exe: PathBuf,
        model: ModelEntry,
        profile: LaunchProfile,
        mode: LaunchMode,
        webui_config_path: Option<PathBuf>,
        mcp_config_path: Option<PathBuf>,
        caps: hardware::LlamaCapabilities,
    },
    LaunchMagnitude {
        mag_exe: PathBuf,
        model: ModelEntry,
        profile: LaunchProfile,
        mode: LaunchMode,
    },
    Stop {
        port: u16,
    },
    StopAll {
        done: Option<oneshot::Sender<()>>,
    },
    RefreshDevices {
        llama_exe: PathBuf,
    },
    RefreshMagnitude {
        mag_override: Option<PathBuf>,
    },
    ShutdownManaged,
}

#[derive(Debug, Clone, Default)]
pub struct TelemetrySample {
    pub vram_used_mib: u32,
    pub vram_total_mib: u32,
    pub ram_used_mib: u64,
    pub ram_total_mib: u64,
    pub disk_read_mbs: f64,
    pub disk_write_mbs: f64,
    pub process_rss_mib: Option<u64>,
}

#[derive(Debug, Clone)]
pub enum HardwareEvent {
    Gpus(Vec<GpuInfo>),
    Ram(Option<RamInfo>),
    Telemetry {
        gpus: Vec<GpuInfo>,
        ram: Option<RamInfo>,
        disk: hardware::DiskIoRates,
        process_rss_mib: Option<u64>,
        mag_placement: Option<hardware::ModelPlacement>,
    },
    Devices(Result<Vec<String>, String>),
    LocalBuild(Option<u32>),
    Capabilities(hardware::LlamaCapabilities),
    MagnitudeCaps(crate::magnitude::MagnitudeCapabilities),
}

#[derive(Debug, Clone)]
pub struct QuickTestOutput {
    pub reply: String,
    pub ttft_ms: f64,
    pub pp_tps: f64,
    pub tg_tps: f64,
    pub tokens: u32,
}

#[derive(Debug, Clone)]
pub enum AsyncUiEvent {
    LlamaRelease(Result<LlamaReleaseInfo, String>),
    HfCatalog(Result<Vec<HfModelSummary>, String>),
    HfFiles(Result<Vec<HfGgufItem>, String>),
    HfReadme(Result<String, String>),
    OnlineSkills(Result<Vec<OnlineSkillItem>, String>),
    RemoteSkills(Result<Vec<SkillEntry>, String>),
    SkillCheck(SkillVerificationReport),
    SkillSyncToast(String),
    StorageStats(store::StorageStats),
    QuickTestResult(Result<QuickTestOutput, String>),
}

pub struct HfJobUiState {
    pub record: DownloadJobRecord,
    pub current_file_label: String,
    pub speed_bps: f64,
    pub chunk_ratios: Vec<f32>,
    pub cancel: Option<CancellationToken>,
}

pub struct HfCatalogState {
    pub search_query: String,
    pub sort_mode: HfSortMode,
    pub category: HfCategoryFilter,
    pub fit_filter: crate::hf::HfFitFilter,
    pub catalog: Option<Result<Vec<HfModelSummary>, String>>,
    pub searching: bool,
    pub selected_repo: String,
    pub selected_model: Option<HfModelSummary>,
    pub selected_quant_idx: usize,
    pub repo_files: Option<Result<Vec<HfGgufItem>, String>>,
    pub fetching_files: bool,
    pub repo_readme: Option<Result<String, String>>,
    pub fetching_readme: bool,
    pub files_modal_open: bool,
    pub include_mmproj: bool,
    pub jobs: Vec<HfJobUiState>,
}

pub struct SkillCatalogState {
    pub skills: Vec<SkillEntry>,
    pub selected_id: Option<String>,
    pub detail_open: bool,
    pub search: String,
    pub category_filter: String,
    pub target: InstallTarget,
    pub project_dir: Option<PathBuf>,
    pub installed_slugs: HashSet<String>,
    pub import_url_modal: bool,
    pub import_url_input: String,
    pub importing_remote: bool,
    pub online_source: OnlineSkillSource,
    pub online_search: String,
    pub online_category: String,
    pub online_items: Option<Result<Vec<OnlineSkillItem>, String>>,
    pub online_fetching: bool,
    pub online_url_input: String,
    pub check_drawer_open: bool,
    pub check_running: bool,
    pub check_port: Option<u16>,
    pub check_report: Option<SkillVerificationReport>,
}

pub struct ActiveDownload {
    pub label: String,
    pub status: String,
    pub downloaded: u64,
    pub total: u64,
    pub cancel: CancellationToken,
}

pub struct UiInstance {
    pub snapshot: InstanceSnapshot,
    pub slots: Option<SlotTelemetry>,
    pub logs: VecDeque<String>,
}

pub const MAX_BENCH_LOG_LINES: usize = 600;

pub struct BenchmarkState {
    pub grid: BenchmarkGrid,
    pub mag_grid: crate::benchmark::MagnitudeBenchmarkGrid,
    pub running: bool,
    pub current_idx: usize,
    pub total: usize,
    pub current_label: String,
    pub results: Vec<BenchmarkRunResult>,
    pub winner_idx: Option<usize>,
    pub logs: VecDeque<String>,
    pub show_logs: bool,
    pub logs_autoscroll: bool,
    pub cancel: Option<CancellationToken>,
}

impl Default for BenchmarkState {
    fn default() -> Self {
        Self {
            grid: BenchmarkGrid::quick_preset(),
            mag_grid: crate::benchmark::MagnitudeBenchmarkGrid::default(),
            running: false,
            current_idx: 0,
            total: 0,
            current_label: String::new(),
            results: Vec::new(),
            winner_idx: None,
            logs: VecDeque::with_capacity(128),
            show_logs: true,
            logs_autoscroll: true,
            cancel: None,
        }
    }
}

pub struct LlamaLauncherApp {
    pub config: AppConfig,
    pub dirty: bool,
    pub active_view: WorkspaceView,
    pub active_tab: AppTab,
    pub instances: BTreeMap<u16, UiInstance>,
    pub selected_console_port: Option<u16>,
    pub console_autoscroll: bool,
    pub gpus: Vec<GpuInfo>,
    pub ram: Option<RamInfo>,
    pub devices: Result<Vec<String>, String>,
    pub local_llama_build: Option<u32>,
    pub llama_caps: hardware::LlamaCapabilities,
    pub mag_caps: crate::magnitude::MagnitudeCapabilities,
    pub show_prerun_dialog: bool,
    pub prerun_report: Option<crate::readiness::ReadinessReport>,
    pub confirm_stop_llama_for_mag: Option<(ModelEntry, LaunchProfile, LaunchMode)>,
    pub confirm_slow_storage_for_mag:
        Option<(ModelEntry, LaunchProfile, LaunchMode, hardware::StorageKind)>,
    pub live_mag_placement: Option<hardware::ModelPlacement>,
    pub resolved_llama_exe: Option<PathBuf>,
    pub resolved_mag_exe: Option<PathBuf>,
    pub resolved_llama_bench: Option<PathBuf>,
    pub path_exists_cache: HashMap<PathBuf, bool>,
    pub pending_config_save_at: Option<Instant>,
    pub opencode_registered: HashSet<String>,
    pub gguf_cache: HashMap<PathBuf, Result<GgufMetadata, String>>,
    pub bench: BenchmarkState,
    pub skills_ui: SkillCatalogState,
    pub dock: DockLayout,
    pub confirm_delete_model: Option<String>,
    pub confirm_delete_skill: Option<String>,
    pub toast: Option<(String, Instant)>,

    // Storage hygiene
    pub storage_stats: Option<store::StorageStats>,
    pub scanning_storage: bool,

    // Connect Client slide-over drawer
    pub connect_drawer_open: bool,
    pub connect_target: crate::clients::ClientTarget,
    pub connect_use_router: bool,
    pub connect_use_lan: bool,
    pub cached_lan_ip: Option<String>,

    // Embedded Auto-Model Router
    pub router_running: bool,
    pub router_addr: String,
    pub router_active_model: Option<String>,
    pub router_cancel: Option<CancellationToken>,
    pub router_shared_cfg: Arc<tokio::sync::RwLock<AppConfig>>,
    pub router_shared_caps: Arc<tokio::sync::RwLock<hardware::LlamaCapabilities>>,
    pub router_tx: mpsc::UnboundedSender<crate::proxy::RouterEvent>,
    pub router_rx: mpsc::UnboundedReceiver<crate::proxy::RouterEvent>,

    // Built-in Quick Smoke-Test in Output Console
    pub quick_test_open: bool,
    pub quick_test_prompt: String,
    pub quick_test_running: bool,
    pub quick_test_output: Option<Result<QuickTestOutput, String>>,
    pub quick_test_cancel: Option<CancellationToken>,

    // System tray (Windows/macOS + opt-in linux-tray)
    pub tray: Option<crate::tray::SystemTrayController>,
    pub tray_quit_requested: bool,

    // On-demand Hybrid Offload Resource Monitor
    pub cpu_topology: hardware::CpuTopology,
    pub telemetry_history: VecDeque<TelemetrySample>,
    pub monitor_enabled: bool,
    pub monitor_active_flag: Arc<std::sync::atomic::AtomicBool>,
    pub monitor_interval_atomic: Arc<std::sync::atomic::AtomicU64>,
    pub monitor_notify: Arc<tokio::sync::Notify>,
    pub monitor_pid_atomic: Arc<std::sync::atomic::AtomicU32>,
    pub monitor_mag_target: Arc<std::sync::Mutex<Option<(PathBuf, Option<String>, u64)>>>,

    // llama-server release downloader state
    pub latest_release: Option<Result<LlamaReleaseInfo, String>>,
    pub checking_release: bool,
    pub selected_asset_idx: usize,
    pub active_download: Option<ActiveDownload>,

    // Hugging Face catalog & parallel resumable downloader state
    pub hf_ui: HfCatalogState,

    pub rt: Arc<Runtime>,
    pub cmd_tx: mpsc::UnboundedSender<AppCommand>,
    pub srv_rx: mpsc::Receiver<ServerEvent>,
    pub bench_tx: mpsc::UnboundedSender<BenchEvent>,
    pub bench_rx: mpsc::UnboundedReceiver<BenchEvent>,
    pub hw_rx: mpsc::Receiver<HardwareEvent>,
    pub async_tx: mpsc::UnboundedSender<AsyncUiEvent>,
    pub async_rx: mpsc::UnboundedReceiver<AsyncUiEvent>,
    pub dl_tx: mpsc::UnboundedSender<DownloadEvent>,
    pub dl_rx: mpsc::UnboundedReceiver<DownloadEvent>,
    pub hf_dl_tx: mpsc::UnboundedSender<HfDownloadEvent>,
    pub hf_dl_rx: mpsc::UnboundedReceiver<HfDownloadEvent>,
    pub egui_ctx: egui::Context,
}

impl LlamaLauncherApp {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: AppConfig,
        rt: Arc<Runtime>,
        cmd_tx: mpsc::UnboundedSender<AppCommand>,
        srv_rx: mpsc::Receiver<ServerEvent>,
        bench_tx: mpsc::UnboundedSender<BenchEvent>,
        bench_rx: mpsc::UnboundedReceiver<BenchEvent>,
        hw_rx: mpsc::Receiver<HardwareEvent>,
        egui_ctx: egui::Context,
        monitor_active_flag: Arc<std::sync::atomic::AtomicBool>,
        monitor_interval_atomic: Arc<std::sync::atomic::AtomicU64>,
        monitor_notify: Arc<tokio::sync::Notify>,
        monitor_pid_atomic: Arc<std::sync::atomic::AtomicU32>,
        monitor_mag_target: Arc<std::sync::Mutex<Option<(PathBuf, Option<String>, u64)>>>,
    ) -> Self {
        let opencode_registered = opencode::list_registered_models(&config.opencode_config_path);
        let skills_list = skills::load_skills();
        let first_skill_id = skills_list.first().map(|s| s.id.clone());
        let installed_slugs = skills::list_installed_slugs(
            InstallTarget::OpenCodeGlobal,
            &config.opencode_config_path,
            None,
        );
        let resolved_llama_exe = hardware::resolve_executable(&config.llama_server_path);
        let resolved_mag_exe =
            crate::magnitude::detect_magnitude_binary(config.magnitude_path.as_deref());
        let resolved_llama_bench = hardware::find_sibling_llama_bench(
            &config.llama_server_path,
            config.llama_bench_path.as_deref(),
        );
        let cached_lan_ip = hardware::local_lan_ip();
        let (async_tx, async_rx) = mpsc::unbounded_channel();
        let (dl_tx, dl_rx) = mpsc::unbounded_channel();
        let (hf_dl_tx, hf_dl_rx) = mpsc::unbounded_channel();
        let (router_tx, router_rx) = mpsc::unbounded_channel();
        let router_shared_cfg = Arc::new(tokio::sync::RwLock::new(config.clone()));
        let router_shared_caps = Arc::new(tokio::sync::RwLock::new(
            hardware::LlamaCapabilities::default(),
        ));
        let auto_start_router = config.router.enabled;
        let tray = if config.minimize_to_tray {
            crate::tray::SystemTrayController::new().ok()
        } else {
            None
        };
        let persisted_jobs: Vec<HfJobUiState> = store::load_downloads()
            .into_iter()
            .map(|mut record| {
                if matches!(
                    record.status,
                    DownloadJobStatus::Downloading | DownloadJobStatus::Queued
                ) {
                    record.status = DownloadJobStatus::Paused;
                }
                HfJobUiState {
                    record,
                    current_file_label: String::new(),
                    speed_bps: 0.0,
                    chunk_ratios: Vec::new(),
                    cancel: None,
                }
            })
            .collect();
        let mut app = Self {
            config,
            dirty: false,
            active_view: WorkspaceView::Models,
            active_tab: AppTab::Editor,
            instances: BTreeMap::new(),
            selected_console_port: None,
            console_autoscroll: true,
            gpus: Vec::new(),
            ram: hardware::query_system_ram(),
            devices: Ok(Vec::new()),
            local_llama_build: None,
            llama_caps: hardware::LlamaCapabilities::default(),
            mag_caps: crate::magnitude::MagnitudeCapabilities::default(),
            show_prerun_dialog: false,
            prerun_report: None,
            confirm_stop_llama_for_mag: None,
            confirm_slow_storage_for_mag: None,
            live_mag_placement: None,
            resolved_llama_exe,
            resolved_mag_exe,
            resolved_llama_bench,
            path_exists_cache: HashMap::new(),
            pending_config_save_at: None,
            opencode_registered,
            gguf_cache: HashMap::new(),
            bench: BenchmarkState::default(),
            skills_ui: SkillCatalogState {
                skills: skills_list,
                selected_id: first_skill_id,
                detail_open: false,
                search: String::new(),
                category_filter: "All".to_string(),
                target: InstallTarget::OpenCodeGlobal,
                project_dir: None,
                installed_slugs,
                import_url_modal: false,
                import_url_input: String::new(),
                importing_remote: false,
                online_source: OnlineSkillSource::AnthropicSkills,
                online_search: String::new(),
                online_category: "All".to_string(),
                online_items: None,
                online_fetching: false,
                online_url_input: String::new(),
                check_drawer_open: false,
                check_running: false,
                check_port: None,
                check_report: None,
            },
            dock: DockLayout::load(),
            confirm_delete_model: None,
            confirm_delete_skill: None,
            toast: None,
            storage_stats: None,
            scanning_storage: false,
            connect_drawer_open: false,
            connect_target: crate::clients::ClientTarget::ClaudeCode,
            connect_use_router: false,
            connect_use_lan: false,
            cached_lan_ip,
            router_running: false,
            router_addr: String::new(),
            router_active_model: None,
            router_cancel: None,
            router_shared_cfg,
            router_shared_caps,
            router_tx,
            router_rx,
            quick_test_open: false,
            quick_test_prompt: "Explain Rust ownership in 2 short sentences.".to_string(),
            quick_test_running: false,
            quick_test_output: None,
            quick_test_cancel: None,
            tray,
            tray_quit_requested: false,
            cpu_topology: hardware::query_cpu_topology(),
            telemetry_history: VecDeque::with_capacity(60),
            monitor_enabled: false,
            monitor_active_flag,
            monitor_interval_atomic,
            monitor_notify,
            monitor_pid_atomic,
            monitor_mag_target,
            latest_release: None,
            checking_release: false,
            selected_asset_idx: 0,
            active_download: None,
            hf_ui: HfCatalogState {
                search_query: String::new(),
                sort_mode: HfSortMode::Trending,
                category: HfCategoryFilter::All,
                fit_filter: crate::hf::HfFitFilter::All,
                catalog: None,
                searching: false,
                selected_repo: String::new(),
                selected_model: None,
                selected_quant_idx: 0,
                repo_files: None,
                fetching_files: false,
                repo_readme: None,
                fetching_readme: false,
                files_modal_open: false,
                include_mmproj: true,
                jobs: persisted_jobs,
            },
            rt,
            cmd_tx,
            srv_rx,
            bench_tx,
            bench_rx,
            hw_rx,
            async_tx,
            async_rx,
            dl_tx,
            dl_rx,
            hf_dl_tx,
            hf_dl_rx,
            egui_ctx,
        };
        app.refresh_readiness_report();
        if !app.config.skip_prerun_check_on_startup
            && app
                .prerun_report
                .as_ref()
                .is_some_and(|r| r.has_required_startup_issue())
        {
            app.show_prerun_dialog = true;
        }
        if auto_start_router {
            app.start_router();
        }
        app
    }

    pub fn selected_model_index(&self) -> Option<usize> {
        let id = self.config.selected_model_id.as_deref()?;
        self.config.models.iter().position(|m| m.id == id)
    }

    pub fn send_cmd(&self, cmd: AppCommand) {
        let _ = self.cmd_tx.send(cmd);
    }

    pub fn save_config_quiet(&mut self) {
        self.pending_config_save_at = None;
        match store::save_config(&self.config) {
            Ok(_) => self.dirty = false,
            Err(e) => self.set_toast(format!("Save error: {e}")),
        }
        // Keep embedded Auto-Model Router config synchronized
        let cfg_clone = self.config.clone();
        let shared = self.router_shared_cfg.clone();
        self.rt.spawn(async move {
            *shared.write().await = cfg_clone;
        });
    }

    /// Schedule a debounced config save (400ms) so typing in text fields never thrashes disk.
    pub fn schedule_debounced_save(&mut self) {
        self.dirty = true;
        self.pending_config_save_at = Some(Instant::now() + Duration::from_millis(400));
    }

    /// Cached filesystem existence check to avoid per-frame `stat()` calls in the UI loop.
    pub fn check_path_exists_cached(&mut self, path: &Path) -> bool {
        if let Some(&cached) = self.path_exists_cache.get(path) {
            return cached;
        }
        let exists = hardware::resolve_executable(path).is_some() || path.exists();
        self.path_exists_cache.insert(path.to_path_buf(), exists);
        exists
    }

    pub fn effective_github_token(&self) -> Option<String> {
        if !self.config.github_token.trim().is_empty() {
            return Some(self.config.github_token.trim().to_string());
        }
        std::env::var("GITHUB_TOKEN")
            .ok()
            .filter(|s| !s.trim().is_empty())
    }

    pub fn start_router(&mut self) {
        if self.router_running {
            return;
        }
        let cancel = CancellationToken::new();
        self.router_cancel = Some(cancel.clone());
        let shared_cfg = self.router_shared_cfg.clone();
        let shared_caps = self.router_shared_caps.clone();
        let rcfg = self.config.router.clone();
        let cfg_snap = self.config.clone();
        let caps_snap = self.llama_caps.clone();
        let tx = self.router_tx.clone();
        let ctx = self.egui_ctx.clone();
        let repaint: Arc<dyn Fn() + Send + Sync> = Arc::new(move || ctx.request_repaint());
        self.rt.spawn(async move {
            *shared_cfg.write().await = cfg_snap;
            *shared_caps.write().await = caps_snap;
            crate::proxy::run_router_server(shared_cfg, rcfg, shared_caps, cancel, tx, repaint)
                .await;
        });
    }

    pub fn stop_router(&mut self) {
        if let Some(tok) = self.router_cancel.take() {
            tok.cancel();
        }
        self.router_running = false;
        self.router_active_model = None;
    }

    pub fn trigger_storage_scan(&mut self) {
        if self.scanning_storage {
            return;
        }
        self.scanning_storage = true;
        let dir = self.config.models_dir.clone();
        let tx = self.async_tx.clone();
        let ctx = self.egui_ctx.clone();
        self.rt.spawn(async move {
            let stats = tokio::task::spawn_blocking(move || store::compute_storage_stats(&dir))
                .await
                .unwrap_or_default();
            let _ = tx.send(AsyncUiEvent::StorageStats(stats));
            ctx.request_repaint();
        });
    }

    pub fn trigger_quick_test(
        &mut self,
        port: u16,
        host: String,
        alias: String,
        api_key: String,
        backend: crate::model::RuntimeBackend,
        magnitude_model_id: Option<String>,
    ) {
        if self.quick_test_running {
            return;
        }
        let prompt = self.quick_test_prompt.trim().to_string();
        if prompt.is_empty() {
            return;
        }
        let cancel = CancellationToken::new();
        self.quick_test_cancel = Some(cancel.clone());
        self.quick_test_running = true;
        self.quick_test_output = None;

        let tx = self.async_tx.clone();
        let ctx = self.egui_ctx.clone();
        self.rt.spawn(async move {
            let connect_host = local_connect_host(&host);
            let is_mag = backend == crate::model::RuntimeBackend::Magnitude;
            let url = if is_mag {
                format!("http://{connect_host}:{port}/inference/v1/chat/completions")
            } else {
                format!("http://{connect_host}:{port}/v1/chat/completions")
            };
            let req_model = if is_mag {
                magnitude_model_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| if alias.is_empty() { "model" } else { alias.as_str() })
            } else if alias.is_empty() {
                "model"
            } else {
                alias.as_str()
            };
            let client = reqwest::Client::builder()
                .timeout(Duration::from_secs(60))
                .build()
                .unwrap_or_default();
            let body = serde_json::json!({
                "model": req_model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 160,
                "temperature": 0.4,
            });
            let mut req = client.post(&url).json(&body);
            if !is_mag && !api_key.trim().is_empty() {
                req = req.bearer_auth(api_key.trim());
            }
            let started = Instant::now();
            let res: Result<QuickTestOutput, String> = tokio::select! {
                _ = cancel.cancelled() => Err("Cancelled".to_string()),
                resp_res = req.send() => {
                    match resp_res {
                        Err(e) => Err(format!("Request failed: {e}")),
                        Ok(resp) if !resp.status().is_success() => {
                            Err(format!("HTTP {}", resp.status()))
                        }
                        Ok(resp) => {
                            match resp.json::<serde_json::Value>().await {
                                Err(e) => Err(format!("Invalid JSON: {e}")),
                                Ok(v) => {
                                    let msg = &v["choices"][0]["message"];
                                    let reply = msg["content"]
                                        .as_str()
                                        .filter(|s| !s.trim().is_empty())
                                        .or_else(|| msg["reasoning_content"].as_str())
                                        .unwrap_or("")
                                        .trim()
                                        .to_string();
                                    let elapsed_s = started.elapsed().as_secs_f64().max(0.001);
                                    let timings = &v["timings"];
                                    let usage = &v["usage"];
                                    let tokens = timings["predicted_n"]
                                        .as_u64()
                                        .or_else(|| usage["completion_tokens"].as_u64())
                                        .unwrap_or(0) as u32;
                                    let pp_tps = timings["prompt_per_second"].as_f64().unwrap_or(0.0);
                                    let tg_tps = timings["predicted_per_second"]
                                        .as_f64()
                                        .unwrap_or_else(|| tokens as f64 / elapsed_s);
                                    let ttft_ms = timings["prompt_ms"]
                                        .as_f64()
                                        .unwrap_or(elapsed_s * 1000.0);
                                    Ok(QuickTestOutput {
                                        reply,
                                        ttft_ms,
                                        pp_tps,
                                        tg_tps,
                                        tokens,
                                    })
                                }
                            }
                        }
                    }
                }
            };
            let _ = tx.send(AsyncUiEvent::QuickTestResult(res));
            ctx.request_repaint();
        });
    }

    pub fn refresh_opencode_registered(&mut self) {
        self.opencode_registered =
            opencode::list_registered_models(&self.config.opencode_config_path);
    }

    pub fn refresh_installed_skills(&mut self) {
        self.skills_ui.installed_slugs = skills::list_installed_slugs(
            self.skills_ui.target,
            &self.config.opencode_config_path,
            self.skills_ui.project_dir.as_deref(),
        );
    }

    /// Auto-enable globally active skills (`config.active_skills`) whenever ANY model starts:
    /// - Always wires `--mcp-servers-config` (`--mcp-skills --live`) so toggling skills in the
    ///   Skills view updates Llama Chat `/prompt` immediately without restarting `llama-server`.
    /// - Writes `--webui-config-file` (`systemMessage`) + syncs OpenCode & Open WebUI conflict-free.
    pub fn sync_active_skills_on_launch(&mut self, port: u16) -> (Option<PathBuf>, Option<PathBuf>) {
        // Wire live MCP skills server only when enabled in Settings (and gated by binary capabilities in server.rs)
        let mcp_cfg = if self.config.enable_mcp_skills_injection {
            skills::write_llama_chat_mcp_config(port).ok()
        } else {
            None
        };

        let selected: Vec<SkillEntry> = self
            .skills_ui
            .skills
            .iter()
            .filter(|s| self.config.active_skills.iter().any(|slug| slug == &s.slug))
            .cloned()
            .collect();
        if selected.is_empty() {
            return (None, mcp_cfg);
        }

        // Generate per-port Llama Chat --webui-config-file with active skills in systemMessage
        let webui_cfg = skills::write_llama_chat_webui_config(port, &selected).ok();

        // Sync to OpenCode Global (writes SKILL.md, commands/<safe>.md, and opencode.json "commands")
        let oc_path = self.config.opencode_config_path.clone();
        let mut oc_ok = 0usize;
        for s in &selected {
            if skills::install_skill_to_target(s, InstallTarget::OpenCodeGlobal, &oc_path, None)
                .is_ok()
            {
                oc_ok += 1;
            }
        }
        self.refresh_installed_skills();

        // If Open WebUI URL + API Key configured, also push prompts via live API asynchronously
        let owui_url = self.config.openwebui_url.trim().to_string();
        let owui_key = self.config.openwebui_api_key.trim().to_string();
        if !owui_url.is_empty() && !owui_key.is_empty() {
            let tx = self.async_tx.clone();
            let ctx = self.egui_ctx.clone();
            self.rt.spawn(async move {
                let msg = match skills::sync_skills_to_openwebui(&owui_url, &owui_key, &selected)
                    .await
                {
                    Ok(n) => format!(
                        "Loaded {oc_ok} skill(s) into Llama Chat (/prompt) + OpenCode + {n} to Open WebUI"
                    ),
                    Err(e) => {
                        format!(
                            "Loaded {oc_ok} skill(s) into Llama Chat (/prompt) + OpenCode (Open WebUI: {e})"
                        )
                    }
                };
                let _ = tx.send(AsyncUiEvent::SkillSyncToast(msg));
                ctx.request_repaint();
            });
        } else if oc_ok > 0 {
            self.set_toast(format!(
                "Loaded {oc_ok} active skill(s) into Llama Chat (/prompt & systemMessage) + OpenCode"
            ));
        }

        (webui_cfg, mcp_cfg)
    }

    pub fn trigger_remote_skill_import(&mut self) {
        if self.skills_ui.importing_remote {
            return;
        }
        let input = self.skills_ui.import_url_input.trim().to_string();
        if input.is_empty() {
            return;
        }
        self.skills_ui.importing_remote = true;
        let token = self.effective_hf_token();
        let tx = self.async_tx.clone();
        let ctx = self.egui_ctx.clone();
        self.rt.spawn(async move {
            let res = skills::import_from_github_or_url(&input, token.as_deref()).await;
            let _ = tx.send(AsyncUiEvent::RemoteSkills(res));
            ctx.request_repaint();
        });
    }

    pub fn set_toast(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), Instant::now()));
    }

    pub fn effective_hf_token(&self) -> Option<String> {
        let t = self.config.hf_token.trim();
        if !t.is_empty() {
            return Some(t.to_string());
        }
        std::env::var("HF_TOKEN").ok().filter(|s| !s.trim().is_empty())
    }

    pub fn get_gguf_metadata(&mut self, path: &Path) -> &Result<GgufMetadata, String> {
        if !self.gguf_cache.contains_key(path) {
            let parsed = gguf::parse_gguf_metadata(path);
            self.gguf_cache.insert(path.to_path_buf(), parsed);
        }
        self.gguf_cache.get(path).unwrap()
    }

    pub fn select_llama_installation(&mut self, path: PathBuf) {
        self.config.llama_server_path = path.clone();
        self.resolved_llama_exe = hardware::resolve_executable(&path);
        self.resolved_llama_bench = hardware::find_sibling_llama_bench(
            &path,
            self.config.llama_bench_path.as_deref(),
        );
        self.path_exists_cache.clear();
        store::ensure_active_installation_listed(&mut self.config);
        self.save_config_quiet();
        self.send_cmd(AppCommand::RefreshDevices { llama_exe: path });
    }

    pub fn trigger_release_check(&mut self) {
        self.trigger_release_check_with(false);
    }

    pub fn trigger_release_check_with(&mut self, force_refresh: bool) {
        if self.checking_release {
            return;
        }
        self.checking_release = true;
        let gh_token = self.effective_github_token();
        let tx = self.async_tx.clone();
        let ctx = self.egui_ctx.clone();
        self.rt.spawn(async move {
            let res =
                updater::fetch_latest_llama_release(gh_token.as_deref(), force_refresh).await;
            let _ = tx.send(AsyncUiEvent::LlamaRelease(res));
            ctx.request_repaint();
        });
    }

    pub fn trigger_llama_download(&mut self, asset_idx: usize) {
        if self.active_download.is_some() {
            return;
        }
        let Some(Ok(rel)) = &self.latest_release else {
            return;
        };
        let Some(asset) = rel.assets.get(asset_idx).cloned() else {
            return;
        };
        let companion = updater::find_companion_cudart(&asset, &rel.all_assets);
        let tag = rel.tag_name.clone();
        let cancel = CancellationToken::new();
        self.active_download = Some(ActiveDownload {
            label: asset.name.clone(),
            status: format!("Starting download of {}...", asset.name),
            downloaded: 0,
            total: asset.size_bytes,
            cancel: cancel.clone(),
        });

        let dest_root = store::binaries_dir();
        let tx = self.dl_tx.clone();
        let ctx = self.egui_ctx.clone();
        self.rt.spawn(async move {
            updater::download_and_install_llama_asset(
                asset,
                companion,
                tag,
                dest_root,
                cancel,
                tx,
                move || ctx.request_repaint(),
            )
            .await;
        });
    }

    pub fn trigger_skill_check(&mut self, preferred_port: Option<u16>) {
        self.skills_ui.check_drawer_open = true;
        if self.skills_ui.check_running {
            return;
        }
        self.skills_ui.check_running = true;

        // Pick preferred running port, or selected console port, or first running instance
        let running_server = preferred_port
            .and_then(|p| self.instances.get(&p))
            .or_else(|| {
                self.selected_console_port
                    .and_then(|p| self.instances.get(&p))
            })
            .or_else(|| self.instances.values().next())
            .map(|inst| {
                let host = local_connect_host(&inst.snapshot.record.host).to_string();
                (host, inst.snapshot.record.port)
            });
        self.skills_ui.check_port = running_server.as_ref().map(|(_, p)| *p);

        let running_backend = self
            .selected_console_port
            .and_then(|p| self.instances.get(&p))
            .or_else(|| self.instances.values().next())
            .map(|inst| inst.snapshot.record.backend)
            .unwrap_or(crate::model::RuntimeBackend::LlamaServer);
        let active_slugs = self.config.active_skills.clone();
        let all_skills = self.skills_ui.skills.clone();
        let target = self.skills_ui.target;
        let oc_path = self.config.opencode_config_path.clone();
        let proj_dir = self.skills_ui.project_dir.clone();
        let tx = self.async_tx.clone();
        let ctx = self.egui_ctx.clone();

        self.rt.spawn(async move {
            let report = skills::verify_skills_loaded_for_backend(
                &active_slugs,
                &all_skills,
                running_server,
                running_backend,
                target,
                &oc_path,
                proj_dir.as_deref(),
            )
            .await;
            let _ = tx.send(AsyncUiEvent::SkillCheck(report));
            ctx.request_repaint();
        });
    }

    pub fn resync_missing_skills(&mut self) {
        let missing: Vec<String> = self
            .skills_ui
            .check_report
            .as_ref()
            .map(|r| r.missing_target_slugs.clone())
            .unwrap_or_default();
        if missing.is_empty() {
            self.set_toast("All active skills are already synced to target");
            return;
        }
        let target = self.skills_ui.target;
        let oc_path = self.config.opencode_config_path.clone();
        let proj_dir = self.skills_ui.project_dir.clone();
        let mut ok_count = 0usize;
        for slug in &missing {
            if let Some(sk) = self.skills_ui.skills.iter().find(|s| &s.slug == slug) {
                if skills::install_skill_to_target(sk, target, &oc_path, proj_dir.as_deref())
                    .is_ok()
                {
                    ok_count += 1;
                }
            }
        }
        self.refresh_installed_skills();
        self.set_toast(format!("Synced {ok_count}/{} missing skill(s) to {}", missing.len(), target.label()));
        let port = self.skills_ui.check_port;
        self.trigger_skill_check(port);
    }

    pub fn trigger_online_skills_fetch(&mut self) {
        if self.skills_ui.online_fetching {
            return;
        }
        self.skills_ui.online_fetching = true;
        let source = self.skills_ui.online_source;
        let query = self.skills_ui.online_search.clone();
        let gh_token = self.effective_github_token();
        let tx = self.async_tx.clone();
        let ctx = self.egui_ctx.clone();
        self.rt.spawn(async move {
            let res = skills::fetch_online_skills(source, &query, gh_token.as_deref()).await;
            let _ = tx.send(AsyncUiEvent::OnlineSkills(res));
            ctx.request_repaint();
        });
    }

    pub fn trigger_online_skill_install(&mut self, item: OnlineSkillItem) {
        if self.skills_ui.importing_remote {
            return;
        }
        self.skills_ui.importing_remote = true;
        let tx = self.async_tx.clone();
        let ctx = self.egui_ctx.clone();
        self.rt.spawn(async move {
            let res = skills::install_online_skill(&item).await;
            let _ = tx.send(AsyncUiEvent::RemoteSkills(res));
            ctx.request_repaint();
        });
    }

    pub fn trigger_hf_catalog_search(&mut self) {
        if self.hf_ui.searching {
            return;
        }
        self.hf_ui.searching = true;
        let query = self.hf_ui.search_query.clone();
        let sort = self.hf_ui.sort_mode;
        let category = self.hf_ui.category;
        let token = self.effective_hf_token();
        let tx = self.async_tx.clone();
        let ctx = self.egui_ctx.clone();
        self.rt.spawn(async move {
            let res = hf::search_hf_gguf_models(&query, sort, category, 30, token.as_deref()).await;
            let _ = tx.send(AsyncUiEvent::HfCatalog(res));
            ctx.request_repaint();
        });
    }

    pub fn effective_gpus(&self) -> Vec<GpuInfo> {
        if !self.gpus.is_empty() {
            return self.gpus.clone();
        }
        if let Ok(ref devs) = self.devices {
            let parsed = hardware::parse_vram_from_list_devices(devs);
            if !parsed.is_empty() {
                return parsed;
            }
        }
        Vec::new()
    }

    pub fn host_spec(&self) -> hf::HostSpec {
        let gpus = self.effective_gpus();
        let vram_mib: u32 = gpus.iter().map(|g| g.total_mib).sum();
        let ram_mib: u64 = self.ram.as_ref().map(|r| r.total_mib).unwrap_or(0);
        hf::HostSpec { vram_mib, ram_mib }
    }

    pub fn open_hf_repo_files(&mut self, repo_id: String, summary: Option<HfModelSummary>) {
        let repo = repo_id
            .trim()
            .trim_start_matches("https://huggingface.co/")
            .trim_end_matches('/')
            .to_string();
        if repo.is_empty() {
            return;
        }
        self.hf_ui.selected_repo = repo.clone();
        self.hf_ui.selected_model = summary;
        self.hf_ui.selected_quant_idx = 0;
        self.hf_ui.files_modal_open = true;
        self.hf_ui.fetching_files = true;
        self.hf_ui.repo_files = None;
        self.hf_ui.fetching_readme = true;
        self.hf_ui.repo_readme = None;
        let token = self.effective_hf_token();
        let tx = self.async_tx.clone();
        let ctx = self.egui_ctx.clone();
        let repo_files_clone = repo.clone();
        let token_files = token.clone();
        self.rt.spawn(async move {
            let res = hf::fetch_hf_gguf_files(&repo_files_clone, token_files.as_deref()).await;
            let _ = tx.send(AsyncUiEvent::HfFiles(res));
            ctx.request_repaint();
        });
        let tx_rm = self.async_tx.clone();
        let ctx_rm = self.egui_ctx.clone();
        self.rt.spawn(async move {
            let res = hf::fetch_hf_readme(&repo, token.as_deref()).await;
            let _ = tx_rm.send(AsyncUiEvent::HfReadme(res));
            ctx_rm.request_repaint();
        });
    }

    pub fn persist_hf_downloads(&self) {
        let recs: Vec<DownloadJobRecord> = self.hf_ui.jobs.iter().map(|j| j.record.clone()).collect();
        let _ = store::save_downloads(&recs);
    }

    pub fn has_active_hf_download(&self) -> bool {
        self.hf_ui
            .jobs
            .iter()
            .any(|j| matches!(j.record.status, DownloadJobStatus::Downloading))
    }

    pub fn start_hf_download_job(
        &mut self,
        repo_id: String,
        item: HfGgufItem,
        mmproj: Option<HfGgufItem>,
    ) {
        let mut files = item.files.clone();
        let mut display_name = item.display_name.clone();
        if let Some(mm) = mmproj {
            for f in mm.files {
                if !files.iter().any(|x| x.path == f.path) {
                    files.push(f);
                }
            }
            display_name.push_str(" + mmproj");
        }

        // Reuse existing paused/failed job if matching repo & display_name
        if let Some(existing_id) = self
            .hf_ui
            .jobs
            .iter()
            .find(|j| {
                j.record.repo_id == repo_id
                    && j.record.display_name == display_name
                    && matches!(
                        j.record.status,
                        DownloadJobStatus::Paused | DownloadJobStatus::Failed(_)
                    )
            })
            .map(|j| j.record.id.clone())
        {
            self.resume_hf_download_job(&existing_id);
            return;
        }

        let conns = self.config.hf_parallel_connections.clamp(1, 8);
        let Ok(mut record) = DownloadJobRecord::new(
            repo_id,
            display_name,
            files,
            &self.config.models_dir,
            conns,
        ) else {
            self.set_toast("Invalid repository path for download");
            return;
        };
        record.status = DownloadJobStatus::Downloading;
        let job_id = record.id.clone();

        let cancel = CancellationToken::new();
        self.hf_ui.jobs.insert(
            0,
            HfJobUiState {
                record: record.clone(),
                current_file_label: String::new(),
                speed_bps: 0.0,
                chunk_ratios: Vec::new(),
                cancel: Some(cancel.clone()),
            },
        );
        self.persist_hf_downloads();
        self.spawn_hf_download_task(record, cancel);
        self.set_toast(format!("Started parallel download ({conns}x) [{job_id:.8}]"));
    }

    pub fn pause_hf_download_job(&mut self, job_id: &str) {
        if let Some(job) = self.hf_ui.jobs.iter_mut().find(|j| j.record.id == job_id) {
            if let Some(tok) = job.cancel.take() {
                tok.cancel();
            }
            job.record.status = DownloadJobStatus::Paused;
            job.speed_bps = 0.0;
        }
        self.persist_hf_downloads();
    }

    pub fn resume_hf_download_job(&mut self, job_id: &str) {
        let conns = self.config.hf_parallel_connections.clamp(1, 8);
        let mut to_spawn: Option<(DownloadJobRecord, CancellationToken)> = None;
        if let Some(job) = self.hf_ui.jobs.iter_mut().find(|j| j.record.id == job_id) {
            if matches!(job.record.status, DownloadJobStatus::Downloading) {
                return;
            }
            let cancel = CancellationToken::new();
            job.record.connections = conns;
            job.record.status = DownloadJobStatus::Downloading;
            job.cancel = Some(cancel.clone());
            to_spawn = Some((job.record.clone(), cancel));
        }
        if let Some((rec, cancel)) = to_spawn {
            self.persist_hf_downloads();
            self.spawn_hf_download_task(rec, cancel);
        }
    }

    pub fn cancel_and_remove_hf_download_job(&mut self, job_id: &str) {
        if let Some(pos) = self.hf_ui.jobs.iter().position(|j| j.record.id == job_id) {
            let job = self.hf_ui.jobs.remove(pos);
            if let Some(tok) = job.cancel {
                tok.cancel();
            }
            if !matches!(job.record.status, DownloadJobStatus::Completed) {
                hf::cleanup_job_partial_files(&job.record.dest_dir, &job.record.files);
            }
        }
        self.persist_hf_downloads();
    }

    pub fn clear_completed_hf_downloads(&mut self) {
        self.hf_ui
            .jobs
            .retain(|j| !matches!(j.record.status, DownloadJobStatus::Completed));
        self.persist_hf_downloads();
    }

    fn spawn_hf_download_task(&self, record: DownloadJobRecord, cancel: CancellationToken) {
        let token = self.effective_hf_token();
        let tx = self.hf_dl_tx.clone();
        let ctx = self.egui_ctx.clone();
        let repaint: Arc<dyn Fn() + Send + Sync> = Arc::new(move || ctx.request_repaint());
        self.rt.spawn(async move {
            hf::run_download_job(record, token, cancel, tx, repaint).await;
        });
    }

    pub fn start_benchmark(&mut self, model_path: PathBuf, base_params: ServerParams) {
        self.start_benchmark_after_stop(model_path, base_params, None);
    }

    pub fn start_benchmark_after_stop(
        &mut self,
        model_path: PathBuf,
        base_params: ServerParams,
        wait_stopped: Option<oneshot::Receiver<()>>,
    ) {
        if self.bench.running {
            return;
        }
        let cancel = CancellationToken::new();
        self.bench.running = true;
        self.bench.results.clear();
        self.bench.logs.clear();
        self.bench.show_logs = true;
        self.bench.winner_idx = None;
        self.bench.current_idx = 0;
        self.bench.total = 0;
        self.bench.current_label = if wait_stopped.is_some() {
            self.bench.logs.push_back(
                "[bench] Stopping running servers & waiting for VRAM release...".into(),
            );
            "Stopping servers & freeing VRAM...".into()
        } else {
            "Starting...".into()
        };
        self.bench.cancel = Some(cancel.clone());

        let llama_exe = self.config.llama_server_path.clone();
        let llama_bench_override = self.config.llama_bench_path.clone();
        let meta = self.get_gguf_metadata(&model_path).as_ref().ok().cloned();
        let grid = self.bench.grid.clone();
        let tx = self.bench_tx.clone();
        let ctx = self.egui_ctx.clone();

        self.rt.spawn(async move {
            if let Some(rx) = wait_stopped {
                let _ = tokio::time::timeout(Duration::from_secs(10), rx).await;
                tokio::time::sleep(Duration::from_millis(1200)).await;
            }
            run_benchmark_sweep(
                llama_exe,
                llama_bench_override,
                model_path,
                base_params,
                meta,
                grid,
                cancel,
                tx,
                move || ctx.request_repaint(),
            )
            .await;
        });
    }

    fn handle_dropped_files(&mut self, paths: Vec<PathBuf>) {
        let mut added_models = 0usize;
        let mut attached_mmproj = false;
        for path in paths {
            let is_gguf = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
            if !is_gguf || !path.is_file() {
                continue;
            }
            if store::is_mmproj_file(&path) {
                if let Some(idx) = self.selected_model_index() {
                    if let Some(p) = self.config.models[idx].active_profile_mut() {
                        p.params.mmproj_path = Some(path);
                        attached_mmproj = true;
                    }
                }
                continue;
            }
            if self.config.models.iter().any(|m| m.gguf_path == path) {
                if let Some(m) = self.config.models.iter().find(|m| m.gguf_path == path) {
                    self.config.selected_model_id = Some(m.id.clone());
                }
                continue;
            }
            let size = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            let stem = path
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "Model".to_string());
            let name = store::parse_split_gguf_stem(&stem)
                .map(|(base, _, _)| base)
                .unwrap_or(stem);
            let mut entry = ModelEntry::new(name, path.clone(), size);
            // Auto-pair sibling mmproj if present in same folder
            if let Some(parent) = path.parent() {
                if let Ok(rd) = fs::read_dir(parent) {
                    let mms: Vec<PathBuf> = rd
                        .flatten()
                        .map(|e| e.path())
                        .filter(|p| {
                            p.extension()
                                .and_then(|e| e.to_str())
                                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                                && store::is_mmproj_file(p)
                        })
                        .collect();
                    if let Some(mm) = store::find_sibling_mmproj(&path, &mms) {
                        if let Some(p) = entry.active_profile_mut() {
                            p.params.mmproj_path = Some(mm);
                        }
                    }
                }
            }
            let id = entry.id.clone();
            self.config.models.push(entry);
            self.config.selected_model_id = Some(id);
            added_models += 1;
        }

        if added_models > 0 || attached_mmproj {
            self.save_config_quiet();
            if added_models > 0 {
                self.set_toast(format!("Imported {added_models} dropped GGUF model(s)"));
            } else {
                self.set_toast("Attached dropped mmproj to active profile");
            }
        }
    }

    fn drain_events(&mut self) {
        while let Ok(ev) = self.srv_rx.try_recv() {
            match ev {
                ServerEvent::Snapshot(snap) => {
                    let port = snap.record.port;
                    if let Some(inst) = self.instances.get_mut(&port) {
                        inst.snapshot = snap;
                    } else {
                        self.instances.insert(
                            port,
                            UiInstance {
                                snapshot: snap,
                                slots: None,
                                logs: VecDeque::with_capacity(256),
                            },
                        );
                        if self.selected_console_port.is_none() {
                            self.selected_console_port = Some(port);
                        }
                    }
                }
                ServerEvent::Slots { port, telemetry } => {
                    if let Some(inst) = self.instances.get_mut(&port) {
                        inst.slots = Some(telemetry);
                    }
                }
                ServerEvent::LogLines { port, lines } => {
                    if let Some(inst) = self.instances.get_mut(&port) {
                        push_bounded_logs(&mut inst.logs, lines);
                    }
                }
                ServerEvent::Removed { port, reason } => {
                    self.instances.remove(&port);
                    self.set_toast(format!("Instance :{port} — {reason}"));
                }
                ServerEvent::Error(e) => {
                    self.set_toast(format!("Server error: {e}"));
                }
            }
        }

        while let Ok(ev) = self.bench_rx.try_recv() {
            match ev {
                BenchEvent::Started { total } => {
                    self.bench.total = total;
                    self.bench.running = true;
                }
                BenchEvent::Progress {
                    index,
                    total,
                    current_label,
                } => {
                    self.bench.current_idx = index;
                    self.bench.total = total;
                    self.bench.current_label = current_label;
                }
                BenchEvent::LogLine(line) => {
                    if self.bench.logs.len() >= MAX_BENCH_LOG_LINES {
                        self.bench.logs.pop_front();
                    }
                    self.bench.logs.push_back(line);
                }
                BenchEvent::RowFinished(row) => {
                    self.bench.results.push(row);
                    self.bench.winner_idx = score_and_pick_winner(&mut self.bench.results);
                }
                BenchEvent::Finished { cancelled } => {
                    self.bench.running = false;
                    self.bench.cancel = None;
                    self.bench.winner_idx = score_and_pick_winner(&mut self.bench.results);
                    self.set_toast(if cancelled {
                        "Benchmark cancelled"
                    } else {
                        "Benchmark complete!"
                    });
                }
            }
        }

        while let Ok(ev) = self.hw_rx.try_recv() {
            match ev {
                HardwareEvent::Gpus(g) => self.gpus = g,
                HardwareEvent::Ram(r) => self.ram = r,
                HardwareEvent::Telemetry {
                    gpus,
                    ram,
                    disk,
                    process_rss_mib,
                    mag_placement,
                } => {
                    if let Some(p) = mag_placement {
                        self.live_mag_placement = Some(p);
                    }
                    let agg_gpu = hardware::aggregate_gpu_vram(&gpus);
                    let sample = TelemetrySample {
                        vram_used_mib: agg_gpu.as_ref().map(|g| g.used_mib).unwrap_or(0),
                        vram_total_mib: agg_gpu.as_ref().map(|g| g.total_mib).unwrap_or(0),
                        ram_used_mib: ram.as_ref().map(|r| r.used_mib).unwrap_or(0),
                        ram_total_mib: ram.as_ref().map(|r| r.total_mib).unwrap_or(0),
                        disk_read_mbs: disk.read_mb_s as f64,
                        disk_write_mbs: disk.write_mb_s as f64,
                        process_rss_mib,
                    };
                    self.gpus = gpus;
                    self.ram = ram;
                    if self.telemetry_history.len() >= 60 {
                        self.telemetry_history.pop_front();
                    }
                    self.telemetry_history.push_back(sample);
                }
                HardwareEvent::Devices(d) => self.devices = d,
                HardwareEvent::LocalBuild(b) => self.local_llama_build = b,
                HardwareEvent::Capabilities(c) => {
                    self.llama_caps = c.clone();
                    let shared = self.router_shared_caps.clone();
                    self.rt.spawn(async move {
                        *shared.write().await = c;
                    });
                }
                HardwareEvent::MagnitudeCaps(mc) => {
                    self.mag_caps = mc;
                    self.resolved_mag_exe = crate::magnitude::detect_magnitude_binary(
                        self.config.magnitude_path.as_deref(),
                    );
                    if self.prerun_report.is_some() {
                        self.refresh_readiness_report();
                    }
                }
            }
        }

        while let Ok(ev) = self.router_rx.try_recv() {
            match ev {
                crate::proxy::RouterEvent::Started { addr } => {
                    self.router_running = true;
                    self.router_addr = addr.clone();
                    self.set_toast(format!("Auto-Model Router listening on http://{addr}/v1"));
                }
                crate::proxy::RouterEvent::Stopped => {
                    self.router_running = false;
                    self.router_active_model = None;
                }
                crate::proxy::RouterEvent::Swapping { alias } => {
                    self.router_active_model = Some(format!("Loading {alias}..."));
                }
                crate::proxy::RouterEvent::ActiveModel {
                    alias,
                    port,
                    backend,
                } => {
                    self.router_active_model =
                        Some(format!("{alias} [{}] (:{port})", backend.label()));
                    // Keep Output Console & Resource Monitor tracking the active engine after swaps
                    self.selected_console_port = Some(port);
                }
                crate::proxy::RouterEvent::IdleUnloaded { alias } => {
                    self.router_active_model = None;
                    self.set_toast(format!("Router unloaded idle model: {alias}"));
                }
                crate::proxy::RouterEvent::Error(e) => {
                    self.router_running = false;
                    self.set_toast(e);
                }
            }
        }

        while let Ok(ev) = self.async_rx.try_recv() {
            match ev {
                AsyncUiEvent::LlamaRelease(res) => {
                    self.checking_release = false;
                    self.selected_asset_idx = 0;
                    self.latest_release = Some(res);
                }
                AsyncUiEvent::HfCatalog(res) => {
                    self.hf_ui.searching = false;
                    self.hf_ui.catalog = Some(res);
                }
                AsyncUiEvent::HfFiles(res) => {
                    self.hf_ui.fetching_files = false;
                    if let Ok(ref items) = res {
                        let host = self.host_spec();
                        self.hf_ui.selected_quant_idx =
                            hf::pick_recommended_quant(items, host).unwrap_or(0);
                    }
                    self.hf_ui.repo_files = Some(res);
                }
                AsyncUiEvent::HfReadme(res) => {
                    self.hf_ui.fetching_readme = false;
                    self.hf_ui.repo_readme = Some(res);
                }
                AsyncUiEvent::OnlineSkills(res) => {
                    self.skills_ui.online_fetching = false;
                    self.skills_ui.online_items = Some(res);
                }
                AsyncUiEvent::RemoteSkills(res) => {
                    self.skills_ui.importing_remote = false;
                    match res {
                        Ok(list) => {
                            let mut added = 0usize;
                            let mut updated = 0usize;
                            for incoming in list {
                                if let Some(existing) = self
                                    .skills_ui
                                    .skills
                                    .iter_mut()
                                    .find(|s| s.slug == incoming.slug)
                                {
                                    existing.name = incoming.name;
                                    existing.description = incoming.description;
                                    existing.body = incoming.body;
                                    existing.source = incoming.source;
                                    self.skills_ui.selected_id = Some(existing.id.clone());
                                    updated += 1;
                                } else {
                                    self.skills_ui.selected_id = Some(incoming.id.clone());
                                    self.skills_ui.skills.push(incoming);
                                    added += 1;
                                }
                            }
                            let _ = skills::save_skills(&self.skills_ui.skills);
                            self.skills_ui.import_url_modal = false;
                            self.set_toast(format!(
                                "Imported {added} new, updated {updated} skill(s)"
                            ));
                        }
                        Err(e) => self.set_toast(format!("Remote skill import failed: {e}")),
                    }
                }
                AsyncUiEvent::SkillCheck(report) => {
                    self.skills_ui.check_running = false;
                    self.skills_ui.check_report = Some(report);
                }
                AsyncUiEvent::SkillSyncToast(msg) => {
                    self.set_toast(msg);
                }
                AsyncUiEvent::StorageStats(stats) => {
                    self.scanning_storage = false;
                    self.storage_stats = Some(stats);
                }
                AsyncUiEvent::QuickTestResult(result) => {
                    self.quick_test_running = false;
                    self.quick_test_cancel = None;
                    self.quick_test_output = Some(result);
                }
            }
        }

        while let Ok(ev) = self.dl_rx.try_recv() {
            match ev {
                DownloadEvent::Progress {
                    label,
                    downloaded,
                    total,
                } => {
                    if let Some(dl) = &mut self.active_download {
                        dl.label = label;
                        dl.downloaded = downloaded;
                        dl.total = total;
                    }
                }
                DownloadEvent::Status(s) => {
                    if let Some(dl) = &mut self.active_download {
                        dl.status = s;
                    }
                }
                DownloadEvent::LlamaInstalled(inst) => {
                    self.active_download = None;
                    let exe = inst.path.clone();
                    let lbl = inst.label.clone();
                    self.config
                        .llama_installations
                        .retain(|i| i.path != inst.path);
                    self.config.llama_installations.push(inst);
                    self.select_llama_installation(exe);
                    self.set_toast(format!("Installed & switched to llama-server {lbl}"));
                }
                DownloadEvent::MagnitudeInstalled(path) => {
                    self.active_download = None;
                    self.config.magnitude_path = Some(path.clone());
                    self.save_config_quiet();
                    self.send_cmd(AppCommand::RefreshMagnitude {
                        mag_override: Some(path),
                    });
                    self.refresh_readiness_report();
                    self.set_toast("Installed Magnitude CLI & engine");
                }
                DownloadEvent::Error(e) => {
                    self.active_download = None;
                    self.set_toast(format!("Download error: {e}"));
                }
                DownloadEvent::Cancelled => {
                    self.active_download = None;
                    self.set_toast("Download cancelled");
                }
            }
        }

        let mut hf_jobs_dirty = false;
        while let Ok(ev) = self.hf_dl_rx.try_recv() {
            match ev {
                HfDownloadEvent::Progress {
                    job_id,
                    file_label,
                    downloaded,
                    total,
                    speed_bps,
                    chunk_ratios,
                } => {
                    if let Some(job) = self.hf_ui.jobs.iter_mut().find(|j| j.record.id == job_id) {
                        job.current_file_label = file_label;
                        job.record.downloaded_bytes = downloaded;
                        if total > 0 {
                            job.record.total_bytes = total;
                        }
                        job.speed_bps = speed_bps;
                        job.chunk_ratios = chunk_ratios;
                    }
                }
                HfDownloadEvent::Paused {
                    job_id,
                    downloaded,
                    total,
                } => {
                    if let Some(job) = self.hf_ui.jobs.iter_mut().find(|j| j.record.id == job_id) {
                        job.record.status = DownloadJobStatus::Paused;
                        job.record.downloaded_bytes = downloaded;
                        if total > 0 {
                            job.record.total_bytes = total;
                        }
                        job.speed_bps = 0.0;
                        job.cancel = None;
                    }
                    hf_jobs_dirty = true;
                }
                HfDownloadEvent::Completed {
                    job_id,
                    dest_dir,
                    files_count,
                } => {
                    if let Some(job) = self.hf_ui.jobs.iter_mut().find(|j| j.record.id == job_id) {
                        job.record.status = DownloadJobStatus::Completed;
                        job.record.downloaded_bytes = job.record.total_bytes;
                        job.speed_bps = 0.0;
                        job.cancel = None;
                    }
                    hf_jobs_dirty = true;
                    let added = store::scan_models_into(&mut self.config, &dest_dir);
                    self.save_config_quiet();
                    self.set_toast(format!(
                        "Download complete ({files_count} file(s)); added {added} model(s)"
                    ));
                }
                HfDownloadEvent::Failed {
                    job_id,
                    error,
                    downloaded,
                    total,
                } => {
                    if let Some(job) = self.hf_ui.jobs.iter_mut().find(|j| j.record.id == job_id) {
                        job.record.status = DownloadJobStatus::Failed(error.clone());
                        job.record.downloaded_bytes = downloaded;
                        if total > 0 {
                            job.record.total_bytes = total;
                        }
                        job.speed_bps = 0.0;
                        job.cancel = None;
                    }
                    hf_jobs_dirty = true;
                    self.set_toast(format!("HF download failed: {error}"));
                }
            }
        }
        if hf_jobs_dirty {
            self.persist_hf_downloads();
        }
    }

    /// Render the content of a specific Visual Studio 2026 Tool Window.
    fn draw_tool_window_body(&mut self, id: ToolWindowId, ui: &mut egui::Ui) {
        match id {
            ToolWindowId::ModelsExplorer => sidebar::draw_sidebar(self, ui),
            ToolWindowId::OutputConsole => console::draw_console(self, ui),
            ToolWindowId::ResourceMonitor => self.draw_resource_monitor(ui),
        }
    }

    fn sync_monitor_poller(&mut self) {
        let panel_visible = self
            .dock
            .get(ToolWindowId::ResourceMonitor)
            .is_some_and(|w| match w.mode {
                dock::PanelMode::Pinned | dock::PanelMode::Floating => true,
                dock::PanelMode::AutoHide => {
                    self.dock.active_flyout == Some(ToolWindowId::ResourceMonitor)
                }
                dock::PanelMode::Closed => false,
            });
        let should_run = self.monitor_enabled && panel_visible;
        let prev = self
            .monitor_active_flag
            .swap(should_run, std::sync::atomic::Ordering::AcqRel);
        if should_run && !prev {
            self.monitor_notify.notify_one();
        }
        // Track the selected running instance PID (or first running instance) for RSS breakdown
        let active_inst = self
            .selected_console_port
            .and_then(|p| self.instances.get(&p))
            .or_else(|| self.instances.values().next());
        let pid = active_inst.map(|inst| inst.snapshot.record.pid).unwrap_or(0);
        self.monitor_pid_atomic
            .store(pid, std::sync::atomic::Ordering::Release);

        // Sync Magnitude live-placement target (and clear stale placement on non-Magnitude / stopped)
        let mag_target = active_inst.and_then(|inst| {
            if inst.snapshot.record.backend != crate::model::RuntimeBackend::Magnitude {
                return None;
            }
            let exe = self.resolved_mag_exe.clone()?;
            let total_mib = self
                .config
                .models
                .iter()
                .find(|m| m.name == inst.snapshot.record.model_name)
                .map(|m| m.size_bytes / (1024 * 1024))
                .unwrap_or(0);
            Some((exe, inst.snapshot.record.magnitude_model_id.clone(), total_mib))
        });
        if mag_target.is_none() {
            self.live_mag_placement = None;
        }
        if let Ok(mut guard) = self.monitor_mag_target.lock() {
            *guard = mag_target;
        }
    }

    fn draw_resource_monitor(&mut self, ui: &mut egui::Ui) {
        // Controls header: On/Off toggle + refresh interval
        ui.horizontal_wrapped(|ui| {
            let toggle_txt = if self.monitor_enabled {
                egui::RichText::new("● Monitoring ON")
                    .color(theme::ACCENT_GREEN)
                    .strong()
            } else {
                egui::RichText::new("○ Monitoring OFF").color(theme::TEXT_SECONDARY)
            };
            if ui
                .selectable_label(self.monitor_enabled, toggle_txt)
                .on_hover_text(
                    "When OFF (or when this panel is closed/hidden), ALL background hardware polling sleeps at 0% CPU.",
                )
                .clicked()
            {
                self.monitor_enabled = !self.monitor_enabled;
                self.sync_monitor_poller();
            }

            ui.separator();
            ui.weak("Interval:");
            for (ms, lbl) in [
                (1000u64, "1s"),
                (2000, "2s"),
                (3000, "3s"),
                (5000, "5s"),
                (10_000, "10s"),
            ] {
                let sel = self.config.monitor_interval_ms == ms;
                if ui.selectable_label(sel, lbl).clicked() && !sel {
                    self.config.monitor_interval_ms = ms;
                    self.monitor_interval_atomic
                        .store(ms, std::sync::atomic::Ordering::Release);
                    self.monitor_notify.notify_one();
                    self.save_config_quiet();
                }
            }
        });

        ui.separator();

        // Active instance selection for Model Hybrid Offload Breakdown
        let active_inst = self
            .selected_console_port
            .and_then(|p| self.instances.get(&p))
            .or_else(|| self.instances.values().next());
        let latest = self.telemetry_history.back().cloned();

        // SSD activity banner: cyan for Magnitude SSD expert streaming, red for llama-server SSD spill
        if let Some(inst) = active_inst {
            if latest.as_ref().is_some_and(|s| s.disk_read_mbs > 50.0) {
                let r_mbs = latest.as_ref().map(|s| s.disk_read_mbs).unwrap_or(0.0);
                let is_mag = inst.snapshot.record.backend == crate::model::RuntimeBackend::Magnitude;
                if is_mag {
                    theme::glass_card().show(ui, |ui| {
                        ui.colored_label(
                            theme::ACCENT_CYAN,
                            egui::RichText::new(format!(
                                "SSD Expert Streaming ({r_mbs:.0} MB/s) — Magnitude is streaming inactive MoE experts from NVMe."
                            ))
                            .strong(),
                        );
                    });
                } else {
                    theme::glass_banner_warn().show(ui, |ui| {
                        ui.colored_label(
                            theme::ACCENT_RED,
                            egui::RichText::new(format!(
                                "SSD Spill! Disk read {r_mbs:.0} MB/s while server is active — model exceeds VRAM + RAM."
                            ))
                            .strong(),
                        );
                    });
                }
                ui.add_space(4.0);
            }
        }

        // Stacked 3-segment Model Hybrid Offload Bar (VRAM | RAM | SSD)
        theme::glass_card().show(ui, |ui| {
            ui.strong("Model Hybrid Offload Placement");
            if let Some(inst) = active_inst {
                let model_size_mib = self
                    .config
                    .models
                    .iter()
                    .find(|m| m.name == inst.snapshot.record.model_name)
                    .map(|m| m.size_bytes / (1024 * 1024))
                    .unwrap_or(0);
                let proc_rss = latest.as_ref().and_then(|s| s.process_rss_mib);
                let is_mag_inst =
                    inst.snapshot.record.backend == crate::model::RuntimeBackend::Magnitude;
                let breakdown = if is_mag_inst {
                    self.live_mag_placement.clone().unwrap_or_else(|| {
                        hardware::parse_model_memory_breakdown(
                            inst.logs.iter().rev().take(200),
                            model_size_mib,
                            proc_rss,
                        )
                    })
                } else {
                    hardware::parse_model_memory_breakdown(
                        inst.logs.iter().rev().take(200),
                        model_size_mib,
                        proc_rss,
                    )
                };

                let live_tag = if is_mag_inst && breakdown.is_live {
                    " [Magnitude live]"
                } else if is_mag_inst {
                    " [Magnitude est.]"
                } else {
                    ""
                };
                ui.weak(format!(
                    "{} (:{}){live_tag}",
                    inst.snapshot.record.model_name, inst.snapshot.record.port
                ));
                let total = breakdown.total_model_mib.max(1) as f32;
                let vram_frac = (breakdown.vram_mib as f32 / total).clamp(0.0, 1.0);
                let ram_frac = (breakdown.ram_mib as f32 / total).clamp(0.0, 1.0);
                let ssd_frac = (breakdown.ssd_mib as f32 / total).clamp(0.0, 1.0);

                let (bar_rect, _) =
                    ui.allocate_exact_size(egui::vec2(ui.available_width().max(80.0), 18.0), egui::Sense::hover());
                let painter = ui.painter_at(bar_rect);
                painter.rect_filled(bar_rect, 4.0, egui::Color32::from_rgb(28, 30, 36));

                let mut x = bar_rect.min.x;
                let w_total = bar_rect.width();
                for (frac, col) in [
                    (vram_frac, theme::ACCENT_GREEN),
                    (ram_frac, theme::ACCENT_CYAN),
                    (ssd_frac, theme::ACCENT_RED),
                ] {
                    let seg_w = w_total * frac;
                    if seg_w > 1.0 {
                        let r = egui::Rect::from_min_max(
                            egui::pos2(x, bar_rect.min.y),
                            egui::pos2((x + seg_w).min(bar_rect.max.x), bar_rect.max.y),
                        );
                        painter.rect_filled(r, 2.0, col);
                        x += seg_w;
                    }
                }

                ui.horizontal_wrapped(|ui| {
                    ui.colored_label(
                        theme::ACCENT_GREEN,
                        format!("■ VRAM {:.1} GB", breakdown.vram_mib as f64 / 1024.0),
                    );
                    ui.colored_label(
                        theme::ACCENT_CYAN,
                        format!("■ RAM {:.1} GB", breakdown.ram_mib as f64 / 1024.0),
                    );
                    ui.colored_label(
                        theme::ACCENT_RED,
                        format!("■ SSD {:.1} GB", breakdown.ssd_mib as f64 / 1024.0),
                    );
                });
            } else {
                ui.weak("No llama-server running. Start a model to inspect VRAM / RAM / SSD placement.");
            }
        });

        ui.add_space(6.0);

        if !self.monitor_enabled {
            ui.weak("Polling paused (0% CPU). Toggle Monitoring ON above to record live charts.");
            return;
        }

        // 3 Task Manager-style filled area charts
        let vram_vals: Vec<f32> = self
            .telemetry_history
            .iter()
            .map(|s| {
                if s.vram_total_mib > 0 {
                    (s.vram_used_mib as f32 / s.vram_total_mib as f32).clamp(0.0, 1.0)
                } else {
                    0.0
                }
            })
            .collect();
        let ram_vals: Vec<f32> = self
            .telemetry_history
            .iter()
            .map(|s| {
                if s.ram_total_mib > 0 {
                    (s.ram_used_mib as f32 / s.ram_total_mib as f32).clamp(0.0, 1.0)
                } else {
                    0.0
                }
            })
            .collect();
        let max_disk = self
            .telemetry_history
            .iter()
            .map(|s| s.disk_read_mbs)
            .fold(100.0_f64, f64::max) as f32;
        let disk_vals: Vec<f32> = self
            .telemetry_history
            .iter()
            .map(|s| (s.disk_read_mbs as f32 / max_disk).clamp(0.0, 1.0))
            .collect();

        let vram_lbl = latest
            .as_ref()
            .map(|s| format!("GPU VRAM  {} / {} MiB", s.vram_used_mib, s.vram_total_mib))
            .unwrap_or_else(|| "GPU VRAM".into());
        let ram_lbl = latest
            .as_ref()
            .map(|s| {
                format!(
                    "System RAM  {:.1} / {:.1} GB",
                    s.ram_used_mib as f64 / 1024.0,
                    s.ram_total_mib as f64 / 1024.0
                )
            })
            .unwrap_or_else(|| "System RAM".into());
        let disk_lbl = latest
            .as_ref()
            .map(|s| {
                format!(
                    "SSD / Disk  R {:.1} MB/s | W {:.1} MB/s",
                    s.disk_read_mbs, s.disk_write_mbs
                )
            })
            .unwrap_or_else(|| "SSD / Disk I/O".into());

        egui::ScrollArea::vertical()
            .id_salt("resource_monitor_charts")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                draw_area_chart(ui, &vram_lbl, &vram_vals, theme::ACCENT_GREEN, 68.0);
                ui.add_space(6.0);
                draw_area_chart(ui, &ram_lbl, &ram_vals, theme::ACCENT_CYAN, 68.0);
                ui.add_space(6.0);
                draw_area_chart(ui, &disk_lbl, &disk_vals, theme::ACCENT_AMBER, 68.0);
            });
    }

    fn draw_top_bar(&mut self, ctx: &egui::Context) {
        // 1. Visual Studio 2026 Menu Bar (File | View | Tools | Window)
        egui::TopBottomPanel::top("vs_menu_bar")
            .frame(theme::glass_panel_frame(egui::Margin::symmetric(8, 3)))
            .show(ctx, |ui| {
                egui::menu::bar(ui, |ui| {
                    ui.label(
                        egui::RichText::new("llama-launcher")
                            .color(theme::ACCENT_CYAN)
                            .strong(),
                    );
                    ui.separator();

                    ui.menu_button("File", |ui| {
                        if ui.button("Add GGUF Model...").clicked() {
                            if let Some(path) = rfd::FileDialog::new()
                                .add_filter("GGUF Model", &["gguf"])
                                .pick_file()
                            {
                                self.handle_dropped_files(vec![path]);
                            }
                            ui.close_menu();
                        }
                        if ui.button("Scan Models Directory").clicked() {
                            let dir = self.config.models_dir.clone();
                            let added = store::scan_models_into(&mut self.config, &dir);
                            self.save_config_quiet();
                            self.set_toast(format!("Scanned {}: added {added}", dir.display()));
                            ui.close_menu();
                        }
                        if ui.button("Hugging Face Catalog...").clicked() {
                            self.active_view = WorkspaceView::Catalog;
                            ui.close_menu();
                        }
                        ui.separator();
                        if ui.button("Save Configuration").clicked() {
                            self.save_config_quiet();
                            self.set_toast("Configuration saved");
                            ui.close_menu();
                        }
                    });

                    ui.menu_button("View", |ui| {
                        for id in ToolWindowId::ALL {
                            let open = self.dock.is_open(id);
                            let lbl = if open {
                                format!("[x] {}", id.title())
                            } else {
                                format!("[ ] {}", id.title())
                            };
                            if ui.button(lbl).clicked() {
                                self.dock.toggle_open(id);
                                ui.close_menu();
                            }
                        }
                        ui.separator();
                        if ui.button("Models Workspace").clicked() {
                            self.active_view = WorkspaceView::Models;
                            self.active_tab = AppTab::Editor;
                            ui.close_menu();
                        }
                        if ui.button("Benchmark Optimizer").clicked() {
                            self.active_view = WorkspaceView::Models;
                            self.active_tab = AppTab::Benchmark;
                            ui.close_menu();
                        }
                        if ui.button("Skills Catalog").clicked() {
                            self.active_view = WorkspaceView::Skills;
                            ui.close_menu();
                        }
                        if ui.button("Hugging Face Catalog").clicked() {
                            self.active_view = WorkspaceView::Catalog;
                            ui.close_menu();
                        }
                        if ui.button("Settings").clicked() {
                            self.active_view = WorkspaceView::Settings;
                            ui.close_menu();
                        }
                    });

                    ui.menu_button("Tools", |ui| {
                        if ui.button("Check llama.cpp Releases").clicked() {
                            self.active_view = WorkspaceView::Settings;
                            self.trigger_release_check();
                            ui.close_menu();
                        }
                        if ui.button("Recheck GPU Devices").clicked() {
                            self.send_cmd(AppCommand::RefreshDevices {
                                llama_exe: self.config.llama_server_path.clone(),
                            });
                            ui.close_menu();
                        }
                        if ui.button("Pre-Run Readiness Check...").clicked() {
                            self.refresh_readiness_report();
                            self.show_prerun_dialog = true;
                            ui.close_menu();
                        }
                        ui.separator();
                        if ui.button("Stop All Running Servers").clicked() {
                            self.send_cmd(AppCommand::StopAll { done: None });
                            ui.close_menu();
                        }
                    });

                    ui.menu_button("Window", |ui| {
                        if ui.button("Pin All Tool Windows").clicked() {
                            self.dock.pin_all();
                            ui.close_menu();
                        }
                        if ui.button("Dock All Floating Windows").clicked() {
                            self.dock.dock_all_floating();
                            ui.close_menu();
                        }
                        ui.separator();
                        if ui.button("Save Current Layout as Default").clicked() {
                            self.dock.save_as_default();
                            self.set_toast("Saved current layout as default");
                            ui.close_menu();
                        }
                        if ui.button("Reset Window Layout").clicked() {
                            self.dock.reset();
                            self.set_toast("Reset Visual Studio window layout");
                            ui.close_menu();
                        }
                    });

                    // Right-aligned Top-Level Workspace Switcher: Models | Skills | Catalog | Settings
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        theme::pill_tab(
                            ui,
                            &mut self.active_view,
                            WorkspaceView::Settings,
                            "Settings",
                        );
                        theme::pill_tab(
                            ui,
                            &mut self.active_view,
                            WorkspaceView::Catalog,
                            "Catalog",
                        );
                        theme::pill_tab(
                            ui,
                            &mut self.active_view,
                            WorkspaceView::Skills,
                            "Skills",
                        );
                        theme::pill_tab(
                            ui,
                            &mut self.active_view,
                            WorkspaceView::Models,
                            "Models",
                        );
                    });
                });
            });

        // 2. Visual Studio 2026 Standard Toolbar (Build Selector | Mode | Start/Stop | Running Instances)
        egui::TopBottomPanel::top("vs_standard_toolbar")
            .frame(theme::glass_panel_frame(egui::Margin::symmetric(10, 5)))
            .show(ctx, |ui| {
                ui.horizontal_wrapped(|ui| {
                    // Build selector (like VS Solution Configuration dropdown)
                    let cur_exe = self.config.llama_server_path.clone();
                    let cur_lbl = self
                        .config
                        .llama_installations
                        .iter()
                        .find(|i| i.path == cur_exe)
                        .map(|i| i.label.clone())
                        .unwrap_or_else(|| store::infer_install_label(&cur_exe));
                    let mut switch_exe: Option<PathBuf> = None;
                    egui::ComboBox::from_id_salt("toolbar_llama_build")
                        .width(195.0)
                        .selected_text(&cur_lbl)
                        .show_ui(ui, |ui| {
                            for inst in &self.config.llama_installations {
                                if ui
                                    .selectable_label(inst.path == cur_exe, &inst.label)
                                    .clicked()
                                {
                                    switch_exe = Some(inst.path.clone());
                                }
                            }
                        });
                    if let Some(p) = switch_exe {
                        self.select_llama_installation(p);
                    }

                    // Launch Mode dropdown (like VS Solution Platform)
                    let prev_mode = self.config.default_launch_mode;
                    egui::ComboBox::from_id_salt("toolbar_launch_mode")
                        .width(92.0)
                        .selected_text(match self.config.default_launch_mode {
                            LaunchMode::Detached => "Detached",
                            LaunchMode::Managed => "Managed",
                        })
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut self.config.default_launch_mode,
                                LaunchMode::Detached,
                                "Detached",
                            );
                            ui.selectable_value(
                                &mut self.config.default_launch_mode,
                                LaunchMode::Managed,
                                "Managed",
                            );
                        });
                    if self.config.default_launch_mode != prev_mode {
                        self.save_config_quiet();
                    }

                    ui.separator();

                    // Iconic VS Start / Stop button for active model + profile
                    if let Some(midx) = self.selected_model_index() {
                        let model = self.config.models[midx].clone();
                        if let Some(profile) = model.active_profile().cloned() {
                            let port = profile.params.port;
                            let running_this = self
                                .instances
                                .get(&port)
                                .is_some_and(|i| i.snapshot.record.profile_id == profile.id);
                            let port_busy = self.instances.contains_key(&port);
                            if running_this {
                                if ui
                                    .button(
                                        egui::RichText::new(format!("Stop :{port}"))
                                            .color(theme::ACCENT_RED)
                                            .strong(),
                                    )
                                    .clicked()
                                {
                                    self.send_cmd(AppCommand::Stop { port });
                                }
                            } else if ui
                                .add_enabled(
                                    !port_busy,
                                    egui::Button::new(
                                        egui::RichText::new(format!("Start :{port}"))
                                            .color(theme::ACCENT_GREEN)
                                            .strong(),
                                    ),
                                )
                                .on_hover_text(format!("Launch {} ({})", model.name, profile.name))
                                .clicked()
                            {
                                self.save_config_quiet();
                                let (webui_config_path, mcp_config_path) =
                                    self.sync_active_skills_on_launch(port);
                                self.send_cmd(AppCommand::Launch {
                                    llama_exe: self.config.llama_server_path.clone(),
                                    model,
                                    profile,
                                    mode: self.config.default_launch_mode,
                                    webui_config_path,
                                    mcp_config_path,
                                    caps: self.llama_caps.clone(),
                                });
                                self.selected_console_port = Some(port);
                                self.dock.focus_or_open(ToolWindowId::OutputConsole);
                            }
                        }
                    }

                    // Running instances quick pills
                    if !self.instances.is_empty() {
                        ui.separator();
                        let mut jump_port: Option<u16> = None;
                        let mut stop_port: Option<u16> = None;
                        let mut open_url: Option<String> = None;
                        for (&port, inst) in &self.instances {
                            let color = match inst.snapshot.status {
                                InstanceStatus::Running => theme::ACCENT_GREEN,
                                InstanceStatus::Starting => theme::ACCENT_AMBER,
                            };
                            theme::status_dot(ui, color);
                            if ui
                                .small_button(
                                    egui::RichText::new(format!(
                                        ":{port} {}",
                                        inst.snapshot.record.alias
                                    ))
                                    .color(color),
                                )
                                .clicked()
                            {
                                jump_port = Some(port);
                            }
                            if inst.snapshot.status == InstanceStatus::Running
                                && ui
                                    .small_button("Chat")
                                    .on_hover_text(format!("Open Llama Chat (:{port})"))
                                    .clicked()
                            {
                                let host = local_connect_host(&inst.snapshot.record.host);
                                open_url = Some(format!("http://{host}:{port}/"));
                            }
                            if ui
                                .small_button("x")
                                .on_hover_text(format!("Stop :{port}"))
                                .clicked()
                            {
                                stop_port = Some(port);
                            }
                        }
                        if let Some(p) = jump_port {
                            self.selected_console_port = Some(p);
                            self.dock.focus_or_open(ToolWindowId::OutputConsole);
                        }
                        if let Some(u) = open_url {
                            if let Err(e) = hardware::open_in_browser(&u) {
                                self.set_toast(e);
                            }
                        }
                        if let Some(p) = stop_port {
                            self.send_cmd(AppCommand::Stop { port: p });
                        }
                    }
                });
            });
    }

    fn draw_settings(&mut self, ui: &mut egui::Ui) {
        let label_w = 156.0;
        let input_w = (ui.available_width() - label_w - 220.0).clamp(260.0, 460.0);

        let settings_row = |ui: &mut egui::Ui, label: &str, ctrl: Box<dyn FnOnce(&mut egui::Ui) + '_>| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                ui.allocate_ui_with_layout(
                    egui::vec2(label_w, 22.0),
                    egui::Layout::left_to_right(egui::Align::Center),
                    |ui| {
                        ui.set_min_size(egui::vec2(label_w, 22.0));
                        ui.set_max_size(egui::vec2(label_w, 22.0));
                        ui.label(egui::RichText::new(label).color(theme::TEXT_SECONDARY));
                    },
                );
                ctrl(ui);
            });
        };

        egui::ScrollArea::vertical()
            .id_salt("settings_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                // Header row with title + quick actions
                ui.horizontal(|ui| {
                    ui.strong(egui::RichText::new("Launcher Settings").size(15.0));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .button(egui::RichText::new("Stop All Servers").color(theme::ACCENT_RED))
                            .clicked()
                        {
                            self.send_cmd(AppCommand::StopAll { done: None });
                        }
                        if ui
                            .button(
                                egui::RichText::new("Save & Recheck GPU")
                                    .color(theme::ACCENT_CYAN)
                                    .strong(),
                            )
                            .clicked()
                        {
                            self.save_config_quiet();
                            self.refresh_opencode_registered();
                            self.send_cmd(AppCommand::RefreshDevices {
                                llama_exe: self.config.llama_server_path.clone(),
                            });
                            self.set_toast("Saved settings & rechecked GPU devices");
                        }
                    });
                });
                ui.add_space(8.0);

                // 1. llama-server Binary Selector
                let build_summary = match self.local_llama_build {
                    Some(b) => format!("b{b}  |  {}/{}", std::env::consts::OS, std::env::consts::ARCH),
                    None => format!("{}/{}", std::env::consts::OS, std::env::consts::ARCH),
                };
                let mut switch_to: Option<PathBuf> = None;
                let mut remove_path: Option<PathBuf> = None;
                let current_path = self.config.llama_server_path.clone();
                let selected_label = self
                    .config
                    .llama_installations
                    .iter()
                    .find(|i| i.path == current_path)
                    .map(|i| i.label.clone())
                    .unwrap_or_else(|| store::infer_install_label(&current_path));

                editor::draw_section_card(
                    ui,
                    "settings_sec_selector",
                    "llama-server Binary Selector",
                    &build_summary,
                    true,
                    |ui| {
                        settings_row(
                            ui,
                            "Installed Builds:",
                            Box::new(|ui| {
                                egui::ComboBox::from_id_salt("llama_install_selector")
                                    .width(input_w)
                                    .selected_text(&selected_label)
                                    .show_ui(ui, |ui| {
                                        for inst in &self.config.llama_installations {
                                            let exists = inst.path.exists();
                                            let lbl = if exists {
                                                inst.label.clone()
                                            } else {
                                                format!("{} [missing]", inst.label)
                                            };
                                            if ui
                                                .selectable_label(inst.path == current_path, lbl)
                                                .on_hover_text(
                                                    inst.path.to_string_lossy().to_string(),
                                                )
                                                .clicked()
                                            {
                                                switch_to = Some(inst.path.clone());
                                            }
                                        }
                                    });

                                if ui.button("+ Add Existing").clicked() {
                                    let dlg = rfd::FileDialog::new();
                                    #[cfg(windows)]
                                    {
                                        dlg = dlg.add_filter("Executable", &["exe"]);
                                    }
                                    if let Some(p) = dlg.pick_file() {
                                        let label = store::infer_install_label(&p);
                                        let (tag, backend) = store::infer_tag_and_backend(&p);
                                        self.config.llama_installations.retain(|i| i.path != p);
                                        self.config.llama_installations.push(
                                            LlamaInstallation::new(label, p.clone(), tag, backend),
                                        );
                                        switch_to = Some(p);
                                    }
                                }

                                if self.config.llama_installations.len() > 1
                                    && ui
                                        .button("Remove")
                                        .on_hover_text(
                                            "Remove from selector list (does not delete files)",
                                        )
                                        .clicked()
                                {
                                    remove_path = Some(current_path.clone());
                                }
                            }),
                        );
                        settings_row(
                            ui,
                            "Active Path:",
                            Box::new(|ui| {
                                ui.monospace(
                                    self.config.llama_server_path.to_string_lossy().to_string(),
                                );
                            }),
                        );
                        let bench_detected = self.resolved_llama_bench.clone();
                        let mut trigger_bench_dl = false;
                        settings_row(
                            ui,
                            "llama-bench:",
                            Box::new(|ui| {
                                if let Some(ref bp) = bench_detected {
                                    ui.colored_label(theme::ACCENT_GREEN, "Detected");
                                    ui.monospace(bp.to_string_lossy().to_string());
                                } else {
                                    ui.colored_label(
                                        theme::ACCENT_AMBER,
                                        "Not found (required for fast kernel sweeps)",
                                    );
                                    if ui.small_button("Download llama-bench").clicked() {
                                        trigger_bench_dl = true;
                                    }
                                }
                            }),
                        );
                        if trigger_bench_dl {
                            self.trigger_release_check();
                        }
                    },
                );

                if let Some(p) = switch_to {
                    self.select_llama_installation(p);
                    self.set_toast("Switched active llama-server binary");
                }
                if let Some(rem) = remove_path {
                    self.config.llama_installations.retain(|i| i.path != rem);
                    if let Some(first) = self.config.llama_installations.first() {
                        let p = first.path.clone();
                        self.select_llama_installation(p);
                    }
                }

                ui.add_space(6.0);

                // 1b. Magnitude CLI Backend (Optional SSD Expert Streaming Engine)
                let mag_detected = self.resolved_mag_exe.clone();
                let mag_summary = if self.mag_caps.installed && self.mag_caps.engine_present {
                    let ver = self
                        .mag_caps
                        .version
                        .as_deref()
                        .unwrap_or("installed");
                    let srv = if self.mag_caps.serve_running {
                        ":10100 running"
                    } else {
                        ":10100 idle"
                    };
                    format!("{ver}  |  {srv}")
                } else if self.mag_caps.installed {
                    "CLI found (magnitude-acn missing)".to_string()
                } else {
                    "Not installed (optional)".to_string()
                };
                let mut trigger_mag_dl = false;
                let mut trigger_mag_refresh = false;
                let mut open_mag_cfg = false;
                let mut located_mag_path: Option<PathBuf> = None;

                editor::draw_section_card(
                    ui,
                    "settings_sec_magnitude",
                    "Magnitude CLI Backend",
                    &mag_summary,
                    false,
                    |ui| {
                        settings_row(
                            ui,
                            "Status:",
                            Box::new(|ui| {
                                if self.mag_caps.installed && self.mag_caps.engine_present {
                                    ui.colored_label(theme::ACCENT_GREEN, "Ready");
                                    if let Some(ref p) = mag_detected {
                                        ui.monospace(p.to_string_lossy().to_string());
                                    }
                                } else if self.mag_caps.installed {
                                    ui.colored_label(
                                        theme::ACCENT_AMBER,
                                        "CLI found, but sibling magnitude-acn engine is missing",
                                    );
                                } else {
                                    ui.colored_label(
                                        theme::ACCENT_AMBER,
                                        "Not installed (~140–160 MB optional download)",
                                    );
                                }
                            }),
                        );
                        if !self.mag_caps.supported_families.is_empty() {
                            settings_row(
                                ui,
                                "Supported Families:",
                                Box::new(|ui| {
                                    ui.weak(self.mag_caps.supported_families.join(", "));
                                }),
                            );
                        }
                        settings_row(
                            ui,
                            "Daemon (:10100):",
                            Box::new(|ui| {
                                if self.mag_caps.serve_running {
                                    ui.colored_label(theme::ACCENT_CYAN, "Listening on :10100");
                                } else {
                                    ui.weak("Stopped (launched on demand)");
                                }
                            }),
                        );
                        settings_row(
                            ui,
                            "Actions:",
                            Box::new(|ui| {
                                let dl_lbl = if self.mag_caps.installed {
                                    "Update Magnitude CLI"
                                } else {
                                    "Download Magnitude CLI"
                                };
                                if ui
                                    .add_enabled(
                                        self.active_download.is_none(),
                                        egui::Button::new(
                                            egui::RichText::new(dl_lbl).color(theme::ACCENT_CYAN),
                                        ),
                                    )
                                    .clicked()
                                {
                                    trigger_mag_dl = true;
                                }
                                if ui.button("Locate...").clicked() {
                                    if let Some(p) = rfd::FileDialog::new()
                                        .set_title("Select magnitude CLI binary")
                                        .pick_file()
                                    {
                                        located_mag_path = Some(p);
                                    }
                                }
                                if ui.button("Refresh").clicked() {
                                    trigger_mag_refresh = true;
                                }
                                if ui
                                    .button("Open config.json")
                                    .on_hover_text("Open ~/.magnitude/config.json")
                                    .clicked()
                                {
                                    open_mag_cfg = true;
                                }
                            }),
                        );
                    },
                );

                if let Some(p) = located_mag_path {
                    self.config.magnitude_path = Some(p.clone());
                    self.save_config_quiet();
                    self.send_cmd(AppCommand::RefreshMagnitude {
                        mag_override: Some(p),
                    });
                    self.set_toast("Updated Magnitude CLI path");
                }
                if trigger_mag_dl {
                    self.trigger_magnitude_install();
                }
                if trigger_mag_refresh {
                    self.send_cmd(AppCommand::RefreshMagnitude {
                        mag_override: self.config.magnitude_path.clone(),
                    });
                    self.set_toast("Refreshing Magnitude CLI status...");
                }
                if open_mag_cfg {
                    let _ = crate::magnitude::ensure_auto_update_disabled();
                    if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME"))
                    {
                        let cfg_path = PathBuf::from(home).join(".magnitude").join("config.json");
                        if let Err(e) = hardware::open_in_browser(&cfg_path.to_string_lossy()) {
                            self.set_toast(format!("Failed to open config.json: {e}"));
                        }
                    }
                }

                ui.add_space(6.0);

                // 2. llama.cpp Release Downloader (Cross-Platform)
                let dl_summary = match &self.latest_release {
                    Some(Ok(rel)) => format!("Latest: {}", rel.tag_name),
                    Some(Err(_)) => "Check failed".to_string(),
                    None => "GitHub Releases".to_string(),
                };
                let mut check_release_clicked = false;
                let mut download_asset_idx: Option<usize> = None;
                let latest_rel_clone = self.latest_release.clone();
                let checking_rel = self.checking_release;
                let has_active_dl = self.active_download.is_some();

                editor::draw_section_card(
                    ui,
                    "settings_sec_downloader",
                    "llama.cpp Binary Downloader (GitHub Releases)",
                    &dl_summary,
                    true,
                    |ui| {
                        settings_row(
                            ui,
                            "Release Check:",
                            Box::new(|ui| {
                                if ui
                                    .add_enabled(
                                        !checking_rel,
                                        egui::Button::new(if checking_rel {
                                            "Checking..."
                                        } else {
                                            "Check Latest Release"
                                        }),
                                    )
                                    .clicked()
                                {
                                    check_release_clicked = true;
                                }
                                if let Some(Ok(ref rel)) = latest_rel_clone {
                                    ui.colored_label(
                                        theme::ACCENT_GREEN,
                                        format!("Latest: {}", rel.tag_name),
                                    );
                                    if ui.small_button("Open Release Page").clicked() {
                                        let _ = hardware::open_in_browser(&rel.html_url);
                                    }
                                }
                            }),
                        );

                        if let Some(ref res) = latest_rel_clone {
                            match res {
                                Ok(rel) => {
                                    if rel.assets.is_empty() {
                                        settings_row(
                                            ui,
                                            "Status:",
                                            Box::new(|ui| {
                                                ui.colored_label(
                                                    theme::ACCENT_AMBER,
                                                    format!(
                                                        "No prebuilt assets matched {}/{} in {}",
                                                        std::env::consts::OS,
                                                        std::env::consts::ARCH,
                                                        rel.tag_name
                                                    ),
                                                );
                                            }),
                                        );
                                    } else {
                                        if self.selected_asset_idx >= rel.assets.len() {
                                            self.selected_asset_idx = 0;
                                        }
                                        let chosen = &rel.assets[self.selected_asset_idx];
                                        let has_cudart = updater::find_companion_cudart(
                                            chosen,
                                            &rel.all_assets,
                                        )
                                        .is_some();

                                        settings_row(
                                            ui,
                                            "Backend Asset:",
                                            Box::new(|ui| {
                                                egui::ComboBox::from_id_salt("release_asset_combo")
                                                    .width(input_w)
                                                    .selected_text(format!(
                                                        "[{}] {} ({:.1} MB)",
                                                        chosen.backend,
                                                        chosen.name,
                                                        chosen.size_bytes as f64
                                                            / (1024.0 * 1024.0)
                                                    ))
                                                    .show_ui(ui, |ui| {
                                                        for (idx, a) in
                                                            rel.assets.iter().enumerate()
                                                        {
                                                            let lbl = format!(
                                                                "[{}] {} ({:.1} MB)",
                                                                a.backend,
                                                                a.name,
                                                                a.size_bytes as f64
                                                                    / (1024.0 * 1024.0)
                                                            );
                                                            ui.selectable_value(
                                                                &mut self.selected_asset_idx,
                                                                idx,
                                                                lbl,
                                                            );
                                                        }
                                                    });

                                                if ui
                                                    .add_enabled(
                                                        !has_active_dl,
                                                        egui::Button::new(
                                                            egui::RichText::new("Download & Switch")
                                                                .color(theme::ACCENT_GREEN)
                                                                .strong(),
                                                        ),
                                                    )
                                                    .clicked()
                                                {
                                                    download_asset_idx =
                                                        Some(self.selected_asset_idx);
                                                }
                                            }),
                                        );

                                        if has_cudart {
                                            settings_row(
                                                ui,
                                                "",
                                                Box::new(|ui| {
                                                    ui.weak(
                                                        "Matching Windows cudart runtime DLL zip will also be downloaded automatically.",
                                                    );
                                                }),
                                            );
                                        }
                                    }
                                }
                                Err(e) => {
                                    settings_row(
                                        ui,
                                        "Error:",
                                        Box::new(|ui| {
                                            ui.colored_label(theme::ACCENT_RED, e);
                                        }),
                                    );
                                }
                            }
                        }

                        self.draw_active_download_bar(ui);
                    },
                );

                if check_release_clicked {
                    self.trigger_release_check();
                }
                if let Some(idx) = download_asset_idx {
                    self.trigger_llama_download(idx);
                }

                ui.add_space(6.0);

                // 3. Paths, Integrations & Tokens
                let mut changed = false;
                let int_summary = format!(
                    "{}x HF parallel  |  {}",
                    self.config.hf_parallel_connections,
                    if self.effective_hf_token().is_some() {
                        "HF Token set"
                    } else {
                        "Public HF"
                    }
                );
                editor::draw_section_card(
                    ui,
                    "settings_sec_paths",
                    "Paths, Integrations & Tokens",
                    &int_summary,
                    true,
                    |ui| {
                        settings_row(
                            ui,
                            "Models Directory:",
                            Box::new(|ui| {
                                let mut dir_str =
                                    self.config.models_dir.to_string_lossy().to_string();
                                if ui
                                    .add_sized(
                                        [input_w, 22.0],
                                        egui::TextEdit::singleline(&mut dir_str),
                                    )
                                    .changed()
                                {
                                    self.config.models_dir = PathBuf::from(dir_str);
                                    changed = true;
                                }
                                if ui.button("Browse").clicked() {
                                    if let Some(p) = rfd::FileDialog::new().pick_folder() {
                                        self.config.models_dir = p;
                                        changed = true;
                                    }
                                }
                            }),
                        );
                        settings_row(
                            ui,
                            "OpenCode Config:",
                            Box::new(|ui| {
                                let mut oc_str =
                                    self.config.opencode_config_path.to_string_lossy().to_string();
                                if ui
                                    .add_sized(
                                        [input_w, 22.0],
                                        egui::TextEdit::singleline(&mut oc_str),
                                    )
                                    .changed()
                                {
                                    self.config.opencode_config_path = PathBuf::from(oc_str);
                                    changed = true;
                                }
                                if ui.button("Browse").clicked() {
                                    if let Some(p) = rfd::FileDialog::new()
                                        .add_filter("JSON", &["json"])
                                        .pick_file()
                                    {
                                        self.config.opencode_config_path = p;
                                        changed = true;
                                    }
                                }
                            }),
                        );
                        settings_row(
                            ui,
                            "Open WebUI URL:",
                            Box::new(|ui| {
                                if ui
                                    .add_sized(
                                        [input_w, 22.0],
                                        egui::TextEdit::singleline(&mut self.config.openwebui_url)
                                            .hint_text("http://127.0.0.1:3000"),
                                    )
                                    .changed()
                                {
                                    changed = true;
                                }
                                ui.weak("For live prompt sync");
                            }),
                        );
                        settings_row(
                            ui,
                            "Open WebUI API Key:",
                            Box::new(|ui| {
                                if ui
                                    .add_sized(
                                        [input_w, 22.0],
                                        egui::TextEdit::singleline(
                                            &mut self.config.openwebui_api_key,
                                        )
                                        .password(true)
                                        .hint_text("sk-... (Open WebUI -> Settings -> Account)"),
                                    )
                                    .changed()
                                {
                                    changed = true;
                                }
                                ui.weak("Auto-syncs skills");
                            }),
                        );
                        settings_row(
                            ui,
                            "HF Token (optional):",
                            Box::new(|ui| {
                                if ui
                                    .add_sized(
                                        [input_w, 22.0],
                                        egui::TextEdit::singleline(&mut self.config.hf_token)
                                            .password(true)
                                            .hint_text("hf_... (or set HF_TOKEN env var)"),
                                    )
                                    .changed()
                                {
                                    changed = true;
                                }
                                ui.weak("For gated repos");
                            }),
                        );
                        settings_row(
                            ui,
                            "GitHub Token (optional):",
                            Box::new(|ui| {
                                if ui
                                    .add_sized(
                                        [input_w, 22.0],
                                        egui::TextEdit::singleline(&mut self.config.github_token)
                                            .password(true)
                                            .hint_text("ghp_... (or GITHUB_TOKEN env var)"),
                                    )
                                    .changed()
                                {
                                    changed = true;
                                }
                                ui.weak("Raises API limit to 5000/hr");
                            }),
                        );
                        settings_row(
                            ui,
                            "HF Parallel Downloads:",
                            Box::new(|ui| {
                                let prev = self.config.hf_parallel_connections;
                                egui::ComboBox::from_id_salt("settings_hf_conn_combo")
                                    .width(90.0)
                                    .selected_text(format!(
                                        "{}x",
                                        self.config.hf_parallel_connections
                                    ))
                                    .show_ui(ui, |ui| {
                                        for n in [1u8, 2, 4, 8] {
                                            ui.selectable_value(
                                                &mut self.config.hf_parallel_connections,
                                                n,
                                                format!("{n}x"),
                                            );
                                        }
                                    });
                                if self.config.hf_parallel_connections != prev {
                                    changed = true;
                                }
                                ui.weak("Parallel HTTP Range connections per file");
                            }),
                        );
                        settings_row(
                            ui,
                            "MCP Skills Injection:",
                            Box::new(|ui| {
                                if ui
                                    .checkbox(
                                        &mut self.config.enable_mcp_skills_injection,
                                        "Pass --mcp-servers-config when supported by llama-server",
                                    )
                                    .changed()
                                {
                                    changed = true;
                                }
                            }),
                        );
                        settings_row(
                            ui,
                            "System Tray:",
                            Box::new(|ui| {
                                let supported = crate::tray::is_supported();
                                if ui
                                    .add_enabled(
                                        supported,
                                        egui::Checkbox::new(
                                            &mut self.config.minimize_to_tray,
                                            if supported {
                                                "Minimize to system tray on close"
                                            } else {
                                                "Minimize to tray (Linux: build with --features linux-tray)"
                                            },
                                        ),
                                    )
                                    .changed()
                                {
                                    if self.config.minimize_to_tray && self.tray.is_none() {
                                        self.tray = crate::tray::SystemTrayController::new().ok();
                                    } else if !self.config.minimize_to_tray {
                                        self.tray = None;
                                    }
                                    changed = true;
                                }
                            }),
                        );
                    },
                );

                if changed {
                    self.schedule_debounced_save();
                }

                ui.add_space(6.0);

                // 3b. Auto-Model Router (Embedded Reverse Proxy)
                let router_summary = if self.router_running {
                    match &self.router_active_model {
                        Some(m) => format!("RUNNING http://{}/v1  |  Active: {m}", self.router_addr),
                        None => format!("RUNNING http://{}/v1  |  Idle", self.router_addr),
                    }
                } else {
                    format!(
                        "Stopped  |  :{}, idle {}s",
                        self.config.router.port, self.config.router.idle_unload_secs
                    )
                };
                let mut router_changed = false;
                let mut toggle_router: Option<bool> = None;
                let router_running = self.router_running;
                editor::draw_section_card(
                    ui,
                    "settings_sec_router",
                    "Auto-Model Router (Embedded Reverse Proxy)",
                    &router_summary,
                    true,
                    |ui| {
                        settings_row(
                            ui,
                            "Router Control:",
                            Box::new(|ui| {
                                if router_running {
                                    if ui
                                        .button(
                                            egui::RichText::new("Stop Router")
                                                .color(theme::ACCENT_RED)
                                                .strong(),
                                        )
                                        .clicked()
                                    {
                                        toggle_router = Some(false);
                                    }
                                } else if ui
                                    .button(
                                        egui::RichText::new("Start Router")
                                            .color(theme::ACCENT_GREEN)
                                            .strong(),
                                    )
                                    .clicked()
                                {
                                    toggle_router = Some(true);
                                }
                                if ui
                                    .checkbox(
                                        &mut self.config.router.enabled,
                                        "Auto-start on launch",
                                    )
                                    .changed()
                                {
                                    router_changed = true;
                                }
                            }),
                        );
                        settings_row(
                            ui,
                            "Bind Host / Port:",
                            Box::new(|ui| {
                                if ui
                                    .add_sized(
                                        [140.0, 22.0],
                                        egui::TextEdit::singleline(&mut self.config.router.host),
                                    )
                                    .changed()
                                {
                                    router_changed = true;
                                }
                                ui.label(":");
                                if ui
                                    .add(
                                        egui::DragValue::new(&mut self.config.router.port)
                                            .range(1024..=65535),
                                    )
                                    .changed()
                                {
                                    router_changed = true;
                                }
                                if ui.small_button("LAN 0.0.0.0").clicked() {
                                    self.config.router.host = "0.0.0.0".to_string();
                                    router_changed = true;
                                }
                            }),
                        );
                        settings_row(
                            ui,
                            "Idle Auto-Unload:",
                            Box::new(|ui| {
                                if ui
                                    .add(
                                        egui::DragValue::new(
                                            &mut self.config.router.idle_unload_secs,
                                        )
                                        .range(0..=86400)
                                        .speed(30)
                                        .suffix(" s"),
                                    )
                                    .changed()
                                {
                                    router_changed = true;
                                }
                                ui.weak("0 = keep loaded; reclaims VRAM when idle");
                            }),
                        );
                        settings_row(
                            ui,
                            "Router API Key:",
                            Box::new(|ui| {
                                if ui
                                    .add_sized(
                                        [input_w, 22.0],
                                        egui::TextEdit::singleline(&mut self.config.router.api_key)
                                            .password(true)
                                            .hint_text("Optional Bearer / x-api-key for LAN safety"),
                                    )
                                    .changed()
                                {
                                    router_changed = true;
                                }
                                if ui.small_button("Generate").clicked() {
                                    self.config.router.api_key = format!(
                                        "sk-ll-{}",
                                        &uuid::Uuid::new_v4().simple().to_string()[..20]
                                    );
                                    router_changed = true;
                                }
                            }),
                        );
                    },
                );
                if router_changed {
                    self.schedule_debounced_save();
                }
                if let Some(start) = toggle_router {
                    if start {
                        self.save_config_quiet();
                        self.start_router();
                    } else {
                        self.stop_router();
                    }
                }

                ui.add_space(6.0);

                // 4. Data, Storage Hygiene & Diagnostics (Collapsed by default)
                let mut scan_storage_clicked = false;
                let mut clean_partials_clicked = false;
                let storage_snap = self.storage_stats.clone();
                let scanning_storage = self.scanning_storage;
                editor::draw_section_card(
                    ui,
                    "settings_sec_data",
                    "Data, Storage Hygiene & Diagnostics",
                    "store.json  |  running.json  |  downloads.json  |  storage",
                    false,
                    |ui| {
                        settings_row(
                            ui,
                            "Models Storage:",
                            Box::new(|ui| {
                                if let Some(ref st) = storage_snap {
                                    let gb = st.gguf_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                                    let part_mb = st.partial_bytes as f64 / (1024.0 * 1024.0);
                                    ui.label(format!(
                                        "{} GGUF file(s) ({gb:.2} GB)  |  {} partial file(s) ({part_mb:.1} MB)",
                                        st.gguf_count,
                                        st.partial_files.len()
                                    ));
                                    if !st.partial_files.is_empty()
                                        && ui
                                            .small_button(
                                                egui::RichText::new("Clean Orphaned Partials")
                                                    .color(theme::ACCENT_AMBER),
                                            )
                                            .clicked()
                                    {
                                        clean_partials_clicked = true;
                                    }
                                } else {
                                    ui.weak("Not scanned yet");
                                }
                                if ui
                                    .add_enabled(
                                        !scanning_storage,
                                        egui::Button::new(if scanning_storage {
                                            "Scanning..."
                                        } else {
                                            "Scan Disk"
                                        }),
                                    )
                                    .clicked()
                                {
                                    scan_storage_clicked = true;
                                }
                            }),
                        );
                        settings_row(
                            ui,
                            "Config File:",
                            Box::new(|ui| {
                                ui.monospace(store::store_path().to_string_lossy().to_string());
                            }),
                        );
                        settings_row(
                            ui,
                            "Managed Binaries:",
                            Box::new(|ui| {
                                ui.monospace(store::binaries_dir().to_string_lossy().to_string());
                            }),
                        );
                        settings_row(
                            ui,
                            "Detached PID Registry:",
                            Box::new(|ui| {
                                ui.monospace(
                                    store::running_registry_path().to_string_lossy().to_string(),
                                );
                            }),
                        );
                        settings_row(
                            ui,
                            "Downloads Registry:",
                            Box::new(|ui| {
                                ui.monospace(
                                    store::downloads_registry_path()
                                        .to_string_lossy()
                                        .to_string(),
                                );
                            }),
                        );
                        settings_row(
                            ui,
                            "Logs Folder:",
                            Box::new(|ui| {
                                ui.monospace(store::logs_dir().to_string_lossy().to_string());
                            }),
                        );
                    },
                );
                if scan_storage_clicked {
                    self.trigger_storage_scan();
                }
                if clean_partials_clicked {
                    let mut keep = HashSet::new();
                    for job in &self.hf_ui.jobs {
                        if matches!(
                            job.record.status,
                            DownloadJobStatus::Downloading
                                | DownloadJobStatus::Queued
                                | DownloadJobStatus::Paused
                        ) {
                            for f in &job.record.files {
                                if let Ok(rel) = hf::sanitize_rel_path(&f.path) {
                                    let dest = job.record.dest_dir.join(rel);
                                    keep.insert(hf::part_file_path(&dest));
                                    keep.insert(hf::state_file_path(&dest));
                                }
                            }
                        }
                    }
                    let (removed, freed) =
                        store::clean_orphaned_partials(&self.config.models_dir, &keep);
                    let mb = freed as f64 / (1024.0 * 1024.0);
                    self.set_toast(format!(
                        "Cleaned {removed} orphaned partial file(s), freed {mb:.1} MB"
                    ));
                    self.trigger_storage_scan();
                }
            });
    }

    pub fn draw_active_download_bar(&mut self, ui: &mut egui::Ui) {
        let mut cancel_clicked = false;
        if let Some(dl) = &self.active_download {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                let frac = if dl.total > 0 {
                    (dl.downloaded as f32 / dl.total as f32).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let mb_done = dl.downloaded as f64 / (1024.0 * 1024.0);
                let mb_tot = dl.total as f64 / (1024.0 * 1024.0);
                let text = if dl.total > 0 {
                    format!("{} ({mb_done:.1}/{mb_tot:.1} MB)", dl.status)
                } else {
                    dl.status.clone()
                };
                ui.add(
                    egui::ProgressBar::new(frac)
                        .desired_width(420.0)
                        .text(text),
                );
                if ui.small_button("Cancel").clicked() {
                    cancel_clicked = true;
                }
            });
        }
        if cancel_clicked {
            if let Some(dl) = &self.active_download {
                dl.cancel.cancel();
            }
        }
    }

    pub fn draw_connect_client_drawer(&mut self, ctx: &egui::Context) {
        let Some(model_idx) = self.selected_model_index() else {
            self.connect_drawer_open = false;
            return;
        };
        let model = self.config.models[model_idx].clone();
        let Some(profile) = model.active_profile().cloned() else {
            self.connect_drawer_open = false;
            return;
        };

        let mut open = self.connect_drawer_open;
        let mut copied_msg: Option<String> = None;

        let subtitle = format!("{}  |  {}", model.name, profile.name);
        theme::draw_side_drawer(
            ctx,
            "connect_client_drawer",
            theme::DrawerSide::Right,
            "Connect Coding Agent / Client",
            &mut open,
            |ui| {
                ui.weak(&subtitle);
            },
            |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.checkbox(&mut self.connect_use_router, "Use Auto-Model Router")
                        .on_hover_text("Target the unified Auto-Model Router port instead of a single server port");
                    if let Some(ref lan) = self.cached_lan_ip {
                        ui.checkbox(&mut self.connect_use_lan, format!("Use LAN IP ({lan})"));
                    }
                });
                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    for target in crate::clients::ClientTarget::ALL {
                        ui.selectable_value(&mut self.connect_target, target, target.label());
                    }
                });
                ui.separator();

                let gguf_meta = self
                    .get_gguf_metadata(&model.gguf_path)
                    .as_ref()
                    .ok()
                    .cloned();
                let host_spec = hf::HostSpec {
                    vram_mib: hardware::aggregate_gpu_vram(&self.gpus)
                        .map(|g| g.total_mib)
                        .unwrap_or(0),
                    ram_mib: self.ram.as_ref().map(|r| r.total_mib).unwrap_or(0),
                };
                let resolved_backend = crate::magnitude::resolve_runtime_backend(
                    profile.params.runtime,
                    profile.params.server_mode,
                    gguf_meta.as_ref(),
                    &model.name,
                    model.size_bytes,
                    host_spec,
                    &self.mag_caps,
                )
                .backend;
                let mag_model_id = self
                    .instances
                    .get(&crate::magnitude::MAGNITUDE_PORT)
                    .and_then(|i| i.snapshot.record.magnitude_model_id.as_deref());

                let override_host = if self.connect_use_lan {
                    self.cached_lan_ip.as_deref()
                } else if self.connect_use_router {
                    Some(local_connect_host(&self.config.router.host))
                } else {
                    None
                };
                let override_port = self.connect_use_router.then_some(self.config.router.port);
                let override_key = if self.connect_use_router {
                    Some(self.config.router.api_key.as_str())
                } else {
                    None
                };

                let snippet = crate::clients::generate_client_snippet_for_backend(
                    self.connect_target,
                    &model,
                    &profile,
                    resolved_backend,
                    self.connect_use_router,
                    override_host,
                    override_port,
                    override_key,
                    mag_model_id,
                );
                if resolved_backend == crate::model::RuntimeBackend::Magnitude {
                    ui.colored_label(
                        theme::ACCENT_CYAN,
                        egui::RichText::new(if self.connect_use_router {
                            "Tip: Uncheck 'Use Auto-Model Router' to connect directly to :10100/inference/v1 with zero proxy hop."
                        } else {
                            "Direct Fast Path active: zero proxy hop straight to Magnitude :10100."
                        })
                        .small(),
                    );
                    ui.add_space(4.0);
                }
                ui.strong(&snippet.title);
                ui.weak(&snippet.hint);
                ui.add_space(6.0);

                let mut code_buf = snippet.code.clone();
                ui.add(
                    egui::TextEdit::multiline(&mut code_buf)
                        .font(egui::TextStyle::Monospace)
                        .desired_width(f32::INFINITY)
                        .desired_rows(10)
                        .interactive(true),
                );
                ui.add_space(8.0);
                if ui
                    .button(
                        egui::RichText::new("Copy Configuration")
                            .color(theme::ACCENT_CYAN)
                            .strong(),
                    )
                    .clicked()
                {
                    ctx.copy_text(snippet.code);
                    copied_msg = Some(format!("Copied {} config", self.connect_target.label()));
                }
            },
            |_ui| {},
        );

        self.connect_drawer_open = open;
        if let Some(msg) = copied_msg {
            self.set_toast(msg);
        }
    }

    pub fn refresh_readiness_report(&mut self) {
        let selected_pair = self.selected_model_index().and_then(|idx| {
            let m = self.config.models.get(idx)?;
            let p = m.active_profile()?;
            Some((m, p))
        });
        let running_ports: Vec<u16> = self.instances.keys().copied().collect();
        let report = crate::readiness::evaluate_readiness(
            &self.config,
            &self.llama_caps,
            &self.mag_caps,
            &self.gpus,
            selected_pair.map(|(_, p)| p.params.runtime),
            selected_pair,
            &running_ports,
        );
        self.prerun_report = Some(report);
    }

    pub fn trigger_magnitude_install(&mut self) {
        if self.active_download.is_some() {
            self.set_toast("Another download is already in progress.");
            return;
        }
        let cancel = CancellationToken::new();
        self.active_download = Some(ActiveDownload {
            label: "Fetching Magnitude CLI release...".to_string(),
            status: "Starting...".to_string(),
            downloaded: 0,
            total: 0,
            cancel: cancel.clone(),
        });
        let tx = self.dl_tx.clone();
        let gh_token = {
            let s = self.config.github_token.trim();
            (!s.is_empty()).then(|| s.to_string())
        };
        let binaries_root = crate::store::app_data_dir().join("binaries");
        self.rt.spawn(async move {
            match crate::updater::fetch_latest_magnitude_release(gh_token.as_deref(), false).await {
                Ok(rel) => {
                    crate::updater::download_and_install_magnitude(
                        rel,
                        binaries_root,
                        cancel,
                        tx,
                        || {},
                    )
                    .await;
                }
                Err(e) => {
                    let _ = tx.send(DownloadEvent::Error(format!(
                        "Failed fetching Magnitude release: {e}"
                    )));
                }
            }
        });
    }

    pub fn request_launch_profile(
        &mut self,
        model: ModelEntry,
        profile: LaunchProfile,
        mode: LaunchMode,
    ) {
        let gguf_meta = self
            .get_gguf_metadata(&model.gguf_path)
            .as_ref()
            .ok()
            .cloned();
        let host_spec = hf::HostSpec {
            vram_mib: hardware::aggregate_gpu_vram(&self.gpus)
                .map(|g| g.total_mib)
                .unwrap_or(0),
            ram_mib: self.ram.as_ref().map(|r| r.total_mib).unwrap_or(0),
        };
        let resolved = crate::magnitude::resolve_runtime_backend(
            profile.params.runtime,
            profile.params.server_mode,
            gguf_meta.as_ref(),
            &model.name,
            model.size_bytes,
            host_spec,
            &self.mag_caps,
        );

        // Pre-launch readiness gate for blocking issues (missing llama-server, magnitude/magnitude-acn, GGUF, or :10100 conflict)
        let running_ports: Vec<u16> = self.instances.keys().copied().collect();
        let report = crate::readiness::evaluate_readiness(
            &self.config,
            &self.llama_caps,
            &self.mag_caps,
            &self.gpus,
            Some(resolved.backend),
            Some((&model, &profile)),
            &running_ports,
        );
        if report.has_blocking() {
            self.prerun_report = Some(report);
            self.show_prerun_dialog = true;
            self.set_toast("Setup required before launching — review Pre-Run Readiness Check.");
            return;
        }

        if resolved.backend == crate::model::RuntimeBackend::Magnitude {
            let storage_kind = hardware::detect_storage_kind(&model.gguf_path);
            if storage_kind.is_slow() {
                self.confirm_slow_storage_for_mag = Some((model, profile, mode, storage_kind));
                return;
            }
            self.continue_magnitude_launch(model, profile, mode);
        } else {
            let port = profile.params.port;
            let (webui_config_path, mcp_config_path) = self.sync_active_skills_on_launch(port);
            self.send_cmd(AppCommand::Launch {
                llama_exe: self.config.llama_server_path.clone(),
                model,
                profile,
                mode,
                webui_config_path,
                mcp_config_path,
                caps: self.llama_caps.clone(),
            });
            self.selected_console_port = Some(port);
            self.dock.focus_or_open(ToolWindowId::OutputConsole);
        }
    }

    pub fn start_magnitude_benchmark(
        &mut self,
        model_path: PathBuf,
        model_size_bytes: u64,
        base_params: ServerParams,
        meta: Option<GgufMetadata>,
        host_spec: hf::HostSpec,
    ) {
        let Some(mag_exe) =
            crate::magnitude::detect_magnitude_binary(self.config.magnitude_path.as_deref())
        else {
            self.set_toast("Magnitude CLI is not installed.");
            return;
        };
        let llama_exe = self.config.llama_server_path.clone();
        let cancel = CancellationToken::new();
        let grid = self.bench.mag_grid.clone();
        self.bench.running = true;
        self.bench.current_idx = 0;
        self.bench.total = grid.total_configs(&base_params);
        self.bench.current_label = "Starting Magnitude benchmark...".to_string();
        self.bench.results.clear();
        self.bench.winner_idx = None;
        self.bench.logs.clear();
        self.bench.cancel = Some(cancel.clone());

        let tx = self.bench_tx.clone();
        let ctx = self.egui_ctx.clone();
        self.rt.spawn(async move {
            crate::benchmark::run_magnitude_benchmark_sweep(
                mag_exe,
                llama_exe,
                model_path,
                model_size_bytes,
                base_params,
                meta,
                host_spec,
                grid,
                cancel,
                tx,
                Arc::new(move || ctx.request_repaint()),
            )
            .await;
        });
    }

    fn continue_magnitude_launch(
        &mut self,
        model: ModelEntry,
        profile: LaunchProfile,
        mode: LaunchMode,
    ) {
        let Some(mag_exe) =
            crate::magnitude::detect_magnitude_binary(self.config.magnitude_path.as_deref())
        else {
            self.refresh_readiness_report();
            self.show_prerun_dialog = true;
            return;
        };
        // Warn then stop if any llama-server instance is currently running
        let has_llama = self
            .instances
            .values()
            .any(|i| i.snapshot.record.backend == crate::model::RuntimeBackend::LlamaServer);
        if has_llama {
            self.confirm_stop_llama_for_mag = Some((model, profile, mode));
            return;
        }
        self.send_cmd(AppCommand::LaunchMagnitude {
            mag_exe,
            model,
            profile,
            mode,
        });
        self.selected_console_port = Some(crate::magnitude::MAGNITUDE_PORT);
        self.dock.focus_or_open(ToolWindowId::OutputConsole);
    }

    fn draw_confirm_slow_storage_modal(&mut self, ctx: &egui::Context) {
        let Some((model, profile, mode, kind)) = self.confirm_slow_storage_for_mag.clone() else {
            return;
        };
        let mut close = false;
        let mut proceed = false;
        egui::Window::new("Slow Storage Detected for Magnitude")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
            .show(ctx, |ui| {
                ui.set_max_width(440.0);
                ui.colored_label(
                    theme::ACCENT_AMBER,
                    format!(
                        "'{}' appears to be stored on {} ({}).",
                        model.name,
                        kind.label(),
                        model.gguf_path.display()
                    ),
                );
                ui.add_space(6.0);
                ui.label(
                    "Magnitude SSD expert streaming requires fast NVMe/SSD random reads. Running from an HDD or network share will cause severe token generation slowdown.",
                );
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    if ui
                        .button(
                            egui::RichText::new("Launch Anyway")
                                .color(theme::ACCENT_AMBER)
                                .strong(),
                        )
                        .clicked()
                    {
                        proceed = true;
                        close = true;
                    }
                    if ui.button("Cancel").clicked() {
                        close = true;
                    }
                });
            });
        if close {
            self.confirm_slow_storage_for_mag = None;
        }
        if proceed {
            self.continue_magnitude_launch(model, profile, mode);
        }
    }

    fn draw_confirm_stop_llama_modal(&mut self, ctx: &egui::Context) {
        let Some((model, profile, mode)) = self.confirm_stop_llama_for_mag.clone() else {
            return;
        };
        let mut close = false;
        let mut proceed = false;
        egui::Window::new("Stop Running llama-server?")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
            .show(ctx, |ui| {
                ui.set_max_width(420.0);
                ui.label(
                    "One or more llama-server instances are currently using VRAM. Stop them before launching Magnitude CLI?",
                );
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    if ui
                        .button(
                            egui::RichText::new("Stop llama-server & Launch Magnitude")
                                .color(theme::ACCENT_CYAN)
                                .strong(),
                        )
                        .clicked()
                    {
                        proceed = true;
                        close = true;
                    }
                    if ui.button("Cancel").clicked() {
                        close = true;
                    }
                });
            });
        if proceed {
            self.send_cmd(AppCommand::StopAll { done: None });
            if let Some(mag_exe) =
                crate::magnitude::detect_magnitude_binary(self.config.magnitude_path.as_deref())
            {
                self.send_cmd(AppCommand::LaunchMagnitude {
                    mag_exe,
                    model,
                    profile,
                    mode,
                });
                self.selected_console_port = Some(crate::magnitude::MAGNITUDE_PORT);
                self.dock.focus_or_open(ToolWindowId::OutputConsole);
            }
        }
        if close {
            self.confirm_stop_llama_for_mag = None;
        }
    }

    fn draw_prerun_readiness_dialog(&mut self, ctx: &egui::Context) {
        if !self.show_prerun_dialog {
            return;
        }
        let mut open = self.show_prerun_dialog;
        let mut install_mag = false;
        let mut check_llama = false;
        let mut recheck = false;
        egui::Window::new("Pre-Run Readiness Check")
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .default_width(560.0)
            .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
            .show(ctx, |ui| {
                if let Some(ref report) = self.prerun_report {
                    for item in &report.items {
                        let (icon, col) = match item.status {
                            crate::readiness::ReadinessStatus::Ready => ("OK", theme::ACCENT_GREEN),
                            crate::readiness::ReadinessStatus::OptionalMissing => ("OPT", theme::ACCENT_AMBER),
                            crate::readiness::ReadinessStatus::Blocking => ("REQ", theme::ACCENT_RED),
                        };
                        ui.horizontal(|ui| {
                            ui.colored_label(col, egui::RichText::new(format!("[{icon}]")).strong());
                            ui.weak(format!("[{}]", item.category));
                            ui.strong(item.label);
                            ui.weak(format!("— {}", item.detail));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                match item.action {
                                    crate::readiness::ReadinessAction::DownloadLlamaCpp => {
                                        if ui.small_button("Download...").clicked() {
                                            check_llama = true;
                                        }
                                    }
                                    crate::readiness::ReadinessAction::DownloadMagnitude => {
                                        if ui.small_button("Install CLI...").clicked() {
                                            install_mag = true;
                                        }
                                    }
                                    crate::readiness::ReadinessAction::OpenSettings => {
                                        if ui.small_button("Settings...").clicked() {
                                            check_llama = true;
                                        }
                                    }
                                    _ => {}
                                }
                            });
                        });
                    }
                } else {
                    ui.weak("Evaluating environment...");
                }
                ui.add_space(10.0);
                ui.separator();
                ui.horizontal(|ui| {
                    if ui
                        .checkbox(
                            &mut self.config.skip_prerun_check_on_startup,
                            "Don't auto-show on startup",
                        )
                        .changed()
                    {
                        self.save_config_quiet();
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("Recheck All").clicked() {
                            recheck = true;
                        }
                    });
                });
            });
        self.show_prerun_dialog = open;
        if check_llama {
            self.active_view = WorkspaceView::Settings;
            self.trigger_release_check();
            self.show_prerun_dialog = false;
        }
        if install_mag {
            self.trigger_magnitude_install();
        }
        if recheck {
            self.send_cmd(AppCommand::RefreshDevices {
                llama_exe: self.config.llama_server_path.clone(),
            });
            self.send_cmd(AppCommand::RefreshMagnitude {
                mag_override: self.config.magnitude_path.clone(),
            });
            self.refresh_readiness_report();
        }
    }
}

impl eframe::App for LlamaLauncherApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        theme::paint_ambient_backdrop(ctx);
        self.drain_events();

        // Flush debounced config saves (prevents disk thrashing while typing in Settings)
        if let Some(due) = self.pending_config_save_at {
            if Instant::now() >= due {
                self.save_config_quiet();
                self.refresh_opencode_registered();
            } else {
                ctx.request_repaint_after(Duration::from_millis(250));
            }
        }

        // System tray menu actions & close-to-tray interception
        if let Some(ref tray) = self.tray {
            if let Some(act) = tray.poll_action() {
                match act {
                    #[cfg(any(windows, target_os = "macos", feature = "linux-tray"))]
                    crate::tray::TrayAction::ShowWindow => {
                        ctx.send_viewport_cmd(egui::ViewportCommand::Visible(true));
                        ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
                    }
                    #[cfg(any(windows, target_os = "macos", feature = "linux-tray"))]
                    crate::tray::TrayAction::StopAll => {
                        self.send_cmd(AppCommand::StopAll { done: None });
                        self.stop_router();
                    }
                    #[cfg(any(windows, target_os = "macos", feature = "linux-tray"))]
                    crate::tray::TrayAction::Quit => {
                        self.tray_quit_requested = true;
                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                }
            }
            if self.config.minimize_to_tray
                && !self.tray_quit_requested
                && ctx.input(|i| i.viewport().close_requested())
            {
                ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
                ctx.send_viewport_cmd(egui::ViewportCommand::Visible(false));
            }
        }

        // Drag-and-drop .gguf files anywhere onto the window
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| f.path.clone())
                .collect()
        });
        if !dropped.is_empty() {
            self.handle_dropped_files(dropped);
        }

        // Expire toast after 5s
        if let Some((_, ts)) = &self.toast {
            if ts.elapsed() > Duration::from_secs(5) {
                self.toast = None;
            }
        }

        self.sync_monitor_poller();
        self.draw_top_bar(ctx);

        // First-Run Setup Banner when llama-server binary is not yet found on disk or PATH
        if self.resolved_llama_exe.is_none() && self.active_view == WorkspaceView::Models {
            egui::TopBottomPanel::top("first_run_setup_banner")
                .frame(
                    egui::Frame::new()
                        .fill(egui::Color32::from_rgb(48, 38, 22))
                        .inner_margin(egui::Margin::symmetric(12, 6))
                        .stroke(egui::Stroke::new(1.0_f32, theme::ACCENT_AMBER)),
                )
                .show(ctx, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.colored_label(
                            theme::ACCENT_AMBER,
                            egui::RichText::new(format!(
                                "Setup needed: '{}' was not found on disk or PATH.",
                                self.config.llama_server_path.display()
                            ))
                            .strong(),
                        );
                        if ui
                            .small_button(
                                egui::RichText::new("Download llama.cpp Binary")
                                    .color(theme::ACCENT_GREEN)
                                    .strong(),
                            )
                            .clicked()
                        {
                            self.active_view = WorkspaceView::Settings;
                            self.trigger_release_check();
                        }
                        if ui.small_button("Locate Existing Binary...").clicked() {
                            let dlg = rfd::FileDialog::new();
                            #[cfg(windows)]
                            let dlg = dlg.add_filter("Executable", &["exe"]);
                            if let Some(p) = dlg.pick_file() {
                                let label = store::infer_install_label(&p);
                                let (tag, backend) = store::infer_tag_and_backend(&p);
                                self.config.llama_installations.retain(|i| i.path != p);
                                self.config.llama_installations.push(LlamaInstallation::new(
                                    label,
                                    p.clone(),
                                    tag,
                                    backend,
                                ));
                                self.select_llama_installation(p);
                                self.set_toast("Configured llama-server binary");
                            }
                        }
                    });
                });
        }

        // Visual Studio 2026 Dynamic Status Bar (#007ACC Ready | #68217A Running | #CA5100 Busy)
        let active_hf = self.has_active_hf_download();
        let status_bg = if self.bench.running || self.active_download.is_some() || active_hf {
            theme::ACCENT_ORANGE
        } else if !self.instances.is_empty() {
            theme::ACCENT_PURPLE
        } else {
            theme::ACCENT_BLUE
        };
        let status_frame = egui::Frame::new()
            .fill(status_bg)
            .inner_margin(egui::Margin::symmetric(10, 4));
        egui::TopBottomPanel::bottom("status_bar")
            .frame(status_frame)
            .show(ctx, |ui| {
                // Blend progress bar tracks smoothly into the VS accent status bar
                ui.visuals_mut().extreme_bg_color =
                    egui::Color32::from_rgba_unmultiplied(0, 0, 0, 70);
                ui.horizontal(|ui| {
                    let msg_text = if let Some((msg, _)) = &self.toast {
                        msg.clone()
                    } else if let Some(dl) = &self.active_download {
                        dl.status.clone()
                    } else if let Some(job) = self
                        .hf_ui
                        .jobs
                        .iter()
                        .find(|j| matches!(j.record.status, DownloadJobStatus::Downloading))
                    {
                        let pct = if job.record.total_bytes > 0 {
                            (job.record.downloaded_bytes as f64 / job.record.total_bytes as f64)
                                * 100.0
                        } else {
                            0.0
                        };
                        let mb_s = job.speed_bps / (1024.0 * 1024.0);
                        format!(
                            "Downloading {} ({}x): {:.0}% | {:.1} MB/s",
                            job.record.repo_id, job.record.connections, pct, mb_s
                        )
                    } else if self.bench.running {
                        format!(
                            "Benchmarking {}/{}: {}",
                            self.bench.current_idx, self.bench.total, self.bench.current_label
                        )
                    } else if !self.instances.is_empty() {
                        format!("Running {} llama-server instance(s)", self.instances.len())
                    } else {
                        "Ready".to_string()
                    };
                    ui.label(egui::RichText::new(msg_text).color(egui::Color32::WHITE));

                    // Right-aligned System Telemetry strip (Readiness + Monitor toggle + RAM + VRAM + GPU status)
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let ready_badge = self
                            .prerun_report
                            .as_ref()
                            .map(|r| r.summary_badge())
                            .unwrap_or("Readiness");
                        if ui
                            .small_button(
                                egui::RichText::new(ready_badge).color(egui::Color32::WHITE),
                            )
                            .on_hover_text("Open Pre-Run Readiness Check (runtimes, CLI, libs, storage & ports)")
                            .clicked()
                        {
                            self.refresh_readiness_report();
                            self.show_prerun_dialog = true;
                        }
                        let mon_open = self.dock.is_open(ToolWindowId::ResourceMonitor);
                        let mon_lbl = if mon_open && self.monitor_enabled {
                            "● Monitor"
                        } else {
                            "Monitor"
                        };
                        if ui
                            .small_button(egui::RichText::new(mon_lbl).color(egui::Color32::WHITE))
                            .on_hover_text(
                                "Toggle Hybrid Offload Monitor (on-demand; 0% CPU polling when closed/off)",
                            )
                            .clicked()
                        {
                            self.dock.toggle_open(ToolWindowId::ResourceMonitor);
                            if self.dock.is_open(ToolWindowId::ResourceMonitor) {
                                self.dock.focus_or_open(ToolWindowId::ResourceMonitor);
                            }
                            self.sync_monitor_poller();
                        }
                        if let Some(r) = &self.ram {
                            let frac = r.usage_fraction();
                            ui.add(
                                egui::ProgressBar::new(frac)
                                    .desired_width(132.0)
                                    .fill(egui::Color32::from_rgba_unmultiplied(255, 255, 255, 75))
                                    .text(format!(
                                        "RAM {:.1}/{:.0} GB",
                                        r.used_mib as f64 / 1024.0,
                                        r.total_mib as f64 / 1024.0
                                    )),
                            );
                        }

                        if let Some(g) = hardware::aggregate_gpu_vram(&self.gpus) {
                            let frac = g.usage_fraction();
                            let hover = self
                                .gpus
                                .iter()
                                .map(|gpu| {
                                    format!(
                                        "GPU {}: {} — {}/{} MiB ({} free)",
                                        gpu.index, gpu.name, gpu.used_mib, gpu.total_mib, gpu.free_mib
                                    )
                                })
                                .collect::<Vec<_>>()
                                .join("\n");
                            ui.add(
                                egui::ProgressBar::new(frac)
                                    .desired_width(175.0)
                                    .fill(egui::Color32::from_rgba_unmultiplied(255, 255, 255, 85))
                                    .text(format!(
                                        "VRAM {}/{} MiB",
                                        g.used_mib, g.total_mib
                                    )),
                            )
                            .on_hover_text(hover);
                        }

                        match &self.devices {
                            Ok(devs) if !devs.is_empty() => {
                                ui.label(
                                    egui::RichText::new(format!("GPU OK ({})", devs.len()))
                                        .color(egui::Color32::WHITE),
                                )
                                .on_hover_text(devs.join("\n"));
                            }
                            Ok(_) => {
                                ui.label(
                                    egui::RichText::new("CPU Only")
                                        .color(egui::Color32::from_rgb(255, 220, 130)),
                                );
                            }
                            Err(e) => {
                                ui.label(
                                    egui::RichText::new("Check binary")
                                        .color(egui::Color32::from_rgb(255, 220, 130)),
                                )
                                .on_hover_text(e);
                            }
                        }

                        if self.dirty {
                            ui.label(
                                egui::RichText::new("Modified")
                                    .color(egui::Color32::from_rgb(255, 235, 140))
                                    .strong(),
                            );
                        }
                    });
                });
            });

        // --- Workspace Body: Separate clean views for Models (VS Dock IDE) | Skills | Settings ---
        if self.active_view != WorkspaceView::Models {
            egui::CentralPanel::default()
                .frame(
                    egui::Frame::new()
                        .fill(theme::BG_CANVAS)
                        .inner_margin(egui::Margin::same(12)),
                )
                .show(ctx, |ui| match self.active_view {
                    WorkspaceView::Skills => skills_view::draw_skills_view(self, ui),
                    WorkspaceView::Catalog => hf_view::draw_hf_view(self, ui),
                    WorkspaceView::Settings => self.draw_settings(ui),
                    WorkspaceView::Models => {}
                });
        } else {
        // --- Visual Studio 2026 Edge Auto-Hide Rails (Unpinned Tool Windows) ---
        let mut rail_clicked_this_frame = false;
        let left_rail = self.dock.ids_on_side(DockSide::Left, PanelMode::AutoHide);
        if !left_rail.is_empty() {
            egui::SidePanel::left("vs_left_rail")
                .resizable(false)
                .exact_width(38.0)
                .frame(dock::rail_frame())
                .show(ctx, |ui| {
                    ui.vertical_centered(|ui| {
                        for id in left_rail {
                            let active = self.dock.active_flyout == Some(id);
                            if dock::draw_rail_icon_button(ui, id, active).clicked() {
                                self.dock.active_flyout = if active { None } else { Some(id) };
                                rail_clicked_this_frame = true;
                            }
                            ui.add_space(4.0);
                        }
                    });
                });
        }

        let right_rail = self.dock.ids_on_side(DockSide::Right, PanelMode::AutoHide);
        if !right_rail.is_empty() {
            egui::SidePanel::right("vs_right_rail")
                .resizable(false)
                .exact_width(38.0)
                .frame(dock::rail_frame())
                .show(ctx, |ui| {
                    ui.vertical_centered(|ui| {
                        for id in right_rail {
                            let active = self.dock.active_flyout == Some(id);
                            if dock::draw_rail_icon_button(ui, id, active).clicked() {
                                self.dock.active_flyout = if active { None } else { Some(id) };
                                rail_clicked_this_frame = true;
                            }
                            ui.add_space(4.0);
                        }
                    });
                });
        }

        let bottom_rail = self.dock.ids_on_side(DockSide::Bottom, PanelMode::AutoHide);
        if !bottom_rail.is_empty() {
            egui::TopBottomPanel::bottom("vs_bottom_rail")
                .resizable(false)
                .frame(dock::rail_frame())
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        for id in bottom_rail {
                            let active = self.dock.active_flyout == Some(id);
                            if dock::draw_rail_icon_button(ui, id, active).clicked() {
                                self.dock.active_flyout = if active { None } else { Some(id) };
                                rail_clicked_this_frame = true;
                            }
                        }
                    });
                });
        }

        // --- Visual Studio 2026 Pinned Docked Tool Windows (Grouped Tabbed Docks per Side) ---
        let mut pending_actions: Vec<(ToolWindowId, dock::ToolHeaderAction)> = Vec::new();

        let left_pinned = self.dock.ids_on_side(DockSide::Left, PanelMode::Pinned);
        if let Some(active_id) = self.dock.active_for_side(DockSide::Left) {
            let default_w = self.dock.get(active_id).map(|w| w.size).unwrap_or(275.0);
            let resp = egui::SidePanel::left("vs_dock_left_group")
                .resizable(true)
                .default_width(default_w)
                .min_width(210.0)
                .frame(theme::dock_container_frame())
                .show(ctx, |ui| {
                    let act = dock::draw_tool_window_header(
                        ui,
                        active_id.title(),
                        PanelMode::Pinned,
                        DockSide::Left,
                    );
                    if act != dock::ToolHeaderAction::None {
                        pending_actions.push((active_id, act));
                    }
                    if left_pinned.len() > 1 {
                        egui::Frame::new()
                            .fill(theme::VS_CHROME)
                            .inner_margin(egui::Margin::symmetric(6, 2))
                            .show(ui, |ui| {
                                ui.horizontal_wrapped(|ui| {
                                    for &tid in &left_pinned {
                                        if ui
                                            .selectable_label(
                                                tid == active_id,
                                                tid.short_rail_label(),
                                            )
                                            .clicked()
                                        {
                                            self.dock.set_active_for_side(DockSide::Left, tid);
                                        }
                                    }
                                });
                            });
                    }
                    egui::Frame::new()
                        .inner_margin(egui::Margin::same(8))
                        .show(ui, |ui| {
                            self.draw_tool_window_body(active_id, ui);
                        });
                });
            let ptr_down = ctx.input(|i| i.pointer.primary_down());
            self.dock
                .update_side_size(DockSide::Left, resp.response.rect.width(), ptr_down);
        }

        let right_pinned = self.dock.ids_on_side(DockSide::Right, PanelMode::Pinned);
        if let Some(active_id) = self.dock.active_for_side(DockSide::Right) {
            let default_w = self.dock.get(active_id).map(|w| w.size).unwrap_or(290.0);
            let resp = egui::SidePanel::right("vs_dock_right_group")
                .resizable(true)
                .default_width(default_w)
                .min_width(220.0)
                .frame(theme::dock_container_frame())
                .show(ctx, |ui| {
                    let act = dock::draw_tool_window_header(
                        ui,
                        active_id.title(),
                        PanelMode::Pinned,
                        DockSide::Right,
                    );
                    if act != dock::ToolHeaderAction::None {
                        pending_actions.push((active_id, act));
                    }
                    if right_pinned.len() > 1 {
                        egui::Frame::new()
                            .fill(theme::VS_CHROME)
                            .inner_margin(egui::Margin::symmetric(6, 2))
                            .show(ui, |ui| {
                                ui.horizontal_wrapped(|ui| {
                                    for &tid in &right_pinned {
                                        if ui
                                            .selectable_label(
                                                tid == active_id,
                                                tid.short_rail_label(),
                                            )
                                            .clicked()
                                        {
                                            self.dock.set_active_for_side(DockSide::Right, tid);
                                        }
                                    }
                                });
                            });
                    }
                    egui::Frame::new()
                        .inner_margin(egui::Margin::same(8))
                        .show(ui, |ui| {
                            self.draw_tool_window_body(active_id, ui);
                        });
                });
            let ptr_down = ctx.input(|i| i.pointer.primary_down());
            self.dock
                .update_side_size(DockSide::Right, resp.response.rect.width(), ptr_down);
        }

        let bottom_pinned = self.dock.ids_on_side(DockSide::Bottom, PanelMode::Pinned);
        if let Some(active_id) = self.dock.active_for_side(DockSide::Bottom) {
            let default_h = self.dock.get(active_id).map(|w| w.size).unwrap_or(195.0);
            let resp = egui::TopBottomPanel::bottom("vs_dock_bottom_group")
                .resizable(true)
                .default_height(default_h)
                .min_height(130.0)
                .frame(theme::dock_container_frame())
                .show(ctx, |ui| {
                    let act = dock::draw_tool_window_header(
                        ui,
                        active_id.title(),
                        PanelMode::Pinned,
                        DockSide::Bottom,
                    );
                    if act != dock::ToolHeaderAction::None {
                        pending_actions.push((active_id, act));
                    }
                    if bottom_pinned.len() > 1 {
                        egui::Frame::new()
                            .fill(theme::VS_CHROME)
                            .inner_margin(egui::Margin::symmetric(6, 2))
                            .show(ui, |ui| {
                                ui.horizontal_wrapped(|ui| {
                                    for &tid in &bottom_pinned {
                                        if ui
                                            .selectable_label(tid == active_id, tid.title())
                                            .clicked()
                                        {
                                            self.dock.set_active_for_side(DockSide::Bottom, tid);
                                        }
                                    }
                                });
                            });
                    }
                    egui::Frame::new()
                        .inner_margin(egui::Margin::same(8))
                        .show(ui, |ui| {
                            self.draw_tool_window_body(active_id, ui);
                        });
                });
            let ptr_down = ctx.input(|i| i.pointer.primary_down());
            self.dock
                .update_side_size(DockSide::Bottom, resp.response.rect.height(), ptr_down);
        }

        // --- Visual Studio 2026 Central Document Tab Well (Flush Edge-to-Edge) ---
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(theme::BG_CANVAS).inner_margin(egui::Margin::ZERO))
            .show(ctx, |ui| {
                // Flush Document Tab Strip
                egui::Frame::new()
                    .fill(theme::VS_CHROME)
                    .stroke(egui::Stroke::new(1.0_f32, theme::VS_BORDER))
                    .inner_margin(egui::Margin {
                        left: 6,
                        right: 6,
                        top: 4,
                        bottom: 0,
                    })
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 2.0;
                            theme::pill_tab(
                                ui,
                                &mut self.active_tab,
                                AppTab::Editor,
                                "Profile Editor",
                            );
                            let bench_lbl = if self.bench.running {
                                format!(
                                    "Benchmark {}/{}",
                                    self.bench.current_idx, self.bench.total
                                )
                            } else {
                                "Benchmark".to_string()
                            };
                            theme::pill_tab(
                                ui,
                                &mut self.active_tab,
                                AppTab::Benchmark,
                                bench_lbl,
                            );
                        });
                    });

                egui::Frame::new()
                    .inner_margin(egui::Margin::same(10))
                    .show(ui, |ui| match self.active_tab {
                        AppTab::Editor => editor::draw_editor(self, ui),
                        AppTab::Benchmark => benchmark_view::draw_benchmark_view(self, ui),
                    });
            });

        // --- Visual Studio 2026 Auto-Hide Flyout Overlay (dismisses on Esc or outside click) ---
        if let Some(fly_id) = self.dock.active_flyout {
            if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
                self.dock.active_flyout = None;
            } else if let Some(st) = self.dock.get(fly_id).cloned() {
                let screen = ctx.screen_rect();
                let (align, offset, max_size) = match st.side {
                    DockSide::Left => (
                        egui::Align2::LEFT_TOP,
                        egui::vec2(42.0, 68.0),
                        egui::vec2(310.0, (screen.height() - 120.0).max(240.0)),
                    ),
                    DockSide::Right => (
                        egui::Align2::RIGHT_TOP,
                        egui::vec2(-42.0, 68.0),
                        egui::vec2(330.0, (screen.height() - 120.0).max(240.0)),
                    ),
                    DockSide::Bottom => (
                        egui::Align2::CENTER_BOTTOM,
                        egui::vec2(0.0, -56.0),
                        egui::vec2((screen.width() - 140.0).max(400.0), 240.0),
                    ),
                };
                let area_resp = egui::Area::new(egui::Id::new(("vs_flyout", fly_id)))
                    .order(egui::Order::Foreground)
                    .anchor(align, offset)
                    .show(ctx, |ui| {
                        dock::flyout_frame().show(ui, |ui| {
                            ui.set_min_size(max_size);
                            ui.set_max_size(max_size);
                            let act = dock::draw_tool_window_header(
                                ui,
                                fly_id.title(),
                                PanelMode::AutoHide,
                                st.side,
                            );
                            if act != dock::ToolHeaderAction::None {
                                pending_actions.push((fly_id, act));
                            }
                            ui.add_space(4.0);
                            self.draw_tool_window_body(fly_id, ui);
                        });
                    });
                // Collapse flyout if user clicks outside of it (and didn't just click the rail)
                if !rail_clicked_this_frame {
                    let clicked_outside = ctx.input(|i| {
                        i.pointer.primary_clicked()
                            && i.pointer
                                .interact_pos()
                                .is_some_and(|p| !area_resp.response.rect.contains(p))
                    });
                    if clicked_outside {
                        self.dock.active_flyout = None;
                    }
                }
            }
        }

        // --- Visual Studio 2026 Undocked Floating Tool Windows ---
        for float_id in self.dock.floating_ids() {
            let side = self
                .dock
                .get(float_id)
                .map(|w| w.side)
                .unwrap_or(DockSide::Left);
            let mut open = true;
            egui::Window::new(float_id.title())
                .id(egui::Id::new(("vs_floating", float_id)))
                .open(&mut open)
                .resizable(true)
                .default_size([460.0, 360.0])
                .show(ctx, |ui| {
                    let act = dock::draw_tool_window_header(
                        ui,
                        float_id.title(),
                        PanelMode::Floating,
                        side,
                    );
                    if act != dock::ToolHeaderAction::None {
                        pending_actions.push((float_id, act));
                    }
                    ui.add_space(4.0);
                    self.draw_tool_window_body(float_id, ui);
                });
            if !open {
                pending_actions.push((float_id, dock::ToolHeaderAction::Close));
            }
        }

        for (id, act) in pending_actions {
            dock::apply_header_action(&mut self.dock, id, act);
        }

        // Visual Studio 2026 drag-and-drop dock guides & drop handler
        dock::handle_drag_drop_overlay(ctx, &mut self.dock);
        }

        // Global right-edge Skill Loaded Checker drawer (accessible from both Skills & Output Console)
        if self.skills_ui.check_drawer_open {
            skills_view::draw_skill_check_drawer(self, ctx);
        }
        if self.connect_drawer_open {
            self.draw_connect_client_drawer(ctx);
        }

        // Hover overlay when dragging files over the window
        if ctx.input(|i| !i.raw.hovered_files.is_empty()) {
            let screen_rect = ctx.screen_rect();
            let painter = ctx.layer_painter(egui::LayerId::new(
                egui::Order::Foreground,
                egui::Id::new("drop_overlay"),
            ));
            painter.rect_filled(screen_rect, 0.0, egui::Color32::from_black_alpha(150));
            painter.text(
                screen_rect.center(),
                egui::Align2::CENTER_CENTER,
                "Drop .gguf model or mmproj file to import",
                egui::FontId::proportional(22.0),
                egui::Color32::from_rgb(130, 225, 160),
            );
        }

        self.draw_prerun_readiness_dialog(ctx);
        self.draw_confirm_slow_storage_modal(ctx);
        self.draw_confirm_stop_llama_modal(ctx);

        if self.toast.is_some() {
            ctx.request_repaint_after(Duration::from_secs(2));
        }
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.dock.save();
        if self.dirty || self.pending_config_save_at.is_some() {
            let _ = store::save_config(&self.config);
        }
        if let Some(tok) = &self.bench.cancel {
            tok.cancel();
        }
        if let Some(tok) = self.router_cancel.take() {
            tok.cancel();
        }
        if let Some(tok) = self.quick_test_cancel.take() {
            tok.cancel();
        }
        if let Some(dl) = &self.active_download {
            dl.cancel.cancel();
        }
        for job in &mut self.hf_ui.jobs {
            if let Some(tok) = job.cancel.take() {
                tok.cancel();
            }
            if matches!(
                job.record.status,
                DownloadJobStatus::Downloading | DownloadJobStatus::Queued
            ) {
                job.record.status = DownloadJobStatus::Paused;
            }
        }
        self.persist_hf_downloads();
        self.send_cmd(AppCommand::ShutdownManaged);
        std::thread::sleep(Duration::from_millis(150));
    }
}

/// Lightweight Task Manager-style filled area chart using `egui::Painter`.
/// Zero extra crate dependencies and zero allocations when empty.
fn draw_area_chart(
    ui: &mut egui::Ui,
    title: &str,
    values: &[f32],
    color: egui::Color32,
    height: f32,
) {
    ui.horizontal(|ui| {
        ui.colored_label(color, egui::RichText::new(title).size(11.5).strong());
    });
    let width = ui.available_width().max(80.0);
    let (rect, _) = ui.allocate_exact_size(egui::vec2(width, height), egui::Sense::hover());
    let painter = ui.painter_at(rect);

    // Background + subtle Task Manager grid lines
    painter.rect_filled(rect, 3.0, egui::Color32::from_rgb(18, 20, 26));
    painter.rect_stroke(
        rect,
        3.0,
        egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 70)),
        egui::StrokeKind::Inside,
    );
    let grid_col = egui::Color32::from_rgba_unmultiplied(255, 255, 255, 16);
    for frac in [0.25_f32, 0.5, 0.75] {
        let y = rect.max.y - rect.height() * frac;
        painter.line_segment(
            [egui::pos2(rect.min.x, y), egui::pos2(rect.max.x, y)],
            egui::Stroke::new(1.0_f32, grid_col),
        );
    }

    if values.len() < 2 {
        return;
    }

    let step = rect.width() / (values.len() - 1).max(1) as f32;
    let fill_col = egui::Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 48);
    let line_pts: Vec<egui::Pos2> = values
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let x = rect.min.x + i as f32 * step;
            let y = rect.max.y - v.clamp(0.0, 1.0) * (rect.height() - 2.0) - 1.0;
            egui::pos2(x, y)
        })
        .collect();

    // Fill area with a single egui::Mesh (zero per-segment heap allocations)
    let mut mesh = egui::Mesh::default();
    let n = line_pts.len();
    mesh.vertices.reserve(n * 2);
    mesh.indices.reserve((n - 1) * 6);
    for &p in &line_pts {
        mesh.colored_vertex(p, fill_col);
        mesh.colored_vertex(egui::pos2(p.x, rect.max.y), fill_col);
    }
    for i in 0..(n as u32 - 1) {
        let base = i * 2;
        mesh.add_triangle(base, base + 2, base + 1);
        mesh.add_triangle(base + 1, base + 2, base + 3);
    }
    painter.add(egui::Shape::mesh(mesh));
    painter.add(egui::Shape::line(line_pts, egui::Stroke::new(1.5_f32, color)));
}
