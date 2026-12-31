mod actions;
mod connect_drawer;
mod downloads_panel;
mod events;
mod modals;
mod monitor_view;
mod notifications;
mod settings_view;
mod top_bar;
mod workspace;
pub mod benchmark_view;
pub mod console;
pub mod dock;
pub mod editor;
pub mod hf_view;
pub mod sidebar;
pub mod skills_view;
pub mod theme;

use crate::benchmark::{BenchEvent, BenchmarkGrid, BenchmarkRunResult};
use crate::gguf::{self, GgufMetadata};
use crate::hardware::{self, GpuInfo, RamInfo};
use crate::hf::{
    self, DownloadJobRecord, DownloadJobStatus, HfCategoryFilter, HfDownloadEvent, HfGgufItem,
    HfModelSummary, HfSortMode,
};
use crate::model::{AppConfig, LaunchMode, LaunchProfile, ModelEntry};
use crate::opencode;
use crate::server::{InstanceSnapshot, ServerEvent, SlotTelemetry};
use crate::skills::{
    self, InstallTarget, OnlineSkillItem, OnlineSkillSource, SkillEntry, SkillVerificationReport,
};
use crate::store;
use crate::ui::dock::DockLayout;
use crate::updater::{DownloadEvent, LlamaReleaseInfo};
use eframe::egui;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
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
    ShutdownManaged {
        done: Option<oneshot::Sender<()>>,
    },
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
    HfReadme(Result<hf::HfReadmeDoc, String>),
    HfReadmeImage {
        repo_id: String,
        url: String,
        result: Result<hf::DecodedReadmeImage, String>,
    },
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

pub enum ReadmeImageState {
    Loading,
    Ready(egui::TextureHandle, [usize; 2]),
    Failed,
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
    pub repo_readme: Option<Result<hf::HfReadmeDoc, String>>,
    pub fetching_readme: bool,
    pub readme_images: HashMap<String, ReadmeImageState>,
    pub readme_show_full: bool,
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

    // Centralized Download Manager & Notification Center state
    pub latest_release: Option<Result<LlamaReleaseInfo, String>>,
    pub checking_release: bool,
    pub selected_asset_idx: usize,
    pub binary_downloads: Vec<downloads_panel::BinaryDownloadJob>,
    pub next_binary_dl_id: u64,
    pub downloads_drawer_open: bool,
    pub downloads_filter: downloads_panel::DownloadFilter,
    pub notifications: notifications::NotificationCenterState,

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
            binary_downloads: Vec::new(),
            next_binary_dl_id: 1,
            downloads_drawer_open: false,
            downloads_filter: downloads_panel::DownloadFilter::All,
            notifications: notifications::NotificationCenterState::default(),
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
                readme_images: HashMap::new(),
                readme_show_full: false,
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

    pub fn resolve_profile_runtime(
        &mut self,
        model: &ModelEntry,
        profile: &LaunchProfile,
    ) -> crate::magnitude::ResolvedRuntime {
        let gguf_meta = self.get_gguf_metadata(&model.gguf_path).as_ref().ok().cloned();
        let host_spec = hf::HostSpec {
            vram_mib: hardware::aggregate_gpu_vram(&self.gpus)
                .map(|g| g.total_mib)
                .unwrap_or(0),
            ram_mib: self.ram.as_ref().map(|r| r.total_mib).unwrap_or(0),
        };
        crate::magnitude::resolve_runtime_backend(
            profile.params.runtime,
            profile.params.server_mode,
            gguf_meta.as_ref(),
            &model.name,
            model.size_bytes,
            host_spec,
            &self.mag_caps,
        )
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


    pub fn notify(
        &mut self,
        level: notifications::NotificationLevel,
        category: notifications::NotificationCategory,
        msg: impl Into<String>,
    ) {
        let s = msg.into();
        self.notifications.push(level, category, s.clone());
        self.toast = Some((s, Instant::now()));
    }

    pub fn set_toast(&mut self, msg: impl Into<String>) {
        let s = msg.into();
        let (level, category) = notifications::infer_notification_meta(&s);
        self.notify(level, category, s);
    }

    pub fn open_downloads_drawer(&mut self) {
        self.notifications.drawer_open = false;
        self.connect_drawer_open = false;
        self.skills_ui.check_drawer_open = false;
        self.downloads_drawer_open = true;
    }

    pub fn toggle_downloads_drawer(&mut self) {
        if self.downloads_drawer_open {
            self.downloads_drawer_open = false;
        } else {
            self.open_downloads_drawer();
        }
    }

    pub fn open_notifications_drawer(&mut self) {
        self.downloads_drawer_open = false;
        self.connect_drawer_open = false;
        self.skills_ui.check_drawer_open = false;
        self.notifications.drawer_open = true;
    }

    pub fn toggle_notifications_drawer(&mut self) {
        if self.notifications.drawer_open {
            self.notifications.drawer_open = false;
        } else {
            self.open_notifications_drawer();
        }
    }

    pub fn has_active_binary_download_of(
        &self,
        kind: downloads_panel::BinaryDownloadKind,
    ) -> bool {
        self.binary_downloads
            .iter()
            .any(|b| b.kind == kind && b.status.is_active())
    }

    pub fn active_download_count(&self) -> usize {
        let bin_active = self
            .binary_downloads
            .iter()
            .filter(|b| b.status.is_active())
            .count();
        let hf_active = self
            .hf_ui
            .jobs
            .iter()
            .filter(|j| {
                matches!(
                    j.record.status,
                    DownloadJobStatus::Downloading | DownloadJobStatus::Queued
                )
            })
            .count();
        bin_active + hf_active
    }

    pub fn aggregate_download_speed_bps(&self) -> f64 {
        let bin_bps: f64 = self
            .binary_downloads
            .iter()
            .filter(|b| matches!(b.status, downloads_panel::BinaryDownloadStatus::Downloading))
            .map(|b| b.speed_bps)
            .sum();
        let hf_bps: f64 = self
            .hf_ui
            .jobs
            .iter()
            .filter(|j| matches!(j.record.status, DownloadJobStatus::Downloading))
            .map(|j| j.speed_bps)
            .sum();
        bin_bps + hf_bps
    }

    pub fn aggregate_active_download_progress(&self) -> (u64, u64) {
        let mut dl: u64 = 0;
        let mut tot: u64 = 0;
        for b in &self.binary_downloads {
            if b.status.is_active() {
                dl = dl.saturating_add(b.downloaded);
                tot = tot.saturating_add(b.total);
            }
        }
        for j in &self.hf_ui.jobs {
            if matches!(
                j.record.status,
                DownloadJobStatus::Downloading | DownloadJobStatus::Queued
            ) {
                dl = dl.saturating_add(j.record.downloaded_bytes);
                tot = tot.saturating_add(j.record.total_bytes);
            }
        }
        (dl, tot)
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

        self.draw_first_run_banner(ctx);
        self.draw_status_bar(ctx);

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
            self.draw_models_dock_workspace(ctx);
        }

        // Global right-edge drawers (accessible from all workspace views)
        if self.skills_ui.check_drawer_open {
            skills_view::draw_skill_check_drawer(self, ctx);
        }
        if self.connect_drawer_open {
            self.draw_connect_client_drawer(ctx);
        }
        if self.downloads_drawer_open {
            self.draw_downloads_manager_drawer(ctx);
        }
        if self.notifications.drawer_open {
            self.draw_notification_center_drawer(ctx);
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
        for dl in &mut self.binary_downloads {
            if let Some(tok) = dl.cancel.take() {
                tok.cancel();
            }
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
        let (done_tx, mut done_rx) = oneshot::channel();
        self.send_cmd(AppCommand::ShutdownManaged {
            done: Some(done_tx),
        });
        // Wait up to 6s for managed servers & GPU VRAM reserves to clean up cleanly on exit.
        let deadline = Instant::now() + Duration::from_secs(6);
        while Instant::now() < deadline {
            if done_rx.try_recv().is_ok() {
                break;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
    }
}

