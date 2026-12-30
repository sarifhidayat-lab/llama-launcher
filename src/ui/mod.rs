pub mod benchmark_view;
pub mod console;
pub mod dock;
pub mod editor;
pub mod sidebar;
pub mod skills_view;
pub mod theme;

use crate::benchmark::{
    run_benchmark_sweep, score_and_pick_winner, BenchEvent, BenchmarkGrid, BenchmarkRunResult,
};
use crate::gguf::{self, GgufMetadata};
use crate::hardware::{self, GpuInfo, RamInfo};
use crate::model::{
    AppConfig, LaunchMode, LaunchProfile, LlamaInstallation, ModelEntry, ServerParams,
};
use crate::opencode;
use crate::server::{
    local_connect_host, push_bounded_logs, InstanceSnapshot, InstanceStatus, ServerEvent,
    SlotTelemetry,
};
use crate::skills::{self, InstallTarget, SkillEntry};
use crate::store;
use crate::ui::dock::{DockLayout, DockSide, PanelMode, ToolWindowId};
use crate::updater::{self, DownloadEvent, HfGgufItem, LlamaReleaseInfo};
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
    ShutdownManaged,
}

#[derive(Debug, Clone)]
pub enum HardwareEvent {
    Gpus(Vec<GpuInfo>),
    Ram(Option<RamInfo>),
    Devices(Result<Vec<String>, String>),
    LocalBuild(Option<u32>),
}

#[derive(Debug, Clone)]
pub enum AsyncUiEvent {
    LlamaRelease(Result<LlamaReleaseInfo, String>),
    HfFiles(Result<Vec<HfGgufItem>, String>),
    RemoteSkills(Result<Vec<SkillEntry>, String>),
    SkillSyncToast(String),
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
    pub opencode_registered: HashSet<String>,
    pub gguf_cache: HashMap<PathBuf, Result<GgufMetadata, String>>,
    pub bench: BenchmarkState,
    pub skills_ui: SkillCatalogState,
    pub dock: DockLayout,
    pub confirm_delete_model: Option<String>,
    pub confirm_delete_skill: Option<String>,
    pub toast: Option<(String, Instant)>,

    // llama-server release downloader state
    pub latest_release: Option<Result<LlamaReleaseInfo, String>>,
    pub checking_release: bool,
    pub selected_asset_idx: usize,

    // Hugging Face pull modal state
    pub hf_modal_open: bool,
    pub hf_repo_input: String,
    pub hf_files: Option<Result<Vec<HfGgufItem>, String>>,
    pub hf_fetching: bool,
    pub active_download: Option<ActiveDownload>,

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
    ) -> Self {
        let opencode_registered = opencode::list_registered_models(&config.opencode_config_path);
        let skills_list = skills::load_skills();
        let first_skill_id = skills_list.first().map(|s| s.id.clone());
        let installed_slugs = skills::list_installed_slugs(
            InstallTarget::OpenCodeGlobal,
            &config.opencode_config_path,
            None,
        );
        let (async_tx, async_rx) = mpsc::unbounded_channel();
        let (dl_tx, dl_rx) = mpsc::unbounded_channel();
        Self {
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
            },
            dock: DockLayout::load(),
            confirm_delete_model: None,
            confirm_delete_skill: None,
            toast: None,
            latest_release: None,
            checking_release: false,
            selected_asset_idx: 0,
            hf_modal_open: false,
            hf_repo_input: String::new(),
            hf_files: None,
            hf_fetching: false,
            active_download: None,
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
            egui_ctx,
        }
    }

    pub fn selected_model_index(&self) -> Option<usize> {
        let id = self.config.selected_model_id.as_deref()?;
        self.config.models.iter().position(|m| m.id == id)
    }

    pub fn send_cmd(&self, cmd: AppCommand) {
        let _ = self.cmd_tx.send(cmd);
    }

    pub fn save_config_quiet(&mut self) {
        match store::save_config(&self.config) {
            Ok(_) => self.dirty = false,
            Err(e) => self.set_toast(format!("Save error: {e}")),
        }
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
        // Always wire live MCP skills server so toggling skills works immediately without restart
        let mcp_cfg = skills::write_llama_chat_mcp_config(port).ok();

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
        store::ensure_active_installation_listed(&mut self.config);
        self.save_config_quiet();
        self.send_cmd(AppCommand::RefreshDevices { llama_exe: path });
    }

    pub fn trigger_release_check(&mut self) {
        if self.checking_release {
            return;
        }
        self.checking_release = true;
        let tx = self.async_tx.clone();
        let ctx = self.egui_ctx.clone();
        self.rt.spawn(async move {
            let res = updater::fetch_latest_llama_release().await;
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

    pub fn trigger_hf_fetch(&mut self) {
        if self.hf_fetching {
            return;
        }
        let repo = self.hf_repo_input.trim().to_string();
        if repo.is_empty() {
            return;
        }
        self.hf_fetching = true;
        let token = self.effective_hf_token();
        let tx = self.async_tx.clone();
        let ctx = self.egui_ctx.clone();
        self.rt.spawn(async move {
            let res = updater::fetch_hf_gguf_files(&repo, token.as_deref()).await;
            let _ = tx.send(AsyncUiEvent::HfFiles(res));
            ctx.request_repaint();
        });
    }

    pub fn trigger_hf_download(&mut self, item: HfGgufItem) {
        if self.active_download.is_some() {
            return;
        }
        let repo = self.hf_repo_input.trim().to_string();
        let cancel = CancellationToken::new();
        self.active_download = Some(ActiveDownload {
            label: item.display_name.clone(),
            status: format!("Downloading {}...", item.display_name),
            downloaded: 0,
            total: item.total_bytes,
            cancel: cancel.clone(),
        });
        let models_root = self.config.models_dir.clone();
        let token = self.effective_hf_token();
        let tx = self.dl_tx.clone();
        let ctx = self.egui_ctx.clone();
        self.rt.spawn(async move {
            updater::download_hf_item(
                repo,
                item,
                models_root,
                token,
                cancel,
                tx,
                move || ctx.request_repaint(),
            )
            .await;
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
                model_path,
                base_params,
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
                HardwareEvent::Devices(d) => self.devices = d,
                HardwareEvent::LocalBuild(b) => self.local_llama_build = b,
            }
        }

        while let Ok(ev) = self.async_rx.try_recv() {
            match ev {
                AsyncUiEvent::LlamaRelease(res) => {
                    self.checking_release = false;
                    self.selected_asset_idx = 0;
                    self.latest_release = Some(res);
                }
                AsyncUiEvent::HfFiles(res) => {
                    self.hf_fetching = false;
                    self.hf_files = Some(res);
                }
                AsyncUiEvent::RemoteSkills(res) => {
                    self.skills_ui.importing_remote = false;
                    match res {
                        Ok(list) => {
                            let count = list.len();
                            if let Some(last) = list.last() {
                                self.skills_ui.selected_id = Some(last.id.clone());
                            }
                            self.skills_ui.skills.extend(list);
                            let _ = skills::save_skills(&self.skills_ui.skills);
                            self.skills_ui.import_url_modal = false;
                            self.set_toast(format!("Imported {count} remote skill(s)"));
                        }
                        Err(e) => self.set_toast(format!("Remote skill import failed: {e}")),
                    }
                }
                AsyncUiEvent::SkillSyncToast(msg) => {
                    self.set_toast(msg);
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
                DownloadEvent::HfFinished {
                    dest_dir,
                    files_count,
                } => {
                    self.active_download = None;
                    let added = store::scan_models_into(&mut self.config, &dest_dir);
                    self.save_config_quiet();
                    self.set_toast(format!(
                        "Downloaded {files_count} file(s); added {added} model(s)"
                    ));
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
    }

    /// Render the content of a specific Visual Studio 2026 Tool Window.
    fn draw_tool_window_body(&mut self, id: ToolWindowId, ui: &mut egui::Ui) {
        match id {
            ToolWindowId::ModelsExplorer => sidebar::draw_sidebar(self, ui),
            ToolWindowId::OutputConsole => console::draw_console(self, ui),
        }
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
                        if ui.button("Pull GGUF from Hugging Face...").clicked() {
                            self.hf_modal_open = true;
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
                        if ui.button("Reset Window Layout").clicked() {
                            self.dock.reset();
                            self.set_toast("Reset Visual Studio window layout");
                            ui.close_menu();
                        }
                    });

                    // Right-aligned Top-Level Workspace Switcher: Models | Skills | Settings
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
        egui::ScrollArea::vertical()
            .id_salt("settings_scroll")
            .show(ui, |ui| {
                ui.heading("Launcher Settings");
                ui.separator();

                // 1. llama-server Binary Selector
                theme::glass_card().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.strong("llama-server Selector");
                        if let Some(b) = self.local_llama_build {
                            ui.colored_label(
                                egui::Color32::from_rgb(120, 215, 255),
                                format!("Active build: b{b}"),
                            );
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.weak(format!(
                                "OS: {} / {}",
                                std::env::consts::OS,
                                std::env::consts::ARCH
                            ));
                        });
                    });
                    ui.add_space(4.0);

                    let current_path = self.config.llama_server_path.clone();
                    let selected_label = self
                        .config
                        .llama_installations
                        .iter()
                        .find(|i| i.path == current_path)
                        .map(|i| i.label.clone())
                        .unwrap_or_else(|| store::infer_install_label(&current_path));

                    let mut switch_to: Option<PathBuf> = None;
                    let mut remove_path: Option<PathBuf> = None;

                    ui.horizontal_wrapped(|ui| {
                        ui.label("Installed Builds:");
                        egui::ComboBox::from_id_salt("llama_install_selector")
                            .width(340.0)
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
                                        .on_hover_text(inst.path.to_string_lossy().to_string())
                                        .clicked()
                                    {
                                        switch_to = Some(inst.path.clone());
                                    }
                                }
                            });

                        if ui.button("+ Add Existing").clicked() {
                            let mut dlg = rfd::FileDialog::new();
                            #[cfg(windows)]
                            {
                                dlg = dlg.add_filter("Executable", &["exe"]);
                            }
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
                                switch_to = Some(p);
                            }
                        }

                        if self.config.llama_installations.len() > 1
                            && ui
                                .button("Remove Selected")
                                .on_hover_text("Remove from selector list (does not delete files)")
                                .clicked()
                        {
                            remove_path = Some(current_path.clone());
                        }
                    });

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

                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        ui.weak("Path:");
                        ui.monospace(self.config.llama_server_path.to_string_lossy().to_string());
                    });
                });

                ui.add_space(8.0);

                // 2. llama.cpp Release Downloader (Cross-Platform)
                theme::glass_card().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.strong("llama.cpp Binary Downloader (GitHub Releases)");
                        if ui
                            .add_enabled(
                                !self.checking_release,
                                egui::Button::new(if self.checking_release {
                                    "Checking..."
                                } else {
                                    "Check Latest Release"
                                }),
                            )
                            .clicked()
                        {
                            self.trigger_release_check();
                        }
                    });

                    if let Some(res) = self.latest_release.clone() {
                        ui.add_space(4.0);
                        match res {
                            Ok(rel) => {
                                ui.horizontal_wrapped(|ui| {
                                    ui.colored_label(
                                        egui::Color32::from_rgb(90, 225, 130),
                                        format!("Latest: {}", rel.tag_name),
                                    );
                                    if ui.small_button("Open Release Page").clicked() {
                                        let _ = hardware::open_in_browser(&rel.html_url);
                                    }
                                });
                                if rel.assets.is_empty() {
                                    ui.colored_label(
                                        egui::Color32::from_rgb(245, 180, 70),
                                        format!(
                                            "No prebuilt assets matched {}/{} in {}",
                                            std::env::consts::OS,
                                            std::env::consts::ARCH,
                                            rel.tag_name
                                        ),
                                    );
                                } else {
                                    if self.selected_asset_idx >= rel.assets.len() {
                                        self.selected_asset_idx = 0;
                                    }
                                    let chosen = &rel.assets[self.selected_asset_idx];
                                    let has_cudart =
                                        updater::find_companion_cudart(chosen, &rel.all_assets)
                                            .is_some();

                                    ui.horizontal_wrapped(|ui| {
                                        ui.label("Backend Asset:");
                                        egui::ComboBox::from_id_salt("release_asset_combo")
                                            .width(380.0)
                                            .selected_text(format!(
                                                "[{}] {} ({:.1} MB)",
                                                chosen.backend,
                                                chosen.name,
                                                chosen.size_bytes as f64 / (1024.0 * 1024.0)
                                            ))
                                            .show_ui(ui, |ui| {
                                                for (idx, a) in rel.assets.iter().enumerate() {
                                                    let lbl = format!(
                                                        "[{}] {} ({:.1} MB)",
                                                        a.backend,
                                                        a.name,
                                                        a.size_bytes as f64 / (1024.0 * 1024.0)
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
                                                self.active_download.is_none(),
                                                egui::Button::new(
                                                    egui::RichText::new("Download & Switch")
                                                        .color(theme::ACCENT_GREEN)
                                                        .strong(),
                                                ),
                                            )
                                            .clicked()
                                        {
                                            self.trigger_llama_download(self.selected_asset_idx);
                                        }
                                    });

                                    if has_cudart {
                                        ui.weak(
                                            "Note: Matching Windows cudart runtime DLL zip will also be downloaded & extracted automatically.",
                                        );
                                    }
                                }
                            }
                            Err(e) => {
                                ui.colored_label(egui::Color32::from_rgb(245, 110, 110), e);
                            }
                        }
                    }

                    self.draw_active_download_bar(ui);
                });

                ui.add_space(8.0);

                // 3. Paths & Tokens
                let mut changed = false;
                egui::Grid::new("settings_grid")
                    .num_columns(3)
                    .spacing([10.0, 8.0])
                    .show(ui, |ui| {
                        ui.label("Models Directory:");
                        let mut dir_str =
                            self.config.models_dir.to_string_lossy().to_string();
                        if ui
                            .add_sized([340.0, 22.0], egui::TextEdit::singleline(&mut dir_str))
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
                        ui.end_row();

                        ui.label("OpenCode Config:");
                        let mut oc_str = self
                            .config
                            .opencode_config_path
                            .to_string_lossy()
                            .to_string();
                        if ui
                            .add_sized([340.0, 22.0], egui::TextEdit::singleline(&mut oc_str))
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
                        ui.end_row();

                        ui.label("Open WebUI URL:");
                        if ui
                            .add_sized(
                                [340.0, 22.0],
                                egui::TextEdit::singleline(&mut self.config.openwebui_url)
                                    .hint_text("http://127.0.0.1:3000"),
                            )
                            .changed()
                        {
                            changed = true;
                        }
                        ui.weak("For live prompt sync");
                        ui.end_row();

                        ui.label("Open WebUI API Key:");
                        if ui
                            .add_sized(
                                [340.0, 22.0],
                                egui::TextEdit::singleline(&mut self.config.openwebui_api_key)
                                    .password(true)
                                    .hint_text("sk-... (Open WebUI -> Settings -> Account)"),
                            )
                            .changed()
                        {
                            changed = true;
                        }
                        ui.weak("Auto-syncs skills");
                        ui.end_row();

                        ui.label("HF Token (optional):");
                        if ui
                            .add_sized(
                                [340.0, 22.0],
                                egui::TextEdit::singleline(&mut self.config.hf_token)
                                    .password(true)
                                    .hint_text("hf_... (or set HF_TOKEN env var)"),
                            )
                            .changed()
                        {
                            changed = true;
                        }
                        ui.weak("For gated repos");
                        ui.end_row();
                    });

                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    if ui.button("Save Settings & Recheck GPU").clicked() || changed {
                        self.save_config_quiet();
                        self.refresh_opencode_registered();
                        self.send_cmd(AppCommand::RefreshDevices {
                            llama_exe: self.config.llama_server_path.clone(),
                        });
                    }
                    if ui.button("Stop All Running Servers").clicked() {
                        self.send_cmd(AppCommand::StopAll { done: None });
                    }
                });

                ui.add_space(12.0);
                ui.weak(format!("Config file: {}", store::store_path().display()));
                ui.weak(format!(
                    "Managed binaries folder: {}",
                    store::binaries_dir().display()
                ));
                ui.weak(format!(
                    "Detached PID registry: {}",
                    store::running_registry_path().display()
                ));
                ui.weak(format!("Logs folder: {}", store::logs_dir().display()));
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

    fn draw_hf_modal(&mut self, ctx: &egui::Context) {
        if !self.hf_modal_open {
            return;
        }
        let mut open = self.hf_modal_open;
        let mut download_item: Option<HfGgufItem> = None;

        egui::Window::new("Pull GGUF from Hugging Face")
            .open(&mut open)
            .resizable(true)
            .default_width(600.0)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Repo ID:");
                    let resp = ui.add_sized(
                        [360.0, 22.0],
                        egui::TextEdit::singleline(&mut self.hf_repo_input)
                            .hint_text("e.g. bartowski/Qwen2.5-Coder-7B-Instruct-GGUF"),
                    );
                    if (resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)))
                        || ui
                            .add_enabled(
                                !self.hf_fetching,
                                egui::Button::new(if self.hf_fetching {
                                    "Fetching..."
                                } else {
                                    "Fetch Files"
                                }),
                            )
                            .clicked()
                    {
                        self.trigger_hf_fetch();
                    }
                });

                ui.weak(format!(
                    "Downloads into: {}",
                    self.config.models_dir.display()
                ));
                self.draw_active_download_bar(ui);
                ui.separator();

                if let Some(res) = &self.hf_files {
                    match res {
                        Ok(items) => {
                            egui::ScrollArea::vertical()
                                .max_height(320.0)
                                .show(ui, |ui| {
                                    for item in items {
                                        ui.horizontal(|ui| {
                                            let gb =
                                                item.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                                            let tag = if item.is_mmproj { " [mmproj]" } else { "" };
                                            ui.label(format!("{}{tag}", item.display_name));
                                            ui.with_layout(
                                                egui::Layout::right_to_left(egui::Align::Center),
                                                |ui| {
                                                    if ui
                                                        .add_enabled(
                                                            self.active_download.is_none(),
                                                            egui::Button::new("Download"),
                                                        )
                                                        .clicked()
                                                    {
                                                        download_item = Some(item.clone());
                                                    }
                                                    ui.weak(format!("{gb:.2} GB"));
                                                },
                                            );
                                        });
                                    }
                                });
                        }
                        Err(e) => {
                            ui.colored_label(egui::Color32::from_rgb(245, 110, 110), e);
                        }
                    }
                } else {
                    ui.weak("Enter a Hugging Face repo ID and click 'Fetch Files'.");
                }
            });

        self.hf_modal_open = open;
        if let Some(item) = download_item {
            self.trigger_hf_download(item);
        }
    }
}

impl eframe::App for LlamaLauncherApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        theme::paint_ambient_backdrop(ctx);
        self.drain_events();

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

        self.draw_top_bar(ctx);

        // Visual Studio 2026 Dynamic Status Bar (#007ACC Ready | #68217A Running | #CA5100 Busy)
        let status_bg = if self.bench.running || self.active_download.is_some() {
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

                    // Right-aligned System Telemetry strip (RAM + VRAM + GPU status)
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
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
                .exact_width(58.0)
                .frame(dock::rail_frame())
                .show(ctx, |ui| {
                    ui.vertical_centered(|ui| {
                        for id in left_rail {
                            let active = self.dock.active_flyout == Some(id);
                            if ui
                                .selectable_label(active, id.short_rail_label())
                                .on_hover_text(format!("Auto-Hide: click to fly out {}", id.title()))
                                .clicked()
                            {
                                self.dock.active_flyout = if active { None } else { Some(id) };
                                rail_clicked_this_frame = true;
                            }
                        }
                    });
                });
        }

        let right_rail = self.dock.ids_on_side(DockSide::Right, PanelMode::AutoHide);
        if !right_rail.is_empty() {
            egui::SidePanel::right("vs_right_rail")
                .resizable(false)
                .exact_width(58.0)
                .frame(dock::rail_frame())
                .show(ctx, |ui| {
                    ui.vertical_centered(|ui| {
                        for id in right_rail {
                            let active = self.dock.active_flyout == Some(id);
                            if ui
                                .selectable_label(active, id.short_rail_label())
                                .on_hover_text(format!("Auto-Hide: click to fly out {}", id.title()))
                                .clicked()
                            {
                                self.dock.active_flyout = if active { None } else { Some(id) };
                                rail_clicked_this_frame = true;
                            }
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
                            if ui
                                .selectable_label(active, id.title())
                                .on_hover_text(format!("Auto-Hide: click to fly out {}", id.title()))
                                .clicked()
                            {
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
            self.dock
                .update_side_size(DockSide::Left, resp.response.rect.width());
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
            self.dock
                .update_side_size(DockSide::Right, resp.response.rect.width());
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
            self.dock
                .update_side_size(DockSide::Bottom, resp.response.rect.height());
        }

        // --- Visual Studio 2026 Central Document Tab Well (Flush Edge-to-Edge) ---
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(theme::BG_CANVAS).inner_margin(egui::Margin::ZERO))
            .show(ctx, |ui| {
                // Flush Document Tab Strip
                egui::Frame::new()
                    .fill(theme::VS_CHROME)
                    .stroke(egui::Stroke::new(1.0, theme::VS_BORDER))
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
                        egui::vec2(62.0, 68.0),
                        egui::vec2(310.0, (screen.height() - 120.0).max(240.0)),
                    ),
                    DockSide::Right => (
                        egui::Align2::RIGHT_TOP,
                        egui::vec2(-62.0, 68.0),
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

        self.draw_hf_modal(ctx);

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

        if self.toast.is_some() {
            ctx.request_repaint_after(Duration::from_secs(2));
        }
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.dock.save();
        if self.dirty {
            let _ = store::save_config(&self.config);
        }
        if let Some(tok) = &self.bench.cancel {
            tok.cancel();
        }
        if let Some(dl) = &self.active_download {
            dl.cancel.cancel();
        }
        self.send_cmd(AppCommand::ShutdownManaged);
        std::thread::sleep(Duration::from_millis(150));
    }
}
