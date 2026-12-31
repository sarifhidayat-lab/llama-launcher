use crate::model::{LaunchMode, LaunchProfile, ModelEntry, RunningRecord, RuntimeBackend};
use crate::store;
use chrono::Utc;
use std::collections::{BTreeMap, VecDeque};
use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

pub const MAX_LOG_LINES: usize = 1500;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;
#[cfg(windows)]
const DETACHED_PROCESS: u32 = 0x0000_0008;
#[cfg(windows)]
const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstanceStatus {
    Starting,
    Running,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SlotTelemetry {
    pub total_slots: usize,
    pub busy_slots: usize,
    pub kv_used_tokens: u64,
    pub kv_total_tokens: u64,
}

impl SlotTelemetry {
    pub fn kv_fill_pct(&self) -> f32 {
        if self.kv_total_tokens == 0 {
            0.0
        } else {
            ((self.kv_used_tokens as f64 / self.kv_total_tokens as f64) * 100.0).clamp(0.0, 100.0)
                as f32
        }
    }
}

#[derive(Debug, Clone)]
pub struct InstanceSnapshot {
    pub record: RunningRecord,
    pub status: InstanceStatus,
    pub reattached: bool,
}

#[derive(Debug, Clone)]
pub enum ServerEvent {
    Snapshot(InstanceSnapshot),
    Slots { port: u16, telemetry: SlotTelemetry },
    LogLines { port: u16, lines: Vec<String> },
    Removed { port: u16, reason: String },
    Error(String),
}

struct ManagedHandle {
    record: RunningRecord,
    cancel: CancellationToken,
    child: Option<std::process::Child>,
    mag_exe: Option<PathBuf>,
}

/// Normalize wildcard bind addresses (`0.0.0.0`, `::`, empty) to `127.0.0.1` for local probes/URLs.
pub fn local_connect_host(host: &str) -> &str {
    let h = host.trim();
    if h.is_empty() || h == "0.0.0.0" || h == "::" || h == "[::]" {
        "127.0.0.1"
    } else {
        h
    }
}

pub struct InstanceManager {
    instances: BTreeMap<u16, ManagedHandle>,
    evt_tx: mpsc::Sender<ServerEvent>,
    exit_tx: mpsc::UnboundedSender<(u16, String)>,
    repaint: Arc<dyn Fn() + Send + Sync>,
    http: reqwest::Client,
}

impl InstanceManager {
    pub fn new(
        evt_tx: mpsc::Sender<ServerEvent>,
        exit_tx: mpsc::UnboundedSender<(u16, String)>,
        repaint: impl Fn() + Send + Sync + 'static,
    ) -> Self {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(2))
            .build()
            .unwrap_or_default();
        Self {
            instances: BTreeMap::new(),
            evt_tx,
            exit_tx,
            repaint: Arc::new(repaint),
            http,
        }
    }

    pub fn emit_error(&self, msg: String) {
        self.emit(ServerEvent::Error(msg));
    }

    fn persist_registry(&self) {
        let records: Vec<RunningRecord> =
            self.instances.values().map(|h| h.record.clone()).collect();
        let _ = store::save_running_records(&records);
    }

    fn emit(&self, ev: ServerEvent) {
        let _ = self.evt_tx.try_send(ev);
        (self.repaint)();
    }

    /// Prune a dead process discovered by a background monitor so its port is immediately unlocked.
    pub fn handle_process_exit(&mut self, port: u16, reason: String) {
        if let Some(handle) = self.instances.remove(&port) {
            handle.cancel.cancel();
            self.persist_registry();
            self.emit(ServerEvent::Removed { port, reason });
        }
    }

    /// Re-attach to detached `llama-server.exe` instances from `running.json` on startup.
    /// Verifies both PID liveness and executable name to avoid Windows PID reuse hazards.
    pub async fn reattach_detached(&mut self) {
        let records = store::load_running_records();
        let mut alive_any = false;
        for rec in records {
            if !is_llama_server_pid(rec.pid) {
                continue;
            }
            let healthy = probe_health(&self.http, &rec.host, rec.port).await;
            let status = if healthy {
                InstanceStatus::Running
            } else {
                InstanceStatus::Starting
            };
            let cancel = CancellationToken::new();
            self.spawn_monitors(&rec, cancel.clone(), true);
            self.instances.insert(
                rec.port,
                ManagedHandle {
                    record: rec.clone(),
                    cancel,
                    child: None,
                    mag_exe: None,
                },
            );
            self.emit(ServerEvent::Snapshot(InstanceSnapshot {
                record: rec,
                status,
                reattached: true,
            }));
            alive_any = true;
        }
        self.persist_registry();
        if alive_any {
            (self.repaint)();
        }
    }

    pub async fn launch(
        &mut self,
        llama_exe: &Path,
        model: &ModelEntry,
        profile: &LaunchProfile,
        mode: LaunchMode,
        webui_config_path: Option<&Path>,
        mcp_config_path: Option<&Path>,
        caps: Option<&crate::hardware::LlamaCapabilities>,
    ) -> Result<(), String> {
        let port = profile.params.port;
        // Double-check if an existing tracked instance already died before rejecting the port
        if let Some(existing) = self.instances.get(&port) {
            if is_llama_server_pid(existing.record.pid) {
                return Err(format!(
                    "Port {port} is already in use by another managed instance."
                ));
            }
            self.handle_process_exit(port, "Previous process exited".to_string());
        }
        let Some(resolved_exe) = crate::hardware::resolve_executable(llama_exe) else {
            return Err(format!(
                "{} not found at {} (nor on PATH)",
                crate::updater::llama_binary_name(),
                llama_exe.display()
            ));
        };
        if !model.gguf_path.exists() {
            return Err(format!(
                "GGUF model not found at {}",
                model.gguf_path.display()
            ));
        }

        let log_path = store::logs_dir().join(format!("port-{port}.log"));
        let log_file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&log_path)
            .map_err(|e| format!("Failed to create log file {}: {e}", log_path.display()))?;
        let log_err = log_file
            .try_clone()
            .map_err(|e| format!("Failed to clone log file handle: {e}"))?;

        let mut args = profile.params.to_cli_args(&model.gguf_path);
        // Strip unsupported optional flags when capabilities were probed
        if let Some(c) = caps {
            if c.probed {
                if !c.supports_no_jinja {
                    args.retain(|a| a != "--no-jinja");
                }
                if !c.supports_kv_unified {
                    args.retain(|a| a != "--kv-unified");
                }
                if !c.supports_no_kv_offload {
                    args.retain(|a| a != "--no-kv-offload");
                }
                let drop_pair = |list: &mut Vec<String>, flag: &str| {
                    let mut i = 0;
                    while i < list.len() {
                        if list[i] == flag {
                            list.remove(i);
                            if i < list.len() {
                                list.remove(i);
                            }
                        } else {
                            i += 1;
                        }
                    }
                };
                if !c.supports_prio {
                    drop_pair(&mut args, "--prio");
                }
                if !c.supports_cpu_mask {
                    drop_pair(&mut args, "--cpu-mask");
                }
                if !c.supports_numa {
                    drop_pair(&mut args, "--numa");
                }
            }
        }
        // Enable --slot-save-path for per-profile KV slot save/restore when enabled and supported
        let allow_slot_save = caps.map_or(true, |c| !c.probed || c.supports_slot_save_path);
        if profile.params.slot_save_enabled && allow_slot_save {
            if !args.iter().any(|a| a == "--slot-save-path") {
                let cache_dir = store::kv_cache_dir(&profile.id);
                args.push("--slot-save-path".to_string());
                args.push(cache_dir.to_string_lossy().to_string());
            }
        }
        let allow_webui = caps.map_or(true, |c| !c.probed || c.supports_webui_config_file);
        if allow_webui {
            if let Some(wcfg) = webui_config_path {
                let already_set = args.iter().any(|a| {
                    a == "--webui-config"
                        || a == "--ui-config"
                        || a == "--webui-config-file"
                        || a == "--ui-config-file"
                });
                if !already_set {
                    args.push("--webui-config-file".to_string());
                    args.push(wcfg.to_string_lossy().to_string());
                }
            }
        }
        // Only pass --mcp-servers-config when the binary explicitly advertises support
        let allow_mcp = caps.is_some_and(|c| c.probed && c.supports_mcp_config);
        if allow_mcp {
            if let Some(mcfg) = mcp_config_path {
                let already_mcp = args
                    .iter()
                    .any(|a| a == "--mcp-servers-config" || a == "--mcp-servers-json");
                if !already_mcp {
                    args.push("--mcp-servers-config".to_string());
                    args.push(mcfg.to_string_lossy().to_string());
                }
            }
        }
        let mut cmd = std::process::Command::new(&resolved_exe);
        cmd.args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::from(log_file))
            .stderr(Stdio::from(log_err));

        if profile.params.strict_vram {
            cmd.env("GGML_CUDA_ENABLE_UNIFIED_MEMORY", "0");
        }

        if let Some(dir) = crate::hardware::executable_dir(&resolved_exe) {
            cmd.current_dir(dir);
            apply_shared_lib_env_std(&mut cmd, dir);
        }

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            let flags = match mode {
                LaunchMode::Detached => {
                    DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
                }
                LaunchMode::Managed => CREATE_NO_WINDOW,
            };
            cmd.creation_flags(flags);
        }

        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            if mode == LaunchMode::Detached {
                cmd.process_group(0);
            }
        }

        let child = cmd
            .spawn()
            .map_err(|e| format!("Failed to spawn llama-server: {e}"))?;
        let pid = child.id();

        let alias = if profile.params.alias.trim().is_empty() {
            model.name.clone()
        } else {
            profile.params.alias.clone()
        };

        let record = RunningRecord {
            pid,
            port,
            host: profile.params.host.clone(),
            backend: RuntimeBackend::LlamaServer,
            magnitude_model_id: None,
            model_id: model.id.clone(),
            model_name: model.name.clone(),
            profile_id: profile.id.clone(),
            profile_name: profile.name.clone(),
            alias,
            mode,
            log_path,
            started_at: Utc::now().format("%H:%M:%S").to_string(),
        };

        let cancel = CancellationToken::new();
        self.spawn_monitors(&record, cancel.clone(), false);

        // For Detached mode, drop Child handle so OS owns it independently; track via PID.
        let owned_child = match mode {
            LaunchMode::Detached => None,
            LaunchMode::Managed => Some(child),
        };

        self.instances.insert(
            port,
            ManagedHandle {
                record: record.clone(),
                cancel,
                child: owned_child,
                mag_exe: None,
            },
        );
        self.persist_registry();
        self.emit(ServerEvent::Snapshot(InstanceSnapshot {
            record,
            status: InstanceStatus::Starting,
            reattached: false,
        }));
        Ok(())
    }

    /// Launch a Magnitude CLI profile under `llama-launcher` ownership on port `10100`.
    /// Refuses to launch if an external Magnitude app/daemon is already listening on `:10100`.
    pub async fn launch_magnitude(
        &mut self,
        mag_exe: &Path,
        model: &ModelEntry,
        profile: &LaunchProfile,
        mode: LaunchMode,
    ) -> Result<String, String> {
        let port = crate::magnitude::MAGNITUDE_PORT;

        if let Some(existing) = self.instances.get(&port) {
            if existing.record.backend == RuntimeBackend::Magnitude {
                return Err(format!(
                    "Magnitude is already running on port {port} ({}). Stop it first.",
                    existing.record.model_name
                ));
            }
            return Err(format!("Port {port} is already in use by another instance."));
        }

        // Refuse external Magnitude app/daemon conflict so launcher owns stdout/stderr & PID cleanly
        if crate::magnitude::probe_magnitude_http(&self.http).await {
            return Err(
                "An external Magnitude app/daemon is already running on port 10100. Quit Magnitude Desktop or stop the external `magnitude serve` process first."
                    .to_string(),
            );
        }

        let Some(resolved_exe) = crate::hardware::resolve_executable(mag_exe) else {
            return Err(format!(
                "{} not found at {} (nor on PATH)",
                crate::magnitude::magnitude_binary_name(),
                mag_exe.display()
            ));
        };
        if !model.gguf_path.exists() {
            return Err(format!(
                "GGUF model not found at {}",
                model.gguf_path.display()
            ));
        }

        let _ = crate::magnitude::ensure_auto_update_disabled();

        let log_path = store::logs_dir().join(format!("port-{port}.log"));
        let log_file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&log_path)
            .map_err(|e| format!("Failed to create log file {}: {e}", log_path.display()))?;
        let log_err = log_file
            .try_clone()
            .map_err(|e| format!("Failed to clone log file handle: {e}"))?;

        let mut cmd = std::process::Command::new(&resolved_exe);
        cmd.arg("serve")
            .stdin(Stdio::null())
            .stdout(Stdio::from(log_file))
            .stderr(Stdio::from(log_err));
        if let Some(dir) = crate::hardware::executable_dir(&resolved_exe) {
            cmd.current_dir(dir);
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            let flags = match mode {
                LaunchMode::Detached => CREATE_NO_WINDOW | DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP,
                LaunchMode::Managed => CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP,
            };
            cmd.creation_flags(flags);
        }

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Failed to spawn magnitude serve: {e}"))?;
        let pid = child.id();

        let alias = if profile.params.alias.trim().is_empty() {
            model.name.clone()
        } else {
            profile.params.alias.clone()
        };

        let mut record = RunningRecord {
            pid,
            port,
            host: "127.0.0.1".to_string(),
            backend: RuntimeBackend::Magnitude,
            magnitude_model_id: None,
            model_id: model.id.clone(),
            model_name: model.name.clone(),
            profile_id: profile.id.clone(),
            profile_name: profile.name.clone(),
            alias,
            mode,
            log_path,
            started_at: Utc::now().format("%H:%M:%S").to_string(),
        };

        let cancel = CancellationToken::new();
        self.spawn_monitors(&record, cancel.clone(), false);
        self.emit(ServerEvent::Snapshot(InstanceSnapshot {
            record: record.clone(),
            status: InstanceStatus::Starting,
            reattached: false,
        }));
        self.emit(ServerEvent::LogLines {
            port,
            lines: vec!["[Magnitude] Starting magnitude serve on :10100...".to_string()],
        });

        // Wait for :10100 HTTP daemon to become ready
        let daemon_deadline = std::time::Instant::now() + Duration::from_secs(30);
        let mut daemon_ready = false;
        while std::time::Instant::now() < daemon_deadline {
            if let Ok(Some(st)) = child.try_wait() {
                cancel.cancel();
                return Err(format!("magnitude serve exited early ({st})"));
            }
            if crate::magnitude::probe_magnitude_http(&self.http).await {
                daemon_ready = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(300)).await;
        }
        if !daemon_ready {
            cancel.cancel();
            let _ = child.kill();
            let _ = child.wait();
            return Err("Timed out waiting for magnitude serve on :10100".to_string());
        }

        if let Some(parent) = model.gguf_path.parent() {
            if let Err(e) = crate::magnitude::ensure_folder_registered(&resolved_exe, parent).await
            {
                self.emit(ServerEvent::LogLines {
                    port,
                    lines: vec![format!(
                        "[Magnitude] Warning: failed to register model folder '{}': {e}",
                        parent.display()
                    )],
                });
            }
        }
        let mag_id = match crate::magnitude::resolve_magnitude_model_id(
            &resolved_exe,
            &model.gguf_path,
            &profile.params.magnitude.model_id_override,
        )
        .await
        {
            Ok(id) => id,
            Err(e) => {
                cancel.cancel();
                let _ = child.kill();
                let _ = child.wait();
                return Err(e);
            }
        };

        let gpus = crate::hardware::query_gpus().await;
        let ram = crate::hardware::query_system_ram_async().await;
        let host_spec = crate::hf::HostSpec {
            vram_mib: crate::hardware::aggregate_gpu_vram(&gpus)
                .map(|g| g.total_mib)
                .unwrap_or(0),
            ram_mib: ram.map(|r| r.total_mib).unwrap_or(0),
        };
        if let Err(e) = crate::magnitude::apply_memory_and_model_settings_with_host(
            &resolved_exe,
            &mag_id,
            &profile.params.magnitude,
            host_spec,
        )
        .await
        {
            self.emit(ServerEvent::LogLines {
                port,
                lines: vec![format!(
                    "[Magnitude] Warning: failed to apply memory/model settings: {e}"
                )],
            });
        }

        let storage_kind = crate::hardware::detect_storage_kind(&model.gguf_path);
        if storage_kind.is_slow() {
            self.emit(ServerEvent::LogLines {
                port,
                lines: vec![format!(
                    "[Magnitude] Warning: '{}' is on {} — SSD expert streaming will be severely bottlenecked.",
                    model.gguf_path.display(),
                    storage_kind.label()
                )],
            });
        }

        self.emit(ServerEvent::LogLines {
            port,
            lines: vec![format!(
                "[Magnitude] Preparing / compiling kernels & loading '{mag_id}' (first run may take 2–5 min)..."
            )],
        });
        (self.repaint)();

        if let Err(e) = crate::magnitude::load_model(&resolved_exe, &mag_id).await {
            cancel.cancel();
            let _ = child.kill();
            let _ = child.wait();
            return Err(e);
        }

        record.magnitude_model_id = Some(mag_id.clone());
        let owned_child = match mode {
            LaunchMode::Detached => None,
            LaunchMode::Managed => Some(child),
        };
        self.instances.insert(
            port,
            ManagedHandle {
                record: record.clone(),
                cancel,
                child: owned_child,
                mag_exe: Some(resolved_exe),
            },
        );
        self.persist_registry();
        self.emit(ServerEvent::Snapshot(InstanceSnapshot {
            record,
            status: InstanceStatus::Running,
            reattached: false,
        }));
        self.emit(ServerEvent::LogLines {
            port,
            lines: vec![format!("[Magnitude] Ready: '{mag_id}' serving on :10100/inference/v1")],
        });
        Ok(mag_id)
    }

    /// Non-blocking async stop for Tokio callers (Router swaps, UI actor).
    /// Runs `magnitude models stop` with a 5s timeout and awaits exit with `tokio::time::sleep`.
    pub async fn stop_async(&mut self, port: u16) -> Result<(), String> {
        let Some(mut handle) = self.instances.remove(&port) else {
            return Ok(());
        };
        handle.cancel.cancel();
        if handle.record.backend == RuntimeBackend::Magnitude {
            let exe_opt = handle
                .mag_exe
                .take()
                .or_else(|| crate::magnitude::detect_magnitude_binary(None));
            if let Some(exe) = exe_opt {
                let mut cmd = tokio::process::Command::new(&exe);
                cmd.args(["models", "stop"]);
                if let Some(ref id) = handle.record.magnitude_model_id {
                    cmd.arg(id);
                }
                cmd.stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null());
                #[cfg(windows)]
                cmd.creation_flags(CREATE_NO_WINDOW);
                let _ = tokio::time::timeout(Duration::from_secs(5), cmd.status()).await;
                crate::magnitude::reset_memory_settings(&exe).await;
            }
        }
        if let Some(mut child) = handle.child.take() {
            let pid = child.id();
            #[cfg(unix)]
            {
                terminate_pid(pid);
                let deadline = std::time::Instant::now() + Duration::from_millis(1500);
                while std::time::Instant::now() < deadline {
                    if let Ok(Some(_)) = child.try_wait() {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
                if child.try_wait().ok().flatten().is_none() {
                    let _ = child.kill();
                    let _ = child.wait();
                }
            }
            #[cfg(not(unix))]
            {
                if handle.record.backend == RuntimeBackend::Magnitude {
                    terminate_process_tree(pid);
                } else {
                    let _ = child.kill();
                }
                let _ = child.wait();
            }
        } else {
            terminate_process_tree(handle.record.pid);
        }
        self.persist_registry();
        self.emit(ServerEvent::Removed {
            port,
            reason: "Stopped by user".to_string(),
        });
        Ok(())
    }

    pub fn stop(&mut self, port: u16) -> Result<(), String> {
        let Some(mut handle) = self.instances.remove(&port) else {
            return Ok(());
        };
        handle.cancel.cancel();
        // Always unload model, clear GPU/RAM reserve, & stop full magnitude process tree to reclaim 100% of VRAM
        if handle.record.backend == RuntimeBackend::Magnitude {
            let exe_opt = handle
                .mag_exe
                .take()
                .or_else(|| crate::magnitude::detect_magnitude_binary(None));
            if let Some(exe) = exe_opt {
                let mut cmd = std::process::Command::new(&exe);
                cmd.args(["models", "stop"]);
                if let Some(ref id) = handle.record.magnitude_model_id {
                    cmd.arg(id);
                }
                cmd.stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null());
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
                        std::thread::sleep(Duration::from_millis(50));
                    }
                    let _ = c.kill();
                    let _ = c.wait();
                });
                crate::magnitude::reset_memory_settings_sync(&exe);
            }
        }
        if let Some(mut child) = handle.child.take() {
            let pid = child.id();
            #[cfg(unix)]
            {
                terminate_pid(pid);
                let deadline = std::time::Instant::now() + Duration::from_millis(1500);
                while std::time::Instant::now() < deadline {
                    if let Ok(Some(_)) = child.try_wait() {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
                if child.try_wait().ok().flatten().is_none() {
                    let _ = child.kill();
                    let _ = child.wait();
                }
            }
            #[cfg(not(unix))]
            {
                if handle.record.backend == RuntimeBackend::Magnitude {
                    terminate_process_tree(pid);
                } else {
                    let _ = child.kill();
                }
                let _ = child.wait();
            }
        } else if handle.record.backend == RuntimeBackend::Magnitude {
            terminate_process_tree(handle.record.pid);
        } else if is_llama_server_pid(handle.record.pid) {
            terminate_pid(handle.record.pid);
        }
        self.persist_registry();
        self.emit(ServerEvent::Removed {
            port,
            reason: "Stopped by user".to_string(),
        });
        Ok(())
    }

    pub fn stop_all(&mut self) {
        let ports: Vec<u16> = self.instances.keys().copied().collect();
        for p in ports {
            let _ = self.stop(p);
        }
    }

    /// On GUI exit: stop only Managed instances; leave Detached servers running!
    pub fn shutdown_managed_only(&mut self) {
        let managed_ports: Vec<u16> = self
            .instances
            .iter()
            .filter(|(_, h)| h.record.mode == LaunchMode::Managed)
            .map(|(p, _)| *p)
            .collect();
        for p in managed_ports {
            let _ = self.stop(p);
        }
        // Cancel monitor tasks for detached instances without killing their processes
        for h in self.instances.values() {
            h.cancel.cancel();
        }
        self.persist_registry();
    }

    fn spawn_monitors(&self, record: &RunningRecord, cancel: CancellationToken, reattached: bool) {
        // 1. File-backed async log tailer
        let log_path = record.log_path.clone();
        let port = record.port;
        let tx_log = self.evt_tx.clone();
        let cancel_log = cancel.clone();
        let rep_log = self.repaint.clone();
        tokio::spawn(async move {
            tail_log_file(log_path, port, reattached, tx_log, cancel_log, rep_log).await;
        });

        // 2. Health, liveness, and /slots telemetry poller (skips /slots on Magnitude)
        let rec_clone = record.clone();
        let http = self.http.clone();
        let tx_health = self.evt_tx.clone();
        let exit_tx = self.exit_tx.clone();
        let cancel_health = cancel;
        let rep_health = self.repaint.clone();
        tokio::spawn(async move {
            let mut last_status = InstanceStatus::Starting;
            let mut last_slots: Option<SlotTelemetry> = None;
            let mut interval = tokio::time::interval(Duration::from_millis(1200));
            let mut tick_count: u64 = 0;
            loop {
                tokio::select! {
                    _ = cancel_health.cancelled() => break,
                    _ = interval.tick() => {
                        tick_count += 1;
                        let pid = rec_clone.pid;
                        let is_mag = rec_clone.backend == RuntimeBackend::Magnitude;
                        let alive = tokio::task::spawn_blocking(move || {
                            if is_mag {
                                true
                            } else {
                                is_llama_server_pid(pid)
                            }
                        })
                        .await
                        .unwrap_or(false);
                        if !alive {
                            let _ = exit_tx.send((rec_clone.port, "Process exited".to_string()));
                            break;
                        }
                        let healthy = if is_mag {
                            crate::magnitude::probe_magnitude_http(&http).await
                        } else {
                            probe_health(&http, &rec_clone.host, rec_clone.port).await
                        };
                        let next = if healthy {
                            InstanceStatus::Running
                        } else {
                            InstanceStatus::Starting
                        };
                        if next != last_status {
                            last_status = next;
                            let _ = tx_health.try_send(ServerEvent::Snapshot(InstanceSnapshot {
                                record: rec_clone.clone(),
                                status: next,
                                reattached,
                            }));
                            rep_health();
                        }
                        // Poll /slots every ~2.4s while running (llama-server only)
                        if !is_mag && healthy && tick_count % 2 == 0 {
                            if let Some(tel) = probe_slots(&http, &rec_clone.host, rec_clone.port).await {
                                if last_slots.as_ref() != Some(&tel) {
                                    last_slots = Some(tel.clone());
                                    let _ = tx_health.try_send(ServerEvent::Slots {
                                        port: rec_clone.port,
                                        telemetry: tel,
                                    });
                                    rep_health();
                                }
                            }
                        }
                    }
                }
            }
        });
    }
}

async fn tail_log_file(
    path: PathBuf,
    port: u16,
    seek_tail: bool,
    tx: mpsc::Sender<ServerEvent>,
    cancel: CancellationToken,
    repaint: Arc<dyn Fn() + Send + Sync>,
) {
    const MAX_READ_BYTES: u64 = 64 * 1024;
    const MAX_LAG_BYTES: u64 = 256 * 1024;
    const MAX_REMAINDER_BYTES: usize = 16 * 1024;

    let mut offset: u64 = 0;
    if seek_tail {
        if let Ok(meta) = std::fs::metadata(&path) {
            offset = meta.len().saturating_sub(32 * 1024);
        }
    }
    let mut remainder = String::new();
    let mut interval = tokio::time::interval(Duration::from_millis(250));
    loop {
        tokio::select! {
            _ = cancel.cancelled() => break,
            _ = interval.tick() => {
                if let Ok(mut file) = std::fs::File::open(&path) {
                    if let Ok(meta) = file.metadata() {
                        let len = meta.len();
                        if len < offset {
                            offset = 0;
                            remainder.clear();
                        } else if len.saturating_sub(offset) > MAX_LAG_BYTES {
                            // Jump near tail if we fell far behind (e.g. system sleep)
                            offset = len.saturating_sub(MAX_READ_BYTES);
                            remainder.clear();
                        }
                        if len > offset && file.seek(SeekFrom::Start(offset)).is_ok() {
                            let mut buf = Vec::new();
                            if let Ok(n) = file.take(MAX_READ_BYTES).read_to_end(&mut buf) {
                                if n > 0 {
                                    offset += n as u64;
                                    let chunk = String::from_utf8_lossy(&buf);
                                    remainder.push_str(&chunk);
                                    let mut lines = Vec::new();
                                    while let Some(pos) = remainder.find('\n') {
                                        let line = remainder[..pos].trim_end_matches('\r').to_string();
                                        remainder.drain(..=pos);
                                        if !line.is_empty() {
                                            lines.push(line);
                                        }
                                    }
                                    if remainder.len() > MAX_REMAINDER_BYTES {
                                        remainder.clear();
                                    }
                                    if remainder.capacity() > 32 * 1024 {
                                        remainder.shrink_to(4096);
                                    }
                                    if !lines.is_empty() {
                                        // Non-blocking try_send prevents unbounded growth while minimized
                                        let _ = tx.try_send(ServerEvent::LogLines { port, lines });
                                        repaint();
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

pub async fn probe_health(http: &reqwest::Client, host: &str, port: u16) -> bool {
    let connect_host = local_connect_host(host);
    let url = format!("http://{connect_host}:{port}/health");
    let Ok(resp) = http.get(url).send().await else {
        return false;
    };
    if !resp.status().is_success() {
        return false;
    }
    resp.json::<serde_json::Value>()
        .await
        .ok()
        .and_then(|v| v.get("status").and_then(|s| s.as_str()).map(|s| s == "ok"))
        .unwrap_or(false)
}

pub async fn probe_slots(http: &reqwest::Client, host: &str, port: u16) -> Option<SlotTelemetry> {
    let connect_host = local_connect_host(host);
    let url = format!("http://{connect_host}:{port}/slots");
    let resp = http.get(url).send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let val = resp.json::<serde_json::Value>().await.ok()?;
    let arr = val.as_array()?;
    let total_slots = arr.len();
    let mut busy_slots = 0usize;
    let mut kv_used_tokens = 0u64;
    let mut kv_total_tokens = 0u64;
    for slot in arr {
        if slot.get("is_processing").and_then(|v| v.as_bool()).unwrap_or(false) {
            busy_slots += 1;
        }
        kv_total_tokens += slot.get("n_ctx").and_then(|v| v.as_u64()).unwrap_or(0);
        // llama.cpp slots expose cached/past token counts differently across builds
        let past = slot
            .get("n_past")
            .or_else(|| slot.get("next_token").and_then(|nt| nt.get("n_decoded")))
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        kv_used_tokens += past;
    }
    Some(SlotTelemetry {
        total_slots,
        busy_slots,
        kv_used_tokens,
        kv_total_tokens,
    })
}

pub fn push_bounded_logs(buf: &mut VecDeque<String>, incoming: Vec<String>) {
    for line in incoming {
        if buf.len() >= MAX_LOG_LINES {
            buf.pop_front();
        }
        buf.push_back(line);
    }
}

fn apply_shared_lib_env_std(cmd: &mut std::process::Command, dir: &Path) {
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

/// Check that `pid` is alive AND its executable image is `llama-server(.exe)` to prevent PID reuse bugs.
#[cfg(windows)]
pub fn is_llama_server_pid(pid: u32) -> bool {
    use windows_sys::Win32::Foundation::{CloseHandle, STILL_ACTIVE};
    use windows_sys::Win32::System::Threading::{
        GetExitCodeProcess, OpenProcess, QueryFullProcessImageNameW,
        PROCESS_QUERY_LIMITED_INFORMATION,
    };
    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if handle.is_null() {
            return false;
        }
        let mut code: u32 = 0;
        let ok = GetExitCodeProcess(handle, &mut code);
        if ok == 0 || code != STILL_ACTIVE as u32 {
            CloseHandle(handle);
            return false;
        }
        let mut buf = [0u16; 1024];
        let mut len = buf.len() as u32;
        let name_ok = QueryFullProcessImageNameW(handle, 0, buf.as_mut_ptr(), &mut len);
        CloseHandle(handle);
        if name_ok == 0 || len == 0 {
            return false;
        }
        let path = String::from_utf16_lossy(&buf[..len as usize]).to_ascii_lowercase();
        path.ends_with("llama-server.exe") || path.ends_with("llama-server")
    }
}

#[cfg(target_os = "linux")]
pub fn is_llama_server_pid(pid: u32) -> bool {
    if let Ok(cmdline) = std::fs::read(format!("/proc/{pid}/cmdline")) {
        let s = String::from_utf8_lossy(&cmdline).to_ascii_lowercase();
        if s.contains("llama-server") {
            return true;
        }
    }
    if let Ok(comm) = std::fs::read_to_string(format!("/proc/{pid}/comm")) {
        return comm.trim().to_ascii_lowercase().contains("llama-server");
    }
    false
}

#[cfg(target_os = "macos")]
pub fn is_llama_server_pid(pid: u32) -> bool {
    let Ok(out) = std::process::Command::new("ps")
        .args(["-p", &pid.to_string(), "-o", "comm="])
        .output()
    else {
        return false;
    };
    if !out.status.success() {
        return false;
    }
    String::from_utf8_lossy(&out.stdout)
        .trim()
        .to_ascii_lowercase()
        .contains("llama-server")
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
pub fn is_llama_server_pid(_pid: u32) -> bool {
    false
}

/// Terminate a process and all of its child processes (critical on Windows so
/// child engine binaries like `magnitude-service.exe` release GPU VRAM).
pub fn terminate_process_tree(pid: u32) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let ok = std::process::Command::new("taskkill")
            .args(["/F", "/T", "/PID", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW)
            .status()
            .is_ok_and(|s| s.success());
        if !ok {
            terminate_pid(pid);
        }
    }
    #[cfg(not(windows))]
    {
        terminate_pid(pid);
    }
}

#[cfg(windows)]
pub fn terminate_pid(pid: u32) {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{OpenProcess, TerminateProcess, PROCESS_TERMINATE};
    unsafe {
        let handle = OpenProcess(PROCESS_TERMINATE, 0, pid);
        if !handle.is_null() {
            TerminateProcess(handle, 1);
            CloseHandle(handle);
        }
    }
}

#[cfg(unix)]
pub fn terminate_pid(pid: u32) {
    let _ = std::process::Command::new("kill")
        .args(["-TERM", &pid.to_string()])
        .status();
}

#[cfg(not(any(windows, unix)))]
pub fn terminate_pid(_pid: u32) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_wildcard_hosts_to_loopback() {
        assert_eq!(local_connect_host("0.0.0.0"), "127.0.0.1");
        assert_eq!(local_connect_host("::"), "127.0.0.1");
        assert_eq!(local_connect_host(""), "127.0.0.1");
        assert_eq!(local_connect_host("127.0.0.1"), "127.0.0.1");
        assert_eq!(local_connect_host("192.168.1.50"), "192.168.1.50");
    }
}
