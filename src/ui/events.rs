use super::downloads_panel::{BinaryDownloadStatus, MAX_BINARY_DOWNLOAD_HISTORY};
use super::notifications::{NotificationCategory, NotificationLevel};
use super::{
    AppCommand, AsyncUiEvent, HardwareEvent, LlamaLauncherApp, TelemetrySample, UiInstance,
    MAX_BENCH_LOG_LINES,
};
use crate::benchmark::{score_and_pick_winner, BenchEvent};
use crate::hardware;
use crate::hf::{self, DownloadJobStatus, HfDownloadEvent};
use crate::model::ModelEntry;
use crate::server::{push_bounded_logs, ServerEvent};
use crate::skills;
use crate::store;
use crate::ui::dock::{self, ToolWindowId};
use crate::updater::DownloadEvent;
use std::collections::VecDeque;
use std::fs;
use std::path::PathBuf;

impl LlamaLauncherApp {
    pub(super) fn handle_dropped_files(&mut self, paths: Vec<PathBuf>) {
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

    pub(super) fn drain_events(&mut self) {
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
                    let images_to_fetch = if let Ok(ref doc) = res {
                        if doc.repo_id == hf::normalize_repo_id(&self.hf_ui.selected_repo) {
                            Some((doc.repo_id.clone(), doc.image_urls.clone()))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    self.hf_ui.repo_readme = Some(res);
                    if let Some((repo_id, urls)) = images_to_fetch {
                        self.trigger_readme_images(repo_id, urls);
                    }
                }
                AsyncUiEvent::HfReadmeImage {
                    repo_id,
                    url,
                    result,
                } => {
                    if repo_id != hf::normalize_repo_id(&self.hf_ui.selected_repo) {
                        continue;
                    }
                    let state = match result {
                        Ok(img) => {
                            let color_img = eframe::egui::ColorImage::from_rgba_unmultiplied(
                                [img.width, img.height],
                                &img.rgba,
                            );
                            let tex = self.egui_ctx.load_texture(
                                format!("hf_readme_img:{url}"),
                                color_img,
                                eframe::egui::TextureOptions::LINEAR,
                            );
                            super::ReadmeImageState::Ready(tex, [img.width, img.height])
                        }
                        Err(_) => super::ReadmeImageState::Failed,
                    };
                    self.hf_ui.readme_images.insert(url, state);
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
                    job_id,
                    label,
                    downloaded,
                    total,
                    speed_bps,
                    chunk_ratios,
                } => {
                    if let Some(dl) = self.binary_downloads.iter_mut().find(|b| b.id == job_id) {
                        dl.status = BinaryDownloadStatus::Downloading;
                        dl.status_detail = label;
                        dl.downloaded = downloaded;
                        if total > 0 {
                            dl.total = total;
                        }
                        dl.speed_bps = speed_bps;
                        dl.chunk_ratios = chunk_ratios;
                    }
                }
                DownloadEvent::Status { job_id, status } => {
                    if let Some(dl) = self.binary_downloads.iter_mut().find(|b| b.id == job_id) {
                        if status.starts_with("Extracting") || status.starts_with("Verifying") {
                            dl.status = BinaryDownloadStatus::Extracting;
                            dl.speed_bps = 0.0;
                        }
                        dl.status_detail = status;
                    }
                }
                DownloadEvent::LlamaInstalled {
                    job_id,
                    installation: inst,
                } => {
                    let exe = inst.path.clone();
                    let lbl = inst.label.clone();
                    if let Some(dl) = self.binary_downloads.iter_mut().find(|b| b.id == job_id) {
                        dl.status = BinaryDownloadStatus::Completed;
                        dl.status_detail = format!("Installed {lbl}");
                        dl.downloaded = dl.total.max(dl.downloaded);
                        dl.speed_bps = 0.0;
                        dl.dest_path = Some(exe.clone());
                        dl.cancel = None;
                    }
                    self.trim_binary_download_history();
                    self.config
                        .llama_installations
                        .retain(|i| i.path != inst.path);
                    self.config.llama_installations.push(inst);
                    self.select_llama_installation(exe);
                    self.notify(
                        NotificationLevel::Success,
                        NotificationCategory::Download,
                        format!("Installed & switched to llama-server {lbl}"),
                    );
                }
                DownloadEvent::MagnitudeInstalled { job_id, path } => {
                    if let Some(dl) = self.binary_downloads.iter_mut().find(|b| b.id == job_id) {
                        dl.status = BinaryDownloadStatus::Completed;
                        dl.status_detail = "Installed & verified".to_string();
                        dl.downloaded = dl.total.max(dl.downloaded);
                        dl.speed_bps = 0.0;
                        dl.dest_path = Some(path.clone());
                        dl.cancel = None;
                    }
                    self.trim_binary_download_history();
                    self.config.magnitude_path = Some(path.clone());
                    self.save_config_quiet();
                    self.send_cmd(AppCommand::RefreshMagnitude {
                        mag_override: Some(path),
                    });
                    self.refresh_readiness_report();
                    self.notify(
                        NotificationLevel::Success,
                        NotificationCategory::Download,
                        "Installed Magnitude CLI & engine",
                    );
                }
                DownloadEvent::Error { job_id, error } => {
                    if let Some(dl) = self.binary_downloads.iter_mut().find(|b| b.id == job_id) {
                        dl.status = BinaryDownloadStatus::Failed(error.clone());
                        dl.status_detail = "Failed".to_string();
                        dl.speed_bps = 0.0;
                        dl.cancel = None;
                    }
                    self.trim_binary_download_history();
                    self.notify(
                        NotificationLevel::Error,
                        NotificationCategory::Download,
                        format!("Download error: {error}"),
                    );
                }
                DownloadEvent::Cancelled { job_id } => {
                    if let Some(dl) = self.binary_downloads.iter_mut().find(|b| b.id == job_id) {
                        dl.status = BinaryDownloadStatus::Cancelled;
                        dl.status_detail = "Cancelled".to_string();
                        dl.speed_bps = 0.0;
                        dl.cancel = None;
                    }
                    self.trim_binary_download_history();
                    self.notify(
                        NotificationLevel::Warning,
                        NotificationCategory::Download,
                        "Download cancelled",
                    );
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
                    self.notify(
                        NotificationLevel::Success,
                        NotificationCategory::Download,
                        format!(
                            "Download complete ({files_count} file(s)); added {added} model(s)"
                        ),
                    );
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
                    self.notify(
                        NotificationLevel::Error,
                        NotificationCategory::Download,
                        format!("HF download failed: {error}"),
                    );
                }
            }
        }
        if hf_jobs_dirty {
            self.persist_hf_downloads();
        }
    }

    fn trim_binary_download_history(&mut self) {
        let mut finished_seen = 0usize;
        self.binary_downloads.retain(|b| {
            if b.status.is_active() {
                true
            } else {
                finished_seen += 1;
                finished_seen <= MAX_BINARY_DOWNLOAD_HISTORY
            }
        });
    }


    pub(super) fn sync_monitor_poller(&mut self) {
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

}
