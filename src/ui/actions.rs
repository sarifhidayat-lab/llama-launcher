use super::{
    AppCommand, AsyncUiEvent, HfJobUiState, LlamaLauncherApp, QuickTestOutput,
};
use crate::benchmark::run_benchmark_sweep;
use crate::gguf::GgufMetadata;
use crate::hardware;
use crate::hf::{self, DownloadJobRecord, DownloadJobStatus, HfGgufItem, HfModelSummary};
use crate::model::{LaunchMode, LaunchProfile, ModelEntry, ServerParams};
use crate::opencode;
use crate::server::local_connect_host;
use crate::skills::{self, InstallTarget, OnlineSkillItem, SkillEntry};
use crate::store;
use crate::ui::dock::ToolWindowId;
use crate::updater::{self, DownloadEvent};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;

impl LlamaLauncherApp {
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
        let Some(Ok(rel)) = &self.latest_release else {
            return;
        };
        let Some(asset) = rel.assets.get(asset_idx).cloned() else {
            return;
        };
        let companion = updater::find_companion_cudart(&asset, &rel.all_assets);
        let tag = rel.tag_name.clone();
        let dedup_key = format!("llama:{tag}:{}", asset.name);
        if self
            .binary_downloads
            .iter()
            .any(|b| b.dedup_key == dedup_key && b.status.is_active())
        {
            self.open_downloads_drawer();
            self.notify(
                super::notifications::NotificationLevel::Warning,
                super::notifications::NotificationCategory::Download,
                format!("Download already in progress for {}", asset.name),
            );
            return;
        }

        let job_id = self.next_binary_dl_id;
        self.next_binary_dl_id = self.next_binary_dl_id.wrapping_add(1).max(1);
        let conns = self.config.hf_parallel_connections.clamp(1, 8);
        let total = asset
            .size_bytes
            .saturating_add(companion.as_ref().map(|c| c.size_bytes).unwrap_or(0));
        let cancel = CancellationToken::new();
        self.binary_downloads.insert(
            0,
            super::downloads_panel::BinaryDownloadJob {
                id: job_id,
                kind: super::downloads_panel::BinaryDownloadKind::LlamaServer,
                dedup_key,
                label: format!("{tag} — {}", asset.name),
                status: super::downloads_panel::BinaryDownloadStatus::Downloading,
                status_detail: format!("Starting parallel download ({conns}x)..."),
                downloaded: 0,
                total,
                speed_bps: 0.0,
                chunk_ratios: Vec::new(),
                connections: conns,
                started_at: chrono::Local::now(),
                dest_path: None,
                cancel: Some(cancel.clone()),
            },
        );
        self.open_downloads_drawer();
        self.notify(
            super::notifications::NotificationLevel::Info,
            super::notifications::NotificationCategory::Download,
            format!("Started llama.cpp download ({conns}x): {}", asset.name),
        );

        let dest_root = store::binaries_dir();
        let tx = self.dl_tx.clone();
        let ctx = self.egui_ctx.clone();
        self.rt.spawn(async move {
            updater::download_and_install_llama_asset(
                job_id,
                asset,
                companion,
                tag,
                dest_root,
                conns,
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
        self.hf_ui.readme_images.clear();
        self.hf_ui.readme_show_full = false;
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

    pub fn trigger_readme_images(&mut self, repo_id: String, urls: Vec<String>) {
        let token = self.effective_hf_token();
        for url in urls {
            if self.hf_ui.readme_images.contains_key(&url) {
                continue;
            }
            self.hf_ui
                .readme_images
                .insert(url.clone(), super::ReadmeImageState::Loading);
            let tx = self.async_tx.clone();
            let ctx = self.egui_ctx.clone();
            let repo_c = repo_id.clone();
            let tok_c = token.clone();
            self.rt.spawn(async move {
                let result = hf::fetch_and_decode_readme_image(&url, tok_c.as_deref()).await;
                let _ = tx.send(AsyncUiEvent::HfReadmeImage {
                    repo_id: repo_c,
                    url,
                    result,
                });
                ctx.request_repaint();
            });
        }
    }

    pub fn persist_hf_downloads(&self) {
        let recs: Vec<DownloadJobRecord> = self.hf_ui.jobs.iter().map(|j| j.record.clone()).collect();
        let _ = store::save_downloads(&recs);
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
        self.open_downloads_drawer();
        self.notify(
            super::notifications::NotificationLevel::Info,
            super::notifications::NotificationCategory::Download,
            format!("Started parallel download ({conns}x) [{job_id:.8}]"),
        );
    }

    pub fn pause_all_hf_downloads(&mut self) {
        for job in &mut self.hf_ui.jobs {
            if matches!(
                job.record.status,
                DownloadJobStatus::Downloading | DownloadJobStatus::Queued
            ) {
                if let Some(tok) = job.cancel.take() {
                    tok.cancel();
                }
                job.record.status = DownloadJobStatus::Paused;
                job.speed_bps = 0.0;
            }
        }
        self.persist_hf_downloads();
    }

    pub fn resume_all_hf_downloads(&mut self) {
        let paused_ids: Vec<String> = self
            .hf_ui
            .jobs
            .iter()
            .filter(|j| matches!(j.record.status, DownloadJobStatus::Paused))
            .map(|j| j.record.id.clone())
            .collect();
        for id in paused_ids {
            self.resume_hf_download_job(&id);
        }
    }

    pub fn cancel_binary_download(&mut self, job_id: u64) {
        if let Some(job) = self.binary_downloads.iter_mut().find(|b| b.id == job_id) {
            if let Some(tok) = job.cancel.take() {
                tok.cancel();
            }
            job.status = super::downloads_panel::BinaryDownloadStatus::Cancelled;
            job.status_detail = "Cancelling...".to_string();
            job.speed_bps = 0.0;
        }
    }

    pub fn remove_binary_download(&mut self, job_id: u64) {
        if let Some(pos) = self.binary_downloads.iter().position(|b| b.id == job_id) {
            let job = self.binary_downloads.remove(pos);
            if let Some(tok) = job.cancel {
                tok.cancel();
            }
        }
    }

    pub fn clear_completed_downloads(&mut self) {
        self.clear_completed_hf_downloads();
        self.binary_downloads.retain(|b| !b.status.is_finished());
    }

    pub fn open_folder_in_explorer(&mut self, path: &std::path::Path) {
        let target = if path.is_file() {
            path.parent().unwrap_or(path)
        } else {
            path
        };
        let _ = std::fs::create_dir_all(target);
        #[cfg(windows)]
        let res = std::process::Command::new("explorer").arg(target).spawn();
        #[cfg(target_os = "macos")]
        let res = std::process::Command::new("open").arg(target).spawn();
        #[cfg(all(unix, not(target_os = "macos")))]
        let res = std::process::Command::new("xdg-open").arg(target).spawn();

        if let Err(e) = res {
            self.notify(
                super::notifications::NotificationLevel::Error,
                super::notifications::NotificationCategory::System,
                format!("Failed to open folder: {e}"),
            );
        }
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
        let dedup_key = "magnitude:latest".to_string();
        if self
            .binary_downloads
            .iter()
            .any(|b| b.dedup_key == dedup_key && b.status.is_active())
        {
            self.open_downloads_drawer();
            self.notify(
                super::notifications::NotificationLevel::Warning,
                super::notifications::NotificationCategory::Download,
                "Magnitude download is already in progress.",
            );
            return;
        }
        let job_id = self.next_binary_dl_id;
        self.next_binary_dl_id = self.next_binary_dl_id.wrapping_add(1).max(1);
        let conns = self.config.hf_parallel_connections.clamp(1, 8);
        let cancel = CancellationToken::new();
        self.binary_downloads.insert(
            0,
            super::downloads_panel::BinaryDownloadJob {
                id: job_id,
                kind: super::downloads_panel::BinaryDownloadKind::Magnitude,
                dedup_key,
                label: "Magnitude CLI & Engine".to_string(),
                status: super::downloads_panel::BinaryDownloadStatus::Downloading,
                status_detail: "Fetching latest release metadata...".to_string(),
                downloaded: 0,
                total: 0,
                speed_bps: 0.0,
                chunk_ratios: Vec::new(),
                connections: conns,
                started_at: chrono::Local::now(),
                dest_path: None,
                cancel: Some(cancel.clone()),
            },
        );
        self.open_downloads_drawer();
        self.notify(
            super::notifications::NotificationLevel::Info,
            super::notifications::NotificationCategory::Download,
            format!("Started Magnitude CLI & engine download ({conns}x)"),
        );

        let tx = self.dl_tx.clone();
        let ctx = self.egui_ctx.clone();
        let gh_token = {
            let s = self.config.github_token.trim();
            (!s.is_empty()).then(|| s.to_string())
        };
        let binaries_root = crate::store::binaries_dir();
        self.rt.spawn(async move {
            match crate::updater::fetch_latest_magnitude_release(gh_token.as_deref(), false).await {
                Ok(rel) => {
                    crate::updater::download_and_install_magnitude(
                        job_id,
                        rel,
                        binaries_root,
                        conns,
                        cancel,
                        tx,
                        move || ctx.request_repaint(),
                    )
                    .await;
                }
                Err(e) => {
                    let _ = tx.send(DownloadEvent::Error {
                        job_id,
                        error: format!("Failed fetching Magnitude release: {e}"),
                    });
                    ctx.request_repaint();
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
        let resolved = self.resolve_profile_runtime(&model, &profile);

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

    pub(super) fn continue_magnitude_launch(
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

}
