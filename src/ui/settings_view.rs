use crate::hardware;
use crate::hf::{self, DownloadJobStatus};
use crate::model::LlamaInstallation;
use crate::store;
use crate::ui::{editor, theme, AppCommand, LlamaLauncherApp};
use crate::updater;
use eframe::egui;
use std::collections::HashSet;
use std::path::PathBuf;

impl LlamaLauncherApp {
    pub(super) fn draw_settings(&mut self, ui: &mut egui::Ui) {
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
                                    let dlg = dlg.add_filter("Executable", &["exe"]);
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
                                let mag_downloading = self.has_active_binary_download_of(
                                    super::downloads_panel::BinaryDownloadKind::Magnitude,
                                );
                                if ui
                                    .add_enabled(
                                        !mag_downloading,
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
                let mut open_dl_mgr_clicked = false;
                let latest_rel_clone = self.latest_release.clone();
                let checking_rel = self.checking_release;
                let has_active_dl = self.has_active_binary_download_of(
                    super::downloads_panel::BinaryDownloadKind::LlamaServer,
                );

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

                        if has_active_dl || self.active_download_count() > 0 {
                            settings_row(
                                ui,
                                "Downloads:",
                                Box::new(|ui| {
                                    if ui.button("Open Download Manager").clicked() {
                                        open_dl_mgr_clicked = true;
                                    }
                                }),
                            );
                        }
                    },
                );

                if check_release_clicked {
                    self.trigger_release_check();
                }
                if let Some(idx) = download_asset_idx {
                    self.trigger_llama_download(idx);
                }
                if open_dl_mgr_clicked {
                    self.open_downloads_drawer();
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
}
