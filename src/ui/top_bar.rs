use super::{AppCommand, AppTab, LlamaLauncherApp, WorkspaceView};
use crate::hardware;
use crate::hf::DownloadJobStatus;
use crate::model::{LaunchMode, LlamaInstallation};
use crate::server::{local_connect_host, InstanceStatus};
use crate::store;
use crate::ui::dock::ToolWindowId;
use crate::ui::theme;
use eframe::egui;
use std::path::PathBuf;

impl LlamaLauncherApp {
    pub(super) fn draw_top_bar(&mut self, ctx: &egui::Context) {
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
                        let dl_lbl = if self.downloads_drawer_open {
                            "[x] Download Manager"
                        } else {
                            "[ ] Download Manager"
                        };
                        if ui.button(dl_lbl).clicked() {
                            self.toggle_downloads_drawer();
                            ui.close_menu();
                        }
                        let unread = self.notifications.unread_count();
                        let notif_lbl = match (self.notifications.drawer_open, unread) {
                            (true, 0) => "[x] Notification Center".to_string(),
                            (true, n) => format!("[x] Notification Center ({n})"),
                            (false, 0) => "[ ] Notification Center".to_string(),
                            (false, n) => format!("[ ] Notification Center ({n})"),
                        };
                        if ui.button(notif_lbl).clicked() {
                            self.toggle_notifications_drawer();
                            ui.close_menu();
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

    pub(super) fn draw_first_run_banner(&mut self, ctx: &egui::Context) {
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
    }

    pub(super) fn draw_status_bar(&mut self, ctx: &egui::Context) {
        // Visual Studio 2026 Dynamic Status Bar (#007ACC Ready | #68217A Running | #CA5100 Busy)
        let active_dl_count = self.active_download_count();
        let status_bg = if self.bench.running || active_dl_count > 0 {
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
                    let mut open_dl_clicked = false;
                    let mut open_notif_clicked = false;

                    if let Some((msg, _)) = &self.toast {
                        let resp = ui
                            .add(
                                egui::Label::new(
                                    egui::RichText::new(msg).color(egui::Color32::WHITE),
                                )
                                .sense(egui::Sense::click()),
                            )
                            .on_hover_text("Click to open Notification Center");
                        if resp.clicked() {
                            open_notif_clicked = true;
                        }
                    } else if let Some(dl) = self
                        .binary_downloads
                        .iter()
                        .find(|b| b.status.is_active())
                    {
                        let txt = format!("{} — {}", dl.kind.label(), dl.status_detail);
                        let resp = ui
                            .add(
                                egui::Label::new(
                                    egui::RichText::new(txt).color(egui::Color32::WHITE),
                                )
                                .sense(egui::Sense::click()),
                            )
                            .on_hover_text("Click to open Download Manager");
                        if resp.clicked() {
                            open_dl_clicked = true;
                        }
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
                        let txt = format!(
                            "Downloading {} ({}x): {:.0}% | {:.1} MB/s",
                            job.record.repo_id, job.record.connections, pct, mb_s
                        );
                        let resp = ui
                            .add(
                                egui::Label::new(
                                    egui::RichText::new(txt).color(egui::Color32::WHITE),
                                )
                                .sense(egui::Sense::click()),
                            )
                            .on_hover_text("Click to open Download Manager");
                        if resp.clicked() {
                            open_dl_clicked = true;
                        }
                    } else if self.bench.running {
                        let txt = format!(
                            "Benchmarking {}/{}: {}",
                            self.bench.current_idx, self.bench.total, self.bench.current_label
                        );
                        ui.label(egui::RichText::new(txt).color(egui::Color32::WHITE));
                    } else if !self.instances.is_empty() {
                        let txt =
                            format!("Running {} llama-server instance(s)", self.instances.len());
                        ui.label(egui::RichText::new(txt).color(egui::Color32::WHITE));
                    } else {
                        ui.label(egui::RichText::new("Ready").color(egui::Color32::WHITE));
                    }

                    // Right-aligned System Telemetry & Global Panel Controls
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        // Notification Center button with unread count & severity color
                        let unread = self.notifications.unread_count();
                        let highest_lvl = self.notifications.highest_unread_level();
                        let notif_lbl = if unread > 0 {
                            format!("Notifications ({unread})")
                        } else {
                            "Notifications".to_string()
                        };
                        let notif_color = match highest_lvl {
                            Some(super::notifications::NotificationLevel::Error) => {
                                egui::Color32::from_rgb(255, 195, 195)
                            }
                            Some(super::notifications::NotificationLevel::Warning) => {
                                egui::Color32::from_rgb(255, 232, 165)
                            }
                            _ => egui::Color32::WHITE,
                        };
                        let notif_btn = ui
                            .small_button(egui::RichText::new(notif_lbl).color(notif_color))
                            .on_hover_text("Toggle Notification Center");
                        if unread > 0 {
                            let dot_col = highest_lvl
                                .map(|l| l.color())
                                .unwrap_or(theme::ACCENT_CYAN);
                            let dot_pos = egui::pos2(
                                notif_btn.rect.right() - 4.0,
                                notif_btn.rect.top() + 4.0,
                            );
                            ui.painter().circle_filled(dot_pos, 3.0, dot_col);
                        }
                        if notif_btn.clicked() {
                            self.toggle_notifications_drawer();
                        }

                        // Download Manager button + live status bar progress bar when active
                        let dl_lbl = if active_dl_count > 0 {
                            format!("Downloads ({active_dl_count})")
                        } else {
                            "Downloads".to_string()
                        };
                        if ui
                            .small_button(egui::RichText::new(dl_lbl).color(egui::Color32::WHITE))
                            .on_hover_text("Toggle Centralized Download Manager")
                            .clicked()
                        {
                            self.toggle_downloads_drawer();
                        }

                        if active_dl_count > 0 {
                            let (dl_bytes, tot_bytes) = self.aggregate_active_download_progress();
                            let frac = if tot_bytes > 0 {
                                (dl_bytes as f64 / tot_bytes as f64).clamp(0.0, 1.0) as f32
                            } else {
                                0.0
                            };
                            let speed_mb = self.aggregate_download_speed_bps() / (1024.0 * 1024.0);
                            let bar_txt = if tot_bytes > 0 {
                                format!("DL {:.0}% | {:.1} MB/s", frac * 100.0, speed_mb)
                            } else {
                                "DL active...".to_string()
                            };
                            let bar_resp = ui
                                .add(
                                    egui::ProgressBar::new(frac)
                                        .desired_width(142.0)
                                        .fill(egui::Color32::from_rgba_unmultiplied(
                                            255, 255, 255, 90,
                                        ))
                                        .text(bar_txt),
                                )
                                .on_hover_text("Click to open Download Manager");
                            if bar_resp.interact(egui::Sense::click()).clicked() {
                                open_dl_clicked = true;
                            }
                        }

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

                    if open_dl_clicked {
                        self.open_downloads_drawer();
                    }
                    if open_notif_clicked {
                        self.open_notifications_drawer();
                    }
                });
            });
    }
}
