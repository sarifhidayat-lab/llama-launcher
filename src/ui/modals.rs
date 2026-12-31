use crate::ui::dock::ToolWindowId;
use crate::ui::{theme, AppCommand, LlamaLauncherApp, WorkspaceView};
use eframe::egui;

impl LlamaLauncherApp {
    pub(super) fn draw_confirm_slow_storage_modal(&mut self, ctx: &egui::Context) {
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

    pub(super) fn draw_confirm_stop_llama_modal(&mut self, ctx: &egui::Context) {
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

    pub(super) fn draw_prerun_readiness_dialog(&mut self, ctx: &egui::Context) {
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
            .default_width(720.0)
            .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
            .show(ctx, |ui| {
                if let Some(ref report) = self.prerun_report {
                    egui::Grid::new("prerun_readiness_grid")
                        .num_columns(2)
                        .spacing([12.0, 6.0])
                        .show(ui, |ui| {
                            for item in &report.items {
                                let (icon, col) = match item.status {
                                    crate::readiness::ReadinessStatus::Ready => {
                                        ("OK", theme::ACCENT_GREEN)
                                    }
                                    crate::readiness::ReadinessStatus::OptionalMissing => {
                                        ("OPT", theme::ACCENT_AMBER)
                                    }
                                    crate::readiness::ReadinessStatus::Blocking => {
                                        ("REQ", theme::ACCENT_RED)
                                    }
                                };
                                ui.horizontal(|ui| {
                                    ui.colored_label(
                                        col,
                                        egui::RichText::new(format!("[{icon}]")).strong(),
                                    );
                                    ui.weak(format!("[{}]", item.category));
                                    ui.strong(item.label);
                                    ui.weak(format!("— {}", item.detail));
                                });
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| match item.action {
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
                                    },
                                );
                                ui.end_row();
                            }
                        });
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
