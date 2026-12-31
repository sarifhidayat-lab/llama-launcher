use crate::hardware;
use crate::model::LaunchMode;
use crate::server::{local_connect_host, InstanceStatus};
use crate::ui::{theme, AppCommand, LlamaLauncherApp};
use eframe::egui;

pub fn draw_console(app: &mut LlamaLauncherApp, ui: &mut egui::Ui) {
    if app.instances.is_empty() {
        ui.centered_and_justified(|ui| {
            ui.label("No running llama-server instances. Launch a profile from the Profile Editor.");
        });
        return;
    }

    // Parallel instance selector tabs
    let ports: Vec<u16> = app.instances.keys().copied().collect();
    if app
        .selected_console_port
        .is_none_or(|p| !app.instances.contains_key(&p))
    {
        app.selected_console_port = ports.first().copied();
    }

    ui.horizontal_wrapped(|ui| {
        for &p in &ports {
            let inst = &app.instances[&p];
            let selected = app.selected_console_port == Some(p);
            let dot_color = match inst.snapshot.status {
                InstanceStatus::Running => theme::ACCENT_GREEN,
                InstanceStatus::Starting => theme::ACCENT_AMBER,
            };
            let mode_tag = match inst.snapshot.record.mode {
                LaunchMode::Detached => "Detached",
                LaunchMode::Managed => "Managed",
            };
            let engine_tag = if inst.snapshot.record.backend == crate::model::RuntimeBackend::Magnitude {
                "Magnitude"
            } else {
                "llama"
            };
            theme::status_dot(ui, dot_color);
            let label = format!(":{p} {} [{engine_tag} · {mode_tag}]", inst.snapshot.record.alias);
            if ui.selectable_label(selected, label).clicked() {
                app.selected_console_port = Some(p);
            }
        }
    });
    ui.separator();

    let Some(port) = app.selected_console_port else {
        return;
    };
    let Some(inst) = app.instances.get_mut(&port) else {
        return;
    };

    let rec = inst.snapshot.record.clone();
    let status = inst.snapshot.status;
    let reattached = inst.snapshot.reattached;
    let slots = inst.slots.clone();
    let connect_host = local_connect_host(&rec.host);
    let endpoint = if rec.backend == crate::model::RuntimeBackend::Magnitude {
        format!("http://{connect_host}:{}/inference/v1", rec.port)
    } else {
        format!("http://{connect_host}:{}/v1", rec.port)
    };
    let webui_url = format!("http://{connect_host}:{}/", rec.port);

    let mut stop_clicked = false;
    let mut check_skills_clicked = false;
    let mut open_webui_err: Option<String> = None;
    ui.horizontal_wrapped(|ui| {
        let (st_text, st_color) = match status {
            InstanceStatus::Running => ("RUNNING", egui::Color32::from_rgb(80, 225, 120)),
            InstanceStatus::Starting => ("STARTING...", egui::Color32::from_rgb(245, 195, 70)),
        };
        ui.colored_label(st_color, egui::RichText::new(st_text).strong());
        ui.label(format!("PID {}", rec.pid));
        if reattached {
            ui.colored_label(egui::Color32::from_rgb(120, 200, 255), "[Re-attached]");
        }
        if let Some(tel) = slots {
            ui.separator();
            ui.colored_label(
                egui::Color32::from_rgb(150, 210, 255),
                format!(
                    "Slots {}/{} | KV {}/{} ({:.0}%)",
                    tel.busy_slots,
                    tel.total_slots,
                    tel.kv_used_tokens,
                    tel.kv_total_tokens,
                    tel.kv_fill_pct()
                ),
            );
        }
        ui.separator();
        ui.monospace(&endpoint);
        if ui.small_button("Copy URL").clicked() {
            ui.ctx().copy_text(endpoint);
        }
        if rec.backend != crate::model::RuntimeBackend::Magnitude {
            if ui
                .add_enabled(
                    status == InstanceStatus::Running,
                    egui::Button::new(
                        egui::RichText::new("Open Chat UI")
                            .color(theme::ACCENT_CYAN)
                            .strong(),
                    ),
                )
                .on_hover_text(format!("Open built-in llama-server web chat ({webui_url})"))
                .clicked()
            {
                if let Err(e) = hardware::open_in_browser(&webui_url) {
                    open_webui_err = Some(e);
                }
            }
        }
        if ui
            .button(egui::RichText::new("Check Skills").color(theme::ACCENT_CYAN))
            .on_hover_text("Verify active skills are loaded in this server's /props, MCP /prompt, and IDE target")
            .clicked()
        {
            check_skills_clicked = true;
        }
        if ui
            .add_enabled(
                status == InstanceStatus::Running,
                egui::Button::new(
                    egui::RichText::new(if app.quick_test_open {
                        "Hide Test"
                    } else {
                        "Quick Test"
                    })
                    .color(theme::ACCENT_GREEN),
                ),
            )
            .on_hover_text("Send a quick smoke-test prompt directly to this server and measure PP/TG speed")
            .clicked()
        {
            app.quick_test_open = !app.quick_test_open;
        }
        ui.separator();
        if ui
            .button(egui::RichText::new("Stop").color(theme::ACCENT_RED))
            .clicked()
        {
            stop_clicked = true;
        }
        if ui.small_button("Clear Logs").clicked() {
            inst.logs.clear();
        }
        ui.checkbox(&mut app.console_autoscroll, "Auto-scroll");
    });

    let mut run_quick_test = false;
    let mut cancel_quick_test = false;
    if app.quick_test_open && status == InstanceStatus::Running {
        ui.add_space(4.0);
        theme::glass_card().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("Prompt:");
                let resp = ui.add_sized(
                    [(ui.available_width() - 160.0).max(160.0), 22.0],
                    egui::TextEdit::singleline(&mut app.quick_test_prompt)
                        .hint_text("Type a quick test prompt..."),
                );
                if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                    run_quick_test = true;
                }
                if app.quick_test_running {
                    if ui
                        .button(egui::RichText::new("Cancel").color(theme::ACCENT_RED))
                        .clicked()
                    {
                        cancel_quick_test = true;
                    }
                } else if ui
                    .button(egui::RichText::new("Send").color(theme::ACCENT_GREEN).strong())
                    .clicked()
                {
                    run_quick_test = true;
                }
            });
            if app.quick_test_running {
                ui.weak("Waiting for response...");
            } else if let Some(ref res) = app.quick_test_output {
                match res {
                    Ok(out) => {
                        ui.colored_label(
                            theme::ACCENT_CYAN,
                            format!(
                                "TG {:.1} t/s  |  PP {:.0} t/s  |  TTFT {:.0} ms  |  {} tok",
                                out.tg_tps, out.pp_tps, out.ttft_ms, out.tokens
                            ),
                        );
                        ui.label(&out.reply);
                    }
                    Err(e) => {
                        ui.colored_label(theme::ACCENT_RED, format!("Quick Test error: {e}"));
                    }
                }
            }
        });
    }

    ui.separator();

    // Virtualized monospace log viewer (O(visible_rows), zero UI lag)
    theme::glass_console_frame().show(ui, |ui| {
        let row_height = ui.text_style_height(&egui::TextStyle::Monospace) + 2.0;
        let total_rows = inst.logs.len();
        egui::ScrollArea::vertical()
            .id_salt(("console_scroll", port))
            .auto_shrink([false, false])
            .stick_to_bottom(app.console_autoscroll)
            .show_rows(ui, row_height, total_rows, |ui, row_range| {
                for row_idx in row_range {
                    if let Some(line) = inst.logs.get(row_idx) {
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(line)
                                    .monospace()
                                    .size(11.5)
                                    .color(egui::Color32::from_rgb(210, 218, 230)),
                            )
                            .wrap_mode(egui::TextWrapMode::Extend),
                        );
                    }
                }
            });
    });

    if cancel_quick_test {
        if let Some(tok) = app.quick_test_cancel.take() {
            tok.cancel();
        }
        app.quick_test_running = false;
    }
    if run_quick_test {
        let api_key = app
            .config
            .models
            .iter()
            .flat_map(|m| m.profiles.iter())
            .find(|p| p.id == rec.profile_id)
            .map(|p| p.params.api_key.clone())
            .unwrap_or_default();
        app.trigger_quick_test(
            port,
            rec.host.clone(),
            rec.alias.clone(),
            api_key,
            rec.backend,
            rec.magnitude_model_id.clone(),
        );
    }
    if check_skills_clicked {
        app.trigger_skill_check(Some(port));
    }
    if stop_clicked {
        app.send_cmd(AppCommand::Stop { port });
    }
    if let Some(e) = open_webui_err {
        app.set_toast(e);
    }
}
