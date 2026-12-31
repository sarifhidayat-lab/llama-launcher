use crate::gguf;
use crate::model::{FlashAttn, KvCacheType, LaunchMode, ReasoningFormat, SpecType, SplitMode};
use crate::opencode;
use crate::ui::dock::ToolWindowId;
use crate::ui::{theme, AppCommand, LlamaLauncherApp};
use eframe::egui;
use std::fs;
use std::path::PathBuf;

pub fn draw_editor(app: &mut LlamaLauncherApp, ui: &mut egui::Ui) {
    let Some(model_idx) = app.selected_model_index() else {
        ui.centered_and_justified(|ui| {
            ui.label("Select or add a GGUF model from the sidebar to configure launch profiles.");
        });
        return;
    };

    let llama_exe = app.config.llama_server_path.clone();
    let opencode_path = app.config.opencode_config_path.clone();
    let default_mode = app.config.default_launch_mode;

    let (model_clone, profile_clone) = {
        let m = &app.config.models[model_idx];
        let Some(p) = m.active_profile() else {
            ui.label("No profile selected.");
            return;
        };
        (m.clone(), p.clone())
    };

    let port = profile_clone.params.port;
    let port_in_use = app.instances.contains_key(&port);
    let this_profile_running = app
        .instances
        .get(&port)
        .is_some_and(|i| i.snapshot.record.profile_id == profile_clone.id);

    // Top Action Bar inside a crisp Liquid Glass Hero Card
    theme::glass_card().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            if this_profile_running {
                if ui
                    .button(
                        egui::RichText::new(format!("Stop :{port}"))
                            .color(theme::ACCENT_RED)
                            .strong(),
                    )
                    .clicked()
                {
                    app.send_cmd(AppCommand::Stop { port });
                }
                if ui.button("Open Output").clicked() {
                    app.selected_console_port = Some(port);
                    app.dock.focus_or_open(ToolWindowId::OutputConsole);
                }
            } else {
                let launch_lbl = match default_mode {
                    LaunchMode::Detached => format!("Launch Detached (:{port})"),
                    LaunchMode::Managed => format!("Launch Managed (:{port})"),
                };
                let btn = egui::Button::new(
                    egui::RichText::new(launch_lbl)
                        .color(theme::ACCENT_GREEN)
                        .strong(),
                );
                if ui.add_enabled(!port_in_use, btn).clicked() {
                    app.save_config_quiet();
                    app.request_launch_profile(
                        model_clone.clone(),
                        profile_clone.clone(),
                        default_mode,
                    );
                }
                if port_in_use {
                    ui.colored_label(
                        theme::ACCENT_AMBER,
                        format!("Port {port} busy — pick another port for parallel run"),
                    );
                }
            }

            ui.separator();

            let save_text = if app.dirty {
                egui::RichText::new("Save *").color(theme::ACCENT_AMBER).strong()
            } else {
                egui::RichText::new("Save")
            };
            if ui.button(save_text).clicked() {
                app.save_config_quiet();
                app.set_toast("Saved profile");
            }

            if ui
                .button(egui::RichText::new("Connect Client").color(theme::ACCENT_CYAN))
                .on_hover_text("Copy ready-to-use config for Claude Code, Cursor, Cline, Roo, Continue, or Aider")
                .clicked()
            {
                app.connect_drawer_open = true;
            }

            let gguf_meta_rt = app
                .get_gguf_metadata(&model_clone.gguf_path)
                .as_ref()
                .ok()
                .cloned();
            let host_spec_rt = crate::hf::HostSpec {
                vram_mib: crate::hardware::aggregate_gpu_vram(&app.gpus)
                    .map(|g| g.total_mib)
                    .unwrap_or(0),
                ram_mib: app.ram.as_ref().map(|r| r.total_mib).unwrap_or(0),
            };
            let resolved_rt = crate::magnitude::resolve_runtime_backend(
                profile_clone.params.runtime,
                profile_clone.params.server_mode,
                gguf_meta_rt.as_ref(),
                &model_clone.name,
                model_clone.size_bytes,
                host_spec_rt,
                &app.mag_caps,
            );
            ui.separator();
            ui.label("Runtime:");
            if let Some(prof) = app.config.models[model_idx].active_profile_mut() {
                let prev = prof.params.runtime;
                egui::ComboBox::from_id_salt("runtime_backend_combo")
                    .selected_text(prof.params.runtime.label())
                    .width(120.0)
                    .show_ui(ui, |ui| {
                        for rt in crate::model::RuntimeBackend::ALL {
                            ui.selectable_value(&mut prof.params.runtime, rt, rt.label());
                        }
                    });
                if prof.params.runtime != prev {
                    app.dirty = true;
                }
            }
            let badge_col = if resolved_rt.backend == crate::model::RuntimeBackend::Magnitude {
                theme::ACCENT_CYAN
            } else {
                theme::ACCENT_GREEN
            };
            ui.colored_label(
                badge_col,
                egui::RichText::new(format!("→ {}", resolved_rt.backend.label())).small(),
            )
            .on_hover_text(&resolved_rt.reason);
            if resolved_rt.suggest_install_magnitude && !app.mag_caps.installed {
                if ui.small_button("Install Magnitude CLI...").clicked() {
                    app.show_prerun_dialog = true;
                    app.refresh_readiness_report();
                }
            }

            let alias = opencode::effective_alias(&model_clone, &profile_clone);
            let is_registered = app.opencode_registered.contains(&alias);
            if is_registered {
                theme::status_dot(ui, theme::ACCENT_GREEN);
                ui.colored_label(theme::ACCENT_GREEN, "OpenCode");
                if ui
                    .button("Update OC")
                    .on_hover_text("Update context/output/port/reasoning in opencode.json")
                    .clicked()
                {
                    app.save_config_quiet();
                    let router_port = app.router_running.then_some(app.config.router.port);
                    match opencode::register_profile_to_opencode_with_options(
                        &opencode_path,
                        &model_clone,
                        &profile_clone,
                        resolved_rt.backend,
                        router_port,
                        None,
                    ) {
                        Ok(msg) => {
                            app.refresh_opencode_registered();
                            app.set_toast(msg);
                        }
                        Err(e) => app.set_toast(format!("OpenCode update failed: {e}")),
                    }
                }
                if ui
                    .button(egui::RichText::new("Unregister").color(theme::ACCENT_RED))
                    .on_hover_text(format!("Remove {alias} from opencode.json"))
                    .clicked()
                {
                    match opencode::unregister_model_from_opencode(&opencode_path, &alias) {
                        Ok(msg) => {
                            app.refresh_opencode_registered();
                            app.set_toast(msg);
                        }
                        Err(e) => app.set_toast(format!("Unregister failed: {e}")),
                    }
                }
            } else if ui
                .button("+ Register OpenCode")
                .on_hover_text(format!("Add {alias} to opencode.json"))
                .clicked()
            {
                app.save_config_quiet();
                let router_port = app.router_running.then_some(app.config.router.port);
                match opencode::register_profile_to_opencode_with_options(
                    &opencode_path,
                    &model_clone,
                    &profile_clone,
                    resolved_rt.backend,
                    router_port,
                    None,
                ) {
                    Ok(msg) => {
                        app.refresh_opencode_registered();
                        app.set_toast(msg);
                    }
                    Err(e) => app.set_toast(format!("Register failed: {e}")),
                }
            }
            let export_lbl = if cfg!(windows) {
                "Export .bat"
            } else {
                "Export .sh"
            };
            if ui.button(export_lbl).clicked() {
                let ext = if cfg!(windows) { "bat" } else { "sh" };
                let default_name = format!("start-{}.{ext}", profile_clone.params.alias);
                let mut dlg = rfd::FileDialog::new().set_file_name(&default_name);
                dlg = if cfg!(windows) {
                    dlg.add_filter("Windows Batch", &["bat"])
                } else {
                    dlg.add_filter("Shell Script", &["sh"])
                };
                if let Some(path) = dlg.save_file() {
                    let title = format!("{} ({})", model_clone.name, profile_clone.name);
                    let script = if cfg!(windows) {
                        profile_clone
                            .params
                            .to_bat_script(&llama_exe, &model_clone.gguf_path, &title)
                    } else {
                        profile_clone
                            .params
                            .to_shell_script(&llama_exe, &model_clone.gguf_path, &title)
                    };
                    match fs::write(&path, script) {
                        Ok(_) => {
                            #[cfg(unix)]
                            {
                                use std::os::unix::fs::PermissionsExt;
                                if let Ok(m) = fs::metadata(&path) {
                                    let mut perms = m.permissions();
                                    perms.set_mode(0o755);
                                    let _ = fs::set_permissions(&path, perms);
                                }
                            }
                            app.set_toast(format!("Exported {}", path.display()));
                        }
                        Err(e) => app.set_toast(format!("Export failed: {e}")),
                    }
                }
            }
            if ui.button("Copy CLI").clicked() {
                let cmd = profile_clone
                    .params
                    .format_command_preview(&llama_exe, &model_clone.gguf_path);
                ui.ctx().copy_text(cmd);
                app.set_toast("Copied CLI command to clipboard");
            }
        });
    });

    ui.add_space(6.0);

    // Cached GGUF metadata inspection + live hardware snapshots for Auto-Configure & VRAM Estimator
    let gguf_meta = app.get_gguf_metadata(&model_clone.gguf_path).clone();
    let gpus_snap = app.effective_gpus();
    let devices_snap = app.devices.clone().unwrap_or_default();
    let ram_snap = app.ram.clone();
    let cpu_snap = app.cpu_topology.clone();
    let lan_ip_snap = app.cached_lan_ip.clone();
    let caps_snap = app.llama_caps.clone();
    let mmproj_exists = profile_clone
        .params
        .mmproj_path
        .as_ref()
        .map(|p| app.check_path_exists_cached(p));
    let draft_exists = profile_clone
        .params
        .draft_model_path
        .as_ref()
        .map(|p| app.check_path_exists_cached(p));
    let model_size_bytes = model_clone.size_bytes;
    let host_spec_ed = crate::hf::HostSpec {
        vram_mib: crate::hardware::aggregate_gpu_vram(&gpus_snap)
            .map(|g| g.total_mib)
            .unwrap_or(0),
        ram_mib: ram_snap.as_ref().map(|r| r.total_mib).unwrap_or(0),
    };
    let resolved_ed = crate::magnitude::resolve_runtime_backend(
        profile_clone.params.runtime,
        profile_clone.params.server_mode,
        gguf_meta.as_ref().ok(),
        &model_clone.name,
        model_size_bytes,
        host_spec_ed,
        &app.mag_caps,
    );
    let is_magnitude = resolved_ed.backend == crate::model::RuntimeBackend::Magnitude;
    let (auto_vram_res, auto_ram_res) = crate::magnitude::compute_auto_reserves(host_spec_ed);
    let mut auto_toast: Option<String> = None;

    // Form Body
    let mut changed = false;
    let model = &mut app.config.models[model_idx];
    let gguf_path = model.gguf_path.clone();
    let Some(profile) = model.active_profile_mut() else {
        return;
    };

    // GGUF Metadata Badge + 1-click Auto-Configure bar
    if let Ok(ref meta) = gguf_meta {
        theme::glass_banner_info().show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.colored_label(
                        egui::Color32::from_rgb(130, 210, 255),
                        format!("GGUF: {}", meta.summary_badge()),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .button(
                                egui::RichText::new("Auto-Configure")
                                    .color(theme::ACCENT_AMBER)
                                    .strong(),
                            )
                            .on_hover_text(
                                "Auto-tune -ngl, -ncmoe, -c, KV quant, MTP & -fit on for your GPU VRAM + System RAM",
                            )
                            .clicked()
                        {
                            let msg = gguf::auto_configure_params(
                                meta,
                                model_size_bytes,
                                &gpus_snap,
                                &devices_snap,
                                ram_snap.as_ref(),
                                Some(&cpu_snap),
                                &mut profile.params,
                            );
                            changed = true;
                            auto_toast = Some(msg);
                        }
                    });
                });
            });
        ui.add_space(4.0);
    }

    // Live Pre-Launch VRAM & KV-Cache Estimator Bar
    {
        let free_vram_mib: u64 = crate::hardware::aggregate_gpu_vram(&gpus_snap)
            .map(|g| g.free_mib as u64)
            .unwrap_or(0);
        let total_vram_mib: u64 = crate::hardware::aggregate_gpu_vram(&gpus_snap)
            .map(|g| g.total_mib as u64)
            .unwrap_or(0);
        let est = gguf::estimate_vram_usage(
            gguf_meta.as_ref().ok(),
            model_size_bytes,
            &profile.params,
            free_vram_mib,
        );
        let (fit_lbl, fit_col) = match est.fit_status {
            gguf::VramFitStatus::Comfortable => ("Comfortable Fit", theme::ACCENT_GREEN),
            gguf::VramFitStatus::Tight => ("Tight Fit", theme::ACCENT_AMBER),
            gguf::VramFitStatus::LikelyOom => ("Likely OOM / Spill", theme::ACCENT_RED),
            gguf::VramFitStatus::CpuOnly => ("CPU Only", theme::TEXT_SECONDARY),
        };
        theme::glass_card().show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(fit_col, egui::RichText::new(format!("VRAM Est: {fit_lbl}")).strong());
                ui.label(format!(
                    "~{:.2} GB total  (Weights {:.2} GB + KV {:.2} GB + Compute {:.2} GB)",
                    est.total_mib as f64 / 1024.0,
                    est.weights_gpu_mib as f64 / 1024.0,
                    est.kv_cache_mib as f64 / 1024.0,
                    est.compute_overhead_mib as f64 / 1024.0,
                ));
                if total_vram_mib > 0 {
                    let frac = (est.total_mib as f32 / free_vram_mib.max(1) as f32).clamp(0.0, 1.0);
                    ui.add(
                        egui::ProgressBar::new(frac)
                            .desired_width(140.0)
                            .fill(fit_col)
                            .text(format!(
                                "{:.1}/{:.1} GB free",
                                est.total_mib as f64 / 1024.0,
                                free_vram_mib as f64 / 1024.0
                            )),
                    );
                }
            });
        });
        ui.add_space(4.0);
    }

    let mut warnings = profile
        .params
        .validation_warnings_with_fs(mmproj_exists, draft_exists);
    if caps_snap.probed {
        if profile.params.fit_mode && !caps_snap.supports_fit {
            warnings.push("Active llama-server binary does not advertise -fit support.".to_string());
        }
        if profile.params.n_cpu_moe.is_some() && !caps_snap.supports_ncmoe {
            warnings.push("Active llama-server binary does not advertise -ncmoe support.".to_string());
        }
    }
    if !warnings.is_empty() {
        theme::glass_banner_warn().show(ui, |ui| {
                for w in &warnings {
                    ui.horizontal(|ui| {
                        ui.colored_label(theme::ACCENT_AMBER, format!("Warning: {w}"));
                        if w.contains("Flash Attention") && ui.small_button("Enable -fa on").clicked()
                        {
                            profile.params.flash_attn = FlashAttn::On;
                            changed = true;
                        }
                    });
                }
            });
        ui.add_space(4.0);
    }

    egui::ScrollArea::vertical()
        .id_salt("editor_scroll")
        .show(ui, |ui| {
            // Profile Identity
            egui::Grid::new("profile_meta_grid")
                .num_columns(2)
                .spacing([12.0, 6.0])
                .show(ui, |ui| {
                    let field_w = (ui.available_width() - 100.0).clamp(180.0, 360.0);
                    ui.label("Profile Name:");
                    changed |= ui
                        .add_sized([field_w, 22.0], egui::TextEdit::singleline(&mut profile.name))
                        .changed();
                    ui.end_row();

                    ui.label("Model File:");
                    ui.weak(gguf_path.to_string_lossy().to_string());
                    ui.end_row();

                    ui.label("Notes:");
                    changed |= ui
                        .add_sized([field_w, 22.0], egui::TextEdit::singleline(&mut profile.notes))
                        .changed();
                    ui.end_row();
                });

            if let Some(b) = &profile.last_bench {
                ui.add_space(4.0);
                ui.colored_label(
                    egui::Color32::from_rgb(120, 210, 255),
                    format!(
                        "Last Benchmark ({}): TG {:.1} t/s | PP {:.0} t/s | TTFT {:.0} ms | VRAM {} MiB ({} free) | MTP {:.1}%",
                        b.timestamp, b.tg_tps, b.pp_tps, b.ttft_ms, b.vram_used_mib, b.vram_free_mib, b.draft_acc_pct
                    ),
                );
            }

            ui.add_space(8.0);
            let p = &mut profile.params;

            // Compute shared strict 4-column widths so all 5 collapsible cards align pixel-for-pixel
            let card_inner_w = (ui.available_width() - 28.0).max(580.0);
            let label_w = 156.0;
            let pair_gap = 20.0;
            let ctrl_w = ((card_inner_w - label_w * 2.0 - pair_gap - 24.0) / 2.0).clamp(150.0, 260.0);
            let cols = FormCols {
                label_w,
                ctrl_w,
                pair_gap,
            };

            // Section 0 (when Magnitude is active): Magnitude CLI Settings
            if is_magnitude {
                let ctx_disp = if p.magnitude.context.trim().is_empty() {
                    "auto"
                } else {
                    p.magnitude.context.trim()
                };
                let dr_disp = if p.magnitude.drafter.trim().is_empty() {
                    "auto"
                } else {
                    p.magnitude.drafter.trim()
                };
                let mag_summary = format!(":10100  |  ctx:{ctx_disp}  |  drafter:{dr_disp}");
                draw_section_card(
                    ui,
                    "editor_sec_magnitude",
                    "Magnitude Settings",
                    &mag_summary,
                    true,
                    |ui| {
                        draw_form_row(
                            ui,
                            cols,
                            p,
                            &mut changed,
                            "Context:",
                            |ui, w, p, ch| {
                                let cur = if p.magnitude.context.trim().is_empty() {
                                    "auto".to_string()
                                } else {
                                    p.magnitude.context.clone()
                                };
                                egui::ComboBox::from_id_salt("mag_ctx_combo")
                                    .width(w)
                                    .selected_text(&cur)
                                    .show_ui(ui, |ui| {
                                        for opt in ["auto", "32k", "64k", "128k"] {
                                            if ui.selectable_label(cur == opt, opt).clicked() {
                                                p.magnitude.context = if opt == "auto" {
                                                    String::new()
                                                } else {
                                                    opt.to_string()
                                                };
                                                *ch = true;
                                            }
                                        }
                                    });
                            },
                            "Drafter:",
                            |ui, w, p, ch| {
                                let cur = if p.magnitude.drafter.trim().is_empty() {
                                    "auto".to_string()
                                } else {
                                    p.magnitude.drafter.clone()
                                };
                                ui.horizontal(|ui| {
                                    egui::ComboBox::from_id_salt("mag_drafter_combo")
                                        .width((w * 0.48).max(76.0))
                                        .selected_text(if cur == "auto" || cur == "none" {
                                            cur.as_str()
                                        } else {
                                            "custom"
                                        })
                                        .show_ui(ui, |ui| {
                                            for opt in ["auto", "none"] {
                                                if ui.selectable_label(cur == opt, opt).clicked() {
                                                    p.magnitude.drafter = opt.to_string();
                                                    *ch = true;
                                                }
                                            }
                                        });
                                    *ch |= ui
                                        .add_sized(
                                            [(w * 0.50).max(70.0), 22.0],
                                            egui::TextEdit::singleline(&mut p.magnitude.drafter)
                                                .hint_text("auto / none / ID"),
                                        )
                                        .changed();
                                });
                            },
                        );

                        let vram_hint = if auto_vram_res.is_empty() {
                            "auto".to_string()
                        } else {
                            format!("auto: {auto_vram_res}")
                        };
                        let ram_hint = if auto_ram_res.is_empty() {
                            "auto".to_string()
                        } else {
                            format!("auto: {auto_ram_res}")
                        };
                        draw_form_row(
                            ui,
                            cols,
                            p,
                            &mut changed,
                            "VRAM Max:",
                            |ui, w, p, ch| {
                                *ch |= ui
                                    .add_sized(
                                        [w, 22.0],
                                        egui::TextEdit::singleline(&mut p.magnitude.vram_max)
                                            .hint_text("auto (uncapped, e.g. 8G)"),
                                    )
                                    .changed();
                            },
                            "VRAM Reserve:",
                            |ui, w, p, ch| {
                                *ch |= ui
                                    .add_sized(
                                        [w, 22.0],
                                        egui::TextEdit::singleline(&mut p.magnitude.vram_reserve)
                                            .hint_text(&vram_hint),
                                    )
                                    .changed();
                            },
                        );

                        draw_form_row(
                            ui,
                            cols,
                            p,
                            &mut changed,
                            "RAM Max:",
                            |ui, w, p, ch| {
                                *ch |= ui
                                    .add_sized(
                                        [w, 22.0],
                                        egui::TextEdit::singleline(&mut p.magnitude.ram_max)
                                            .hint_text("auto (uncapped, e.g. 24G)"),
                                    )
                                    .changed();
                            },
                            "RAM Reserve:",
                            |ui, w, p, ch| {
                                *ch |= ui
                                    .add_sized(
                                        [w, 22.0],
                                        egui::TextEdit::singleline(&mut p.magnitude.ram_reserve)
                                            .hint_text(&ram_hint),
                                    )
                                    .changed();
                            },
                        );

                        draw_form_row(
                            ui,
                            cols,
                            p,
                            &mut changed,
                            "Model ID Override:",
                            |ui, w, p, ch| {
                                *ch |= ui
                                    .add_sized(
                                        [w, 22.0],
                                        egui::TextEdit::singleline(
                                            &mut p.magnitude.model_id_override,
                                        )
                                        .hint_text("auto-discover from GGUF"),
                                    )
                                    .changed();
                            },
                            "Endpoint:",
                            |ui, _w, _p, _ch| {
                                ui.monospace("http://127.0.0.1:10100/inference/v1");
                            },
                        );

                        ui.add_space(4.0);
                        ui.colored_label(
                            theme::ACCENT_CYAN,
                            egui::RichText::new(
                                "Skills load via your coding agent's skills folder (OpenCode / Claude Code / Cursor). llama-server cards below stay collapsed by default while Magnitude is active.",
                            )
                            .small(),
                        );
                    },
                );
                ui.add_space(6.0);
            }

            // Section 1: Server & Reasoning (Expanded by default for llama-server)
            let srv_summary = format!(
                ":{}  |  {}  |  {}  |  {}",
                p.port,
                p.server_mode.label(),
                p.reasoning_format.as_str(),
                if p.jinja { "jinja" } else { "no-jinja" }
            );
            draw_section_card(
                ui,
                "editor_sec_srv",
                "Server & Reasoning",
                &srv_summary,
                !is_magnitude,
                |ui| {
                    draw_form_row(
                        ui,
                        cols,
                        p,
                        &mut changed,
                        "Alias (--alias):",
                        |ui, w, p, ch| {
                            *ch |= ui
                                .add_sized([w, 22.0], egui::TextEdit::singleline(&mut p.alias))
                                .changed();
                        },
                        "Host:",
                        |ui, w, p, ch| {
                            let is_lan = p.host.trim() == "0.0.0.0";
                            ui.horizontal(|ui| {
                                *ch |= ui
                                    .add_sized(
                                        [(w - 64.0).max(80.0), 22.0],
                                        egui::TextEdit::singleline(&mut p.host),
                                    )
                                    .changed();
                                if ui
                                    .selectable_label(is_lan, "LAN")
                                    .on_hover_text(match &lan_ip_snap {
                                        Some(ip) => format!("Toggle 0.0.0.0 LAN bind (detected IP: {ip})"),
                                        None => "Toggle 0.0.0.0 LAN bind".to_string(),
                                    })
                                    .clicked()
                                {
                                    p.host = if is_lan {
                                        "127.0.0.1".to_string()
                                    } else {
                                        "0.0.0.0".to_string()
                                    };
                                    *ch = true;
                                }
                            });
                        },
                    );
                    draw_form_row(
                        ui,
                        cols,
                        p,
                        &mut changed,
                        "Port (--port):",
                        |ui, w, p, ch| {
                            *ch |= ui
                                .add_sized(
                                    [w.min(110.0), 22.0],
                                    egui::DragValue::new(&mut p.port).range(1024..=65535),
                                )
                                .changed();
                        },
                        "Parallel Slots (-np):",
                        |ui, w, p, ch| {
                            *ch |= ui
                                .add_sized(
                                    [w.min(110.0), 22.0],
                                    egui::DragValue::new(&mut p.parallel_slots).range(1..=16),
                                )
                                .changed();
                        },
                    );
                    draw_form_row(
                        ui,
                        cols,
                        p,
                        &mut changed,
                        "Server Mode:",
                        |ui, w, p, ch| {
                            egui::ComboBox::from_id_salt("server_mode_combo")
                                .width(w)
                                .selected_text(p.server_mode.label())
                                .show_ui(ui, |ui| {
                                    for mode in crate::model::ServerMode::ALL {
                                        if ui
                                            .selectable_value(
                                                &mut p.server_mode,
                                                mode,
                                                mode.label(),
                                            )
                                            .changed()
                                        {
                                            *ch = true;
                                        }
                                    }
                                });
                        },
                        "API Key (--api-key):",
                        |ui, w, p, ch| {
                            ui.horizontal(|ui| {
                                *ch |= ui
                                    .add_sized(
                                        [(w - 58.0).max(80.0), 22.0],
                                        egui::TextEdit::singleline(&mut p.api_key)
                                            .password(true)
                                            .hint_text("Optional LAN auth"),
                                    )
                                    .changed();
                                if ui.small_button("Gen").on_hover_text("Generate random API key").clicked() {
                                    p.api_key = format!(
                                        "sk-ll-{}",
                                        &uuid::Uuid::new_v4().simple().to_string()[..18]
                                    );
                                    *ch = true;
                                }
                            });
                        },
                    );
                    if p.server_mode != crate::model::ServerMode::Chat {
                        draw_form_row(
                            ui,
                            cols,
                            p,
                            &mut changed,
                            "Pooling (--pooling):",
                            |ui, w, p, ch| {
                                egui::ComboBox::from_id_salt("pooling_combo")
                                    .width(w)
                                    .selected_text(if p.pooling.is_empty() {
                                        "default"
                                    } else {
                                        p.pooling.as_str()
                                    })
                                    .show_ui(ui, |ui| {
                                        for opt in ["", "mean", "cls", "last", "rank"] {
                                            let lbl = if opt.is_empty() { "default" } else { opt };
                                            if ui
                                                .selectable_value(&mut p.pooling, opt.to_string(), lbl)
                                                .changed()
                                            {
                                                *ch = true;
                                            }
                                        }
                                    });
                            },
                            "Sidecar Presets:",
                            |ui, _w, p, ch| {
                                ui.horizontal(|ui| {
                                    if ui.small_button("Embed :8081").clicked() {
                                        p.server_mode = crate::model::ServerMode::Embedding;
                                        p.port = 8081;
                                        p.context_size = 8192;
                                        p.pooling = "mean".to_string();
                                        *ch = true;
                                    }
                                    if ui.small_button("Rerank :8082").clicked() {
                                        p.server_mode = crate::model::ServerMode::Reranking;
                                        p.port = 8082;
                                        p.context_size = 8192;
                                        p.pooling = "rank".to_string();
                                        *ch = true;
                                    }
                                });
                            },
                        );
                    }
                    draw_form_row(
                        ui,
                        cols,
                        p,
                        &mut changed,
                        "Reasoning Format:",
                        |ui, w, p, ch| {
                            egui::ComboBox::from_id_salt("reasoning_fmt")
                                .width(w)
                                .selected_text(p.reasoning_format.as_str())
                                .show_ui(ui, |ui| {
                                    for fmt in ReasoningFormat::ALL {
                                        if ui
                                            .selectable_value(
                                                &mut p.reasoning_format,
                                                fmt,
                                                fmt.as_str(),
                                            )
                                            .changed()
                                        {
                                            *ch = true;
                                        }
                                    }
                                });
                        },
                        "Tool Calling (--jinja):",
                        |ui, _w, p, ch| {
                            *ch |= ui.checkbox(&mut p.jinja, "Enabled").changed();
                        },
                    );
                    let right_lbl = if p.reasoning_budget.is_some() {
                        "Max Think Tokens:"
                    } else {
                        "OpenCode Output:"
                    };
                    draw_form_row(
                        ui,
                        cols,
                        p,
                        &mut changed,
                        "Reasoning Budget:",
                        |ui, _w, p, ch| {
                            let mut has_budget = p.reasoning_budget.is_some();
                            if ui.checkbox(&mut has_budget, "Cap thinking tokens").changed() {
                                p.reasoning_budget = if has_budget { Some(512) } else { None };
                                *ch = true;
                            }
                        },
                        right_lbl,
                        |ui, w, p, ch| {
                            if let Some(ref mut b) = p.reasoning_budget {
                                *ch |= ui
                                    .add_sized(
                                        [w.min(110.0), 22.0],
                                        egui::DragValue::new(b).range(0..=16384).speed(32),
                                    )
                                    .changed();
                            } else {
                                *ch |= ui
                                    .add_sized(
                                        [w.min(110.0), 22.0],
                                        egui::DragValue::new(&mut p.opencode_output_limit)
                                            .range(1024..=65536)
                                            .speed(1024),
                                    )
                                    .changed();
                            }
                        },
                    );
                    if p.reasoning_budget.is_some() {
                        draw_form_row(
                            ui,
                            cols,
                            p,
                            &mut changed,
                            "OpenCode Output:",
                            |ui, w, p, ch| {
                                *ch |= ui
                                    .add_sized(
                                        [w.min(110.0), 22.0],
                                        egui::DragValue::new(&mut p.opencode_output_limit)
                                            .range(1024..=65536)
                                            .speed(1024),
                                    )
                                    .changed();
                            },
                            "",
                            |_, _, _, _| {},
                        );
                    }
                },
            );

            ui.add_space(6.0);

            // Section 2: Hardware, Context & KV Cache (Expanded by default)
            let hw_summary = format!(
                "ngl {}  |  {}K ctx  |  {}/{}  |  -fa {}",
                p.gpu_layers,
                p.context_size / 1024,
                p.cache_type_k.as_str(),
                p.cache_type_v.as_str(),
                p.flash_attn.as_str()
            );
            draw_section_card(
                ui,
                "editor_sec_hw",
                "Hardware, Context & KV Cache",
                &hw_summary,
                !is_magnitude,
                |ui| {
                    draw_form_row(
                        ui,
                        cols,
                        p,
                        &mut changed,
                        "GPU Layers (-ngl):",
                        |ui, w, p, ch| {
                            *ch |= ui
                                .add_sized(
                                    [w.min(110.0), 22.0],
                                    egui::DragValue::new(&mut p.gpu_layers).range(0..=999),
                                )
                                .changed();
                        },
                        "Flash Attention (-fa):",
                        |ui, w, p, ch| {
                            egui::ComboBox::from_id_salt("fa_combo")
                                .width(w)
                                .selected_text(p.flash_attn.as_str())
                                .show_ui(ui, |ui| {
                                    for v in FlashAttn::ALL {
                                        if ui
                                            .selectable_value(&mut p.flash_attn, v, v.as_str())
                                            .changed()
                                        {
                                            *ch = true;
                                        }
                                    }
                                });
                        },
                    );
                    draw_form_row(
                        ui,
                        cols,
                        p,
                        &mut changed,
                        "Context Length (-c):",
                        |ui, _w, p, ch| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 4.0;
                                *ch |= ui
                                    .add(
                                        egui::DragValue::new(&mut p.context_size)
                                            .range(2048..=262144)
                                            .speed(1024),
                                    )
                                    .changed();
                                for (lbl, val) in [
                                    ("16K", 16384),
                                    ("32K", 32768),
                                    ("48K", 49152),
                                    ("64K", 65536),
                                ] {
                                    if ui.small_button(lbl).clicked() {
                                        p.context_size = val;
                                        *ch = true;
                                    }
                                }
                            });
                        },
                        "Cache Reuse:",
                        |ui, w, p, ch| {
                            *ch |= ui
                                .add_sized(
                                    [w.min(110.0), 22.0],
                                    egui::DragValue::new(&mut p.cache_reuse)
                                        .range(0..=8192)
                                        .speed(64),
                                )
                                .on_hover_text("--cache-reuse N (0 = off; 256 recommended for OpenCode)")
                                .changed();
                        },
                    );
                    draw_form_row(
                        ui,
                        cols,
                        p,
                        &mut changed,
                        "K Cache (-ctk):",
                        |ui, w, p, ch| {
                            egui::ComboBox::from_id_salt("ctk_combo")
                                .width(w)
                                .selected_text(p.cache_type_k.as_str())
                                .show_ui(ui, |ui| {
                                    for v in KvCacheType::ALL {
                                        if ui
                                            .selectable_value(&mut p.cache_type_k, v, v.as_str())
                                            .changed()
                                        {
                                            *ch = true;
                                        }
                                    }
                                });
                        },
                        "V Cache (-ctv):",
                        |ui, w, p, ch| {
                            egui::ComboBox::from_id_salt("ctv_combo")
                                .width(w)
                                .selected_text(p.cache_type_v.as_str())
                                .show_ui(ui, |ui| {
                                    for v in KvCacheType::ALL {
                                        if ui
                                            .selectable_value(&mut p.cache_type_v, v, v.as_str())
                                            .changed()
                                        {
                                            *ch = true;
                                        }
                                    }
                                });
                        },
                    );
                    draw_form_row(
                        ui,
                        cols,
                        p,
                        &mut changed,
                        "Batch (-b):",
                        |ui, w, p, ch| {
                            *ch |= ui
                                .add_sized(
                                    [w.min(110.0), 22.0],
                                    egui::DragValue::new(&mut p.batch_size)
                                        .range(128..=8192)
                                        .speed(128),
                                )
                                .changed();
                        },
                        "uBatch (-ub):",
                        |ui, w, p, ch| {
                            *ch |= ui
                                .add_sized(
                                    [w.min(110.0), 22.0],
                                    egui::DragValue::new(&mut p.ubatch_size)
                                        .range(128..=4096)
                                        .speed(128),
                                )
                                .changed();
                        },
                    );
                    draw_form_row(
                        ui,
                        cols,
                        p,
                        &mut changed,
                        "Memory Flags:",
                        |ui, _w, p, ch| {
                            ui.horizontal_wrapped(|ui| {
                                *ch |= ui
                                    .checkbox(&mut p.fit_mode, "-fit on")
                                    .on_hover_text("Auto-fit context & offload to device VRAM")
                                    .changed();
                                *ch |= ui.checkbox(&mut p.no_mmap, "--no-mmap").changed();
                                *ch |= ui.checkbox(&mut p.mlock, "--mlock").changed();
                                *ch |= ui
                                    .checkbox(&mut p.kv_unified, "--kv-unified")
                                    .on_hover_text("Share a single unified KV cache pool across slots (saves VRAM).")
                                    .changed();
                                *ch |= ui
                                    .checkbox(&mut p.no_kv_offload, "--no-kv-offload")
                                    .on_hover_text("Keep KV cache in RAM instead of VRAM (Hybrid Offload fallback when VRAM is tight).")
                                    .changed();
                                *ch |= ui
                                    .checkbox(&mut p.strict_vram, "Strict VRAM")
                                    .on_hover_text(
                                        "Sets GGML_CUDA_ENABLE_UNIFIED_MEMORY=0 to prevent CUDA unified memory spill. Note: on Windows NVIDIA, also set Control Panel → CUDA - Sysmem Fallback Policy → Prefer No Sysmem Fallback.",
                                    )
                                    .changed();
                                *ch |= ui
                                    .checkbox(&mut p.slot_save_enabled, "SSD Slot Cache")
                                    .on_hover_text(
                                        "Pass --slot-save-path so Auto-Model Router can save/restore KV cache across swaps.",
                                    )
                                    .changed();
                            });
                        },
                        "CPU Threads (-t / -tb):",
                        |ui, _w, p, ch| {
                            ui.horizontal(|ui| {
                                let mut t_val = p.threads.unwrap_or(0);
                                if ui
                                    .add(egui::DragValue::new(&mut t_val).range(0..=256))
                                    .on_hover_text("0 = auto")
                                    .changed()
                                {
                                    p.threads = if t_val > 0 { Some(t_val) } else { None };
                                    *ch = true;
                                }
                                ui.weak("/");
                                let mut tb_val = p.threads_batch.unwrap_or(0);
                                if ui
                                    .add(egui::DragValue::new(&mut tb_val).range(0..=256))
                                    .on_hover_text("Batch threads (0 = same as -t)")
                                    .changed()
                                {
                                    p.threads_batch = if tb_val > 0 { Some(tb_val) } else { None };
                                    *ch = true;
                                }
                                if ui
                                    .small_button("P-Cores")
                                    .on_hover_text(format!(
                                        "Set -t to physical cores ({}) and -tb to logical cores ({})",
                                        cpu_snap.recommended_gen_threads,
                                        cpu_snap.recommended_batch_threads
                                    ))
                                    .clicked()
                                {
                                    p.threads = Some(cpu_snap.recommended_gen_threads);
                                    p.threads_batch = Some(cpu_snap.recommended_batch_threads);
                                    *ch = true;
                                }
                            });
                        },
                    );
                    draw_form_row(
                        ui,
                        cols,
                        p,
                        &mut changed,
                        "Priority / NUMA:",
                        |ui, _w, p, ch| {
                            ui.horizontal(|ui| {
                                let prio_lbl = match p.process_priority {
                                    0 => "0 (Normal)",
                                    1 => "1 (Medium)",
                                    2 => "2 (High)",
                                    3 => "3 (Realtime)",
                                    _ => "0 (Normal)",
                                };
                                egui::ComboBox::from_id_salt("editor_prio_combo")
                                    .width(102.0)
                                    .selected_text(prio_lbl)
                                    .show_ui(ui, |ui| {
                                        for (val, lbl) in [
                                            (0_i32, "0 (Normal)"),
                                            (1_i32, "1 (Medium)"),
                                            (2_i32, "2 (High)"),
                                            (3_i32, "3 (Realtime)"),
                                        ] {
                                            if ui
                                                .selectable_value(&mut p.process_priority, val, lbl)
                                                .changed()
                                            {
                                                *ch = true;
                                            }
                                        }
                                    });
                                let numa_lbl = if p.numa_mode.is_empty() {
                                    "NUMA: Off"
                                } else {
                                    p.numa_mode.as_str()
                                };
                                egui::ComboBox::from_id_salt("editor_numa_combo")
                                    .width(104.0)
                                    .selected_text(numa_lbl)
                                    .show_ui(ui, |ui| {
                                        for (val, lbl) in [
                                            ("", "Off"),
                                            ("distribute", "distribute"),
                                            ("isolate", "isolate"),
                                            ("numactl", "numactl"),
                                        ] {
                                            if ui
                                                .selectable_value(
                                                    &mut p.numa_mode,
                                                    val.to_string(),
                                                    lbl,
                                                )
                                                .changed()
                                            {
                                                *ch = true;
                                            }
                                        }
                                    });
                            });
                        },
                        "CPU Mask (--cpu-mask):",
                        |ui, w, p, ch| {
                            *ch |= ui
                                .add_sized(
                                    [w, 22.0],
                                    egui::TextEdit::singleline(&mut p.cpu_mask)
                                        .hint_text("e.g. 0xff (empty = auto)"),
                                )
                                .on_hover_text("Hex bitmask to pin llama-server threads to specific CPU cores.")
                                .changed();
                        },
                    );
                },
            );

            ui.add_space(6.0);

            // Section 3: MoE Offload, Multi-GPU & Multimodal (Collapsed by default)
            let moe_summary = format!(
                "ncmoe {}  |  {}  |  {}",
                p.n_cpu_moe.unwrap_or(0),
                p.split_mode.map(|s| s.as_str()).unwrap_or("default"),
                if p.mmproj_path.is_some() {
                    "mmproj attached"
                } else {
                    "no mmproj"
                }
            );
            draw_section_card(
                ui,
                "editor_sec_moe",
                "MoE Offload, Multi-GPU & Multimodal",
                &moe_summary,
                false,
                |ui| {
                    draw_form_row(
                        ui,
                        cols,
                        p,
                        &mut changed,
                        "MoE CPU Layers (-ncmoe):",
                        |ui, w, p, ch| {
                            let mut ncmoe = p.n_cpu_moe.unwrap_or(0);
                            if ui
                                .add_sized(
                                    [w.min(110.0), 22.0],
                                    egui::DragValue::new(&mut ncmoe).range(0..=256),
                                )
                                .on_hover_text(
                                    "Keep first N MoE expert layers in CPU RAM (0 = disabled)",
                                )
                                .changed()
                            {
                                p.n_cpu_moe = if ncmoe > 0 { Some(ncmoe) } else { None };
                                *ch = true;
                            }
                        },
                        "Override Tensor (-ot):",
                        |ui, w, p, ch| {
                            *ch |= ui
                                .add_sized(
                                    [w, 22.0],
                                    egui::TextEdit::singleline(&mut p.override_tensor)
                                        .hint_text(".ffn_.*_exps.=CPU"),
                                )
                                .changed();
                        },
                    );
                    draw_form_row(
                        ui,
                        cols,
                        p,
                        &mut changed,
                        "Devices (-dev):",
                        |ui, w, p, ch| {
                            *ch |= ui
                                .add_sized(
                                    [w, 22.0],
                                    egui::TextEdit::singleline(&mut p.devices)
                                        .hint_text("e.g. CUDA0,CUDA1"),
                                )
                                .changed();
                        },
                        "Split Mode (-sm):",
                        |ui, w, p, ch| {
                            let cur_sm = p.split_mode.map(|s| s.as_str()).unwrap_or("default");
                            egui::ComboBox::from_id_salt("sm_combo")
                                .width(w)
                                .selected_text(cur_sm)
                                .show_ui(ui, |ui| {
                                    if ui
                                        .selectable_value(&mut p.split_mode, None, "default")
                                        .changed()
                                    {
                                        *ch = true;
                                    }
                                    for sm in SplitMode::ALL {
                                        if ui
                                            .selectable_value(
                                                &mut p.split_mode,
                                                Some(sm),
                                                sm.as_str(),
                                            )
                                            .changed()
                                        {
                                            *ch = true;
                                        }
                                    }
                                });
                        },
                    );
                    draw_form_row(
                        ui,
                        cols,
                        p,
                        &mut changed,
                        "Tensor Split (-ts):",
                        |ui, w, p, ch| {
                            *ch |= ui
                                .add_sized(
                                    [w, 22.0],
                                    egui::TextEdit::singleline(&mut p.tensor_split)
                                        .hint_text("e.g. 1,1"),
                                )
                                .changed();
                        },
                        "MMProj (-mm):",
                        |ui, w, p, ch| {
                            ui.horizontal(|ui| {
                                let mut mm_str = p
                                    .mmproj_path
                                    .as_ref()
                                    .map(|m| m.to_string_lossy().to_string())
                                    .unwrap_or_default();
                                let btn_space = if p.mmproj_path.is_some() { 104.0 } else { 58.0 };
                                if ui
                                    .add_sized(
                                        [(w - btn_space).max(90.0), 22.0],
                                        egui::TextEdit::singleline(&mut mm_str)
                                            .hint_text("Optional vision .gguf"),
                                    )
                                    .changed()
                                {
                                    p.mmproj_path = if mm_str.trim().is_empty() {
                                        None
                                    } else {
                                        Some(PathBuf::from(mm_str.trim()))
                                    };
                                    *ch = true;
                                }
                                if ui.small_button("Browse").clicked() {
                                    if let Some(path) = rfd::FileDialog::new()
                                        .add_filter("GGUF", &["gguf"])
                                        .pick_file()
                                    {
                                        p.mmproj_path = Some(path);
                                        *ch = true;
                                    }
                                }
                                if p.mmproj_path.is_some() && ui.small_button("Clear").clicked() {
                                    p.mmproj_path = None;
                                    *ch = true;
                                }
                            });
                        },
                    );
                },
            );

            ui.add_space(6.0);

            // Section 4: Speculative Decoding (Collapsed by default)
            let spec_summary = if p.spec_type.uses_draft_n_max() {
                format!("{}  |  n-max {}", p.spec_type.as_str(), p.spec_draft_n_max)
            } else {
                p.spec_type.as_str().to_string()
            };
            draw_section_card(
                ui,
                "editor_sec_spec",
                "Speculative Decoding (MTP / Draft / N-gram)",
                &spec_summary,
                false,
                |ui| {
                    draw_form_row(
                        ui,
                        cols,
                        p,
                        &mut changed,
                        "Spec Type:",
                        |ui, w, p, ch| {
                            egui::ComboBox::from_id_salt("spec_combo")
                                .width(w)
                                .selected_text(p.spec_type.as_str())
                                .show_ui(ui, |ui| {
                                    for v in SpecType::ALL {
                                        if ui
                                            .selectable_value(&mut p.spec_type, v, v.as_str())
                                            .changed()
                                        {
                                            *ch = true;
                                        }
                                    }
                                });
                        },
                        "Draft n-max:",
                        |ui, w, p, ch| {
                            ui.spacing_mut().slider_width = (w - 58.0).max(80.0);
                            *ch |= ui
                                .add_enabled(
                                    p.spec_type.uses_draft_n_max(),
                                    egui::Slider::new(&mut p.spec_draft_n_max, 1..=12),
                                )
                                .changed();
                        },
                    );
                    if p.spec_type.uses_external_draft() {
                        draw_form_row(
                            ui,
                            cols,
                            p,
                            &mut changed,
                            "Draft Model (-md):",
                            |ui, w, p, ch| {
                                ui.horizontal(|ui| {
                                    let mut dm_str = p
                                        .draft_model_path
                                        .as_ref()
                                        .map(|m| m.to_string_lossy().to_string())
                                        .unwrap_or_default();
                                    let btn_space =
                                        if p.draft_model_path.is_some() { 104.0 } else { 58.0 };
                                    if ui
                                        .add_sized(
                                            [(w - btn_space).max(90.0), 22.0],
                                            egui::TextEdit::singleline(&mut dm_str)
                                                .hint_text("Draft .gguf file"),
                                        )
                                        .changed()
                                    {
                                        p.draft_model_path = if dm_str.trim().is_empty() {
                                            None
                                        } else {
                                            Some(PathBuf::from(dm_str.trim()))
                                        };
                                        *ch = true;
                                    }
                                    if ui.small_button("Browse").clicked() {
                                        if let Some(path) = rfd::FileDialog::new()
                                            .add_filter("GGUF", &["gguf"])
                                            .pick_file()
                                        {
                                            p.draft_model_path = Some(path);
                                            *ch = true;
                                        }
                                    }
                                    if p.draft_model_path.is_some()
                                        && ui.small_button("Clear").clicked()
                                    {
                                        p.draft_model_path = None;
                                        *ch = true;
                                    }
                                });
                            },
                            "Draft GPU Layers (-ngld):",
                            |ui, w, p, ch| {
                                let mut ngld = p.draft_gpu_layers.unwrap_or(99);
                                if ui
                                    .add_sized(
                                        [w.min(110.0), 22.0],
                                        egui::DragValue::new(&mut ngld).range(0..=999),
                                    )
                                    .changed()
                                {
                                    p.draft_gpu_layers = Some(ngld);
                                    *ch = true;
                                }
                            },
                        );
                    }
                },
            );

            ui.add_space(6.0);

            // Section 5: Sampling Defaults (Collapsed by default)
            let samp_summary = format!(
                "temp {:.2}  |  top_p {:.2}  |  top_k {}  |  min_p {:.2}",
                p.temp, p.top_p, p.top_k, p.min_p
            );
            draw_section_card(
                ui,
                "editor_sec_samp",
                "Sampling Defaults",
                &samp_summary,
                false,
                |ui| {
                    draw_form_row(
                        ui,
                        cols,
                        p,
                        &mut changed,
                        "Temperature:",
                        |ui, w, p, ch| {
                            ui.spacing_mut().slider_width = (w - 58.0).max(80.0);
                            *ch |= ui
                                .add(egui::Slider::new(&mut p.temp, 0.0..=2.0).fixed_decimals(2))
                                .changed();
                        },
                        "Top-P:",
                        |ui, w, p, ch| {
                            ui.spacing_mut().slider_width = (w - 58.0).max(80.0);
                            *ch |= ui
                                .add(egui::Slider::new(&mut p.top_p, 0.05..=1.0).fixed_decimals(2))
                                .changed();
                        },
                    );
                    draw_form_row(
                        ui,
                        cols,
                        p,
                        &mut changed,
                        "Top-K:",
                        |ui, w, p, ch| {
                            *ch |= ui
                                .add_sized(
                                    [w.min(110.0), 22.0],
                                    egui::DragValue::new(&mut p.top_k).range(0..=200),
                                )
                                .changed();
                        },
                        "Min-P:",
                        |ui, w, p, ch| {
                            ui.spacing_mut().slider_width = (w - 58.0).max(80.0);
                            *ch |= ui
                                .add(egui::Slider::new(&mut p.min_p, 0.0..=0.5).fixed_decimals(2))
                                .changed();
                        },
                    );
                    draw_form_row(
                        ui,
                        cols,
                        p,
                        &mut changed,
                        "Repeat Penalty:",
                        |ui, w, p, ch| {
                            ui.spacing_mut().slider_width = (w - 58.0).max(80.0);
                            *ch |= ui
                                .add(
                                    egui::Slider::new(&mut p.repeat_penalty, 0.9..=1.5)
                                        .fixed_decimals(2),
                                )
                                .changed();
                        },
                        "Presence Penalty:",
                        |ui, w, p, ch| {
                            ui.spacing_mut().slider_width = (w - 58.0).max(80.0);
                            *ch |= ui
                                .add(
                                    egui::Slider::new(&mut p.presence_penalty, 0.0..=1.5)
                                        .fixed_decimals(2),
                                )
                                .changed();
                        },
                    );
                },
            );

            ui.add_space(6.0);

            // Section 6: Extra Args & CLI Preview
            ui.horizontal(|ui| {
                ui.label("Extra CLI Args:");
                changed |= ui
                    .add_sized(
                        [ui.available_width().max(200.0), 22.0],
                        egui::TextEdit::singleline(&mut p.extra_args)
                            .hint_text("e.g. --metrics --no-context-shift"),
                    )
                    .changed();
            });

            ui.add_space(6.0);
            let preview = p.format_command_preview(&llama_exe, &gguf_path);
            ui.label(egui::RichText::new("Command Preview:").weak());
            theme::glass_console_frame().show(ui, |ui| {
                ui.add(
                    egui::TextEdit::multiline(&mut preview.clone())
                        .font(egui::TextStyle::Monospace)
                        .desired_width(f32::INFINITY)
                        .desired_rows(3)
                        .interactive(false),
                );
            });
        });

    if changed {
        app.dirty = true;
    }
    if let Some(msg) = auto_toast {
        app.set_toast(msg);
    }
}

#[derive(Clone, Copy)]
struct FormCols {
    label_w: f32,
    ctrl_w: f32,
    pair_gap: f32,
}

/// Visual Studio 2026 framed collapsible card with a full-width clickable header bar,
/// vector chevron, and live right-aligned summary pill.
pub fn draw_section_card(
    ui: &mut egui::Ui,
    id_str: &str,
    title: &str,
    summary: &str,
    default_open: bool,
    body: impl FnOnce(&mut egui::Ui),
) {
    let state_id = ui.make_persistent_id(id_str);
    let mut is_open = ui
        .ctx()
        .data_mut(|d| *d.get_temp_mut_or(state_id, default_open));

    egui::Frame::new()
        .fill(theme::VS_SURFACE)
        .stroke(egui::Stroke::new(1.0_f32, theme::VS_BORDER))
        .corner_radius(egui::CornerRadius::same(5))
        .inner_margin(egui::Margin::same(0))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.spacing_mut().item_spacing.y = 0.0;

            // Full-width clickable header bar (#2A2A2C)
            let header_h = 30.0;
            let (hdr_rect, hdr_resp) = ui.allocate_exact_size(
                egui::vec2(ui.available_width(), header_h),
                egui::Sense::click(),
            );
            let hdr_bg = if hdr_resp.hovered() {
                theme::VS_WIDGET_HOVER
            } else {
                theme::VS_SURFACE_ACTIVE
            };
            let corner = if is_open {
                egui::CornerRadius {
                    nw: 5,
                    ne: 5,
                    sw: 0,
                    se: 0,
                }
            } else {
                egui::CornerRadius::same(5)
            };
            let p = ui.painter();
            p.rect_filled(hdr_rect, corner, hdr_bg);

            // Crisp vector chevron
            let cx = hdr_rect.left() + 14.0;
            let cy = hdr_rect.center().y;
            let chev_col = theme::TEXT_SECONDARY;
            if is_open {
                p.line_segment(
                    [egui::pos2(cx - 4.0, cy - 2.0), egui::pos2(cx, cy + 2.5)],
                    egui::Stroke::new(1.5_f32, chev_col),
                );
                p.line_segment(
                    [egui::pos2(cx, cy + 2.5), egui::pos2(cx + 4.0, cy - 2.0)],
                    egui::Stroke::new(1.5_f32, chev_col),
                );
            } else {
                p.line_segment(
                    [egui::pos2(cx - 2.0, cy - 4.0), egui::pos2(cx + 2.5, cy)],
                    egui::Stroke::new(1.5_f32, chev_col),
                );
                p.line_segment(
                    [egui::pos2(cx + 2.5, cy), egui::pos2(cx - 2.0, cy + 4.0)],
                    egui::Stroke::new(1.5_f32, chev_col),
                );
            }

            // Title text
            p.text(
                egui::pos2(hdr_rect.left() + 26.0, cy),
                egui::Align2::LEFT_CENTER,
                title,
                egui::FontId::proportional(12.5),
                theme::TEXT_PRIMARY,
            );

            // Right-aligned live summary text
            p.text(
                egui::pos2(hdr_rect.right() - 12.0, cy),
                egui::Align2::RIGHT_CENTER,
                summary,
                egui::FontId::proportional(11.0),
                theme::TEXT_SECONDARY,
            );

            if hdr_resp.clicked() {
                is_open = !is_open;
                ui.ctx().data_mut(|d| d.insert_temp(state_id, is_open));
            }

            if is_open {
                let (sep_rect, _) = ui.allocate_exact_size(
                    egui::vec2(ui.available_width(), 1.0),
                    egui::Sense::hover(),
                );
                ui.painter().rect_filled(sep_rect, 0.0, theme::VS_BORDER);

                egui::Frame::new()
                    .fill(theme::VS_SURFACE)
                    .inner_margin(egui::Margin::symmetric(12, 9))
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing.y = 6.0;
                        body(ui);
                    });
            }
        });
}

/// Strictly aligned 4-column unstriped form row (fixed label_w + ctrl_w per pair).
#[allow(clippy::too_many_arguments)]
fn draw_form_row(
    ui: &mut egui::Ui,
    cols: FormCols,
    params: &mut crate::model::ServerParams,
    changed: &mut bool,
    left_label: &str,
    left_ctrl: impl FnOnce(&mut egui::Ui, f32, &mut crate::model::ServerParams, &mut bool),
    right_label: &str,
    right_ctrl: impl FnOnce(&mut egui::Ui, f32, &mut crate::model::ServerParams, &mut bool),
) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;

        ui.allocate_ui_with_layout(
            egui::vec2(cols.label_w, 22.0),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.set_min_size(egui::vec2(cols.label_w, 22.0));
                ui.set_max_size(egui::vec2(cols.label_w, 22.0));
                ui.label(egui::RichText::new(left_label).color(theme::TEXT_SECONDARY));
            },
        );
        ui.allocate_ui_with_layout(
            egui::vec2(cols.ctrl_w, 22.0),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.set_min_size(egui::vec2(cols.ctrl_w, 22.0));
                ui.set_max_size(egui::vec2(cols.ctrl_w, 22.0));
                left_ctrl(ui, cols.ctrl_w, params, changed);
            },
        );

        ui.add_space(cols.pair_gap);

        ui.allocate_ui_with_layout(
            egui::vec2(cols.label_w, 22.0),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.set_min_size(egui::vec2(cols.label_w, 22.0));
                ui.set_max_size(egui::vec2(cols.label_w, 22.0));
                if !right_label.is_empty() {
                    ui.label(egui::RichText::new(right_label).color(theme::TEXT_SECONDARY));
                }
            },
        );
        ui.allocate_ui_with_layout(
            egui::vec2(cols.ctrl_w, 22.0),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.set_min_size(egui::vec2(cols.ctrl_w, 22.0));
                ui.set_max_size(egui::vec2(cols.ctrl_w, 22.0));
                right_ctrl(ui, cols.ctrl_w, params, changed);
            },
        );
    });
}
