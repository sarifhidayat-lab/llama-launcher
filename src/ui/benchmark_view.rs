use crate::benchmark::{
    build_profile_from_winner, BenchmarkGrid, BenchmarkRunStatus, BENCH_TEMP_PORT,
};
use crate::ui::{theme, AppCommand, LlamaLauncherApp};
use eframe::egui;
use tokio::sync::oneshot;

pub fn draw_benchmark_view(app: &mut LlamaLauncherApp, ui: &mut egui::Ui) {
    let Some(model_idx) = app.selected_model_index() else {
        ui.centered_and_justified(|ui| {
            ui.label("Select a model from the sidebar to benchmark.");
        });
        return;
    };

    let model_name = app.config.models[model_idx].name.clone();
    let gguf_path = app.config.models[model_idx].gguf_path.clone();
    let base_params = app.config.models[model_idx]
        .active_profile()
        .map(|p| p.params.clone())
        .unwrap_or_default();
    let target_port = base_params.port;

    ui.horizontal(|ui| {
        ui.heading(format!("Benchmark Optimizer — {model_name}"));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.weak(format!("Temp port: :{BENCH_TEMP_PORT}"));
        });
    });
    ui.separator();

    // VRAM conflict warning if servers are running
    if !app.instances.is_empty() && !app.bench.running {
        theme::glass_banner_warn().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.colored_label(
                        theme::ACCENT_AMBER,
                        format!(
                            "Warning: {} active llama-server instance(s) currently using VRAM. Stop them first for accurate benchmark results.",
                            app.instances.len()
                        ),
                    );
                    if ui.button("Stop All & Run Benchmark").clicked() {
                        let (tx, rx) = oneshot::channel();
                        app.send_cmd(AppCommand::StopAll { done: Some(tx) });
                        app.start_benchmark_after_stop(
                            gguf_path.clone(),
                            base_params.clone(),
                            Some(rx),
                        );
                    }
                });
            });
        ui.add_space(6.0);
    }

    // Sweep Configuration Matrix
    let gguf_meta = app.get_gguf_metadata(&gguf_path).as_ref().ok().cloned();
    let supports_mtp = gguf_meta.as_ref().map_or(true, |m| m.supports_mtp());
    let is_moe = gguf_meta.as_ref().is_some_and(|m| m.is_moe());
    let detected_bench = app.resolved_llama_bench.clone();
    let host_spec = crate::hf::HostSpec {
        vram_mib: crate::hardware::aggregate_gpu_vram(&app.gpus)
            .map(|g| g.total_mib)
            .unwrap_or(0),
        ram_mib: app.ram.as_ref().map(|r| r.total_mib).unwrap_or(0),
    };
    let resolved_rt = app
        .config
        .models
        .get(model_idx)
        .and_then(|m| m.active_profile().map(|p| (m.clone(), p.clone())))
        .map(|(m, p)| app.resolve_profile_runtime(&m, &p))
        .unwrap_or(crate::magnitude::ResolvedRuntime {
            backend: crate::model::RuntimeBackend::LlamaServer,
            reason: String::new(),
            suggest_install_magnitude: false,
        });
    let is_mag_bench = resolved_rt.backend == crate::model::RuntimeBackend::Magnitude;

    theme::glass_card().show(ui, |ui| {
        if is_mag_bench {
            ui.horizontal(|ui| {
                ui.colored_label(theme::ACCENT_CYAN, "Magnitude CLI Benchmark");
                ui.weak("— single-daemon sweep (:10100/inference/v1) with warm-up & cache nonce");
                let total_count = app.bench.mag_grid.total_configs(&base_params);
                ui.weak(format!("({total_count} configs)"));
            });
            ui.add_space(4.0);
            ui.add_enabled_ui(!app.bench.running, |ui| {
                egui::Grid::new("mag_bench_grid")
                    .num_columns(5)
                    .spacing([14.0, 4.0])
                    .show(ui, |ui| {
                        ui.label("Context:");
                        ui.checkbox(&mut app.bench.mag_grid.ctx_32k, "32K");
                        ui.checkbox(&mut app.bench.mag_grid.ctx_64k, "64K");
                        ui.checkbox(&mut app.bench.mag_grid.ctx_128k, "128K");
                        ui.label("");
                        ui.end_row();

                        ui.label("Drafter:");
                        ui.checkbox(&mut app.bench.mag_grid.drafter_auto, "auto");
                        ui.checkbox(&mut app.bench.mag_grid.drafter_none, "none");
                        ui.checkbox(
                            &mut app.bench.mag_grid.compare_llama_baseline,
                            "Compare vs llama-server baseline",
                        )
                        .on_hover_text("Opt-in: runs 1 auto-tuned llama-server baseline per selected context (skips larger contexts if a smaller one fails).");
                        ui.label("");
                        ui.end_row();
                    });
            });
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                if app.bench.running {
                    if ui
                        .button(egui::RichText::new("Cancel Benchmark").color(theme::ACCENT_RED))
                        .clicked()
                    {
                        if let Some(tok) = &app.bench.cancel {
                            tok.cancel();
                        }
                    }
                    let frac = if app.bench.total > 0 {
                        app.bench.current_idx as f32 / app.bench.total as f32
                    } else {
                        0.0
                    };
                    ui.add(
                        egui::ProgressBar::new(frac)
                            .desired_width(320.0)
                            .text(format!(
                                "{}/{} — {}",
                                app.bench.current_idx, app.bench.total, app.bench.current_label
                            )),
                    );
                } else {
                    let run_btn = egui::Button::new(
                        egui::RichText::new("Run Magnitude Benchmark")
                            .color(theme::ACCENT_CYAN)
                            .strong(),
                    );
                    if ui.add_enabled(app.mag_caps.installed, run_btn).clicked() {
                        let size_bytes = app.config.models[model_idx].size_bytes;
                        app.start_magnitude_benchmark(
                            gguf_path.clone(),
                            size_bytes,
                            base_params.clone(),
                            gguf_meta.clone(),
                            host_spec,
                        );
                    }
                    if !app.mag_caps.installed {
                        ui.colored_label(theme::ACCENT_AMBER, "Magnitude CLI not installed.");
                    }
                    if let Some(w_idx) = app.bench.winner_idx {
                        if let Some(winner) = app.bench.results.get(w_idx).cloned() {
                            if ui.button("Save Winner to Active Profile").clicked() {
                                if let Some(prof) = app.config.models[model_idx].active_profile_mut() {
                                    prof.params.runtime = winner.params.runtime;
                                    if winner.params.runtime == crate::model::RuntimeBackend::Magnitude {
                                        prof.params.magnitude.context = winner.params.magnitude.context.clone();
                                        prof.params.magnitude.drafter = winner.params.magnitude.drafter.clone();
                                    }
                                    app.save_config_quiet();
                                    app.set_toast(format!("Applied winner '{}' to active profile", winner.label));
                                }
                            }
                        }
                    }
                }
            });
            return;
        }

        ui.horizontal(|ui| {
            ui.strong("Sweep Presets:");
            if ui
                .add_enabled(!app.bench.running, egui::Button::new("Quick Smart Sweep"))
                .clicked()
            {
                app.bench.grid = BenchmarkGrid::quick_preset();
            }
            if ui
                .add_enabled(!app.bench.running, egui::Button::new("Full Sweep"))
                .clicked()
            {
                app.bench.grid = BenchmarkGrid::full_preset();
            }
            ui.separator();
            ui.add_enabled(
                !app.bench.running,
                egui::Checkbox::new(&mut app.bench.grid.use_llama_bench, "Fast llama-bench"),
            )
            .on_hover_text(
                "Uses sibling llama-bench for 3x-5x faster raw kernel sweeps (pp512 / tg128 JSON). Turn off to run HTTP sweeps testing MTP, NgramCache, and TTFT.",
            );
            let count = app
                .bench
                .grid
                .expand_for_model(&base_params, gguf_meta.as_ref())
                .len();
            ui.weak(format!("({count} configs selected)"));
            if !app.bench.grid.use_llama_bench && !supports_mtp {
                ui.colored_label(
                    theme::ACCENT_AMBER,
                    "(MTP auto-skipped: model has no MTP heads)",
                );
            }
        });

        if app.bench.grid.use_llama_bench {
            ui.horizontal(|ui| {
                if let Some(ref b) = detected_bench {
                    ui.colored_label(
                        theme::ACCENT_GREEN,
                        format!("llama-bench ready: {}", b.display()),
                    );
                    ui.weak("— sweeps raw kernels (MTP/Ngram/TTFT skipped)");
                } else {
                    ui.colored_label(
                        theme::ACCENT_AMBER,
                        "llama-bench not found — will fall back to HTTP sweep unless installed.",
                    );
                    if ui.small_button("Download llama-bench").clicked() {
                        app.active_view = crate::ui::WorkspaceView::Settings;
                        app.trigger_release_check();
                    }
                }
            });
        }

        ui.add_space(4.0);
        ui.add_enabled_ui(!app.bench.running, |ui| {
            let http_mode = !app.bench.grid.use_llama_bench;
            egui::Grid::new("bench_grid")
                .num_columns(6)
                .spacing([14.0, 4.0])
                .show(ui, |ui| {
                    ui.label("Context:");
                    ui.add_enabled(http_mode, egui::Checkbox::new(&mut app.bench.grid.ctx_8k, "8K"));
                    ui.add_enabled(http_mode, egui::Checkbox::new(&mut app.bench.grid.ctx_16k, "16K"));
                    ui.add_enabled(http_mode, egui::Checkbox::new(&mut app.bench.grid.ctx_32k, "32K"));
                    ui.add_enabled(http_mode, egui::Checkbox::new(&mut app.bench.grid.ctx_48k, "48K"));
                    ui.add_enabled(http_mode, egui::Checkbox::new(&mut app.bench.grid.ctx_64k, "64K"));
                    ui.end_row();

                    ui.label("KV Cache:");
                    ui.checkbox(&mut app.bench.grid.kv_f16, "FP16");
                    ui.checkbox(&mut app.bench.grid.kv_q8, "Q8_0");
                    ui.checkbox(&mut app.bench.grid.kv_q8_q4, "Q8K/Q4V");
                    ui.checkbox(&mut app.bench.grid.kv_q4, "Q4_0");
                    ui.label("");
                    ui.end_row();

                    ui.label("Spec Decode:");
                    ui.add_enabled(http_mode, egui::Checkbox::new(&mut app.bench.grid.spec_none, "Off"));
                    ui.add_enabled(
                        http_mode,
                        egui::Checkbox::new(&mut app.bench.grid.spec_ngram_cache, "NgramCache"),
                    )
                    .on_hover_text("Zero-VRAM speculative decoding (HTTP sweep only).");
                    ui.add_enabled(
                        http_mode && supports_mtp,
                        egui::Checkbox::new(&mut app.bench.grid.spec_mtp_3, "MTP n=3"),
                    );
                    ui.add_enabled(
                        http_mode && supports_mtp,
                        egui::Checkbox::new(&mut app.bench.grid.spec_mtp_5, "MTP n=5"),
                    );
                    ui.add_enabled(
                        http_mode && supports_mtp,
                        egui::Checkbox::new(&mut app.bench.grid.spec_mtp_7, "MTP n=7"),
                    );
                    ui.end_row();

                    ui.label("uBatch:");
                    ui.checkbox(&mut app.bench.grid.ub_512, "512");
                    ui.checkbox(&mut app.bench.grid.ub_1024, "1024");
                    if is_moe {
                        ui.checkbox(&mut app.bench.grid.sweep_ncmoe, "Sweep -ncmoe");
                    } else {
                        ui.label("");
                    }
                    ui.add_enabled_ui(http_mode, |ui| {
                        ui.horizontal(|ui| {
                            ui.label("Gen:");
                            ui.add(
                                egui::DragValue::new(&mut app.bench.grid.max_gen_tokens)
                                    .range(64..=512)
                                    .speed(32),
                            );
                        });
                    });
                    ui.add_enabled_ui(http_mode, |ui| {
                        ui.horizontal(|ui| {
                            ui.label("Prompt:");
                            for (lbl, k) in [("2K", 2u32), ("8K", 8), ("16K", 16)] {
                                ui.selectable_value(&mut app.bench.grid.prompt_target_k, k, lbl);
                            }
                        });
                    });
                    ui.end_row();
                });
        });

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            let count = app
                .bench
                .grid
                .expand_for_model(&base_params, gguf_meta.as_ref())
                .len();
            if app.bench.running {
                if ui
                    .button(
                        egui::RichText::new("Cancel Benchmark")
                            .color(theme::ACCENT_RED),
                    )
                    .clicked()
                {
                    if let Some(tok) = &app.bench.cancel {
                        tok.cancel();
                    }
                }
                let frac = if app.bench.total > 0 {
                    app.bench.current_idx as f32 / app.bench.total as f32
                } else {
                    0.0
                };
                ui.add(
                    egui::ProgressBar::new(frac)
                        .desired_width(320.0)
                        .text(format!(
                            "{}/{} — {}",
                            app.bench.current_idx, app.bench.total, app.bench.current_label
                        )),
                );
            } else {
                let run_btn = egui::Button::new(
                    egui::RichText::new("Run Benchmark")
                        .color(theme::ACCENT_GREEN)
                        .strong(),
                );
                if ui.add_enabled(count > 0, run_btn).clicked() {
                    app.start_benchmark(gguf_path, base_params);
                }

                if let Some(w_idx) = app.bench.winner_idx {
                    if let Some(winner) = app.bench.results.get(w_idx).cloned() {
                        if ui.button("Save Winner as Profile").clicked() {
                            let prof = build_profile_from_winner(&winner, target_port);
                            let pid = prof.id.clone();
                            let pname = prof.name.clone();
                            app.config.models[model_idx].profiles.push(prof);
                            app.config.models[model_idx].active_profile_id = Some(pid);
                            app.save_config_quiet();
                            app.set_toast(format!("Saved profile '{pname}'"));
                        }
                    }
                }
            }
        });
    });

    ui.add_space(8.0);

    // Results Table
    let mut save_row: Option<usize> = None;
    let table_max_h = if app.bench.show_logs { 260.0 } else { f32::INFINITY };
    egui::ScrollArea::vertical()
        .id_salt("bench_results_scroll")
        .max_height(table_max_h)
        .show(ui, |ui| {
            if app.bench.results.is_empty() {
                ui.weak("No benchmark results yet. Pick a preset and click 'Run Benchmark'.");
                return;
            }

            egui::Grid::new("bench_table")
                .striped(true)
                .spacing([12.0, 6.0])
                .show(ui, |ui| {
                    for hdr in [
                        "Config",
                        "Status",
                        "VRAM (Free)",
                        "PP (t/s)",
                        "TTFT",
                        "TG (t/s)",
                        "Tokens",
                        "MTP Acc",
                        "Wall",
                        "Score",
                        "",
                    ] {
                        ui.strong(hdr);
                    }
                    ui.end_row();

                    for (i, row) in app.bench.results.iter().enumerate() {
                        let is_winner = app.bench.winner_idx == Some(i);
                        let lbl = if is_winner {
                            egui::RichText::new(format!("[BEST] {}", row.label))
                                .color(theme::ACCENT_GREEN)
                                .strong()
                        } else {
                            egui::RichText::new(&row.label)
                        };
                        ui.label(lbl);

                        let spill = row.metrics.as_ref().is_some_and(|m| m.vram_spill_suspected);
                        let st_resp = match &row.status {
                            BenchmarkRunStatus::Ok if spill => {
                                ui.colored_label(theme::ACCENT_AMBER, "Spill?")
                            }
                            BenchmarkRunStatus::Ok => ui.colored_label(
                                egui::Color32::from_rgb(90, 220, 120),
                                "OK",
                            ),
                            BenchmarkRunStatus::LowVramHeadroom => ui.colored_label(
                                egui::Color32::from_rgb(245, 180, 70),
                                "Low VRAM",
                            ),
                            BenchmarkRunStatus::Failed(e) => ui.colored_label(
                                egui::Color32::from_rgb(245, 100, 100),
                                e,
                            ),
                        };
                        if let Some(tail) = &row.stderr_tail {
                            st_resp.on_hover_text(tail);
                        }

                        if let Some(m) = &row.metrics {
                            let mut vram_txt =
                                format!("{} ({} MiB)", m.vram_used_mib, m.vram_free_mib);
                            let mut vram_hover = None;
                            if let (Some(pv), Some(pr), Some(ps)) = (
                                m.placement_vram_mib,
                                m.placement_ram_mib,
                                m.placement_ssd_mib,
                            ) {
                                if pr > 0 || ps > 0 {
                                    vram_txt.push_str(&format!(
                                        " [R:{:.1}G S:{:.1}G]",
                                        pr as f64 / 1024.0,
                                        ps as f64 / 1024.0
                                    ));
                                }
                                vram_hover = Some(format!(
                                    "Magnitude Placement:\nVRAM: {} MiB ({:.2} GiB)\nRAM:  {} MiB ({:.2} GiB)\nSSD:  {} MiB ({:.2} GiB)",
                                    pv,
                                    pv as f64 / 1024.0,
                                    pr,
                                    pr as f64 / 1024.0,
                                    ps,
                                    ps as f64 / 1024.0
                                ));
                            }
                            let vram_resp = ui.label(vram_txt);
                            if let Some(h) = vram_hover {
                                vram_resp.on_hover_text(h);
                            }
                            ui.label(format!("{:.0}", m.pp_tps));
                            ui.label(format!("{:.2}s", m.ttft_ms / 1000.0));
                            ui.label(egui::RichText::new(format!("{:.1}", m.tg_tps)).strong());
                            ui.label(format!("{}", m.predicted_n))
                                .on_hover_text(format!("Prompt: {} tok", m.prompt_n));
                            ui.label(format!("{:.1}%", m.draft_acc_pct));
                            ui.label(format!("{:.1}s", m.wall_s));
                            ui.label(format!("{:.3}", row.score));
                            if ui.small_button("Save").clicked() {
                                save_row = Some(i);
                            }
                        } else {
                            for _ in 0..9 {
                                ui.weak("—");
                            }
                        }
                        ui.end_row();
                    }
                });
        });

    ui.add_space(6.0);
    ui.separator();

    // Live Benchmark Progress Output
    ui.horizontal(|ui| {
        let toggle_lbl = if app.bench.show_logs {
            format!("v Live Progress Output ({} lines)", app.bench.logs.len())
        } else {
            format!("> Live Progress Output ({} lines)", app.bench.logs.len())
        };
        if ui.selectable_label(app.bench.show_logs, toggle_lbl).clicked() {
            app.bench.show_logs = !app.bench.show_logs;
        }
        if app.bench.show_logs {
            ui.checkbox(&mut app.bench.logs_autoscroll, "Auto-scroll");
            if ui.small_button("Copy").clicked() {
                let text = app
                    .bench
                    .logs
                    .iter()
                    .cloned()
                    .collect::<Vec<_>>()
                    .join("\n");
                ui.ctx().copy_text(text);
                app.set_toast("Copied benchmark output");
            }
            if ui.small_button("Clear").clicked() {
                app.bench.logs.clear();
            }
        }
    });

    if app.bench.show_logs {
        theme::glass_console_frame().show(ui, |ui| {
                let row_height = ui.text_style_height(&egui::TextStyle::Monospace) + 2.0;
                let total_rows = app.bench.logs.len();
                if total_rows == 0 {
                    ui.weak("Progress output and llama-server stderr will stream here during a benchmark.");
                } else {
                    egui::ScrollArea::vertical()
                        .id_salt("bench_live_logs")
                        .auto_shrink([false, false])
                        .stick_to_bottom(app.bench.logs_autoscroll)
                        .show_rows(ui, row_height, total_rows, |ui, row_range| {
                            for row_idx in row_range {
                                if let Some(line) = app.bench.logs.get(row_idx) {
                                    let color = if line.contains("FAILED") {
                                        egui::Color32::from_rgb(245, 110, 110)
                                    } else if line.contains("SPILL?") || line.contains("LOW_VRAM") {
                                        egui::Color32::from_rgb(245, 185, 80)
                                    } else if line.starts_with('[') && line.contains(" OK ") {
                                        egui::Color32::from_rgb(100, 225, 130)
                                    } else if line.starts_with('[') {
                                        egui::Color32::from_rgb(130, 205, 255)
                                    } else {
                                        egui::Color32::from_rgb(190, 198, 210)
                                    };
                                    ui.add(
                                        egui::Label::new(
                                            egui::RichText::new(line)
                                                .monospace()
                                                .size(11.0)
                                                .color(color),
                                        )
                                        .wrap_mode(egui::TextWrapMode::Extend),
                                    );
                                }
                            }
                        });
                }
            });
    }

    if let Some(idx) = save_row {
        if let Some(row) = app.bench.results.get(idx).cloned() {
            let prof = build_profile_from_winner(&row, target_port);
            let pid = prof.id.clone();
            let pname = prof.name.clone();
            app.config.models[model_idx].profiles.push(prof);
            app.config.models[model_idx].active_profile_id = Some(pid);
            app.save_config_quiet();
            app.set_toast(format!("Saved profile '{pname}'"));
        }
    }
}
