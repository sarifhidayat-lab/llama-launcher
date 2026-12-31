use crate::hardware;
use crate::ui::{theme, LlamaLauncherApp};
use eframe::egui;

impl LlamaLauncherApp {
    pub(super) fn draw_resource_monitor(&mut self, ui: &mut egui::Ui) {
        // Controls header: On/Off toggle + refresh interval
        ui.horizontal_wrapped(|ui| {
            let toggle_txt = if self.monitor_enabled {
                egui::RichText::new("● Monitoring ON")
                    .color(theme::ACCENT_GREEN)
                    .strong()
            } else {
                egui::RichText::new("○ Monitoring OFF").color(theme::TEXT_SECONDARY)
            };
            if ui
                .selectable_label(self.monitor_enabled, toggle_txt)
                .on_hover_text(
                    "When OFF (or when this panel is closed/hidden), ALL background hardware polling sleeps at 0% CPU.",
                )
                .clicked()
            {
                self.monitor_enabled = !self.monitor_enabled;
                self.sync_monitor_poller();
            }

            ui.separator();
            ui.weak("Interval:");
            for (ms, lbl) in [
                (1000u64, "1s"),
                (2000, "2s"),
                (3000, "3s"),
                (5000, "5s"),
                (10_000, "10s"),
            ] {
                let sel = self.config.monitor_interval_ms == ms;
                if ui.selectable_label(sel, lbl).clicked() && !sel {
                    self.config.monitor_interval_ms = ms;
                    self.monitor_interval_atomic
                        .store(ms, std::sync::atomic::Ordering::Release);
                    self.monitor_notify.notify_one();
                    self.save_config_quiet();
                }
            }
        });

        ui.separator();

        // Active instance selection for Model Hybrid Offload Breakdown
        let active_inst = self
            .selected_console_port
            .and_then(|p| self.instances.get(&p))
            .or_else(|| self.instances.values().next());
        let latest = self.telemetry_history.back().cloned();

        // SSD activity banner: cyan for Magnitude SSD expert streaming, red for llama-server SSD spill
        if let Some(inst) = active_inst {
            if latest.as_ref().is_some_and(|s| s.disk_read_mbs > 50.0) {
                let r_mbs = latest.as_ref().map(|s| s.disk_read_mbs).unwrap_or(0.0);
                let is_mag = inst.snapshot.record.backend == crate::model::RuntimeBackend::Magnitude;
                if is_mag {
                    theme::glass_card().show(ui, |ui| {
                        ui.colored_label(
                            theme::ACCENT_CYAN,
                            egui::RichText::new(format!(
                                "SSD Expert Streaming ({r_mbs:.0} MB/s) — Magnitude is streaming inactive MoE experts from NVMe."
                            ))
                            .strong(),
                        );
                    });
                } else {
                    theme::glass_banner_warn().show(ui, |ui| {
                        ui.colored_label(
                            theme::ACCENT_RED,
                            egui::RichText::new(format!(
                                "SSD Spill! Disk read {r_mbs:.0} MB/s while server is active — model exceeds VRAM + RAM."
                            ))
                            .strong(),
                        );
                    });
                }
                ui.add_space(4.0);
            }
        }

        // Stacked 3-segment Model Hybrid Offload Bar (VRAM | RAM | SSD)
        theme::glass_card().show(ui, |ui| {
            ui.strong("Model Hybrid Offload Placement");
            if let Some(inst) = active_inst {
                let model_size_mib = self
                    .config
                    .models
                    .iter()
                    .find(|m| m.name == inst.snapshot.record.model_name)
                    .map(|m| m.size_bytes / (1024 * 1024))
                    .unwrap_or(0);
                let proc_rss = latest.as_ref().and_then(|s| s.process_rss_mib);
                let is_mag_inst =
                    inst.snapshot.record.backend == crate::model::RuntimeBackend::Magnitude;
                let breakdown = if is_mag_inst {
                    self.live_mag_placement.clone().unwrap_or_else(|| {
                        hardware::parse_model_memory_breakdown(
                            inst.logs.iter().rev().take(200),
                            model_size_mib,
                            proc_rss,
                        )
                    })
                } else {
                    hardware::parse_model_memory_breakdown(
                        inst.logs.iter().rev().take(200),
                        model_size_mib,
                        proc_rss,
                    )
                };

                let live_tag = if is_mag_inst && breakdown.is_live {
                    " [Magnitude live]"
                } else if is_mag_inst {
                    " [Magnitude est.]"
                } else {
                    ""
                };
                ui.weak(format!(
                    "{} (:{}){live_tag}",
                    inst.snapshot.record.model_name, inst.snapshot.record.port
                ));
                let total = breakdown.total_model_mib.max(1) as f32;
                let vram_frac = (breakdown.vram_mib as f32 / total).clamp(0.0, 1.0);
                let ram_frac = (breakdown.ram_mib as f32 / total).clamp(0.0, 1.0);
                let ssd_frac = (breakdown.ssd_mib as f32 / total).clamp(0.0, 1.0);

                let (bar_rect, _) =
                    ui.allocate_exact_size(egui::vec2(ui.available_width().max(80.0), 18.0), egui::Sense::hover());
                let painter = ui.painter_at(bar_rect);
                painter.rect_filled(bar_rect, 4.0, egui::Color32::from_rgb(28, 30, 36));

                let mut x = bar_rect.min.x;
                let w_total = bar_rect.width();
                for (frac, col) in [
                    (vram_frac, theme::ACCENT_GREEN),
                    (ram_frac, theme::ACCENT_CYAN),
                    (ssd_frac, theme::ACCENT_RED),
                ] {
                    let seg_w = w_total * frac;
                    if seg_w > 1.0 {
                        let r = egui::Rect::from_min_max(
                            egui::pos2(x, bar_rect.min.y),
                            egui::pos2((x + seg_w).min(bar_rect.max.x), bar_rect.max.y),
                        );
                        painter.rect_filled(r, 2.0, col);
                        x += seg_w;
                    }
                }

                ui.horizontal_wrapped(|ui| {
                    ui.colored_label(
                        theme::ACCENT_GREEN,
                        format!("■ VRAM {:.1} GB", breakdown.vram_mib as f64 / 1024.0),
                    );
                    ui.colored_label(
                        theme::ACCENT_CYAN,
                        format!("■ RAM {:.1} GB", breakdown.ram_mib as f64 / 1024.0),
                    );
                    ui.colored_label(
                        theme::ACCENT_RED,
                        format!("■ SSD {:.1} GB", breakdown.ssd_mib as f64 / 1024.0),
                    );
                });
            } else {
                ui.weak("No llama-server running. Start a model to inspect VRAM / RAM / SSD placement.");
            }
        });

        ui.add_space(6.0);

        if !self.monitor_enabled {
            ui.weak("Polling paused (0% CPU). Toggle Monitoring ON above to record live charts.");
            return;
        }

        // 3 Task Manager-style filled area charts
        let vram_vals: Vec<f32> = self
            .telemetry_history
            .iter()
            .map(|s| {
                if s.vram_total_mib > 0 {
                    (s.vram_used_mib as f32 / s.vram_total_mib as f32).clamp(0.0, 1.0)
                } else {
                    0.0
                }
            })
            .collect();
        let ram_vals: Vec<f32> = self
            .telemetry_history
            .iter()
            .map(|s| {
                if s.ram_total_mib > 0 {
                    (s.ram_used_mib as f32 / s.ram_total_mib as f32).clamp(0.0, 1.0)
                } else {
                    0.0
                }
            })
            .collect();
        let max_disk = self
            .telemetry_history
            .iter()
            .map(|s| s.disk_read_mbs)
            .fold(100.0_f64, f64::max) as f32;
        let disk_vals: Vec<f32> = self
            .telemetry_history
            .iter()
            .map(|s| (s.disk_read_mbs as f32 / max_disk).clamp(0.0, 1.0))
            .collect();

        let vram_lbl = latest
            .as_ref()
            .map(|s| format!("GPU VRAM  {} / {} MiB", s.vram_used_mib, s.vram_total_mib))
            .unwrap_or_else(|| "GPU VRAM".into());
        let ram_lbl = latest
            .as_ref()
            .map(|s| {
                format!(
                    "System RAM  {:.1} / {:.1} GB",
                    s.ram_used_mib as f64 / 1024.0,
                    s.ram_total_mib as f64 / 1024.0
                )
            })
            .unwrap_or_else(|| "System RAM".into());
        let disk_lbl = latest
            .as_ref()
            .map(|s| {
                format!(
                    "SSD / Disk  R {:.1} MB/s | W {:.1} MB/s",
                    s.disk_read_mbs, s.disk_write_mbs
                )
            })
            .unwrap_or_else(|| "SSD / Disk I/O".into());

        egui::ScrollArea::vertical()
            .id_salt("resource_monitor_charts")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                draw_area_chart(ui, &vram_lbl, &vram_vals, theme::ACCENT_GREEN, 68.0);
                ui.add_space(6.0);
                draw_area_chart(ui, &ram_lbl, &ram_vals, theme::ACCENT_CYAN, 68.0);
                ui.add_space(6.0);
                draw_area_chart(ui, &disk_lbl, &disk_vals, theme::ACCENT_AMBER, 68.0);
            });
    }
}

/// Lightweight Task Manager-style filled area chart using `egui::Painter`.
/// Zero extra crate dependencies and zero allocations when empty.
fn draw_area_chart(
    ui: &mut egui::Ui,
    title: &str,
    values: &[f32],
    color: egui::Color32,
    height: f32,
) {
    ui.horizontal(|ui| {
        ui.colored_label(color, egui::RichText::new(title).size(11.5).strong());
    });
    let width = ui.available_width().max(80.0);
    let (rect, _) = ui.allocate_exact_size(egui::vec2(width, height), egui::Sense::hover());
    let painter = ui.painter_at(rect);

    // Background + subtle Task Manager grid lines
    painter.rect_filled(rect, 3.0, egui::Color32::from_rgb(18, 20, 26));
    painter.rect_stroke(
        rect,
        3.0,
        egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 70)),
        egui::StrokeKind::Inside,
    );
    let grid_col = egui::Color32::from_rgba_unmultiplied(255, 255, 255, 16);
    for frac in [0.25_f32, 0.5, 0.75] {
        let y = rect.max.y - rect.height() * frac;
        painter.line_segment(
            [egui::pos2(rect.min.x, y), egui::pos2(rect.max.x, y)],
            egui::Stroke::new(1.0_f32, grid_col),
        );
    }

    if values.len() < 2 {
        return;
    }

    let step = rect.width() / (values.len() - 1).max(1) as f32;
    let fill_col = egui::Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 48);
    let line_pts: Vec<egui::Pos2> = values
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let x = rect.min.x + i as f32 * step;
            let y = rect.max.y - v.clamp(0.0, 1.0) * (rect.height() - 2.0) - 1.0;
            egui::pos2(x, y)
        })
        .collect();

    // Fill area with a single egui::Mesh (zero per-segment heap allocations)
    let mut mesh = egui::Mesh::default();
    let n = line_pts.len();
    mesh.vertices.reserve(n * 2);
    mesh.indices.reserve((n - 1) * 6);
    for &p in &line_pts {
        mesh.colored_vertex(p, fill_col);
        mesh.colored_vertex(egui::pos2(p.x, rect.max.y), fill_col);
    }
    for i in 0..(n as u32 - 1) {
        let base = i * 2;
        mesh.add_triangle(base, base + 2, base + 1);
        mesh.add_triangle(base + 1, base + 2, base + 3);
    }
    painter.add(egui::Shape::mesh(mesh));
    painter.add(egui::Shape::line(line_pts, egui::Stroke::new(1.5_f32, color)));
}
