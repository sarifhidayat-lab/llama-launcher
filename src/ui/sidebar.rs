use crate::model::{LaunchProfile, ModelEntry};
use crate::opencode;
use crate::server::InstanceStatus;
use crate::store;
use crate::ui::{theme, LlamaLauncherApp, WorkspaceView};
use eframe::egui;
use std::fs;

pub fn draw_sidebar(app: &mut LlamaLauncherApp, ui: &mut egui::Ui) {
    ui.horizontal(|ui| {
        ui.heading("Models");
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.small_button("+ HF").on_hover_text("Browse & download GGUF models from Hugging Face Catalog").clicked() {
                app.active_view = WorkspaceView::Catalog;
            }
            if ui.small_button("Scan").on_hover_text("Scan models folder for .gguf files").clicked() {
                let dir = app.config.models_dir.clone();
                let added = store::scan_models_into(&mut app.config, &dir);
                app.save_config_quiet();
                app.set_toast(format!("Scanned {}: added {added} model(s)", dir.display()));
            }
            if ui.small_button("+ Add").on_hover_text("Add a .gguf model file").clicked() {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("GGUF Model", &["gguf"])
                    .pick_file()
                {
                    let size = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                    let name = path
                        .file_stem()
                        .map(|s| s.to_string_lossy().to_string())
                        .unwrap_or_else(|| "Model".to_string());
                    let entry = ModelEntry::new(name, path, size);
                    let id = entry.id.clone();
                    app.config.models.push(entry);
                    app.config.selected_model_id = Some(id);
                    app.save_config_quiet();
                    app.set_toast("Added model");
                }
            }
        });
    });

    ui.separator();

    let mut select_model: Option<String> = None;
    let mut select_profile: Option<(String, String)> = None;
    let mut new_profile_for: Option<String> = None;
    let mut dup_profile: Option<(String, String)> = None;
    let mut del_profile: Option<(String, String)> = None;
    let mut del_model: Option<(String, bool)> = None;

    egui::ScrollArea::vertical().id_salt("sidebar_scroll").show(ui, |ui| {
        if app.config.models.is_empty() {
            ui.weak("No GGUF models found.\nClick '+ Add' or 'Scan'.");
            return;
        }

        for model in &app.config.models {
            let is_selected_model = app.config.selected_model_id.as_deref() == Some(model.id.as_str());
            let gb = model.size_bytes as f64 / (1024.0 * 1024.0 * 1024.0);

            // Clean Visual Studio Solution Explorer tree section (no heavy double-bordered cards)
            let row_frame = egui::Frame::new()
                .fill(if is_selected_model {
                    egui::Color32::from_rgb(36, 39, 44)
                } else {
                    egui::Color32::TRANSPARENT
                })
                .corner_radius(egui::CornerRadius::same(3))
                .inner_margin(egui::Margin::symmetric(6, 4));
            row_frame.show(ui, |ui| {
                    ui.horizontal(|ui| {
                        let lbl = egui::RichText::new(&model.name)
                            .color(if is_selected_model {
                                egui::Color32::WHITE
                            } else {
                                theme::TEXT_PRIMARY
                            })
                            .strong();
                        if ui.selectable_label(is_selected_model, lbl).clicked() {
                            select_model = Some(model.id.clone());
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let confirming =
                                app.confirm_delete_model.as_deref() == Some(model.id.as_str());
                            if confirming {
                                if ui
                                    .small_button(
                                        egui::RichText::new("Disk")
                                            .color(theme::ACCENT_RED)
                                            .strong(),
                                    )
                                    .on_hover_text("Delete GGUF file(s) permanently from disk AND remove from list")
                                    .clicked()
                                {
                                    del_model = Some((model.id.clone(), true));
                                }
                                if ui
                                    .small_button(
                                        egui::RichText::new("List")
                                            .color(theme::ACCENT_AMBER)
                                            .strong(),
                                    )
                                    .on_hover_text("Remove from launcher list only (keep files on disk)")
                                    .clicked()
                                {
                                    del_model = Some((model.id.clone(), false));
                                }
                            } else if ui
                                .small_button("x")
                                .on_hover_text("Remove model from list or delete from disk")
                                .clicked()
                            {
                                app.confirm_delete_model = Some(model.id.clone());
                            }
                            ui.weak(format!("{gb:.1} GB"));
                        });
                    });

                    // Indented profiles (like Visual Studio Solution Explorer child nodes)
                    ui.indent(("model_profiles", &model.id), |ui| {
                        for prof in &model.profiles {
                            let is_active_prof = is_selected_model
                                && model.active_profile_id.as_deref() == Some(prof.id.as_str());

                            let running_state = app
                                .instances
                                .values()
                                .find(|inst| inst.snapshot.record.profile_id == prof.id);

                            let prof_fill = if is_active_prof {
                                theme::VS_ROW_SELECTED
                            } else {
                                egui::Color32::TRANSPARENT
                            };
                            egui::Frame::new()
                                .fill(prof_fill)
                                .corner_radius(egui::CornerRadius::same(3))
                                .inner_margin(egui::Margin::symmetric(5, 2))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        if let Some(inst) = running_state {
                                            let dot_color = match inst.snapshot.status {
                                                InstanceStatus::Running => theme::ACCENT_GREEN,
                                                InstanceStatus::Starting => theme::ACCENT_AMBER,
                                            };
                                            theme::status_dot(ui, dot_color);
                                            ui.colored_label(
                                                dot_color,
                                                format!(":{}", inst.snapshot.record.port),
                                            );
                                        } else {
                                            theme::status_dot(
                                                ui,
                                                egui::Color32::from_rgba_unmultiplied(
                                                    150, 160, 180, 75,
                                                ),
                                            );
                                        }

                                        let alias = opencode::effective_alias(model, prof);
                                        let oc_tag = if app.opencode_registered.contains(&alias) {
                                            " [OC]"
                                        } else {
                                            ""
                                        };
                                        let text = if let Some(b) = &prof.last_bench {
                                            format!("{} ({:.0} t/s){oc_tag}", prof.name, b.tg_tps)
                                        } else {
                                            format!("{}{oc_tag}", prof.name)
                                        };
                                        if ui.selectable_label(is_active_prof, text).clicked() {
                                            select_profile =
                                                Some((model.id.clone(), prof.id.clone()));
                                        }
                                    });
                                });
                        }
                    });

                    if is_selected_model {
                        ui.add_space(3.0);
                        ui.horizontal(|ui| {
                            if ui.small_button("+ Profile").clicked() {
                                new_profile_for = Some(model.id.clone());
                            }
                            if let Some(pid) = &model.active_profile_id {
                                if ui.small_button("Duplicate").clicked() {
                                    dup_profile = Some((model.id.clone(), pid.clone()));
                                }
                                if model.profiles.len() > 1 && ui.small_button("Delete").clicked() {
                                    del_profile = Some((model.id.clone(), pid.clone()));
                                }
                            }
                        });
                    }
                });
            ui.add_space(2.0);
        }
    });

    if let Some(mid) = select_model {
        app.config.selected_model_id = Some(mid);
    }
    if let Some((mid, pid)) = select_profile {
        app.config.selected_model_id = Some(mid.clone());
        if let Some(m) = app.config.models.iter_mut().find(|m| m.id == mid) {
            m.active_profile_id = Some(pid);
        }
    }
    if let Some(mid) = new_profile_for {
        if let Some(m) = app.config.models.iter_mut().find(|m| m.id == mid) {
            let base = m
                .active_profile()
                .map(|p| p.params.clone())
                .unwrap_or_default();
            let p = LaunchProfile::new(format!("Profile {}", m.profiles.len() + 1), base);
            let pid = p.id.clone();
            m.profiles.push(p);
            m.active_profile_id = Some(pid);
        }
        app.save_config_quiet();
    }
    if let Some((mid, pid)) = dup_profile {
        if let Some(m) = app.config.models.iter_mut().find(|m| m.id == mid) {
            if let Some(orig) = m.profiles.iter().find(|p| p.id == pid).cloned() {
                let mut copy = LaunchProfile::new(format!("{} (Copy)", orig.name), orig.params);
                copy.notes = orig.notes;
                let new_id = copy.id.clone();
                m.profiles.push(copy);
                m.active_profile_id = Some(new_id);
            }
        }
        app.save_config_quiet();
    }
    if let Some((mid, pid)) = del_profile {
        if let Some(m) = app.config.models.iter_mut().find(|m| m.id == mid) {
            if m.profiles.len() > 1 {
                m.profiles.retain(|p| p.id != pid);
                m.active_profile_id = m.profiles.first().map(|p| p.id.clone());
            }
        }
        app.save_config_quiet();
    }
    if let Some((mid, delete_disk)) = del_model {
        app.confirm_delete_model = None;
        let removed_path = app
            .config
            .models
            .iter()
            .find(|m| m.id == mid)
            .map(|m| m.gguf_path.clone());
        let is_running = app
            .instances
            .values()
            .any(|inst| inst.snapshot.record.model_id == mid);

        if delete_disk && is_running {
            app.set_toast("Cannot delete from disk while this model is running — stop it first");
        } else {
            let mut disk_ok = true;
            if delete_disk {
                if let Some(ref path) = removed_path {
                    match store::delete_model_files_from_disk(path) {
                        Ok(n) => app.set_toast(format!("Deleted {n} GGUF file(s) from disk")),
                        Err(e) => {
                            app.set_toast(format!("Disk delete failed: {e}"));
                            disk_ok = false;
                        }
                    }
                }
            }
            if disk_ok {
                if let Some(ref path) = removed_path {
                    app.gguf_cache.remove(path);
                }
                app.config.models.retain(|m| m.id != mid);
                if app.config.selected_model_id.as_deref() == Some(mid.as_str()) {
                    app.config.selected_model_id =
                        app.config.models.first().map(|m| m.id.clone());
                }
                app.save_config_quiet();
            }
        }
    }
}
