use crate::skills::{self, InstallTarget, SkillEntry};
use crate::ui::{theme, LlamaLauncherApp};
use eframe::egui;
use std::collections::BTreeSet;
use std::fs;

pub fn draw_skills_view(app: &mut LlamaLauncherApp, ui: &mut egui::Ui) {
    // Always keep the Skills Card Grid visible underneath
    draw_skills_card_grid(app, ui);

    // Popup windows (Skill Detail & Import URL)
    draw_import_url_modal(app, ui.ctx());
    if app.skills_ui.detail_open {
        draw_skill_detail_popup(app, ui.ctx());
    }
}

fn draw_skills_card_grid(app: &mut LlamaLauncherApp, ui: &mut egui::Ui) {
    // 1. Clean Top Control Bar (Search, Categories, Target, New / Import / Export)
    theme::glass_card().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            // Search input
            ui.label("Search:");
            ui.add_sized(
                [210.0, 22.0],
                egui::TextEdit::singleline(&mut app.skills_ui.search)
                    .hint_text("Filter name, /cmd, tag..."),
            );

            ui.separator();

            // Category filter pills
            let mut categories: BTreeSet<String> = BTreeSet::new();
            for s in &app.skills_ui.skills {
                if !s.category.trim().is_empty() {
                    categories.insert(s.category.clone());
                }
            }
            if ui
                .selectable_label(app.skills_ui.category_filter == "All", "All")
                .clicked()
            {
                app.skills_ui.category_filter = "All".to_string();
            }
            for cat in categories {
                if ui
                    .selectable_label(app.skills_ui.category_filter == cat, &cat)
                    .clicked()
                {
                    app.skills_ui.category_filter = cat;
                }
            }

            // Right-aligned primary actions: + New, Import menu, Export All menu
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.menu_button("Export All", |ui| {
                    if ui.button("Open WebUI Prompts JSON...").clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .set_file_name("openwebui-prompts.json")
                            .add_filter("JSON", &["json"])
                            .save_file()
                        {
                            let refs: Vec<&SkillEntry> = app.skills_ui.skills.iter().collect();
                            match skills::export_openwebui_prompts_json(&refs, &path) {
                                Ok(msg) => app.set_toast(msg),
                                Err(e) => app.set_toast(format!("Export failed: {e}")),
                            }
                        }
                        ui.close_menu();
                    }
                    if ui.button("Catalog Backup JSON...").clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .set_file_name("llama-launcher-skills.json")
                            .add_filter("JSON", &["json"])
                            .save_file()
                        {
                            match serde_json::to_string_pretty(&app.skills_ui.skills)
                                .map_err(|e| e.to_string())
                                .and_then(|s| fs::write(&path, s).map_err(|e| e.to_string()))
                            {
                                Ok(_) => {
                                    app.set_toast(format!("Exported catalog to {}", path.display()))
                                }
                                Err(e) => app.set_toast(format!("Export failed: {e}")),
                            }
                        }
                        ui.close_menu();
                    }
                });

                ui.menu_button("Import", |ui| {
                    if ui.button("Import File (SKILL.md / .mdc / JSON)...").clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("Skills / Prompts", &["md", "mdc", "json"])
                            .pick_file()
                        {
                            match skills::import_from_file(&path) {
                                Ok(list) => {
                                    let count = list.len();
                                    if let Some(last) = list.last() {
                                        app.skills_ui.selected_id = Some(last.id.clone());
                                    }
                                    app.skills_ui.skills.extend(list);
                                    let _ = skills::save_skills(&app.skills_ui.skills);
                                    app.set_toast(format!("Imported {count} skill(s)"));
                                }
                                Err(e) => app.set_toast(format!("Import failed: {e}")),
                            }
                        }
                        ui.close_menu();
                    }
                    if ui.button("Import Folder / Plugin Bundle...").clicked() {
                        if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                            match skills::import_from_folder(&dir) {
                                Ok(list) => {
                                    let count = list.len();
                                    if let Some(last) = list.last() {
                                        app.skills_ui.selected_id = Some(last.id.clone());
                                    }
                                    app.skills_ui.skills.extend(list);
                                    let _ = skills::save_skills(&app.skills_ui.skills);
                                    app.set_toast(format!("Imported {count} skill(s) from folder"));
                                }
                                Err(e) => app.set_toast(format!("Folder import failed: {e}")),
                            }
                        }
                        ui.close_menu();
                    }
                    if ui.button("Import from GitHub / Raw URL...").clicked() {
                        app.skills_ui.import_url_modal = true;
                        ui.close_menu();
                    }
                    ui.separator();
                    if ui.button("Restore Built-in Samples").clicked() {
                        let mut added = 0;
                        for sample in skills::builtin_skills() {
                            if !app.skills_ui.skills.iter().any(|s| s.slug == sample.slug) {
                                app.skills_ui.skills.push(sample);
                                added += 1;
                            }
                        }
                        let _ = skills::save_skills(&app.skills_ui.skills);
                        app.set_toast(format!("Restored {added} sample skill(s)"));
                        ui.close_menu();
                    }
                });

                if ui
                    .button(
                        egui::RichText::new("+ New Skill")
                            .color(theme::ACCENT_CYAN)
                            .strong(),
                    )
                    .clicked()
                {
                    let s = SkillEntry::new_custom("New Skill");
                    let id = s.id.clone();
                    app.skills_ui.skills.push(s);
                    app.skills_ui.selected_id = Some(id);
                    app.skills_ui.detail_open = true;
                    let _ = skills::save_skills(&app.skills_ui.skills);
                }
            });
        });

        ui.separator();

        // Active on Launch summary + Install Target selector
        ui.horizontal_wrapped(|ui| {
            let active_count = app.config.active_skills.len();
            ui.strong(format!("Active on Launch ({active_count}):"));
            if active_count == 0 {
                ui.weak("Check any card to auto-load on launch & live in Llama Chat /prompt");
            } else {
                let preview = app
                    .config
                    .active_skills
                    .iter()
                    .map(|s| format!("/{s}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                ui.colored_label(theme::ACCENT_GREEN, preview);
            }
            if active_count > 0 && ui.small_button("Clear").clicked() {
                app.config.active_skills.clear();
                app.save_config_quiet();
                app.set_toast("Cleared active skills (updated live in Llama Chat /prompt)");
            }
            if ui.small_button("All").clicked() {
                app.config.active_skills =
                    app.skills_ui.skills.iter().map(|s| s.slug.clone()).collect();
                app.save_config_quiet();
                app.set_toast("Activated all skills for launch & live Llama Chat /prompt");
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let mut target_changed = false;
                if app.skills_ui.target.needs_project_dir() {
                    if ui.small_button("Browse...").clicked() {
                        if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                            app.skills_ui.project_dir = Some(dir);
                            target_changed = true;
                        }
                    }
                    let proj_lbl = app
                        .skills_ui
                        .project_dir
                        .as_ref()
                        .and_then(|p| p.file_name())
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_else(|| "No folder".to_string());
                    ui.weak(proj_lbl);
                }
                egui::ComboBox::from_id_salt("skill_target_combo")
                    .width(215.0)
                    .selected_text(app.skills_ui.target.label())
                    .show_ui(ui, |ui| {
                        for t in InstallTarget::ALL {
                            if ui
                                .selectable_value(&mut app.skills_ui.target, t, t.label())
                                .changed()
                            {
                                target_changed = true;
                            }
                        }
                    });
                ui.weak("Target:");
                if target_changed {
                    app.refresh_installed_skills();
                }
            });
        });
    });

    ui.add_space(10.0);

    // 2. Responsive Visual Studio Card Grid (2-3 columns depending on width)
    let query = app.skills_ui.search.trim().to_ascii_lowercase();
    let cat_filter = app.skills_ui.category_filter.clone();
    let filtered: Vec<SkillEntry> = app
        .skills_ui
        .skills
        .iter()
        .filter(|s| {
            if cat_filter != "All" && s.category != cat_filter {
                return false;
            }
            if query.is_empty() {
                return true;
            }
            let hay = format!(
                "{} {} {} {} {}",
                s.name,
                s.slug,
                s.description,
                s.category,
                s.tags.join(" ")
            )
            .to_ascii_lowercase();
            hay.contains(&query)
        })
        .cloned()
        .collect();

    if filtered.is_empty() {
        ui.centered_and_justified(|ui| {
            ui.weak("No skills match your filter. Click '+ New Skill' or 'Import'.");
        });
        return;
    }

    let mut open_detail_id: Option<String> = None;
    let mut toggle_active: Option<(String, bool)> = None;

    let avail_w = ui.available_width();
    let col_gap = 10.0;
    let target_card_w = 320.0;
    let num_cols = ((avail_w + col_gap) / (target_card_w + col_gap))
        .floor()
        .clamp(1.0, 6.0) as usize;
    let card_w = ((avail_w - col_gap * (num_cols as f32 - 1.0)) / num_cols as f32)
        .clamp(240.0, 380.0);

    egui::ScrollArea::vertical()
        .id_salt("skills_card_grid_scroll")
        .show(ui, |ui| {
            for row in filtered.chunks(num_cols) {
                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing.x = col_gap;
                    for s in row {
                        let mut is_active = app.config.active_skills.iter().any(|a| a == &s.slug);
                        let installed = app.skills_ui.installed_slugs.contains(&s.slug);

                        let frame = if is_active {
                            theme::glass_card_active()
                        } else {
                            theme::glass_card()
                        };

                        ui.allocate_ui_with_layout(
                            egui::vec2(card_w, 128.0),
                            egui::Layout::top_down(egui::Align::Min),
                            |ui| {
                                frame.show(ui, |ui| {
                                    ui.set_min_size(egui::vec2(card_w - 20.0, 108.0));
                                    ui.set_max_size(egui::vec2(card_w - 20.0, 108.0));

                                    // Card Header: Active checkbox + Name + Category badge
                                    ui.horizontal(|ui| {
                                        if ui
                                            .checkbox(&mut is_active, "")
                                            .on_hover_text(
                                                "Enable globally on launch & live in Llama Chat /prompt",
                                            )
                                            .changed()
                                        {
                                            toggle_active = Some((s.slug.clone(), is_active));
                                        }
                                        ui.add(
                                            egui::Label::new(
                                                egui::RichText::new(&s.name)
                                                    .color(theme::TEXT_PRIMARY)
                                                    .strong(),
                                            )
                                            .truncate(),
                                        );
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                ui.weak(format!("[{}]", s.category));
                                            },
                                        );
                                    });

                                    // Command pill + Description
                                    ui.horizontal(|ui| {
                                        if let Some(ref cmd) = s.slash_command {
                                            ui.colored_label(
                                                theme::ACCENT_CYAN,
                                                format!("/{cmd}"),
                                            );
                                        } else {
                                            ui.weak(&s.slug);
                                        }
                                    });

                                    ui.add_space(2.0);
                                    ui.add(
                                        egui::Label::new(
                                            egui::RichText::new(if s.description.is_empty() {
                                                "No description."
                                            } else {
                                                &s.description
                                            })
                                            .color(theme::TEXT_SECONDARY)
                                            .small(),
                                        )
                                        .wrap(),
                                    );

                                    // Card Footer pinned to bottom: Status left | Details button right
                                    ui.with_layout(
                                        egui::Layout::bottom_up(egui::Align::Min),
                                        |ui| {
                                            ui.horizontal(|ui| {
                                                if installed {
                                                    theme::status_dot(ui, theme::ACCENT_GREEN);
                                                    ui.colored_label(
                                                        theme::ACCENT_GREEN,
                                                        "Installed",
                                                    );
                                                } else if is_active {
                                                    theme::status_dot(ui, theme::ACCENT_CYAN);
                                                    ui.colored_label(
                                                        theme::ACCENT_CYAN,
                                                        "Active on Launch",
                                                    );
                                                } else {
                                                    ui.weak("Catalog");
                                                }

                                                ui.with_layout(
                                                    egui::Layout::right_to_left(
                                                        egui::Align::Center,
                                                    ),
                                                    |ui| {
                                                        if ui.small_button("Details").clicked() {
                                                            open_detail_id = Some(s.id.clone());
                                                        }
                                                    },
                                                );
                                            });
                                        },
                                    );
                                });
                            },
                        );
                    }
                });
                ui.add_space(10.0);
            }
        });

    if let Some((slug, enable)) = toggle_active {
        if enable {
            if !app.config.active_skills.contains(&slug) {
                app.config.active_skills.push(slug.clone());
            }
            app.set_toast(format!("Activated '/{slug}' (live in Llama Chat /prompt)"));
        } else {
            app.config.active_skills.retain(|s| s != &slug);
            app.set_toast(format!("Deactivated '/{slug}'"));
        }
        app.save_config_quiet();
    }
    if let Some(id) = open_detail_id {
        app.skills_ui.selected_id = Some(id);
        app.skills_ui.detail_open = true;
    }
}

/// Popup Window opened after clicking "Details" on a skill card (height < 700px per VS UX guidelines).
/// Holds all skill metadata, instructions editor, Install/Uninstall, Export, Copy, and Delete operations.
fn draw_skill_detail_popup(app: &mut LlamaLauncherApp, ctx: &egui::Context) {
    if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        app.skills_ui.detail_open = false;
        app.confirm_delete_skill = None;
        return;
    }

    let Some(sel_idx) = app
        .skills_ui
        .selected_id
        .as_deref()
        .and_then(|id| app.skills_ui.skills.iter().position(|s| s.id == id))
    else {
        app.skills_ui.detail_open = false;
        return;
    };

    let skill_clone = app.skills_ui.skills[sel_idx].clone();
    let target = app.skills_ui.target;
    let oc_path = app.config.opencode_config_path.clone();
    let proj_dir = app.skills_ui.project_dir.clone();
    let is_installed = app.skills_ui.installed_slugs.contains(&skill_clone.slug);
    let mut is_active = app
        .config
        .active_skills
        .iter()
        .any(|a| a == &skill_clone.slug);

    let mut open = app.skills_ui.detail_open;
    let mut delete_selected = false;
    let mut toast_msg: Option<String> = None;
    let mut need_refresh_installed = false;
    let mut toggle_active: Option<bool> = None;
    let mut modified = false;

    let win_title = if let Some(ref c) = skill_clone.slash_command {
        format!("Skill Details — /{c} ({})", skill_clone.name)
    } else {
        format!("Skill Details — {}", skill_clone.name)
    };

    let mut confirming_del_next = app.confirm_delete_skill.clone();
    let skill = &mut app.skills_ui.skills[sel_idx];

    egui::Window::new(win_title)
        .id(egui::Id::new("skill_detail_popup_window"))
        .open(&mut open)
        .resizable(true)
        .collapsible(false)
        .default_size([760.0, 600.0])
        .min_size([560.0, 420.0])
        .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
        .show(ctx, |ui| {
            // 1. Operations Bar
            ui.horizontal_wrapped(|ui| {
                if ui
                    .checkbox(&mut is_active, "Active on Launch")
                    .on_hover_text(
                        "Auto-load whenever any model starts & live in Llama Chat /prompt",
                    )
                    .changed()
                {
                    toggle_active = Some(is_active);
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let confirming_del =
                        confirming_del_next.as_deref() == Some(skill_clone.id.as_str());
                    if confirming_del {
                        if ui
                            .button(
                                egui::RichText::new("Confirm Delete?")
                                    .color(theme::ACCENT_RED)
                                    .strong(),
                            )
                            .clicked()
                        {
                            delete_selected = true;
                        }
                    } else if ui
                        .button(egui::RichText::new("Delete").color(theme::ACCENT_RED))
                        .clicked()
                    {
                        confirming_del_next = Some(skill_clone.id.clone());
                    }

                    ui.menu_button("Export", |ui| {
                        if ui
                            .button("SKILL.md (OpenCode / Claude / Antigravity)")
                            .clicked()
                        {
                            if let Some(p) = rfd::FileDialog::new()
                                .set_file_name("SKILL.md")
                                .add_filter("Markdown", &["md"])
                                .save_file()
                            {
                                toast_msg = Some(match fs::write(&p, skill_clone.to_skill_md()) {
                                    Ok(_) => format!("Exported {}", p.display()),
                                    Err(e) => format!("Export failed: {e}"),
                                });
                            }
                            ui.close_menu();
                        }
                        if ui.button("Cursor Rule (.mdc)").clicked() {
                            if let Some(p) = rfd::FileDialog::new()
                                .set_file_name(format!("{}.mdc", skill_clone.slug))
                                .add_filter("Cursor Rule", &["mdc"])
                                .save_file()
                            {
                                toast_msg =
                                    Some(match fs::write(&p, skill_clone.to_cursor_mdc()) {
                                        Ok(_) => format!("Exported {}", p.display()),
                                        Err(e) => format!("Export failed: {e}"),
                                    });
                            }
                            ui.close_menu();
                        }
                        if ui.button("Open WebUI Prompt (.json)").clicked() {
                            if let Some(p) = rfd::FileDialog::new()
                                .set_file_name(format!("{}-openwebui.json", skill_clone.slug))
                                .add_filter("JSON", &["json"])
                                .save_file()
                            {
                                toast_msg = Some(
                                    match skills::export_openwebui_prompts_json(
                                        &[&skill_clone],
                                        &p,
                                    ) {
                                        Ok(m) => m,
                                        Err(e) => format!("Export failed: {e}"),
                                    },
                                );
                            }
                            ui.close_menu();
                        }
                        if ui.button("Plugin Bundle Folder...").clicked() {
                            if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                                toast_msg =
                                    Some(match skills::export_plugin_bundle(&skill_clone, &dir) {
                                        Ok(m) => m,
                                        Err(e) => format!("Export failed: {e}"),
                                    });
                            }
                            ui.close_menu();
                        }
                        ui.separator();
                        if ui.button("Copy SKILL.md to Clipboard").clicked() {
                            ui.ctx().copy_text(skill_clone.to_skill_md());
                            toast_msg = Some("Copied SKILL.md to clipboard".to_string());
                            ui.close_menu();
                        }
                    });

                    let can_install = !target.needs_project_dir() || proj_dir.is_some();
                    if is_installed {
                        if ui
                            .add_enabled(
                                can_install,
                                egui::Button::new(
                                    egui::RichText::new("Uninstall").color(theme::ACCENT_RED),
                                ),
                            )
                            .clicked()
                        {
                            match skills::uninstall_skill_from_target(
                                &skill_clone,
                                target,
                                &oc_path,
                                proj_dir.as_deref(),
                            ) {
                                Ok(m) => {
                                    toast_msg = Some(m);
                                    need_refresh_installed = true;
                                }
                                Err(e) => toast_msg = Some(format!("Uninstall failed: {e}")),
                            }
                        }
                        if ui
                            .add_enabled(
                                can_install,
                                egui::Button::new(
                                    egui::RichText::new("Update Installed")
                                        .color(theme::ACCENT_GREEN),
                                ),
                            )
                            .on_hover_text(format!("Update in {}", target.label()))
                            .clicked()
                        {
                            match skills::install_skill_to_target(
                                &skill_clone,
                                target,
                                &oc_path,
                                proj_dir.as_deref(),
                            ) {
                                Ok(m) => {
                                    toast_msg = Some(m);
                                    need_refresh_installed = true;
                                }
                                Err(e) => toast_msg = Some(format!("Install failed: {e}")),
                            }
                        }
                    } else if ui
                        .add_enabled(
                            can_install,
                            egui::Button::new(
                                egui::RichText::new(format!("+ Install ({})", target.label()))
                                    .color(theme::ACCENT_GREEN)
                                    .strong(),
                            ),
                        )
                        .clicked()
                    {
                        match skills::install_skill_to_target(
                            &skill_clone,
                            target,
                            &oc_path,
                            proj_dir.as_deref(),
                        ) {
                            Ok(m) => {
                                toast_msg = Some(m);
                                need_refresh_installed = true;
                            }
                            Err(e) => toast_msg = Some(format!("Install failed: {e}")),
                        }
                    }
                });
            });

            ui.separator();

            // 2. Scrollable Skill Info & Instructions Body
            egui::ScrollArea::vertical()
                .id_salt("skill_detail_popup_scroll")
                .show(ui, |ui| {
                    let half_w = ((ui.available_width() - 210.0) / 2.0).max(150.0);
                    egui::Grid::new("skill_detail_meta")
                        .num_columns(4)
                        .spacing([10.0, 6.0])
                        .show(ui, |ui| {
                            ui.label("Name:");
                            modified |= ui
                                .add_sized(
                                    [half_w, 22.0],
                                    egui::TextEdit::singleline(&mut skill.name),
                                )
                                .changed();
                            ui.label("Category:");
                            modified |= ui
                                .add_sized(
                                    [half_w, 22.0],
                                    egui::TextEdit::singleline(&mut skill.category),
                                )
                                .changed();
                            ui.end_row();

                            ui.label("Slug / ID:");
                            modified |= ui
                                .add_sized(
                                    [half_w, 22.0],
                                    egui::TextEdit::singleline(&mut skill.slug),
                                )
                                .changed();
                            ui.label("Slash Command:");
                            let mut cmd_str = skill.slash_command.clone().unwrap_or_default();
                            if ui
                                .add_sized(
                                    [half_w, 22.0],
                                    egui::TextEdit::singleline(&mut cmd_str)
                                        .hint_text("optional, e.g. plan"),
                                )
                                .changed()
                            {
                                let cleaned = cmd_str.trim().trim_start_matches('/').to_string();
                                skill.slash_command = if cleaned.is_empty() {
                                    None
                                } else {
                                    Some(cleaned)
                                };
                                modified = true;
                            }
                            ui.end_row();

                            ui.label("Cursor Globs:");
                            modified |= ui
                                .add_sized(
                                    [half_w, 22.0],
                                    egui::TextEdit::singleline(&mut skill.globs)
                                        .hint_text("optional, e.g. **/*.rs"),
                                )
                                .changed();
                            ui.label("Source:");
                            ui.weak(&skill.source);
                            ui.end_row();
                        });

                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        ui.label("Description:");
                        modified |= ui
                            .add_sized(
                                [ui.available_width().max(200.0), 22.0],
                                egui::TextEdit::singleline(&mut skill.description),
                            )
                            .changed();
                    });

                    ui.add_space(8.0);
                    ui.label(egui::RichText::new("Instructions (Markdown Body)").strong());
                    theme::glass_console_frame().show(ui, |ui| {
                        modified |= ui
                            .add(
                                egui::TextEdit::multiline(&mut skill.body)
                                    .font(egui::TextStyle::Monospace)
                                    .desired_width(f32::INFINITY)
                                    .desired_rows(16),
                            )
                            .changed();
                    });
                });
        });

    app.confirm_delete_skill = confirming_del_next;
    app.skills_ui.detail_open = open;
    if !open {
        app.confirm_delete_skill = None;
    }

    if modified {
        let _ = skills::save_skills(&app.skills_ui.skills);
    }
    if let Some(enable) = toggle_active {
        let slug = skill_clone.slug.clone();
        if enable {
            if !app.config.active_skills.contains(&slug) {
                app.config.active_skills.push(slug.clone());
            }
            app.set_toast(format!("Activated '/{slug}' (live in Llama Chat /prompt)"));
        } else {
            app.config.active_skills.retain(|s| s != &slug);
            app.set_toast(format!("Deactivated '/{slug}'"));
        }
        app.save_config_quiet();
    }
    if delete_selected {
        app.confirm_delete_skill = None;
        let slug = app.skills_ui.skills[sel_idx].slug.clone();
        app.skills_ui.skills.remove(sel_idx);
        app.config.active_skills.retain(|s| s != &slug);
        app.save_config_quiet();
        app.skills_ui.selected_id = app.skills_ui.skills.first().map(|s| s.id.clone());
        app.skills_ui.detail_open = false;
        let _ = skills::save_skills(&app.skills_ui.skills);
        app.set_toast("Deleted skill");
    }
    if need_refresh_installed {
        app.refresh_installed_skills();
    }
    if let Some(m) = toast_msg {
        app.set_toast(m);
    }
}

fn draw_import_url_modal(app: &mut LlamaLauncherApp, ctx: &egui::Context) {
    if !app.skills_ui.import_url_modal {
        return;
    }
    let mut open = app.skills_ui.import_url_modal;
    let mut trigger = false;

    egui::Window::new("Import Skill from GitHub or URL")
        .open(&mut open)
        .resizable(false)
        .default_width(480.0)
        .show(ctx, |ui| {
            ui.label("Enter a GitHub repository (owner/repo) or a direct raw SKILL.md / .mdc / JSON URL:");
            ui.add_space(6.0);
            let resp = ui.add_sized(
                [ui.available_width().max(260.0), 22.0],
                egui::TextEdit::singleline(&mut app.skills_ui.import_url_input)
                    .hint_text("e.g. owner/repo or https://raw.githubusercontent.com/.../SKILL.md"),
            );
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                if (resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)))
                    || ui
                        .add_enabled(
                            !app.skills_ui.importing_remote,
                            egui::Button::new(if app.skills_ui.importing_remote {
                                "Fetching..."
                            } else {
                                "Import"
                            }),
                        )
                        .clicked()
                {
                    trigger = true;
                }
            });
        });

    app.skills_ui.import_url_modal = open;
    if trigger {
        app.trigger_remote_skill_import();
    }
}
