use crate::skills::{
    self, InstallTarget, OnlineSkillItem, OnlineSkillSource, SkillCheckStatus, SkillEntry,
};
use crate::ui::{theme, LlamaLauncherApp};
use eframe::egui;
use std::collections::BTreeSet;
use std::fs;

fn skill_card_grid_metrics(avail_w: f32) -> (usize, f32, f32, f32) {
    let col_gap = 10.0;
    let card_h = 128.0;
    let usable_w = (avail_w - 14.0).max(220.0);
    let target_card_w = 320.0;
    let num_cols = ((usable_w + col_gap) / (target_card_w + col_gap))
        .floor()
        .clamp(1.0, 6.0) as usize;
    let card_w = ((usable_w - col_gap * (num_cols as f32 - 1.0)) / num_cols as f32)
        .floor()
        .clamp(220.0, 380.0);
    (num_cols, card_w, card_h, col_gap)
}

pub fn draw_skills_view(app: &mut LlamaLauncherApp, ui: &mut egui::Ui) {
    // Auto-load initial online skills catalog on first visit
    if app.skills_ui.online_items.is_none() && !app.skills_ui.online_fetching {
        app.trigger_online_skills_fetch();
    }

    let total_w = ui.available_width();
    let total_h = ui.available_height();
    let divider_w = 12.0;
    let left_w = ((total_w - divider_w) * 0.50).max(300.0);
    let right_w = (total_w - left_w - divider_w).max(300.0);

    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;

        // Left Pane: Local Skills
        ui.allocate_ui_with_layout(
            egui::vec2(left_w, total_h),
            egui::Layout::top_down(egui::Align::LEFT),
            |ui| {
                ui.horizontal(|ui| {
                    ui.strong(
                        egui::RichText::new(format!("Local Skills ({})", app.skills_ui.skills.len()))
                            .size(14.0),
                    );
                });
                ui.add_space(4.0);
                draw_skills_card_grid(app, ui);
            },
        );

        // Subtle vertical divider
        let (div_rect, _) = ui.allocate_exact_size(
            egui::vec2(divider_w, total_h),
            egui::Sense::hover(),
        );
        let x = div_rect.center().x;
        ui.painter().line_segment(
            [egui::pos2(x, div_rect.top()), egui::pos2(x, div_rect.bottom())],
            egui::Stroke::new(1.0_f32, theme::VS_BORDER),
        );

        // Right Pane: Online Skills (GitHub Registries + MCP Market Companion)
        ui.allocate_ui_with_layout(
            egui::vec2(right_w, total_h),
            egui::Layout::top_down(egui::Align::LEFT),
            |ui| {
                draw_online_skills_pane(app, ui);
            },
        );
    });

    // Popup windows (Skill Detail & Import URL)
    draw_import_url_modal(app, ui.ctx());
    if app.skills_ui.detail_open {
        draw_skill_detail_popup(app, ui.ctx());
    }
}

fn draw_online_skills_pane(app: &mut LlamaLauncherApp, ui: &mut egui::Ui) {
    let mut trigger_fetch = false;
    let mut install_item: Option<OnlineSkillItem> = None;
    let mut quick_import_url: Option<String> = None;

    ui.horizontal(|ui| {
        let count_txt = match &app.skills_ui.online_items {
            Some(Ok(v)) => format!("Online Skills ({})", v.len()),
            _ => "Online Skills".to_string(),
        };
        ui.strong(egui::RichText::new(count_txt).size(14.0));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .button(egui::RichText::new("Open MCP Market").color(theme::ACCENT_CYAN))
                .on_hover_text("Browse mcpmarket.com/tools/skills in your browser")
                .clicked()
            {
                let _ = open_external_url("https://mcpmarket.com/tools/skills");
            }
        });
    });
    ui.add_space(4.0);

    // Top control bar: Registry selector, Search, Category filter pills, Direct MCP Market / GitHub URL import
    theme::glass_card().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label("Source:");
            let prev_src = app.skills_ui.online_source;
            egui::ComboBox::from_id_salt("online_skill_source_combo")
                .width(152.0)
                .selected_text(app.skills_ui.online_source.label())
                .show_ui(ui, |ui| {
                    for src in OnlineSkillSource::ALL {
                        ui.selectable_value(&mut app.skills_ui.online_source, src, src.label());
                    }
                });
            if app.skills_ui.online_source != prev_src {
                app.skills_ui.online_category = "All".to_string();
                trigger_fetch = true;
            }

            let resp = ui.add_sized(
                [140.0, 22.0],
                egui::TextEdit::singleline(&mut app.skills_ui.online_search)
                    .hint_text("Filter / search..."),
            );
            if (resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)))
                || ui
                    .add_enabled(
                        !app.skills_ui.online_fetching,
                        egui::Button::new(if app.skills_ui.online_fetching {
                            "Loading..."
                        } else {
                            "Refresh"
                        }),
                    )
                    .clicked()
            {
                trigger_fetch = true;
            }

            ui.separator();

            // Dynamic category filter pills (matching Local Skills)
            let mut online_cats: BTreeSet<String> = BTreeSet::new();
            if let Some(Ok(list)) = &app.skills_ui.online_items {
                for it in list {
                    if !it.category.is_empty() {
                        online_cats.insert(it.category.clone());
                    }
                }
            }
            if ui
                .selectable_label(app.skills_ui.online_category == "All", "All")
                .clicked()
            {
                app.skills_ui.online_category = "All".to_string();
            }
            for cat in online_cats {
                if ui
                    .selectable_label(app.skills_ui.online_category == cat, &cat)
                    .clicked()
                {
                    app.skills_ui.online_category = cat;
                }
            }
        });

        ui.separator();

        // Direct Paste bar for any GitHub repo or SKILL.md URL found on MCP Market
        ui.horizontal(|ui| {
            ui.weak("Quick URL:");
            let input_w = (ui.available_width() - 78.0).max(120.0);
            let resp = ui.add_sized(
                [input_w, 22.0],
                egui::TextEdit::singleline(&mut app.skills_ui.online_url_input)
                    .hint_text("owner/repo or raw SKILL.md URL from MCP Market..."),
            );
            let can_go =
                !app.skills_ui.importing_remote && !app.skills_ui.online_url_input.trim().is_empty();
            if (resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) && can_go)
                || ui
                    .add_enabled(
                        can_go,
                        egui::Button::new(if app.skills_ui.importing_remote {
                            "..."
                        } else {
                            "Import"
                        }),
                    )
                    .clicked()
            {
                quick_import_url = Some(app.skills_ui.online_url_input.trim().to_string());
            }
        });
    });

    ui.add_space(8.0);

    // Online skills list
    match &app.skills_ui.online_items {
        None => {
            ui.centered_and_justified(|ui| {
                if app.skills_ui.online_fetching {
                    ui.weak("Fetching online skills from GitHub...");
                } else {
                    ui.weak("Click Refresh to load online skills.");
                }
            });
        }
        Some(Err(err)) => {
            ui.colored_label(theme::ACCENT_RED, format!("Online catalog error: {err}"));
            if ui.button("Retry").clicked() {
                trigger_fetch = true;
            }
        }
        Some(Ok(items)) => {
            let q = app.skills_ui.online_search.trim().to_ascii_lowercase();
            let cat_filter = app.skills_ui.online_category.as_str();
            let filtered_online: Vec<&OnlineSkillItem> = items
                .iter()
                .filter(|it| {
                    if cat_filter != "All" && it.category != cat_filter {
                        return false;
                    }
                    if q.is_empty() {
                        return true;
                    }
                    it.name.to_ascii_lowercase().contains(&q)
                        || it.slug.contains(&q)
                        || it.repo.to_ascii_lowercase().contains(&q)
                        || it.description.to_ascii_lowercase().contains(&q)
                        || it.category.to_ascii_lowercase().contains(&q)
                })
                .collect();

            if filtered_online.is_empty() {
                ui.weak("No online skills matched your filter.");
            } else {
                let (num_cols, card_w, card_h, col_gap) =
                    skill_card_grid_metrics(ui.available_width());

                egui::ScrollArea::vertical()
                    .id_salt("online_skills_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        for row in filtered_online.chunks(num_cols) {
                            ui.horizontal_top(|ui| {
                                ui.spacing_mut().item_spacing.x = col_gap;
                                for item in row {
                                    let already_local =
                                        app.skills_ui.skills.iter().any(|s| s.slug == item.slug);
                                    let frame = if already_local {
                                        theme::glass_card_active()
                                    } else {
                                        theme::glass_card()
                                    };

                                    ui.allocate_ui_with_layout(
                                        egui::vec2(card_w, card_h),
                                        egui::Layout::top_down(egui::Align::Min),
                                        |ui| {
                                            frame.show(ui, |ui| {
                                                let inner_w = (card_w - 20.0).max(160.0);
                                                let inner_h = (card_h - 20.0).max(96.0);
                                                ui.set_min_size(egui::vec2(inner_w, inner_h));
                                                ui.set_max_size(egui::vec2(inner_w, inner_h));

                                                // Row 1: Skill Name + [Category] badge
                                                ui.horizontal(|ui| {
                                                    ui.with_layout(
                                                        egui::Layout::right_to_left(
                                                            egui::Align::Center,
                                                        ),
                                                        |ui| {
                                                            ui.weak(format!("[{}]", item.category));
                                                            ui.with_layout(
                                                                egui::Layout::left_to_right(
                                                                    egui::Align::Center,
                                                                ),
                                                                |ui| {
                                                                    ui.add(
                                                                        egui::Label::new(
                                                                            egui::RichText::new(
                                                                                &item.name,
                                                                            )
                                                                            .strong()
                                                                            .color(
                                                                                theme::TEXT_PRIMARY,
                                                                            ),
                                                                        )
                                                                        .truncate(),
                                                                    );
                                                                },
                                                            );
                                                        },
                                                    );
                                                });

                                                // Row 2: Repo + optional stars
                                                ui.horizontal(|ui| {
                                                    ui.add(
                                                        egui::Label::new(
                                                            egui::RichText::new(&item.repo)
                                                                .size(11.0)
                                                                .color(theme::ACCENT_CYAN),
                                                        )
                                                        .truncate(),
                                                    );
                                                    if item.stars > 0 {
                                                        ui.weak(format!("| {} stars", item.stars));
                                                    }
                                                });

                                                ui.add_space(3.0);

                                                // Row 3: Description
                                                ui.add(
                                                    egui::Label::new(
                                                        egui::RichText::new(&item.description)
                                                            .size(11.5)
                                                            .color(theme::TEXT_SECONDARY),
                                                    )
                                                    .wrap_mode(egui::TextWrapMode::Truncate),
                                                );

                                                // Row 4: Bottom-pinned status + Web + Install/Update
                                                ui.with_layout(
                                                    egui::Layout::bottom_up(egui::Align::LEFT),
                                                    |ui| {
                                                        ui.horizontal(|ui| {
                                                            if already_local {
                                                                let (dot, _) = ui
                                                                    .allocate_exact_size(
                                                                        egui::vec2(8.0, 8.0),
                                                                        egui::Sense::hover(),
                                                                    );
                                                                ui.painter().circle_filled(
                                                                    dot.center(),
                                                                    3.5,
                                                                    theme::ACCENT_GREEN,
                                                                );
                                                                ui.colored_label(
                                                                    theme::ACCENT_GREEN,
                                                                    "In Local",
                                                                );
                                                            } else {
                                                                ui.weak("Online");
                                                            }

                                                            ui.with_layout(
                                                                egui::Layout::right_to_left(
                                                                    egui::Align::Center,
                                                                ),
                                                                |ui| {
                                                                    let lbl = if app
                                                                        .skills_ui
                                                                        .importing_remote
                                                                    {
                                                                        "..."
                                                                    } else if already_local {
                                                                        "Update"
                                                                    } else {
                                                                        "Install"
                                                                    };
                                                                    if ui
                                                                        .add_enabled(
                                                                            !app.skills_ui
                                                                                .importing_remote,
                                                                            egui::Button::new(lbl),
                                                                        )
                                                                        .clicked()
                                                                    {
                                                                        install_item =
                                                                            Some((*item).clone());
                                                                    }
                                                                    if ui
                                                                        .small_button("Web")
                                                                        .on_hover_text(
                                                                            &item.web_url,
                                                                        )
                                                                        .clicked()
                                                                    {
                                                                        let _ = open_external_url(
                                                                            &item.web_url,
                                                                        );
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
                            ui.add_space(col_gap);
                        }
                    });
            }
        }
    }

    if trigger_fetch {
        app.trigger_online_skills_fetch();
    }
    if let Some(item) = install_item {
        app.trigger_online_skill_install(item);
    }
    if let Some(url) = quick_import_url {
        app.skills_ui.import_url_input = url;
        app.skills_ui.online_url_input.clear();
        app.trigger_remote_skill_import();
    }
}

fn open_external_url(url: &str) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        std::process::Command::new("cmd")
            .args(["/C", "start", "", url])
            .spawn()?;
    }
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("open").arg(url).spawn()?;
    }
    #[cfg(target_os = "linux")]
    {
        std::process::Command::new("xdg-open").arg(url).spawn()?;
    }
    Ok(())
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
            if ui
                .small_button(
                    egui::RichText::new("Verify Loaded")
                        .color(theme::ACCENT_CYAN)
                        .strong(),
                )
                .on_hover_text("Check whether active skills are loaded across live llama-server /props, MCP /prompt, and IDE targets")
                .clicked()
            {
                app.trigger_skill_check(None);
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

    let (num_cols, card_w, card_h, col_gap) = skill_card_grid_metrics(ui.available_width());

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
                            egui::vec2(card_w, card_h),
                            egui::Layout::top_down(egui::Align::Min),
                            |ui| {
                                frame.show(ui, |ui| {
                                    ui.set_min_size(egui::vec2(card_w - 20.0, card_h - 20.0));
                                    ui.set_max_size(egui::vec2(card_w - 20.0, card_h - 20.0));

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

    theme::draw_side_drawer(
        ctx,
        "skill_details_drawer",
        theme::DrawerSide::Right,
        &win_title,
        &mut open,
        // Sticky Header right-side: Active on Launch toggle
        |ui| {
            if ui
                .checkbox(&mut is_active, "Active on Launch")
                .on_hover_text(
                    "Auto-load whenever any model starts & live in Llama Chat /prompt",
                )
                .changed()
            {
                toggle_active = Some(is_active);
            }
        },
        // Scrollable Drawer Body: Metadata + Markdown Instructions
        |ui| {
            let half_w = ((ui.available_width() - 210.0) / 2.0).max(140.0);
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

            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label("Description:");
                modified |= ui
                    .add_sized(
                        [ui.available_width().max(200.0), 22.0],
                        egui::TextEdit::singleline(&mut skill.description),
                    )
                    .changed();
            });

            ui.add_space(10.0);
            ui.label(egui::RichText::new("Instructions (Markdown Body)").strong());
            ui.add_space(4.0);
            theme::glass_console_frame().show(ui, |ui| {
                modified |= ui
                    .add(
                        egui::TextEdit::multiline(&mut skill.body)
                            .font(egui::TextStyle::Monospace)
                            .desired_width(f32::INFINITY)
                            .desired_rows(20),
                    )
                    .changed();
            });
        },
        // Sticky Bottom Action Footer
        |ui| {
            let can_install = !target.needs_project_dir() || proj_dir.is_some();
            if is_installed {
                let update_btn = egui::Button::new(
                    egui::RichText::new("Update Installed")
                        .strong()
                        .color(egui::Color32::WHITE),
                )
                .fill(theme::ACCENT_BLUE)
                .min_size(egui::vec2(140.0, 30.0));
                if ui
                    .add_enabled(can_install, update_btn)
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
                if ui
                    .add_enabled(
                        can_install,
                        egui::Button::new(
                            egui::RichText::new("Uninstall").color(theme::ACCENT_RED),
                        )
                        .min_size(egui::vec2(84.0, 30.0)),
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
            } else {
                let install_btn = egui::Button::new(
                    egui::RichText::new(format!("+ Install ({})", target.label()))
                        .strong()
                        .color(egui::Color32::WHITE),
                )
                .fill(theme::ACCENT_BLUE)
                .min_size(egui::vec2(170.0, 30.0));
                if ui.add_enabled(can_install, install_btn).clicked() {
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
                            toast_msg = Some(match fs::write(&p, skill_clone.to_cursor_mdc()) {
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
                                match skills::export_openwebui_prompts_json(&[&skill_clone], &p) {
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
            });
        },
    );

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

pub fn draw_skill_check_drawer(app: &mut LlamaLauncherApp, ctx: &egui::Context) {
    let mut open = app.skills_ui.check_drawer_open;
    let mut rerun = false;
    let mut resync = false;

    let running = app.skills_ui.check_running;
    let report_opt = app.skills_ui.check_report.clone();
    let has_missing = report_opt
        .as_ref()
        .is_some_and(|r| !r.missing_target_slugs.is_empty());

    theme::draw_side_drawer(
        ctx,
        "skill_loaded_checker_drawer",
        theme::DrawerSide::Right,
        "Skill Loaded Checker",
        &mut open,
        // Header right-side
        |ui| {
            if let Some(ref rep) = report_opt {
                ui.weak(format!("Checked {}", rep.checked_at));
            }
        },
        // Scrollable Body
        |ui| {
            if running {
                ui.add_space(16.0);
                ui.weak("Probing live llama-server /props, MCP prompts/list, and target files...");
                return;
            }
            let Some(ref rep) = report_opt else {
                ui.weak("Click 'Re-run Check' to verify loaded skills.");
                return;
            };

            // Overall summary banner
            let (banner_title, banner_col) = match rep.overall {
                SkillCheckStatus::Pass => ("ALL CHECKS PASSED", theme::ACCENT_GREEN),
                SkillCheckStatus::Warn => ("PARTIAL — ATTENTION NEEDED", theme::ACCENT_AMBER),
                SkillCheckStatus::Fail => ("VERIFICATION FAILED", theme::ACCENT_RED),
            };
            let fill = egui::Color32::from_rgba_unmultiplied(
                banner_col.r(),
                banner_col.g(),
                banner_col.b(),
                26,
            );
            let stroke = egui::Color32::from_rgba_unmultiplied(
                banner_col.r(),
                banner_col.g(),
                banner_col.b(),
                100,
            );
            egui::Frame::new()
                .fill(fill)
                .stroke(egui::Stroke::new(1.0_f32, stroke))
                .corner_radius(egui::CornerRadius::same(5))
                .inner_margin(egui::Margin::symmetric(12, 9))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.strong(egui::RichText::new(banner_title).color(banner_col).size(13.0));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let srv = rep
                                .server_endpoint
                                .as_deref()
                                .unwrap_or("No server running");
                            ui.weak(format!("Active: {}  |  {srv}", rep.active_count));
                        });
                    });
                });

            ui.add_space(10.0);

            // 4 Verification Layers
            for layer in &rep.layers {
                let (l_tag, l_col) = check_status_badge(layer.status);
                theme::glass_card().show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.colored_label(l_col, egui::RichText::new(l_tag).strong());
                        ui.strong(
                            egui::RichText::new(&layer.title)
                                .size(12.5)
                                .color(theme::TEXT_PRIMARY),
                        );
                    });
                    ui.weak(&layer.summary);
                    ui.add_space(4.0);
                    ui.separator();
                    ui.add_space(3.0);

                    for item in &layer.items {
                        let (i_tag, i_col) = check_status_badge(item.status);
                        ui.horizontal_wrapped(|ui| {
                            ui.colored_label(i_col, egui::RichText::new(i_tag).size(11.0).strong());
                            ui.label(
                                egui::RichText::new(&item.label)
                                    .strong()
                                    .size(11.5)
                                    .color(theme::TEXT_PRIMARY),
                            );
                            ui.label(
                                egui::RichText::new(format!("— {}", item.detail))
                                    .size(11.5)
                                    .color(theme::TEXT_SECONDARY),
                            );
                        });
                        ui.add_space(2.0);
                    }
                });
                ui.add_space(8.0);
            }
        },
        // Sticky Bottom Action Footer
        |ui| {
            let rerun_btn = egui::Button::new(
                egui::RichText::new(if running { "Checking..." } else { "Re-run Check" })
                    .strong()
                    .color(egui::Color32::WHITE),
            )
            .fill(theme::ACCENT_BLUE)
            .min_size(egui::vec2(130.0, 30.0));
            if ui.add_enabled(!running, rerun_btn).clicked() {
                rerun = true;
            }

            if has_missing {
                let sync_btn = egui::Button::new(
                    egui::RichText::new("Resync Missing")
                        .strong()
                        .color(theme::ACCENT_GREEN),
                )
                .min_size(egui::vec2(130.0, 30.0));
                if ui.add_enabled(!running, sync_btn).clicked() {
                    resync = true;
                }
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.weak("Tip: Restart llama-server after toggling Active skills for /props systemMessage");
            });
        },
    );

    app.skills_ui.check_drawer_open = open;
    if resync {
        app.resync_missing_skills();
    } else if rerun {
        let port = app.skills_ui.check_port;
        app.trigger_skill_check(port);
    }
}

fn check_status_badge(status: SkillCheckStatus) -> (&'static str, egui::Color32) {
    match status {
        SkillCheckStatus::Pass => ("[PASS]", theme::ACCENT_GREEN),
        SkillCheckStatus::Warn => ("[WARN]", theme::ACCENT_AMBER),
        SkillCheckStatus::Fail => ("[FAIL]", theme::ACCENT_RED),
    }
}
