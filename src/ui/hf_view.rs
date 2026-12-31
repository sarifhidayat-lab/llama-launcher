use crate::hf::{
    self, DownloadJobStatus, HfCategoryFilter, HfFitFilter, HfGgufItem, HfModelSummary, HfSortMode,
    HostSpec, HybridOffloadTier,
};
use crate::ui::{theme, LlamaLauncherApp};
use eframe::egui;

pub fn draw_hf_view(app: &mut LlamaLauncherApp, ui: &mut egui::Ui) {
    // Auto-fetch trending GGUF models on first visit
    if app.hf_ui.catalog.is_none() && !app.hf_ui.searching {
        app.trigger_hf_catalog_search();
    }

    draw_search_toolbar(app, ui);
    ui.add_space(6.0);

    // Reserve bottom space for Downloads Manager when jobs exist
    let has_jobs = !app.hf_ui.jobs.is_empty();
    let dl_panel_h = if has_jobs {
        (app.hf_ui.jobs.len().min(3) as f32 * 64.0 + 44.0).min(240.0)
    } else {
        0.0
    };
    let catalog_h =
        (ui.available_height() - dl_panel_h - if has_jobs { 8.0 } else { 0.0 }).max(180.0);

    ui.allocate_ui_with_layout(
        egui::vec2(ui.available_width(), catalog_h),
        egui::Layout::top_down(egui::Align::LEFT),
        |ui| {
            draw_catalog_grid(app, ui);
        },
    );

    if has_jobs {
        ui.add_space(6.0);
        draw_downloads_panel(app, ui);
    }

    if app.hf_ui.files_modal_open {
        draw_model_details_popup(app, ui.ctx());
    }
}

fn draw_search_toolbar(app: &mut LlamaLauncherApp, ui: &mut egui::Ui) {
    let mut trigger_search = false;
    let mut open_direct_repo: Option<String> = None;
    let host = app.host_spec();

    theme::glass_card().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label("Search:");
            let resp = ui.add_sized(
                [240.0, 22.0],
                egui::TextEdit::singleline(&mut app.hf_ui.search_query)
                    .hint_text("Search GGUF models or paste owner/repo..."),
            );
            if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                let q = app.hf_ui.search_query.trim().to_string();
                if q.contains('/') && !q.contains(' ') {
                    open_direct_repo = Some(q);
                } else {
                    trigger_search = true;
                }
            }

            if ui
                .add_enabled(
                    !app.hf_ui.searching,
                    egui::Button::new(if app.hf_ui.searching {
                        "Searching..."
                    } else {
                        "Search"
                    }),
                )
                .clicked()
            {
                trigger_search = true;
            }

            let trimmed = app.hf_ui.search_query.trim();
            if trimmed.contains('/') && !trimmed.contains(' ') {
                if ui
                    .button("Open Repo")
                    .on_hover_text("Inspect GGUF files & README for this repository")
                    .clicked()
                {
                    open_direct_repo = Some(trimmed.to_string());
                }
            }

            ui.separator();

            // Sort dropdown
            ui.label("Sort:");
            let prev_sort = app.hf_ui.sort_mode;
            egui::ComboBox::from_id_salt("hf_sort_combo")
                .width(126.0)
                .selected_text(app.hf_ui.sort_mode.label())
                .show_ui(ui, |ui| {
                    for mode in HfSortMode::ALL {
                        ui.selectable_value(&mut app.hf_ui.sort_mode, mode, mode.label());
                    }
                });
            if app.hf_ui.sort_mode != prev_sort {
                trigger_search = true;
            }

            ui.separator();

            // Category filter pills
            for cat in HfCategoryFilter::ALL {
                if ui
                    .selectable_label(app.hf_ui.category == cat, cat.label())
                    .clicked()
                    && app.hf_ui.category != cat
                {
                    app.hf_ui.category = cat;
                    trigger_search = true;
                }
            }

            ui.separator();

            // Host-Spec / Hybrid Offload Filter Pills
            for ff in HfFitFilter::ALL {
                let selected = app.hf_ui.fit_filter == ff;
                let color = match ff {
                    HfFitFilter::FullGpuOnly if selected => theme::ACCENT_GREEN,
                    HfFitFilter::HybridOffload if selected => theme::ACCENT_CYAN,
                    HfFitFilter::FitsMyPc if selected => theme::ACCENT_GREEN,
                    _ => theme::TEXT_PRIMARY,
                };
                let tip = match ff {
                    HfFitFilter::FitsMyPc => {
                        "Show models that fit in VRAM or VRAM + usable RAM (Q4_K_M est., 4.5 GiB OS reserve)"
                    }
                    HfFitFilter::HybridOffload => {
                        "Show models that can run with Hybrid Offload (GPU + RAM split)"
                    }
                    HfFitFilter::FullGpuOnly => {
                        "Show only models that fit completely in GPU VRAM at Q4_K_M"
                    }
                    HfFitFilter::All => "",
                };
                if ui
                    .selectable_label(selected, egui::RichText::new(ff.label()).color(color))
                    .on_hover_text(tip)
                    .clicked()
                {
                    app.hf_ui.fit_filter = if selected { HfFitFilter::All } else { ff };
                }
            }

            // Right-aligned parallel connections selector
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let prev_conn = app.config.hf_parallel_connections;
                egui::ComboBox::from_id_salt("hf_conn_combo")
                    .width(62.0)
                    .selected_text(format!("{}x", app.config.hf_parallel_connections))
                    .show_ui(ui, |ui| {
                        for n in [1u8, 2, 4, 8] {
                            ui.selectable_value(
                                &mut app.config.hf_parallel_connections,
                                n,
                                format!("{n}x"),
                            );
                        }
                    });
                if app.config.hf_parallel_connections != prev_conn {
                    app.save_config_quiet();
                }
                ui.weak("Connections:");
            });
        });

        ui.add_space(2.0);
        ui.horizontal_wrapped(|ui| {
            // Host Spec summary pill
            let host_str = format_host_spec_summary(host, app.cpu_topology.physical_cores as usize);
            ui.colored_label(theme::ACCENT_CYAN, format!("Host: {host_str}"));
            ui.separator();
            ui.weak(format!(
                "Download folder: {}",
                app.config.models_dir.display()
            ));
            if app.effective_hf_token().is_some() {
                ui.separator();
                ui.colored_label(theme::ACCENT_GREEN, "HF Token Active");
            }
        });
    });

    if let Some(repo) = open_direct_repo {
        app.open_hf_repo_files(repo, None);
    } else if trigger_search {
        app.trigger_hf_catalog_search();
    }
}

fn draw_catalog_grid(app: &mut LlamaLauncherApp, ui: &mut egui::Ui) {
    let mut open_model: Option<HfModelSummary> = None;
    let host = app.host_spec();

    match &app.hf_ui.catalog {
        None => {
            ui.centered_and_justified(|ui| {
                if app.hf_ui.searching {
                    ui.weak("Loading Hugging Face GGUF catalog...");
                } else {
                    ui.weak("Click Search to browse Hugging Face GGUF models.");
                }
            });
        }
        Some(Err(err)) => {
            ui.add_space(12.0);
            ui.colored_label(theme::ACCENT_RED, format!("Catalog error: {err}"));
            if ui.button("Retry").clicked() {
                app.trigger_hf_catalog_search();
            }
        }
        Some(Ok(models)) => {
            // Optionally filter & sort by host spec / Hybrid Offload tier (scored strictly at Q4_K_M)
            let filter = app.hf_ui.fit_filter;
            let mut visible: Vec<&HfModelSummary> = models
                .iter()
                .filter(|m| {
                    let tier = hf::classify_model_hybrid_offload(m, host);
                    match filter {
                        HfFitFilter::All => true,
                        HfFitFilter::FitsMyPc => {
                            tier.fits_pc_with_magnitude(app.mag_caps.installed)
                        }
                        HfFitFilter::HybridOffload => tier.is_hybrid(),
                        HfFitFilter::FullGpuOnly => tier == HybridOffloadTier::FullGpu,
                    }
                })
                .collect();

            if filter != HfFitFilter::All {
                visible.sort_by_key(|m| hf::classify_model_hybrid_offload(m, host).sort_rank());
            }

            if visible.is_empty() {
                ui.add_space(12.0);
                ui.weak("No GGUF models matched your search / host spec filter.");
                return;
            }

            let avail_w = ui.available_width();
            let gap = 10.0;
            let min_card_w = 290.0;
            let max_card_w = 380.0;
            let cols = (((avail_w + gap) / (min_card_w + gap)).floor() as usize).clamp(1, 6);
            let card_w = (((avail_w - gap * (cols as f32 - 1.0)) / cols as f32).floor())
                .clamp(240.0, max_card_w);
            let card_h = 152.0;

            egui::ScrollArea::vertical()
                .id_salt("hf_catalog_grid_scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    for row in visible.chunks(cols) {
                        ui.horizontal_top(|ui| {
                            ui.spacing_mut().item_spacing.x = gap;
                            for model in row {
                                ui.allocate_ui_with_layout(
                                    egui::vec2(card_w, card_h),
                                    egui::Layout::top_down(egui::Align::Min),
                                    |ui| {
                                        if draw_model_card(ui, model, host, card_w, card_h) {
                                            open_model = Some((*model).clone());
                                        }
                                    },
                                );
                            }
                        });
                        ui.add_space(gap);
                    }
                });
        }
    }

    if let Some(m) = open_model {
        let id = m.id.clone();
        app.open_hf_repo_files(id, Some(m));
    }
}

fn draw_model_card(
    ui: &mut egui::Ui,
    m: &HfModelSummary,
    host: HostSpec,
    card_w: f32,
    card_h: f32,
) -> bool {
    let mut open_clicked = false;
    let tier = hf::classify_model_hybrid_offload(m, host);

    let border_col = match tier {
        HybridOffloadTier::FullGpu => egui::Color32::from_rgb(46, 86, 66),
        HybridOffloadTier::MoeHybridFast | HybridOffloadTier::MoeSsdStream => {
            egui::Color32::from_rgb(48, 86, 98)
        }
        _ => theme::VS_BORDER,
    };

    egui::Frame::new()
        .fill(theme::VS_SURFACE)
        .stroke(egui::Stroke::new(1.0_f32, border_col))
        .corner_radius(egui::CornerRadius::same(6))
        .inner_margin(egui::Margin::symmetric(11, 9))
        .show(ui, |ui| {
            let inner_w = (card_w - 24.0).max(180.0);
            let inner_h = (card_h - 20.0).max(110.0);
            ui.set_min_size(egui::vec2(inner_w, inner_h));
            ui.set_max_size(egui::vec2(inner_w, inner_h));

            // Row 1: Model name + gated tag
            ui.horizontal(|ui| {
                if m.gated {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.colored_label(theme::ACCENT_AMBER, "[Gated]");
                        ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(&m.name)
                                        .strong()
                                        .size(13.0)
                                        .color(theme::TEXT_PRIMARY),
                                )
                                .truncate(),
                            );
                        });
                    });
                } else {
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(&m.name)
                                .strong()
                                .size(13.0)
                                .color(theme::TEXT_PRIMARY),
                        )
                        .truncate(),
                    );
                }
            });

            // Row 2: Author + updated date
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(&m.author)
                        .size(11.5)
                        .color(theme::ACCENT_CYAN),
                );
                if !m.last_modified.is_empty() {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.weak(&m.last_modified);
                    });
                }
            });

            ui.add_space(6.0);

            // Row 3: Single compact horizontal row of spec pills (PARAMS | ARCH | CAPABILITIES)
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                if let Some(ref p) = m.params_label {
                    draw_spec_badge(ui, p, theme::ACCENT_BLUE);
                }
                draw_spec_badge(ui, &m.arch_label, theme::TEXT_SECONDARY);
                for cap in m.capabilities.iter().take(2) {
                    let col = capability_color(cap);
                    draw_spec_badge(ui, cap, col);
                }
            });

            ui.add_space(6.0);

            // Row 4: Host Fit / Hybrid Offload verdict pill
            ui.horizontal(|ui| {
                if tier != HybridOffloadTier::Unknown {
                    draw_hybrid_tier_pill(ui, tier, true);
                } else {
                    draw_spec_badge(ui, "Inspect Files for Size", theme::TEXT_SECONDARY);
                }
            });

            // Row 5: Bottom-pinned Stats + Details & Download CTA
            ui.with_layout(egui::Layout::bottom_up(egui::Align::LEFT), |ui| {
                ui.horizontal(|ui| {
                    ui.weak(format!(
                        "DL {}  |  Likes {}",
                        format_compact_count(m.downloads),
                        format_compact_count(m.likes)
                    ));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .button(
                                egui::RichText::new("Details & Download")
                                    .color(theme::ACCENT_CYAN),
                            )
                            .clicked()
                        {
                            open_clicked = true;
                        }
                    });
                });
            });
        });

    open_clicked
}

fn draw_model_details_popup(app: &mut LlamaLauncherApp, ctx: &egui::Context) {
    let mut open = app.hf_ui.files_modal_open;
    let mut start_download: Option<(HfGgufItem, Option<HfGgufItem>)> = None;
    let mut trigger_footer_download: Option<(HfGgufItem, Option<HfGgufItem>)> = None;
    let mut refresh_clicked = false;
    let mut copy_clicked = false;

    let host = app.host_spec();
    let repo_title = app.hf_ui.selected_repo.clone();
    let summary_opt = app.hf_ui.selected_model.clone();
    let repo_dest_dir = hf::sanitize_rel_path(&repo_title)
        .map(|rel| app.config.models_dir.join(rel))
        .unwrap_or_else(|_| app.config.models_dir.clone());

    // Precompute selected item info for the sticky footer button
    let footer_dl_state: Option<(HfGgufItem, Option<HfGgufItem>, bool, bool)> =
        if let Some(Ok(items)) = &app.hf_ui.repo_files {
            if !items.is_empty() {
                let rec = hf::pick_recommended_quant(items, host);
                let idx = if app.hf_ui.selected_quant_idx < items.len() {
                    app.hf_ui.selected_quant_idx
                } else {
                    rec.unwrap_or(0)
                };
                let sel = items[idx].clone();
                let first_mm = items.iter().find(|it| it.is_mmproj).cloned();
                let resumable = hf::has_resumable_state(&repo_dest_dir, &sel.files);
                let already_active = app.hf_ui.jobs.iter().any(|j| {
                    j.record.repo_id == repo_title
                        && j.record.display_name == sel.display_name
                        && matches!(
                            j.record.status,
                            DownloadJobStatus::Downloading | DownloadJobStatus::Queued
                        )
                });
                Some((sel, first_mm, resumable, already_active))
            } else {
                None
            }
        } else {
            None
        };

    let fetching_files = app.hf_ui.fetching_files;
    let parallel_conns = app.config.hf_parallel_connections;

    theme::draw_side_drawer(
        ctx,
        "hf_model_details_drawer",
        theme::DrawerSide::Right,
        &repo_title,
        &mut open,
        // Sticky Header extra controls
        |ui| {
            if ui
                .add_enabled(!fetching_files, egui::Button::new("Refresh"))
                .clicked()
            {
                refresh_clicked = true;
            }
            if ui.button("Open on HF").clicked() {
                open_external_url(&format!("https://huggingface.co/{repo_title}"));
            }
            if ui.button("Copy ID").clicked() {
                copy_clicked = true;
            }
        },
        // Scrollable Drawer Body
        |ui| {
            // 1. Stats + Metadata Spec Strip
            if let Some(ref s) = summary_opt {
                ui.weak(format!(
                    "Downloads {}  |  Likes {}  |  Updated {}",
                    format_compact_count(s.downloads),
                    format_compact_count(s.likes),
                    if s.last_modified.is_empty() {
                        "-"
                    } else {
                        s.last_modified.as_str()
                    }
                ));
                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    if let Some(ref p) = s.params_label {
                        ui.weak("PARAMS");
                        draw_spec_badge(ui, p, theme::ACCENT_BLUE);
                    }
                    ui.weak("ARCH");
                    draw_spec_badge(ui, &s.arch_label, theme::TEXT_PRIMARY);
                    if !s.pipeline_tag.is_empty() {
                        ui.weak("DOMAIN");
                        draw_spec_badge(ui, &s.pipeline_tag, theme::ACCENT_CYAN);
                    }
                    ui.weak("FORMAT");
                    draw_spec_badge(ui, "GGUF", theme::ACCENT_PURPLE);
                });
                if !s.capabilities.is_empty() {
                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        ui.weak("CAPABILITIES");
                        for cap in &s.capabilities {
                            draw_spec_badge(ui, cap, capability_color(cap));
                        }
                    });
                }
                ui.add_space(8.0);
            }

            // 2. Download Options Card
            theme::glass_card().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.strong("Download Options");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.weak(format!(
                            "Host: {}  |  {}x parallel",
                            format_host_spec_summary(host, app.cpu_topology.physical_cores as usize),
                            parallel_conns
                        ));
                    });
                });
                ui.add_space(6.0);

                if app.hf_ui.fetching_files {
                    ui.weak("Fetching GGUF quantizations from Hugging Face...");
                } else if let Some(Err(e)) = &app.hf_ui.repo_files {
                    ui.colored_label(theme::ACCENT_RED, e);
                } else if let Some(Ok(items)) = &app.hf_ui.repo_files {
                    let is_moe = summary_opt.as_ref().is_some_and(|m| m.is_moe());
                    let active_b = summary_opt.as_ref().and_then(|m| m.active_params_billions);
                    let recommended_idx =
                        hf::pick_recommended_quant_with_moe(items, is_moe, active_b, host);
                    let first_mmproj = items.iter().find(|it| it.is_mmproj).cloned();
                    if app.hf_ui.selected_quant_idx >= items.len() {
                        app.hf_ui.selected_quant_idx = recommended_idx.unwrap_or(0);
                    }

                    let sel = &items[app.hf_ui.selected_quant_idx];
                    let sel_tier =
                        hf::classify_hybrid_offload(sel.total_bytes, is_moe, active_b, host);

                    let rec_tag = if recommended_idx == Some(app.hf_ui.selected_quant_idx) {
                        " [Recommended]"
                    } else {
                        ""
                    };
                    let selected_text = format!(
                        "[{}] {}  ({}){rec_tag}",
                        sel.quant_label,
                        sel.display_name,
                        format_bytes(sel.total_bytes)
                    );
                    let combo_w = (ui.available_width() - 8.0).max(240.0);
                    egui::ComboBox::from_id_salt("hf_quant_select_combo")
                        .width(combo_w)
                        .selected_text(selected_text)
                        .show_ui(ui, |ui| {
                            for (idx, it) in items.iter().enumerate() {
                                let tier_i = hf::classify_hybrid_offload(
                                    it.total_bytes,
                                    is_moe,
                                    active_b,
                                    host,
                                );
                                let fit_txt = if it.is_mmproj {
                                    "Vision Adapter"
                                } else {
                                    tier_i.label(false)
                                };
                                let rec = if recommended_idx == Some(idx) {
                                    "  [Recommended]"
                                } else {
                                    ""
                                };
                                let lbl = format!(
                                    "[{}] {}  —  {}  ({fit_txt}){rec}",
                                    it.quant_label,
                                    it.display_name,
                                    format_bytes(it.total_bytes)
                                );
                                ui.selectable_value(
                                    &mut app.hf_ui.selected_quant_idx,
                                    idx,
                                    lbl,
                                );
                            }
                        });

                    ui.add_space(6.0);

                    // Host Fit / Hybrid Offload Verdict Banner for selected quant
                    ui.horizontal_wrapped(|ui| {
                        if !sel.is_mmproj && sel_tier != HybridOffloadTier::Unknown {
                            draw_hybrid_tier_pill(ui, sel_tier, false);
                        }
                        if recommended_idx == Some(app.hf_ui.selected_quant_idx) {
                            draw_spec_badge(ui, "Recommended for Your PC", theme::ACCENT_GREEN);
                        }
                        if sel.files.len() > 1 {
                            ui.weak(format!("Split across {} shard files", sel.files.len()));
                        }
                    });

                    if let Some(ref mm) = first_mmproj {
                        ui.add_space(4.0);
                        ui.checkbox(
                            &mut app.hf_ui.include_mmproj,
                            format!(
                                "Also download paired vision adapter ({} — {})",
                                mm.display_name,
                                format_bytes(mm.total_bytes)
                            ),
                        );
                    }

                    ui.add_space(4.0);
                    egui::CollapsingHeader::new(format!("All GGUF Files ({})", items.len()))
                        .default_open(false)
                        .show(ui, |ui| {
                            for (idx, it) in items.iter().enumerate() {
                                let tier_i = hf::classify_hybrid_offload(
                                    it.total_bytes,
                                    is_moe,
                                    active_b,
                                    host,
                                );
                                ui.horizontal(|ui| {
                                    let col = if it.is_mmproj {
                                        theme::ACCENT_PURPLE
                                    } else {
                                        theme::ACCENT_CYAN
                                    };
                                    ui.colored_label(col, format!("[{}]", it.quant_label));
                                    ui.add(egui::Label::new(&it.display_name).truncate());
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if ui.small_button("Select").clicked() {
                                                app.hf_ui.selected_quant_idx = idx;
                                            }
                                            ui.weak(format_bytes(it.total_bytes));
                                            if !it.is_mmproj && tier_i != HybridOffloadTier::Unknown
                                            {
                                                draw_hybrid_tier_pill(ui, tier_i, false);
                                            }
                                        },
                                    );
                                });
                            }
                        });
                }
            });

            ui.add_space(10.0);

            // 3. README Preview Card
            theme::glass_card().show(ui, |ui| {
                ui.strong("README");
                ui.separator();
                if app.hf_ui.fetching_readme {
                    ui.weak("Loading README.md from Hugging Face...");
                } else if let Some(Ok(readme)) = &app.hf_ui.repo_readme {
                    render_readme_markdown(ui, readme);
                } else if let Some(Err(e)) = &app.hf_ui.repo_readme {
                    ui.weak(e);
                } else {
                    ui.weak("No README loaded.");
                }
            });
        },
        // Sticky Bottom Action Footer
        |ui| {
            if let Some((sel, first_mm, resumable, already_active)) = footer_dl_state {
                let btn_label = if already_active {
                    "Downloading...".to_string()
                } else if resumable {
                    format!("Resume {} ({})", sel.quant_label, format_bytes(sel.total_bytes))
                } else {
                    format!("Download {} ({})", sel.quant_label, format_bytes(sel.total_bytes))
                };
                let primary_btn = egui::Button::new(
                    egui::RichText::new(btn_label)
                        .strong()
                        .color(egui::Color32::WHITE),
                )
                .fill(theme::ACCENT_BLUE)
                .min_size(egui::vec2(210.0, 30.0));
                if ui.add_enabled(!already_active, primary_btn).clicked() {
                    trigger_footer_download = Some((sel, first_mm));
                }
            } else {
                ui.weak("Select a quantization above to download.");
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.weak(format!("Dest: {}", repo_dest_dir.display()));
            });
        },
    );

    if copy_clicked {
        ctx.copy_text(repo_title.clone());
        app.set_toast(format!("Copied '{repo_title}'"));
    }
    if refresh_clicked {
        app.open_hf_repo_files(repo_title.clone(), summary_opt);
    }

    app.hf_ui.files_modal_open = open;

    if let Some((sel, first_mm)) = trigger_footer_download {
        let pair_mm = if !sel.is_mmproj && app.hf_ui.include_mmproj {
            first_mm
        } else {
            None
        };
        start_download = Some((sel, pair_mm));
    }

    if let Some((item, mmproj_opt)) = start_download {
        app.start_hf_download_job(repo_title, item, mmproj_opt);
        app.hf_ui.files_modal_open = false;
    }
}

fn draw_spec_badge(ui: &mut egui::Ui, label: &str, color: egui::Color32) {
    let fill = egui::Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 30);
    let stroke = egui::Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 95);
    egui::Frame::new()
        .fill(fill)
        .stroke(egui::Stroke::new(1.0_f32, stroke))
        .corner_radius(egui::CornerRadius::same(4))
        .inner_margin(egui::Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.add(
                egui::Label::new(egui::RichText::new(label).size(10.5).color(color))
                    .wrap_mode(egui::TextWrapMode::Extend),
            );
        });
}

fn draw_hybrid_tier_pill(ui: &mut egui::Ui, tier: HybridOffloadTier, is_estimate: bool) {
    if tier == HybridOffloadTier::Unknown {
        return;
    }
    let color = match tier {
        HybridOffloadTier::FullGpu => theme::ACCENT_GREEN,
        HybridOffloadTier::MoeHybridFast | HybridOffloadTier::MoeSsdStream => theme::ACCENT_CYAN,
        HybridOffloadTier::DenseHybridMild => theme::ACCENT_BLUE,
        HybridOffloadTier::HybridSlow => theme::ACCENT_AMBER,
        HybridOffloadTier::CpuOnly => theme::ACCENT_AMBER,
        HybridOffloadTier::TooLarge => theme::ACCENT_RED,
        HybridOffloadTier::Unknown => theme::TEXT_SECONDARY,
    };
    let label = tier.label(is_estimate);
    let fill = egui::Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 30);
    let stroke = egui::Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 95);
    egui::Frame::new()
        .fill(fill)
        .stroke(egui::Stroke::new(1.0_f32, stroke))
        .corner_radius(egui::CornerRadius::same(4))
        .inner_margin(egui::Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.add(
                egui::Label::new(egui::RichText::new(label).size(10.5).color(color))
                    .wrap_mode(egui::TextWrapMode::Extend),
            )
            .on_hover_text(tier.tooltip());
        });
}

fn capability_color(cap: &str) -> egui::Color32 {
    match cap {
        "Vision" => theme::ACCENT_AMBER,
        "Tool Use" => theme::ACCENT_CYAN,
        "Reasoning" => theme::ACCENT_GREEN,
        "Coding" => theme::ACCENT_BLUE,
        "MoE" => egui::Color32::from_rgb(180, 140, 255),
        _ => theme::TEXT_SECONDARY,
    }
}

fn format_host_spec_summary(host: HostSpec, physical_cores: usize) -> String {
    let vram_gb = host.vram_mib as f64 / 1024.0;
    let ram_gb = host.ram_mib as f64 / 1024.0;
    let core_part = if physical_cores > 0 {
        format!(" | {physical_cores}C")
    } else {
        String::new()
    };
    if host.vram_mib > 0 && host.ram_mib > 0 {
        format!("{vram_gb:.1} GB VRAM | {ram_gb:.0} GB RAM{core_part}")
    } else if host.vram_mib > 0 {
        format!("{vram_gb:.1} GB VRAM{core_part}")
    } else if host.ram_mib > 0 {
        format!("CPU Only | {ram_gb:.0} GB RAM{core_part}")
    } else {
        "Detecting hardware...".to_string()
    }
}

fn render_readme_markdown(ui: &mut egui::Ui, md: &str) {
    let mut in_code = false;
    let mut code_buf = String::new();
    let mut table_rows: Vec<Vec<String>> = Vec::new();
    let mut table_idx = 0usize;
    let mut rendered_lines = 0usize;

    let flush_table = |ui: &mut egui::Ui, rows: &mut Vec<Vec<String>>, tidx: &mut usize| {
        if rows.is_empty() {
            return;
        }
        render_markdown_table(ui, rows, *tidx);
        *tidx += 1;
        rows.clear();
    };

    for raw_line in md.lines() {
        if rendered_lines > 160 {
            flush_table(ui, &mut table_rows, &mut table_idx);
            ui.weak("... (open on Hugging Face for full README)");
            break;
        }
        let trimmed = raw_line.trim();
        if trimmed.starts_with("```") {
            flush_table(ui, &mut table_rows, &mut table_idx);
            if in_code {
                render_code_block(ui, &code_buf);
                code_buf.clear();
                in_code = false;
            } else {
                in_code = true;
            }
            continue;
        }
        if in_code {
            if !code_buf.is_empty() {
                code_buf.push('\n');
            }
            code_buf.push_str(raw_line);
            continue;
        }

        // Detect Markdown table rows (`| col1 | col2 |`)
        if is_markdown_table_line(trimmed) {
            if !is_markdown_table_separator(trimmed) {
                let cells = parse_markdown_table_cells(trimmed);
                if !cells.is_empty() {
                    table_rows.push(cells);
                    rendered_lines += 1;
                }
            }
            continue;
        } else if !table_rows.is_empty() {
            flush_table(ui, &mut table_rows, &mut table_idx);
        }

        if trimmed.is_empty() {
            ui.add_space(4.0);
            continue;
        }
        if trimmed == "---" || trimmed == "***" || trimmed == "___" {
            ui.separator();
            continue;
        }

        rendered_lines += 1;
        if let Some(h1) = trimmed.strip_prefix("# ") {
            ui.add_space(5.0);
            ui.strong(
                egui::RichText::new(strip_inline_markers(h1))
                    .size(15.5)
                    .color(theme::TEXT_PRIMARY),
            );
        } else if let Some(h2) = trimmed.strip_prefix("## ") {
            ui.add_space(5.0);
            ui.strong(
                egui::RichText::new(strip_inline_markers(h2))
                    .size(13.5)
                    .color(theme::ACCENT_CYAN),
            );
        } else if let Some(h3) = trimmed.strip_prefix("### ") {
            ui.add_space(3.0);
            ui.strong(
                egui::RichText::new(strip_inline_markers(h3))
                    .size(12.5)
                    .color(theme::TEXT_PRIMARY),
            );
        } else if let Some(quote) = trimmed.strip_prefix('>') {
            let clean_q = quote.trim_start();
            if !clean_q.is_empty() {
                egui::Frame::new()
                    .fill(egui::Color32::from_rgba_unmultiplied(0, 122, 204, 18))
                    .stroke(egui::Stroke::new(
                        1.0_f32,
                        egui::Color32::from_rgba_unmultiplied(0, 122, 204, 70),
                    ))
                    .corner_radius(egui::CornerRadius::same(4))
                    .inner_margin(egui::Margin::symmetric(8, 4))
                    .show(ui, |ui| {
                        ui.label(build_inline_layout_job(clean_q, 11.8));
                    });
                ui.add_space(2.0);
            }
        } else if let Some(bullet) = trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))
        {
            ui.horizontal_top(|ui| {
                ui.add_space(6.0);
                ui.colored_label(theme::ACCENT_CYAN, "-");
                ui.label(build_inline_layout_job(bullet, 12.0));
            });
        } else {
            ui.label(build_inline_layout_job(trimmed, 12.0));
        }
    }

    flush_table(ui, &mut table_rows, &mut table_idx);
    if in_code && !code_buf.is_empty() {
        render_code_block(ui, &code_buf);
    }
}

fn is_markdown_table_line(trimmed: &str) -> bool {
    trimmed.starts_with('|') && trimmed.ends_with('|') && trimmed.matches('|').count() >= 2
}

fn is_markdown_table_separator(trimmed: &str) -> bool {
    let inner = trimmed.trim_matches('|');
    if inner.is_empty() {
        return false;
    }
    inner.split('|').all(|cell| {
        let c = cell.trim();
        !c.is_empty() && c.chars().all(|ch| matches!(ch, '-' | ':' | ' ')) && c.contains('-')
    })
}

fn parse_markdown_table_cells(trimmed: &str) -> Vec<String> {
    trimmed
        .trim_matches('|')
        .split('|')
        .map(|s| s.trim().to_string())
        .collect()
}

fn render_markdown_table(ui: &mut egui::Ui, rows: &[Vec<String>], table_idx: usize) {
    let col_count = rows.iter().map(|r| r.len()).max().unwrap_or(0);
    if col_count == 0 {
        return;
    }
    ui.add_space(4.0);
    egui::Frame::new()
        .fill(theme::VS_INPUT)
        .stroke(egui::Stroke::new(1.0_f32, theme::VS_BORDER))
        .corner_radius(egui::CornerRadius::same(4))
        .inner_margin(egui::Margin::symmetric(8, 6))
        .show(ui, |ui| {
            egui::ScrollArea::horizontal()
                .id_salt(("hf_readme_table", table_idx))
                .show(ui, |ui| {
                    egui::Grid::new(("hf_readme_table_grid", table_idx))
                        .num_columns(col_count)
                        .striped(true)
                        .spacing([14.0, 5.0])
                        .show(ui, |ui| {
                            for (row_idx, row) in rows.iter().enumerate() {
                                for c in 0..col_count {
                                    let cell = row.get(c).map(|s| s.as_str()).unwrap_or("");
                                    if row_idx == 0 {
                                        ui.strong(
                                            egui::RichText::new(strip_inline_markers(cell))
                                                .size(11.5)
                                                .color(theme::TEXT_PRIMARY),
                                        );
                                    } else {
                                        ui.label(build_inline_layout_job(cell, 11.5));
                                    }
                                }
                                ui.end_row();
                            }
                        });
                });
        });
    ui.add_space(5.0);
}

fn render_code_block(ui: &mut egui::Ui, code: &str) {
    ui.add_space(3.0);
    egui::Frame::new()
        .fill(theme::VS_INPUT)
        .stroke(egui::Stroke::new(1.0_f32, theme::VS_BORDER))
        .corner_radius(egui::CornerRadius::same(4))
        .inner_margin(egui::Margin::symmetric(10, 7))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                egui::RichText::new(code.trim_end())
                    .font(egui::FontId::monospace(11.5))
                    .color(theme::TEXT_PRIMARY),
            );
        });
    ui.add_space(3.0);
}

/// Convert markdown links `[label](url)` -> `label` and strip image markdown `![alt](url)`.
fn strip_md_links(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let is_img = chars[i] == '!' && i + 1 < chars.len() && chars[i + 1] == '[';
        if is_img || chars[i] == '[' {
            let start_bracket = if is_img { i + 1 } else { i };
            // Find matching ']' followed immediately by '(' ... ')'
            let mut depth = 0usize;
            let mut end_bracket = None;
            for j in start_bracket..chars.len() {
                if chars[j] == '[' {
                    depth += 1;
                } else if chars[j] == ']' {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        end_bracket = Some(j);
                        break;
                    }
                }
            }
            if let Some(eb) = end_bracket {
                if eb + 1 < chars.len() && chars[eb + 1] == '(' {
                    if let Some(ep) = chars[eb + 2..].iter().position(|&c| c == ')') {
                        let label: String = chars[start_bracket + 1..eb].iter().collect();
                        if !is_img {
                            // Recursively clean nested badge links like [![alt](img)](url)
                            out.push_str(&strip_md_links(&label));
                        }
                        i = eb + 2 + ep + 1;
                        continue;
                    }
                }
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn strip_inline_markers(s: &str) -> String {
    strip_md_links(s).replace("**", "").replace('`', "")
}

/// Build an `egui::text::LayoutJob` rendering `**bold**` and `` `code` `` cleanly with no raw syntax.
fn build_inline_layout_job(raw: &str, font_size: f32) -> egui::text::LayoutJob {
    let text = strip_md_links(raw);
    let mut job = egui::text::LayoutJob::default();
    let normal_fmt = egui::TextFormat {
        font_id: egui::FontId::proportional(font_size),
        color: theme::TEXT_SECONDARY,
        ..Default::default()
    };
    let bold_fmt = egui::TextFormat {
        font_id: egui::FontId::proportional(font_size),
        color: theme::TEXT_PRIMARY,
        ..Default::default()
    };
    let code_fmt = egui::TextFormat {
        font_id: egui::FontId::monospace((font_size - 0.5).max(10.0)),
        color: theme::ACCENT_CYAN,
        background: egui::Color32::from_rgb(38, 40, 46),
        ..Default::default()
    };

    let bytes = text.as_bytes();
    let mut i = 0;
    let mut in_bold = false;
    let mut in_code = false;
    let mut buf = String::new();

    let flush = |job: &mut egui::text::LayoutJob, buf: &mut String, bold: bool, code: bool| {
        if buf.is_empty() {
            return;
        }
        let fmt = if code {
            code_fmt.clone()
        } else if bold {
            bold_fmt.clone()
        } else {
            normal_fmt.clone()
        };
        job.append(buf, 0.0, fmt);
        buf.clear();
    };

    while i < bytes.len() {
        if !in_code && i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'*' {
            flush(&mut job, &mut buf, in_bold, in_code);
            in_bold = !in_bold;
            i += 2;
            continue;
        }
        if bytes[i] == b'`' {
            flush(&mut job, &mut buf, in_bold, in_code);
            in_code = !in_code;
            i += 1;
            continue;
        }
        if let Some(ch) = text[i..].chars().next() {
            buf.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    flush(&mut job, &mut buf, in_bold, in_code);
    job
}

fn open_external_url(url: &str) {
    #[cfg(windows)]
    {
        let _ = std::process::Command::new("cmd")
            .args(["/C", "start", "", url])
            .spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("open").arg(url).spawn();
    }
    #[cfg(target_os = "linux")]
    {
        let _ = std::process::Command::new("xdg-open").arg(url).spawn();
    }
}

fn draw_downloads_panel(app: &mut LlamaLauncherApp, ui: &mut egui::Ui) {
    let mut pause_id: Option<String> = None;
    let mut resume_id: Option<String> = None;
    let mut cancel_delete_id: Option<String> = None;
    let mut clear_completed = false;

    theme::glass_card().show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.strong(format!("Downloads ({})", app.hf_ui.jobs.len()));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let any_done = app
                    .hf_ui
                    .jobs
                    .iter()
                    .any(|j| matches!(j.record.status, DownloadJobStatus::Completed));
                if any_done && ui.button("Clear Completed").clicked() {
                    clear_completed = true;
                }
            });
        });
        ui.separator();

        egui::ScrollArea::vertical()
            .id_salt("hf_downloads_scroll")
            .max_height(185.0)
            .auto_shrink([false, true])
            .show(ui, |ui| {
                for job in &app.hf_ui.jobs {
                    let rec = &job.record;
                    let pct = if rec.total_bytes > 0 {
                        (rec.downloaded_bytes as f64 / rec.total_bytes as f64).clamp(0.0, 1.0)
                            as f32
                    } else {
                        0.0
                    };

                    ui.horizontal(|ui| {
                        let (status_txt, status_col) = match &rec.status {
                            DownloadJobStatus::Downloading => {
                                (format!("{}x", rec.connections), theme::ACCENT_BLUE)
                            }
                            DownloadJobStatus::Queued => {
                                ("Queued".to_string(), theme::TEXT_SECONDARY)
                            }
                            DownloadJobStatus::Paused => ("Paused".to_string(), theme::ACCENT_AMBER),
                            DownloadJobStatus::Completed => {
                                ("Done".to_string(), theme::ACCENT_GREEN)
                            }
                            DownloadJobStatus::Failed(_) => {
                                ("Failed".to_string(), theme::ACCENT_RED)
                            }
                        };

                        ui.colored_label(status_col, format!("[{status_txt}]"));
                        let title = if !job.current_file_label.is_empty()
                            && matches!(rec.status, DownloadJobStatus::Downloading)
                        {
                            format!("{} — {}", rec.repo_id, job.current_file_label)
                        } else {
                            format!("{} — {}", rec.repo_id, rec.display_name)
                        };
                        ui.add(egui::Label::new(title).truncate());

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            match &rec.status {
                                DownloadJobStatus::Downloading | DownloadJobStatus::Queued => {
                                    if ui.small_button("Cancel").clicked() {
                                        cancel_delete_id = Some(rec.id.clone());
                                    }
                                    if ui.small_button("Pause").clicked() {
                                        pause_id = Some(rec.id.clone());
                                    }
                                }
                                DownloadJobStatus::Paused | DownloadJobStatus::Failed(_) => {
                                    if ui.small_button("Delete").clicked() {
                                        cancel_delete_id = Some(rec.id.clone());
                                    }
                                    if ui.small_button("Resume").clicked() {
                                        resume_id = Some(rec.id.clone());
                                    }
                                }
                                DownloadJobStatus::Completed => {
                                    if ui.small_button("Remove").clicked() {
                                        cancel_delete_id = Some(rec.id.clone());
                                    }
                                }
                            }

                            if matches!(rec.status, DownloadJobStatus::Downloading) {
                                let mb_s = job.speed_bps / (1024.0 * 1024.0);
                                let eta = if job.speed_bps > 1024.0
                                    && rec.total_bytes > rec.downloaded_bytes
                                {
                                    let secs = ((rec.total_bytes - rec.downloaded_bytes) as f64
                                        / job.speed_bps)
                                        as u64;
                                    format!(" | ETA {}", format_eta(secs))
                                } else {
                                    String::new()
                                };
                                ui.weak(format!("{mb_s:.1} MB/s{eta}"));
                            }

                            ui.weak(format!(
                                "{} / {} ({:.0}%)",
                                format_bytes(rec.downloaded_bytes),
                                format_bytes(rec.total_bytes),
                                pct * 100.0
                            ));
                        });
                    });

                    paint_segmented_progress_bar(ui, &job.chunk_ratios, pct, &rec.status);

                    if let DownloadJobStatus::Failed(err) = &rec.status {
                        ui.colored_label(theme::ACCENT_RED, err);
                    }
                    ui.add_space(5.0);
                }
            });
    });

    if let Some(id) = pause_id {
        app.pause_hf_download_job(&id);
    }
    if let Some(id) = resume_id {
        app.resume_hf_download_job(&id);
    }
    if let Some(id) = cancel_delete_id {
        app.cancel_and_remove_hf_download_job(&id);
    }
    if clear_completed {
        app.clear_completed_hf_downloads();
    }
}

fn paint_segmented_progress_bar(
    ui: &mut egui::Ui,
    chunk_ratios: &[f32],
    overall_pct: f32,
    status: &DownloadJobStatus,
) {
    let desired = egui::vec2(ui.available_width(), 8.0);
    let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
    let painter = ui.painter();

    painter.rect_filled(rect, 3.0, theme::VS_INPUT);
    let fill_col = match status {
        DownloadJobStatus::Completed => theme::ACCENT_GREEN,
        DownloadJobStatus::Paused => theme::ACCENT_AMBER,
        DownloadJobStatus::Failed(_) => theme::ACCENT_RED,
        _ => theme::ACCENT_BLUE,
    };

    if chunk_ratios.len() > 1 && !matches!(status, DownloadJobStatus::Completed) {
        let n = chunk_ratios.len() as f32;
        let gap = 2.0;
        let seg_w = ((rect.width() - gap * (n - 1.0)) / n).max(2.0);
        for (i, &ratio) in chunk_ratios.iter().enumerate() {
            let x0 = rect.left() + i as f32 * (seg_w + gap);
            let seg_bg = egui::Rect::from_min_size(
                egui::pos2(x0, rect.top()),
                egui::vec2(seg_w, rect.height()),
            );
            painter.rect_filled(seg_bg, 2.0, egui::Color32::from_rgb(38, 39, 44));
            let fw = (seg_w * ratio.clamp(0.0, 1.0)).max(0.0);
            if fw > 0.5 {
                let seg_fg = egui::Rect::from_min_size(
                    egui::pos2(x0, rect.top()),
                    egui::vec2(fw, rect.height()),
                );
                painter.rect_filled(seg_fg, 2.0, fill_col);
            }
        }
    } else {
        let fw = rect.width() * overall_pct.clamp(0.0, 1.0);
        if fw > 0.5 {
            let fg = egui::Rect::from_min_size(rect.min, egui::vec2(fw, rect.height()));
            painter.rect_filled(fg, 3.0, fill_col);
        }
    }
}

pub fn format_bytes(bytes: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    if bytes as f64 >= GIB {
        format!("{:.2} GB", bytes as f64 / GIB)
    } else if bytes as f64 >= MIB {
        format!("{:.1} MB", bytes as f64 / MIB)
    } else if bytes >= 1024 {
        format!("{:.0} KB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

fn format_compact_count(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}K", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

fn format_eta(secs: u64) -> String {
    if secs >= 3600 {
        format!("{}h {}m", secs / 3600, (secs % 3600) / 60)
    } else if secs >= 60 {
        format!("{}m {:02}s", secs / 60, secs % 60)
    } else {
        format!("{secs}s")
    }
}
