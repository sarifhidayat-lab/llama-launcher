use super::{benchmark_view, console, dock, editor, sidebar, theme, AppTab, LlamaLauncherApp};
use crate::ui::dock::{DockSide, PanelMode, ToolWindowId};
use eframe::egui;

impl LlamaLauncherApp {
    /// Render the content of a specific Visual Studio 2026 Tool Window.
    fn draw_tool_window_body(&mut self, id: ToolWindowId, ui: &mut egui::Ui) {
        match id {
            ToolWindowId::ModelsExplorer => sidebar::draw_sidebar(self, ui),
            ToolWindowId::OutputConsole => console::draw_console(self, ui),
            ToolWindowId::ResourceMonitor => self.draw_resource_monitor(ui),
        }
    }


    pub(super) fn draw_models_dock_workspace(&mut self, ctx: &egui::Context) {
        // --- Visual Studio 2026 Edge Auto-Hide Rails (Unpinned Tool Windows) ---
        let mut rail_clicked_this_frame = false;
        let left_rail = self.dock.ids_on_side(DockSide::Left, PanelMode::AutoHide);
        if !left_rail.is_empty() {
            egui::SidePanel::left("vs_left_rail")
                .resizable(false)
                .exact_width(38.0)
                .frame(dock::rail_frame())
                .show(ctx, |ui| {
                    ui.vertical_centered(|ui| {
                        for id in left_rail {
                            let active = self.dock.active_flyout == Some(id);
                            if dock::draw_rail_icon_button(ui, id, active).clicked() {
                                self.dock.active_flyout = if active { None } else { Some(id) };
                                rail_clicked_this_frame = true;
                            }
                            ui.add_space(4.0);
                        }
                    });
                });
        }

        let right_rail = self.dock.ids_on_side(DockSide::Right, PanelMode::AutoHide);
        if !right_rail.is_empty() {
            egui::SidePanel::right("vs_right_rail")
                .resizable(false)
                .exact_width(38.0)
                .frame(dock::rail_frame())
                .show(ctx, |ui| {
                    ui.vertical_centered(|ui| {
                        for id in right_rail {
                            let active = self.dock.active_flyout == Some(id);
                            if dock::draw_rail_icon_button(ui, id, active).clicked() {
                                self.dock.active_flyout = if active { None } else { Some(id) };
                                rail_clicked_this_frame = true;
                            }
                            ui.add_space(4.0);
                        }
                    });
                });
        }

        let bottom_rail = self.dock.ids_on_side(DockSide::Bottom, PanelMode::AutoHide);
        if !bottom_rail.is_empty() {
            egui::TopBottomPanel::bottom("vs_bottom_rail")
                .resizable(false)
                .frame(dock::rail_frame())
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        for id in bottom_rail {
                            let active = self.dock.active_flyout == Some(id);
                            if dock::draw_rail_icon_button(ui, id, active).clicked() {
                                self.dock.active_flyout = if active { None } else { Some(id) };
                                rail_clicked_this_frame = true;
                            }
                        }
                    });
                });
        }

        // --- Visual Studio 2026 Pinned Docked Tool Windows (Grouped Tabbed Docks per Side) ---
        let mut pending_actions: Vec<(ToolWindowId, dock::ToolHeaderAction)> = Vec::new();

        let left_pinned = self.dock.ids_on_side(DockSide::Left, PanelMode::Pinned);
        if let Some(active_id) = self.dock.active_for_side(DockSide::Left) {
            let default_w = self.dock.get(active_id).map(|w| w.size).unwrap_or(275.0);
            let resp = egui::SidePanel::left("vs_dock_left_group")
                .resizable(true)
                .default_width(default_w)
                .min_width(210.0)
                .frame(theme::dock_container_frame())
                .show(ctx, |ui| {
                    let act = dock::draw_tool_window_header(
                        ui,
                        active_id.title(),
                        PanelMode::Pinned,
                        DockSide::Left,
                    );
                    if act != dock::ToolHeaderAction::None {
                        pending_actions.push((active_id, act));
                    }
                    if left_pinned.len() > 1 {
                        egui::Frame::new()
                            .fill(theme::VS_CHROME)
                            .inner_margin(egui::Margin::symmetric(6, 2))
                            .show(ui, |ui| {
                                ui.horizontal_wrapped(|ui| {
                                    for &tid in &left_pinned {
                                        if ui
                                            .selectable_label(
                                                tid == active_id,
                                                tid.short_rail_label(),
                                            )
                                            .clicked()
                                        {
                                            self.dock.set_active_for_side(DockSide::Left, tid);
                                        }
                                    }
                                });
                            });
                    }
                    egui::Frame::new()
                        .inner_margin(egui::Margin::same(8))
                        .show(ui, |ui| {
                            self.draw_tool_window_body(active_id, ui);
                        });
                });
            let ptr_down = ctx.input(|i| i.pointer.primary_down());
            self.dock
                .update_side_size(DockSide::Left, resp.response.rect.width(), ptr_down);
        }

        let right_pinned = self.dock.ids_on_side(DockSide::Right, PanelMode::Pinned);
        if let Some(active_id) = self.dock.active_for_side(DockSide::Right) {
            let default_w = self.dock.get(active_id).map(|w| w.size).unwrap_or(290.0);
            let resp = egui::SidePanel::right("vs_dock_right_group")
                .resizable(true)
                .default_width(default_w)
                .min_width(220.0)
                .frame(theme::dock_container_frame())
                .show(ctx, |ui| {
                    let act = dock::draw_tool_window_header(
                        ui,
                        active_id.title(),
                        PanelMode::Pinned,
                        DockSide::Right,
                    );
                    if act != dock::ToolHeaderAction::None {
                        pending_actions.push((active_id, act));
                    }
                    if right_pinned.len() > 1 {
                        egui::Frame::new()
                            .fill(theme::VS_CHROME)
                            .inner_margin(egui::Margin::symmetric(6, 2))
                            .show(ui, |ui| {
                                ui.horizontal_wrapped(|ui| {
                                    for &tid in &right_pinned {
                                        if ui
                                            .selectable_label(
                                                tid == active_id,
                                                tid.short_rail_label(),
                                            )
                                            .clicked()
                                        {
                                            self.dock.set_active_for_side(DockSide::Right, tid);
                                        }
                                    }
                                });
                            });
                    }
                    egui::Frame::new()
                        .inner_margin(egui::Margin::same(8))
                        .show(ui, |ui| {
                            self.draw_tool_window_body(active_id, ui);
                        });
                });
            let ptr_down = ctx.input(|i| i.pointer.primary_down());
            self.dock
                .update_side_size(DockSide::Right, resp.response.rect.width(), ptr_down);
        }

        let bottom_pinned = self.dock.ids_on_side(DockSide::Bottom, PanelMode::Pinned);
        if let Some(active_id) = self.dock.active_for_side(DockSide::Bottom) {
            let default_h = self.dock.get(active_id).map(|w| w.size).unwrap_or(195.0);
            let resp = egui::TopBottomPanel::bottom("vs_dock_bottom_group")
                .resizable(true)
                .default_height(default_h)
                .min_height(130.0)
                .frame(theme::dock_container_frame())
                .show(ctx, |ui| {
                    let act = dock::draw_tool_window_header(
                        ui,
                        active_id.title(),
                        PanelMode::Pinned,
                        DockSide::Bottom,
                    );
                    if act != dock::ToolHeaderAction::None {
                        pending_actions.push((active_id, act));
                    }
                    if bottom_pinned.len() > 1 {
                        egui::Frame::new()
                            .fill(theme::VS_CHROME)
                            .inner_margin(egui::Margin::symmetric(6, 2))
                            .show(ui, |ui| {
                                ui.horizontal_wrapped(|ui| {
                                    for &tid in &bottom_pinned {
                                        if ui
                                            .selectable_label(tid == active_id, tid.title())
                                            .clicked()
                                        {
                                            self.dock.set_active_for_side(DockSide::Bottom, tid);
                                        }
                                    }
                                });
                            });
                    }
                    egui::Frame::new()
                        .inner_margin(egui::Margin::same(8))
                        .show(ui, |ui| {
                            self.draw_tool_window_body(active_id, ui);
                        });
                });
            let ptr_down = ctx.input(|i| i.pointer.primary_down());
            self.dock
                .update_side_size(DockSide::Bottom, resp.response.rect.height(), ptr_down);
        }

        // --- Visual Studio 2026 Central Document Tab Well (Flush Edge-to-Edge) ---
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(theme::BG_CANVAS).inner_margin(egui::Margin::ZERO))
            .show(ctx, |ui| {
                // Flush Document Tab Strip
                egui::Frame::new()
                    .fill(theme::VS_CHROME)
                    .stroke(egui::Stroke::new(1.0_f32, theme::VS_BORDER))
                    .inner_margin(egui::Margin {
                        left: 6,
                        right: 6,
                        top: 4,
                        bottom: 0,
                    })
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 2.0;
                            theme::pill_tab(
                                ui,
                                &mut self.active_tab,
                                AppTab::Editor,
                                "Profile Editor",
                            );
                            let bench_lbl = if self.bench.running {
                                format!(
                                    "Benchmark {}/{}",
                                    self.bench.current_idx, self.bench.total
                                )
                            } else {
                                "Benchmark".to_string()
                            };
                            theme::pill_tab(
                                ui,
                                &mut self.active_tab,
                                AppTab::Benchmark,
                                bench_lbl,
                            );
                        });
                    });

                egui::Frame::new()
                    .inner_margin(egui::Margin::same(10))
                    .show(ui, |ui| match self.active_tab {
                        AppTab::Editor => editor::draw_editor(self, ui),
                        AppTab::Benchmark => benchmark_view::draw_benchmark_view(self, ui),
                    });
            });

        // --- Visual Studio 2026 Auto-Hide Flyout Overlay (dismisses on Esc or outside click) ---
        if let Some(fly_id) = self.dock.active_flyout {
            if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
                self.dock.active_flyout = None;
            } else if let Some(st) = self.dock.get(fly_id).cloned() {
                let screen = ctx.screen_rect();
                let (align, offset, max_size) = match st.side {
                    DockSide::Left => (
                        egui::Align2::LEFT_TOP,
                        egui::vec2(42.0, 68.0),
                        egui::vec2(310.0, (screen.height() - 120.0).max(240.0)),
                    ),
                    DockSide::Right => (
                        egui::Align2::RIGHT_TOP,
                        egui::vec2(-42.0, 68.0),
                        egui::vec2(330.0, (screen.height() - 120.0).max(240.0)),
                    ),
                    DockSide::Bottom => (
                        egui::Align2::CENTER_BOTTOM,
                        egui::vec2(0.0, -56.0),
                        egui::vec2((screen.width() - 140.0).max(400.0), 240.0),
                    ),
                };
                let area_resp = egui::Area::new(egui::Id::new(("vs_flyout", fly_id)))
                    .order(egui::Order::Foreground)
                    .anchor(align, offset)
                    .show(ctx, |ui| {
                        dock::flyout_frame().show(ui, |ui| {
                            ui.set_min_size(max_size);
                            ui.set_max_size(max_size);
                            let act = dock::draw_tool_window_header(
                                ui,
                                fly_id.title(),
                                PanelMode::AutoHide,
                                st.side,
                            );
                            if act != dock::ToolHeaderAction::None {
                                pending_actions.push((fly_id, act));
                            }
                            ui.add_space(4.0);
                            self.draw_tool_window_body(fly_id, ui);
                        });
                    });
                // Collapse flyout if user clicks outside of it (and didn't just click the rail)
                if !rail_clicked_this_frame {
                    let clicked_outside = ctx.input(|i| {
                        i.pointer.primary_clicked()
                            && i.pointer
                                .interact_pos()
                                .is_some_and(|p| !area_resp.response.rect.contains(p))
                    });
                    if clicked_outside {
                        self.dock.active_flyout = None;
                    }
                }
            }
        }

        // --- Visual Studio 2026 Undocked Floating Tool Windows ---
        for float_id in self.dock.floating_ids() {
            let side = self
                .dock
                .get(float_id)
                .map(|w| w.side)
                .unwrap_or(DockSide::Left);
            let mut open = true;
            egui::Window::new(float_id.title())
                .id(egui::Id::new(("vs_floating", float_id)))
                .open(&mut open)
                .resizable(true)
                .default_size([460.0, 360.0])
                .show(ctx, |ui| {
                    let act = dock::draw_tool_window_header(
                        ui,
                        float_id.title(),
                        PanelMode::Floating,
                        side,
                    );
                    if act != dock::ToolHeaderAction::None {
                        pending_actions.push((float_id, act));
                    }
                    ui.add_space(4.0);
                    self.draw_tool_window_body(float_id, ui);
                });
            if !open {
                pending_actions.push((float_id, dock::ToolHeaderAction::Close));
            }
        }

        for (id, act) in pending_actions {
            dock::apply_header_action(&mut self.dock, id, act);
        }

        // Visual Studio 2026 drag-and-drop dock guides & drop handler
        dock::handle_drag_drop_overlay(ctx, &mut self.dock);
    }
}
