use crate::store;
use crate::ui::theme;
use eframe::egui::{self, Color32, CornerRadius, Frame, Margin, Shadow, Stroke};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ToolWindowId {
    ModelsExplorer,
    OutputConsole,
    ResourceMonitor,
}

impl ToolWindowId {
    pub fn title(&self) -> &'static str {
        match self {
            ToolWindowId::ModelsExplorer => "Models Explorer",
            ToolWindowId::OutputConsole => "Output",
            ToolWindowId::ResourceMonitor => "Hybrid Offload Monitor",
        }
    }

    pub fn short_rail_label(&self) -> &'static str {
        match self {
            ToolWindowId::ModelsExplorer => "Models",
            ToolWindowId::OutputConsole => "Output",
            ToolWindowId::ResourceMonitor => "Monitor",
        }
    }

    pub const ALL: [ToolWindowId; 3] = [
        ToolWindowId::ModelsExplorer,
        ToolWindowId::OutputConsole,
        ToolWindowId::ResourceMonitor,
    ];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DockSide {
    Left,
    Right,
    Bottom,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PanelMode {
    Pinned,
    AutoHide,
    Floating,
    Closed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolWindowState {
    pub id: ToolWindowId,
    pub side: DockSide,
    pub mode: PanelMode,
    pub size: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DockLayout {
    pub windows: Vec<ToolWindowState>,
    #[serde(default)]
    pub active_left: Option<ToolWindowId>,
    #[serde(default)]
    pub active_right: Option<ToolWindowId>,
    #[serde(default)]
    pub active_bottom: Option<ToolWindowId>,
    #[serde(skip)]
    pub active_flyout: Option<ToolWindowId>,
    #[serde(skip)]
    pub dragging: Option<ToolWindowId>,
}

impl Default for DockLayout {
    fn default() -> Self {
        Self {
            windows: vec![
                ToolWindowState {
                    id: ToolWindowId::ModelsExplorer,
                    side: DockSide::Right,
                    mode: PanelMode::Pinned,
                    size: 275.0,
                },
                ToolWindowState {
                    id: ToolWindowId::OutputConsole,
                    side: DockSide::Bottom,
                    mode: PanelMode::Pinned,
                    size: 195.0,
                },
                ToolWindowState {
                    id: ToolWindowId::ResourceMonitor,
                    side: DockSide::Right,
                    mode: PanelMode::Closed,
                    size: 320.0,
                },
            ],
            active_left: None,
            active_right: Some(ToolWindowId::ModelsExplorer),
            active_bottom: Some(ToolWindowId::OutputConsole),
            active_flyout: None,
            dragging: None,
        }
    }
}

impl DockLayout {
    pub fn layout_path() -> PathBuf {
        store::app_data_dir().join("layout.json")
    }

    pub fn user_default_layout_path() -> PathBuf {
        store::app_data_dir().join("layout_default.json")
    }

    fn load_from_path(path: &std::path::Path) -> Option<Self> {
        let raw = fs::read_to_string(path).ok()?;
        let mut layout = serde_json::from_str::<DockLayout>(&raw).ok()?;
        // Ensure all tool windows exist even after upgrades
        for id in ToolWindowId::ALL {
            if !layout.windows.iter().any(|w| w.id == id) {
                if let Some(def) = DockLayout::default().windows.into_iter().find(|w| w.id == id) {
                    layout.windows.push(def);
                }
            }
        }
        layout.active_flyout = None;
        layout.dragging = None;
        Some(layout)
    }

    fn save_to_path(&self, path: &std::path::Path) {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(data) = serde_json::to_string_pretty(self) {
            let tmp = path.with_extension("json.tmp");
            if fs::write(&tmp, data).is_ok() {
                let _ = fs::rename(&tmp, path);
            }
        }
    }

    pub fn load() -> Self {
        Self::load_from_path(&Self::layout_path())
            .or_else(|| Self::load_from_path(&Self::user_default_layout_path()))
            .unwrap_or_default()
    }

    pub fn save(&self) {
        self.save_to_path(&Self::layout_path());
    }

    pub fn save_as_default(&self) {
        self.save_to_path(&Self::user_default_layout_path());
        self.save();
    }

    pub fn reset(&mut self) {
        *self = Self::load_from_path(&Self::user_default_layout_path()).unwrap_or_default();
        self.save();
    }

    pub fn get(&self, id: ToolWindowId) -> Option<&ToolWindowState> {
        self.windows.iter().find(|w| w.id == id)
    }

    pub fn get_mut(&mut self, id: ToolWindowId) -> Option<&mut ToolWindowState> {
        self.windows.iter_mut().find(|w| w.id == id)
    }

    pub fn is_open(&self, id: ToolWindowId) -> bool {
        self.get(id).is_some_and(|w| w.mode != PanelMode::Closed)
    }

    pub fn toggle_open(&mut self, id: ToolWindowId) {
        if let Some(w) = self.get_mut(id) {
            if w.mode == PanelMode::Closed {
                w.mode = PanelMode::Pinned;
            } else {
                w.mode = PanelMode::Closed;
                if self.active_flyout == Some(id) {
                    self.active_flyout = None;
                }
            }
        }
        self.save();
    }

    pub fn focus_or_open(&mut self, id: ToolWindowId) {
        let mut target_side = None;
        if let Some(w) = self.get_mut(id) {
            target_side = Some(w.side);
            match w.mode {
                PanelMode::Closed => w.mode = PanelMode::Pinned,
                PanelMode::AutoHide => self.active_flyout = Some(id),
                PanelMode::Pinned | PanelMode::Floating => {}
            }
        }
        if let Some(side) = target_side {
            self.set_active_for_side(side, id);
        }
        self.save();
    }

    pub fn active_for_side(&self, side: DockSide) -> Option<ToolWindowId> {
        let pinned = self.ids_on_side(side, PanelMode::Pinned);
        if pinned.is_empty() {
            return None;
        }
        let pref = match side {
            DockSide::Left => self.active_left,
            DockSide::Right => self.active_right,
            DockSide::Bottom => self.active_bottom,
        };
        pref.filter(|id| pinned.contains(id))
            .or_else(|| pinned.first().copied())
    }

    pub fn set_active_for_side(&mut self, side: DockSide, id: ToolWindowId) {
        let changed = match side {
            DockSide::Left => {
                let c = self.active_left != Some(id);
                self.active_left = Some(id);
                c
            }
            DockSide::Right => {
                let c = self.active_right != Some(id);
                self.active_right = Some(id);
                c
            }
            DockSide::Bottom => {
                let c = self.active_bottom != Some(id);
                self.active_bottom = Some(id);
                c
            }
        };
        if changed {
            self.save();
        }
    }

    pub fn update_side_size(&mut self, side: DockSide, new_size: f32, pointer_down: bool) {
        if new_size < 100.0 {
            return;
        }
        let mut changed = false;
        for w in &mut self.windows {
            if w.side == side && w.mode == PanelMode::Pinned && (w.size - new_size).abs() >= 2.0 {
                w.size = new_size;
                changed = true;
            }
        }
        if changed && !pointer_down {
            self.save();
        }
    }

    pub fn pin_all(&mut self) {
        for w in &mut self.windows {
            if w.mode == PanelMode::AutoHide {
                w.mode = PanelMode::Pinned;
            }
        }
        self.active_flyout = None;
        self.save();
    }

    pub fn dock_all_floating(&mut self) {
        for w in &mut self.windows {
            if w.mode == PanelMode::Floating {
                w.mode = PanelMode::Pinned;
            }
        }
        self.save();
    }

    pub fn ids_on_side(&self, side: DockSide, mode: PanelMode) -> Vec<ToolWindowId> {
        self.windows
            .iter()
            .filter(|w| w.side == side && w.mode == mode)
            .map(|w| w.id)
            .collect()
    }

    pub fn floating_ids(&self) -> Vec<ToolWindowId> {
        self.windows
            .iter()
            .filter(|w| w.mode == PanelMode::Floating)
            .map(|w| w.id)
            .collect()
    }
}

/// Actions returned from a Visual Studio 2026 Tool Window title bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolHeaderAction {
    None,
    StartDrag,
    TogglePin,
    Float,
    Dock(DockSide),
    Close,
}

#[derive(Debug, Clone, Copy)]
enum HeaderIcon {
    ChevronDown,
    PinVertical,
    PinAngled,
    DockBack,
    CloseX,
}

/// Crisp DPI-independent Visual Studio 2026 vector icon button (zero font-glyph fallback bugs).
fn icon_button(ui: &mut egui::Ui, icon: HeaderIcon, tooltip: &str) -> egui::Response {
    let size = egui::vec2(22.0, 20.0);
    let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click());
    let hovered = resp.hovered();
    let active = resp.is_pointer_button_down_on();

    if active {
        ui.painter()
            .rect_filled(rect, CornerRadius::same(4), theme::VS_WIDGET_ACTIVE);
    } else if hovered {
        ui.painter()
            .rect_filled(rect, CornerRadius::same(4), theme::VS_WIDGET_HOVER);
    }

    let color = if hovered || active {
        Color32::WHITE
    } else {
        theme::TEXT_PRIMARY
    };
    let stroke = Stroke::new(1.3_f32, color);
    let c = rect.center();
    let p = ui.painter();

    match icon {
        HeaderIcon::ChevronDown => {
            let pts = [
                egui::pos2(c.x - 4.0, c.y - 1.8),
                egui::pos2(c.x, c.y + 2.4),
                egui::pos2(c.x + 4.0, c.y - 1.8),
            ];
            p.line_segment([pts[0], pts[1]], stroke);
            p.line_segment([pts[1], pts[2]], stroke);
        }
        HeaderIcon::PinVertical => {
            // Upright Visual Studio pushpin (Pinned)
            p.line_segment(
                [egui::pos2(c.x - 3.2, c.y - 4.8), egui::pos2(c.x + 3.2, c.y - 4.8)],
                stroke,
            );
            p.line_segment(
                [egui::pos2(c.x - 2.2, c.y - 4.8), egui::pos2(c.x - 2.2, c.y + 0.2)],
                stroke,
            );
            p.line_segment(
                [egui::pos2(c.x + 2.2, c.y - 4.8), egui::pos2(c.x + 2.2, c.y + 0.2)],
                stroke,
            );
            p.line_segment(
                [egui::pos2(c.x - 4.2, c.y + 0.2), egui::pos2(c.x + 4.2, c.y + 0.2)],
                stroke,
            );
            p.line_segment(
                [egui::pos2(c.x, c.y + 0.2), egui::pos2(c.x, c.y + 5.2)],
                stroke,
            );
        }
        HeaderIcon::PinAngled => {
            // Tilted 45-degree Visual Studio pushpin (Unpinned / Auto-Hide)
            p.line_segment(
                [egui::pos2(c.x + 0.5, c.y - 4.8), egui::pos2(c.x + 4.8, c.y - 0.5)],
                stroke,
            );
            p.line_segment(
                [egui::pos2(c.x + 1.2, c.y - 4.0), egui::pos2(c.x - 1.8, c.y - 1.0)],
                stroke,
            );
            p.line_segment(
                [egui::pos2(c.x + 4.0, c.y - 1.2), egui::pos2(c.x + 1.0, c.y + 1.8)],
                stroke,
            );
            p.line_segment(
                [egui::pos2(c.x - 3.0, c.y - 2.2), egui::pos2(c.x + 2.2, c.y + 3.0)],
                stroke,
            );
            p.line_segment(
                [egui::pos2(c.x - 0.5, c.y + 0.5), egui::pos2(c.x - 4.6, c.y + 4.6)],
                stroke,
            );
        }
        HeaderIcon::DockBack => {
            // Small window outline with docked left strip
            let box_r = egui::Rect::from_center_size(c, egui::vec2(10.0, 8.5));
            p.rect_stroke(box_r, CornerRadius::same(1), stroke, egui::StrokeKind::Middle);
            p.line_segment(
                [
                    egui::pos2(box_r.left() + 3.5, box_r.top()),
                    egui::pos2(box_r.left() + 3.5, box_r.bottom()),
                ],
                stroke,
            );
        }
        HeaderIcon::CloseX => {
            let d = 4.0;
            p.line_segment(
                [egui::pos2(c.x - d, c.y - d), egui::pos2(c.x + d, c.y + d)],
                stroke,
            );
            p.line_segment(
                [egui::pos2(c.x + d, c.y - d), egui::pos2(c.x - d, c.y + d)],
                stroke,
            );
        }
    }

    resp.on_hover_text(tooltip)
}

/// Draw a crisp Visual Studio 2026 Tool Window header bar with the iconic 3-icon strip:
/// `[v Window Position]  [Pin/Unpin]  [X Close]`
pub fn draw_tool_window_header(
    ui: &mut egui::Ui,
    title: &str,
    mode: PanelMode,
    side: DockSide,
) -> ToolHeaderAction {
    let mut action = ToolHeaderAction::None;
    Frame::new()
        .fill(theme::VS_SURFACE_ACTIVE)
        .stroke(Stroke::new(1.0_f32, theme::VS_BORDER))
        .inner_margin(Margin::symmetric(10, 4))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                // Signature 3px VS Blue left accent bar on tool window title
                let (bar_rect, _) =
                    ui.allocate_exact_size(egui::vec2(3.0, 14.0), egui::Sense::hover());
                ui.painter()
                    .rect_filled(bar_rect, CornerRadius::same(1), theme::ACCENT_BLUE);

                // Draggable title handle (drag to dock Left / Right / Bottom or Float)
                let title_resp = ui
                    .add(
                        egui::Label::new(
                            egui::RichText::new(title)
                                .color(theme::TEXT_PRIMARY)
                                .strong(),
                        )
                        .sense(egui::Sense::drag()),
                    )
                    .on_hover_cursor(egui::CursorIcon::Grab)
                    .on_hover_text("Drag title to dock Left, Right, Bottom, or Float");
                if title_resp.drag_started() {
                    action = ToolHeaderAction::StartDrag;
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;

                    // 3. Close [X]
                    if icon_button(ui, HeaderIcon::CloseX, "Close").clicked() {
                        action = ToolHeaderAction::Close;
                    }

                    // 2. Pin / Unpin (or Dock back if Floating)
                    if mode == PanelMode::Floating {
                        if icon_button(ui, HeaderIcon::DockBack, "Dock back into IDE").clicked() {
                            action = ToolHeaderAction::Dock(side);
                        }
                    } else {
                        let (icon, tip) = if mode == PanelMode::Pinned {
                            (HeaderIcon::PinVertical, "Auto Hide (Unpin)")
                        } else {
                            (HeaderIcon::PinAngled, "Pin Open")
                        };
                        if icon_button(ui, icon, tip).clicked() {
                            action = ToolHeaderAction::TogglePin;
                        }
                    }

                    // 1. Window Position Dropdown [v]
                    let popup_id = ui.make_persistent_id(("vs_win_pos_menu", title));
                    let chev_resp = icon_button(ui, HeaderIcon::ChevronDown, "Window Position");
                    if chev_resp.clicked() {
                        ui.memory_mut(|m| m.toggle_popup(popup_id));
                    }
                    egui::popup_below_widget(
                        ui,
                        popup_id,
                        &chev_resp,
                        egui::PopupCloseBehavior::CloseOnClick,
                        |ui| {
                            ui.set_min_width(135.0);
                            if mode != PanelMode::Floating && ui.button("Float").clicked() {
                                action = ToolHeaderAction::Float;
                            }
                            if ui
                                .selectable_label(
                                    mode == PanelMode::Pinned && side == DockSide::Left,
                                    "Dock Left",
                                )
                                .clicked()
                            {
                                action = ToolHeaderAction::Dock(DockSide::Left);
                            }
                            if ui
                                .selectable_label(
                                    mode == PanelMode::Pinned && side == DockSide::Right,
                                    "Dock Right",
                                )
                                .clicked()
                            {
                                action = ToolHeaderAction::Dock(DockSide::Right);
                            }
                            if ui
                                .selectable_label(
                                    mode == PanelMode::Pinned && side == DockSide::Bottom,
                                    "Dock Bottom",
                                )
                                .clicked()
                            {
                                action = ToolHeaderAction::Dock(DockSide::Bottom);
                            }
                            ui.separator();
                            if mode != PanelMode::Floating {
                                let auto_lbl = if mode == PanelMode::Pinned {
                                    "Auto Hide"
                                } else {
                                    "Pin"
                                };
                                if ui.button(auto_lbl).clicked() {
                                    action = ToolHeaderAction::TogglePin;
                                }
                            }
                            if ui.button("Hide").clicked() {
                                action = ToolHeaderAction::Close;
                            }
                        },
                    );
                });
            });
        });
    action
}

pub fn apply_header_action(layout: &mut DockLayout, id: ToolWindowId, action: ToolHeaderAction) {
    if action == ToolHeaderAction::None {
        return;
    }
    match action {
        ToolHeaderAction::None => {}
        ToolHeaderAction::StartDrag => {
            layout.dragging = Some(id);
            layout.active_flyout = None;
            return;
        }
        ToolHeaderAction::TogglePin => {
            if let Some(w) = layout.get_mut(id) {
                if w.mode == PanelMode::Pinned {
                    w.mode = PanelMode::AutoHide;
                    layout.active_flyout = None;
                } else {
                    w.mode = PanelMode::Pinned;
                    if layout.active_flyout == Some(id) {
                        layout.active_flyout = None;
                    }
                }
            }
        }
        ToolHeaderAction::Float => {
            if let Some(w) = layout.get_mut(id) {
                w.mode = PanelMode::Floating;
                if layout.active_flyout == Some(id) {
                    layout.active_flyout = None;
                }
            }
        }
        ToolHeaderAction::Dock(side) => {
            if let Some(w) = layout.get_mut(id) {
                w.side = side;
                w.mode = PanelMode::Pinned;
                if layout.active_flyout == Some(id) {
                    layout.active_flyout = None;
                }
            }
            layout.set_active_for_side(side, id);
        }
        ToolHeaderAction::Close => {
            if let Some(w) = layout.get_mut(id) {
                w.mode = PanelMode::Closed;
                if layout.active_flyout == Some(id) {
                    layout.active_flyout = None;
                }
            }
        }
    }
    layout.save();
}

/// Determine which dock zone a pointer position falls into (or `None` for Float).
pub fn hit_test_dock_zone(screen: egui::Rect, pos: egui::Pos2) -> Option<DockSide> {
    let edge_x = (screen.width() * 0.18).clamp(90.0, 220.0);
    let edge_y = (screen.height() * 0.22).clamp(90.0, 190.0);
    if pos.x <= screen.left() + edge_x {
        Some(DockSide::Left)
    } else if pos.x >= screen.right() - edge_x {
        Some(DockSide::Right)
    } else if pos.y >= screen.bottom() - edge_y {
        Some(DockSide::Bottom)
    } else {
        None
    }
}

/// Paint Visual Studio 2026 translucent dock-drop guides while dragging a tool window
/// and finalize docking/floating on pointer release.
pub fn handle_drag_drop_overlay(ctx: &egui::Context, layout: &mut DockLayout) {
    let Some(drag_id) = layout.dragging else {
        return;
    };

    if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        layout.dragging = None;
        return;
    }

    let screen = ctx.screen_rect();
    let pointer = ctx.input(|i| i.pointer.hover_pos().or_else(|| i.pointer.interact_pos()));
    let hovered_side = pointer.and_then(|p| hit_test_dock_zone(screen, p));

    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Foreground,
        egui::Id::new("vs_dock_drop_overlay"),
    ));

    // Preview highlight rectangle for the active drop target
    let preview_rect = match hovered_side {
        Some(DockSide::Left) => egui::Rect::from_min_max(
            egui::pos2(screen.left() + 4.0, screen.top() + 60.0),
            egui::pos2(screen.left() + 260.0, screen.bottom() - 28.0),
        ),
        Some(DockSide::Right) => egui::Rect::from_min_max(
            egui::pos2(screen.right() - 260.0, screen.top() + 60.0),
            egui::pos2(screen.right() - 4.0, screen.bottom() - 28.0),
        ),
        Some(DockSide::Bottom) => egui::Rect::from_min_max(
            egui::pos2(screen.left() + 4.0, screen.bottom() - 210.0),
            egui::pos2(screen.right() - 4.0, screen.bottom() - 28.0),
        ),
        None => egui::Rect::NOTHING,
    };

    if preview_rect.is_positive() {
        painter.rect_filled(
            preview_rect,
            CornerRadius::same(4),
            Color32::from_rgba_unmultiplied(0, 122, 204, 52),
        );
        painter.rect_stroke(
            preview_rect,
            CornerRadius::same(4),
            Stroke::new(2.0_f32, theme::ACCENT_BLUE),
            egui::StrokeKind::Inside,
        );
    }

    // Visual Studio edge dock target badges (Left / Right / Bottom)
    let badge_size = egui::vec2(64.0, 32.0);
    let targets = [
        (
            DockSide::Left,
            "Left",
            egui::pos2(screen.left() + 56.0, screen.center().y),
        ),
        (
            DockSide::Right,
            "Right",
            egui::pos2(screen.right() - 56.0, screen.center().y),
        ),
        (
            DockSide::Bottom,
            "Bottom",
            egui::pos2(screen.center().x, screen.bottom() - 62.0),
        ),
    ];
    for (side, label, center) in targets {
        let active = hovered_side == Some(side);
        let r = egui::Rect::from_center_size(center, badge_size);
        let fill = if active {
            theme::ACCENT_BLUE
        } else {
            Color32::from_rgba_unmultiplied(37, 37, 38, 230)
        };
        let stroke = Stroke::new(
            1.5_f32,
            if active {
                Color32::WHITE
            } else {
                theme::ACCENT_BLUE
            },
        );
        painter.rect_filled(r, CornerRadius::same(5), fill);
        painter.rect_stroke(r, CornerRadius::same(5), stroke, egui::StrokeKind::Inside);
        painter.text(
            center,
            egui::Align2::CENTER_CENTER,
            label,
            egui::FontId::proportional(12.5),
            Color32::WHITE,
        );
    }

    // Cursor-following ghost pill showing what will happen on release
    if let Some(pos) = pointer {
        let action_txt = match hovered_side {
            Some(DockSide::Left) => format!("Dock {} Left", drag_id.title()),
            Some(DockSide::Right) => format!("Dock {} Right", drag_id.title()),
            Some(DockSide::Bottom) => format!("Dock {} Bottom", drag_id.title()),
            None => format!("Float {} (release anywhere)", drag_id.title()),
        };
        let pill = egui::Rect::from_min_size(pos + egui::vec2(14.0, 14.0), egui::vec2(215.0, 24.0));
        painter.rect_filled(
            pill,
            CornerRadius::same(4),
            Color32::from_rgba_unmultiplied(24, 24, 24, 235),
        );
        painter.rect_stroke(
            pill,
            CornerRadius::same(4),
            Stroke::new(1.0_f32, theme::ACCENT_BLUE),
            egui::StrokeKind::Inside,
        );
        painter.text(
            pill.center(),
            egui::Align2::CENTER_CENTER,
            action_txt,
            egui::FontId::proportional(11.5),
            Color32::WHITE,
        );
    }

    // Finalize drop when primary mouse button is released
    if !ctx.input(|i| i.pointer.primary_down()) {
        layout.dragging = None;
        if let Some(side) = hovered_side {
            apply_header_action(layout, drag_id, ToolHeaderAction::Dock(side));
        } else {
            apply_header_action(layout, drag_id, ToolHeaderAction::Float);
        }
    }
}

/// Visual Studio Auto-Hide flyout overlay frame with elevated drop shadow.
pub fn flyout_frame() -> Frame {
    Frame::new()
        .fill(theme::VS_SURFACE)
        .stroke(Stroke::new(1.0_f32, theme::ACCENT_BLUE))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::same(6))
        .shadow(Shadow {
            offset: [0, 6],
            blur: 20,
            spread: 1,
            color: Color32::from_black_alpha(150),
        })
}

/// Visual Studio Auto-Hide edge rail frame.
pub fn rail_frame() -> Frame {
    Frame::new()
        .fill(theme::VS_CHROME)
        .stroke(Stroke::new(1.0_f32, theme::VS_BORDER))
        .inner_margin(Margin::symmetric(3, 4))
}

/// Crisp Visual Studio 2026 vector icon button for collapsed Auto-Hide tool window rails.
pub fn draw_rail_icon_button(
    ui: &mut egui::Ui,
    id: ToolWindowId,
    active: bool,
) -> egui::Response {
    let size = egui::vec2(30.0, 30.0);
    let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click());
    let hovered = resp.hovered();

    let bg = if active {
        theme::VS_ROW_SELECTED
    } else if hovered {
        theme::VS_WIDGET_HOVER
    } else {
        Color32::TRANSPARENT
    };
    let border = if active {
        Stroke::new(1.0_f32, theme::ACCENT_BLUE)
    } else {
        Stroke::NONE
    };
    let p = ui.painter();
    p.rect(rect, CornerRadius::same(4), bg, border, egui::StrokeKind::Inside);

    let fg = if active || hovered {
        theme::TEXT_PRIMARY
    } else {
        theme::TEXT_SECONDARY
    };
    let c = rect.center();
    let st = Stroke::new(1.4_f32, fg);

    match id {
        ToolWindowId::ModelsExplorer => {
            // Isometric 3-layer stack icon (Models / Solution Explorer)
            let top_pts = vec![
                c + egui::vec2(0.0, -7.0),
                c + egui::vec2(7.5, -3.5),
                c + egui::vec2(0.0, 0.0),
                c + egui::vec2(-7.5, -3.5),
            ];
            p.add(egui::Shape::closed_line(top_pts, st));
            // Middle layer chevron
            p.line_segment([c + egui::vec2(-7.5, 0.5), c + egui::vec2(0.0, 4.0)], st);
            p.line_segment([c + egui::vec2(0.0, 4.0), c + egui::vec2(7.5, 0.5)], st);
            // Bottom layer chevron
            p.line_segment([c + egui::vec2(-7.5, 4.0), c + egui::vec2(0.0, 7.5)], st);
            p.line_segment([c + egui::vec2(0.0, 7.5), c + egui::vec2(7.5, 4.0)], st);
        }
        ToolWindowId::OutputConsole => {
            // Terminal window frame + `>_` prompt
            let box_rect = egui::Rect::from_center_size(c, egui::vec2(16.0, 13.0));
            p.rect_stroke(box_rect, CornerRadius::same(2), st, egui::StrokeKind::Inside);
            // `>`
            p.line_segment([c + egui::vec2(-5.0, -2.5), c + egui::vec2(-2.0, 0.0)], st);
            p.line_segment([c + egui::vec2(-2.0, 0.0), c + egui::vec2(-5.0, 2.5)], st);
            // `_`
            p.line_segment([c + egui::vec2(0.0, 2.5), c + egui::vec2(4.5, 2.5)], st);
        }
        ToolWindowId::ResourceMonitor => {
            // Activity / pulse waveform inside monitor frame
            let box_rect = egui::Rect::from_center_size(c, egui::vec2(16.0, 13.0));
            p.rect_stroke(box_rect, CornerRadius::same(2), st, egui::StrokeKind::Inside);
            let pts = vec![
                c + egui::vec2(-6.5, 1.0),
                c + egui::vec2(-3.0, 1.0),
                c + egui::vec2(-1.2, -4.0),
                c + egui::vec2(1.2, 4.0),
                c + egui::vec2(3.0, 1.0),
                c + egui::vec2(6.5, 1.0),
            ];
            p.add(egui::Shape::line(pts, st));
        }
    }

    resp.on_hover_text(format!("{} (click to fly out)", id.title()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dock_layout_pin_float_dock_and_close_transitions() {
        let mut layout = DockLayout::default();
        assert_eq!(
            layout.get(ToolWindowId::ModelsExplorer).unwrap().mode,
            PanelMode::Pinned
        );

        apply_header_action(
            &mut layout,
            ToolWindowId::ModelsExplorer,
            ToolHeaderAction::TogglePin,
        );
        assert_eq!(
            layout.get(ToolWindowId::ModelsExplorer).unwrap().mode,
            PanelMode::AutoHide
        );

        apply_header_action(
            &mut layout,
            ToolWindowId::ModelsExplorer,
            ToolHeaderAction::Float,
        );
        assert_eq!(
            layout.get(ToolWindowId::ModelsExplorer).unwrap().mode,
            PanelMode::Floating
        );

        apply_header_action(
            &mut layout,
            ToolWindowId::ModelsExplorer,
            ToolHeaderAction::Dock(DockSide::Right),
        );
        let w = layout.get(ToolWindowId::ModelsExplorer).unwrap();
        assert_eq!(w.mode, PanelMode::Pinned);
        assert_eq!(w.side, DockSide::Right);
    }

    #[test]
    fn hit_test_dock_zones_maps_edges_and_center_float() {
        let screen = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1280.0, 720.0));
        assert_eq!(
            hit_test_dock_zone(screen, egui::pos2(40.0, 360.0)),
            Some(DockSide::Left)
        );
        assert_eq!(
            hit_test_dock_zone(screen, egui::pos2(1240.0, 360.0)),
            Some(DockSide::Right)
        );
        assert_eq!(
            hit_test_dock_zone(screen, egui::pos2(640.0, 680.0)),
            Some(DockSide::Bottom)
        );
        assert_eq!(hit_test_dock_zone(screen, egui::pos2(640.0, 300.0)), None);
    }
}
