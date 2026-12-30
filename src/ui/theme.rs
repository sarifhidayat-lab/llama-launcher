use eframe::egui::{
    self, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Frame, Margin,
    Shadow, Stroke, TextStyle, Visuals,
};
use std::sync::Arc;

// Visual Studio 2026 — Refined Fluent UI Dark Palette
pub const BG_CANVAS: Color32 = Color32::from_rgb(31, 31, 31);          // #1F1F1F document canvas
pub const VS_CHROME: Color32 = Color32::from_rgb(24, 24, 24);          // #181818 menu/toolbar/tab-well bg
pub const VS_SIDEBAR: Color32 = Color32::from_rgb(28, 28, 28);         // #1C1C1C tool window body
pub const VS_SURFACE: Color32 = Color32::from_rgb(37, 37, 38);         // #252526 elevated cards / popups
pub const VS_SURFACE_ACTIVE: Color32 = Color32::from_rgb(42, 42, 44);  // #2A2A2C tool window title bar
pub const VS_ROW_SELECTED: Color32 = Color32::from_rgb(14, 65, 108);   // #0E416C VS Solution Explorer selection
pub const VS_INPUT: Color32 = Color32::from_rgb(26, 26, 26);           // #1A1A1A text inputs & output logs
pub const VS_WIDGET_IDLE: Color32 = Color32::from_rgb(45, 45, 48);     // #2D2D30 subtle button fill
pub const VS_WIDGET_HOVER: Color32 = Color32::from_rgb(58, 58, 62);    // #3A3A3E hover fill
pub const VS_WIDGET_ACTIVE: Color32 = Color32::from_rgb(68, 68, 72);   // #444448 pressed fill

pub const VS_BORDER: Color32 = Color32::from_rgb(46, 46, 48);          // #2E2E30 ultra-clean hairline divider
pub const VS_BORDER_CONTROL: Color32 = Color32::from_rgb(62, 62, 66);  // #3E3E42 input/control border
pub const VS_BORDER_HOVER: Color32 = Color32::from_rgb(90, 90, 96);    // #5A5A60 control hover border

pub const ACCENT_BLUE: Color32 = Color32::from_rgb(0, 122, 204);       // #007ACC VS Blue
pub const ACCENT_PURPLE: Color32 = Color32::from_rgb(104, 33, 122);    // #68217A VS Running status
pub const ACCENT_ORANGE: Color32 = Color32::from_rgb(202, 81, 0);      // #CA5100 VS Busy status
pub const ACCENT_CYAN: Color32 = Color32::from_rgb(79, 193, 255);      // #4FC1FF VS Light Blue
pub const ACCENT_GREEN: Color32 = Color32::from_rgb(78, 201, 130);     // #4EC982 VS Run / OK
pub const ACCENT_AMBER: Color32 = Color32::from_rgb(220, 188, 118);    // #DCBC76 VS Warning
pub const ACCENT_RED: Color32 = Color32::from_rgb(241, 76, 76);        // #F14C4C VS Error / Stop

pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(232, 232, 232);    // #E8E8E8 crisp text
pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(154, 154, 160);  // #9A9AA0 muted text

/// Load native OS UI & monospace fonts (Segoe UI + Cascadia Mono/Consolas on Windows;
/// SF Pro / Menlo on macOS; Inter / DejaVu on Linux) for authentic Visual Studio 2026 crispness.
fn load_native_ide_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();

    #[cfg(windows)]
    let (ui_candidates, mono_candidates): (&[&str], &[&str]) = (
        &[
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\SegoeUI.ttf",
        ],
        &[
            r"C:\Windows\Fonts\CascadiaMono.ttf",
            r"C:\Windows\Fonts\consola.ttf",
        ],
    );

    #[cfg(target_os = "macos")]
    let (ui_candidates, mono_candidates): (&[&str], &[&str]) = (
        &[
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
        ],
        &[
            "/System/Library/Fonts/SFNSMono.ttf",
            "/System/Library/Fonts/Menlo.ttc",
        ],
    );

    #[cfg(target_os = "linux")]
    let (ui_candidates, mono_candidates): (&[&str], &[&str]) = (
        &[
            "/usr/share/fonts/truetype/inter/Inter-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ],
        &[
            "/usr/share/fonts/truetype/cascadia-code/CascadiaMono.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        ],
    );

    #[cfg(not(any(windows, target_os = "macos", target_os = "linux")))]
    let (ui_candidates, mono_candidates): (&[&str], &[&str]) = (&[], &[]);

    for path in ui_candidates {
        if let Ok(bytes) = std::fs::read(path) {
            fonts
                .font_data
                .insert("native_ui".to_owned(), Arc::new(FontData::from_owned(bytes)));
            if let Some(fam) = fonts.families.get_mut(&FontFamily::Proportional) {
                fam.insert(0, "native_ui".to_owned());
            }
            break;
        }
    }

    for path in mono_candidates {
        if let Ok(bytes) = std::fs::read(path) {
            fonts
                .font_data
                .insert("native_mono".to_owned(), Arc::new(FontData::from_owned(bytes)));
            if let Some(fam) = fonts.families.get_mut(&FontFamily::Monospace) {
                fam.insert(0, "native_mono".to_owned());
            }
            break;
        }
    }

    ctx.set_fonts(fonts);
}

/// Configure global egui Visuals, native fonts, and compact Visual Studio 2026 Fluent Dark typography.
pub fn apply_liquid_glass_theme(ctx: &egui::Context) {
    load_native_ide_fonts(ctx);

    let mut visuals = Visuals::dark();

    visuals.override_text_color = Some(TEXT_PRIMARY);
    visuals.panel_fill = BG_CANVAS;
    visuals.window_fill = VS_SURFACE;
    visuals.faint_bg_color = Color32::from_rgb(35, 35, 37);
    visuals.extreme_bg_color = VS_INPUT;
    visuals.code_bg_color = VS_INPUT;

    visuals.window_corner_radius = CornerRadius::same(6);
    visuals.menu_corner_radius = CornerRadius::same(5);
    visuals.window_stroke = Stroke::new(1.0, VS_BORDER_CONTROL);
    visuals.window_shadow = Shadow {
        offset: [0, 8],
        blur: 20,
        spread: 0,
        color: Color32::from_black_alpha(125),
    };
    visuals.popup_shadow = Shadow {
        offset: [0, 4],
        blur: 14,
        spread: 0,
        color: Color32::from_black_alpha(110),
    };

    visuals.selection.bg_fill = Color32::from_rgb(38, 79, 120);
    visuals.selection.stroke = Stroke::new(1.0, ACCENT_BLUE);
    visuals.hyperlink_color = ACCENT_CYAN;

    // Non-interactive surfaces
    visuals.widgets.noninteractive.bg_fill = VS_SURFACE;
    visuals.widgets.noninteractive.weak_bg_fill = VS_SURFACE;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, VS_BORDER);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_SECONDARY);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(4);

    // Idle interactive widgets — Fluent subtle buttons (no heavy boxy borders at rest)
    visuals.widgets.inactive.bg_fill = VS_WIDGET_IDLE;
    visuals.widgets.inactive.weak_bg_fill = Color32::from_rgb(36, 36, 38);
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, VS_BORDER_CONTROL);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(4);

    // Hovered widgets
    visuals.widgets.hovered.bg_fill = VS_WIDGET_HOVER;
    visuals.widgets.hovered.weak_bg_fill = VS_WIDGET_HOVER;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, VS_BORDER_HOVER);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, Color32::WHITE);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(4);
    visuals.widgets.hovered.expansion = 0.0;

    // Active / pressed widgets
    visuals.widgets.active.bg_fill = VS_WIDGET_ACTIVE;
    visuals.widgets.active.weak_bg_fill = VS_WIDGET_ACTIVE;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0, ACCENT_BLUE);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0, Color32::WHITE);
    visuals.widgets.active.corner_radius = CornerRadius::same(4);

    // Open combo/menu
    visuals.widgets.open.bg_fill = VS_WIDGET_ACTIVE;
    visuals.widgets.open.weak_bg_fill = VS_WIDGET_ACTIVE;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0, ACCENT_BLUE);
    visuals.widgets.open.fg_stroke = Stroke::new(1.0, Color32::WHITE);
    visuals.widgets.open.corner_radius = CornerRadius::same(4);

    visuals.striped = true;

    let mut style = (*ctx.style()).clone();
    style.visuals = visuals;

    // Crisp Visual Studio 2026 typographic scale
    style.text_styles = [
        (TextStyle::Heading, FontId::new(14.5, FontFamily::Proportional)),
        (TextStyle::Body, FontId::new(12.5, FontFamily::Proportional)),
        (TextStyle::Button, FontId::new(12.5, FontFamily::Proportional)),
        (TextStyle::Small, FontId::new(11.5, FontFamily::Proportional)),
        (TextStyle::Monospace, FontId::new(11.5, FontFamily::Monospace)),
    ]
    .into();

    style.spacing.item_spacing = egui::vec2(6.0, 5.0);
    style.spacing.button_padding = egui::vec2(8.0, 3.5);
    style.spacing.window_margin = Margin::same(10);
    style.spacing.indent = 14.0;
    style.spacing.scroll.bar_width = 7.0;
    style.spacing.scroll.floating = false;
    ctx.set_style(style);
}

/// Paint flat neutral Visual Studio 2026 dark canvas.
pub fn paint_ambient_backdrop(ctx: &egui::Context) {
    let rect = ctx.screen_rect();
    let painter = ctx.layer_painter(egui::LayerId::background());
    painter.rect_filled(rect, 0.0, BG_CANVAS);
}

/// Draw a crisp vector status dot.
pub fn status_dot(ui: &mut egui::Ui, color: Color32) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(8.0, 12.0), egui::Sense::hover());
    ui.painter().circle_filled(rect.center(), 3.2, color);
}

/// Flush Visual Studio 2026 chrome frame for menu bar, toolbar, and docked tool windows.
pub fn glass_panel_frame(margin: Margin) -> Frame {
    Frame::new()
        .fill(VS_CHROME)
        .stroke(Stroke::new(1.0, VS_BORDER))
        .inner_margin(margin)
}

/// Edge-to-edge flush docked tool-window container (zero double-border gaps).
pub fn dock_container_frame() -> Frame {
    Frame::new()
        .fill(VS_SIDEBAR)
        .stroke(Stroke::new(1.0, VS_BORDER))
        .inner_margin(Margin::ZERO)
}

/// Visual Studio 2026 Document Tab — flush top-accent active tab (`#1F1F1F` blending into canvas)
/// with a crisp 2px `#007ACC` top bar, just like Visual Studio's document well.
pub fn pill_tab<T: PartialEq>(
    ui: &mut egui::Ui,
    current: &mut T,
    target: T,
    label: impl Into<String>,
) -> egui::Response {
    let active = *current == target;
    let fill = if active { BG_CANVAS } else { VS_CHROME };
    let text_color = if active {
        Color32::WHITE
    } else {
        TEXT_SECONDARY
    };
    let btn = egui::Button::new(egui::RichText::new(label.into()).color(text_color))
        .min_size(egui::vec2(78.0, 22.0))
        .fill(fill)
        .stroke(if active {
            Stroke::new(1.0, VS_BORDER)
        } else {
            Stroke::NONE
        })
        .corner_radius(CornerRadius {
            nw: 4,
            ne: 4,
            sw: 0,
            se: 0,
        });
    let resp = ui.add(btn);
    if active {
        let r = resp.rect;
        // 2px VS Blue top accent bar on active document tab
        ui.painter().line_segment(
            [
                egui::pos2(r.left() + 1.0, r.top() + 1.0),
                egui::pos2(r.right() - 1.0, r.top() + 1.0),
            ],
            Stroke::new(2.0, ACCENT_BLUE),
        );
        // Seamlessly erase bottom border so active tab merges into the document canvas
        ui.painter().line_segment(
            [
                egui::pos2(r.left() + 1.0, r.bottom()),
                egui::pos2(r.right() - 1.0, r.bottom()),
            ],
            Stroke::new(2.0, BG_CANVAS),
        );
    }
    if resp.clicked() {
        *current = target;
    }
    resp
}

/// Subtle Visual Studio 2026 section card (`#252526`, hairline `#2E2E30` border, 5px radius).
pub fn glass_card() -> Frame {
    Frame::new()
        .fill(VS_SURFACE)
        .stroke(Stroke::new(1.0, VS_BORDER))
        .corner_radius(CornerRadius::same(5))
        .inner_margin(Margin::same(9))
}

/// Selected Visual Studio 2026 list card (`#0E416C` subtle selection tint + `#007ACC` border).
pub fn glass_card_active() -> Frame {
    Frame::new()
        .fill(Color32::from_rgb(24, 46, 68))
        .stroke(Stroke::new(1.0, ACCENT_BLUE))
        .corner_radius(CornerRadius::same(5))
        .inner_margin(Margin::same(9))
}

/// Visual Studio info bar (subtle blue-tinted IDE info strip).
pub fn glass_banner_info() -> Frame {
    Frame::new()
        .fill(Color32::from_rgb(25, 39, 52))
        .stroke(Stroke::new(1.0, Color32::from_rgb(0, 102, 174)))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::symmetric(10, 6))
}

/// Visual Studio warning info bar.
pub fn glass_banner_warn() -> Frame {
    Frame::new()
        .fill(Color32::from_rgb(52, 43, 22))
        .stroke(Stroke::new(1.0, Color32::from_rgb(168, 134, 48)))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::symmetric(10, 6))
}

/// Visual Studio output/terminal pane (`#1A1A1A`, crisp 1px `#2E2E30` border).
pub fn glass_console_frame() -> Frame {
    Frame::new()
        .fill(VS_INPUT)
        .stroke(Stroke::new(1.0, VS_BORDER))
        .corner_radius(CornerRadius::same(3))
        .inner_margin(Margin::same(8))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrawerSide {
    #[allow(dead_code)]
    Left,
    Right,
}

/// Full-height edge slide-over drawer overlay (dimmed scrim + sticky header + scrollable body + sticky footer).
/// Closes on `[X]`, `Esc`, or clicking the dimmed scrim outside the drawer.
#[allow(clippy::too_many_arguments)]
pub fn draw_side_drawer(
    ctx: &egui::Context,
    id: &str,
    side: DrawerSide,
    title: &str,
    open: &mut bool,
    header_extra: impl FnOnce(&mut egui::Ui),
    body: impl FnOnce(&mut egui::Ui),
    footer: impl FnOnce(&mut egui::Ui),
) {
    if !*open {
        return;
    }

    if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        *open = false;
        return;
    }

    let screen = ctx.screen_rect();
    let drawer_w = (screen.width() * 0.48)
        .clamp(500.0, 780.0)
        .min((screen.width() - 48.0).max(360.0));
    let (drawer_rect, scrim_rect) = match side {
        DrawerSide::Right => (
            egui::Rect::from_min_max(
                egui::pos2(screen.right() - drawer_w, screen.top()),
                screen.max,
            ),
            egui::Rect::from_min_max(
                screen.min,
                egui::pos2(screen.right() - drawer_w, screen.bottom()),
            ),
        ),
        DrawerSide::Left => (
            egui::Rect::from_min_max(
                screen.min,
                egui::pos2(screen.left() + drawer_w, screen.bottom()),
            ),
            egui::Rect::from_min_max(
                egui::pos2(screen.left() + drawer_w, screen.top()),
                screen.max,
            ),
        ),
    };

    // 1. Dimmed clickable scrim covering only the non-drawer area (never interferes with drawer ComboBoxes)
    egui::Area::new(egui::Id::new((id, "scrim")))
        .order(egui::Order::Middle)
        .fixed_pos(scrim_rect.min)
        .constrain(false)
        .show(ctx, |ui| {
            let (rect, resp) = ui.allocate_exact_size(scrim_rect.size(), egui::Sense::click());
            ui.painter()
                .rect_filled(rect, 0.0, Color32::from_rgba_unmultiplied(0, 0, 0, 125));
            if resp.clicked() {
                *open = false;
            }
        });

    // 2. Full-height edge-docked drawer panel
    let mut close_clicked = false;
    egui::Area::new(egui::Id::new((id, "panel")))
        .order(egui::Order::Middle)
        .fixed_pos(drawer_rect.min)
        .constrain(false)
        .show(ctx, |ui| {
            let panel_frame = Frame::new()
                .fill(BG_CANVAS)
                .stroke(Stroke::new(1.0, VS_BORDER_CONTROL))
                .shadow(Shadow {
                    offset: [if side == DrawerSide::Right { -6 } else { 6 }, 0],
                    blur: 22,
                    spread: 0,
                    color: Color32::from_black_alpha(140),
                })
                .inner_margin(Margin::same(0));

            panel_frame.show(ui, |ui| {
                ui.set_min_size(drawer_rect.size());
                ui.set_max_size(drawer_rect.size());
                ui.spacing_mut().item_spacing.y = 0.0;

                let header_h = 46.0;
                let footer_h = 54.0;
                let body_h = (drawer_rect.height() - header_h - footer_h - 4.0).max(120.0);

                // --- Sticky Header ---
                Frame::new()
                    .fill(VS_SURFACE)
                    .inner_margin(Margin::symmetric(16, 10))
                    .show(ui, |ui| {
                        ui.set_min_size(egui::vec2(drawer_rect.width() - 32.0, header_h - 20.0));
                        ui.horizontal(|ui| {
                            // Crisp circular close button (like the reference screenshot)
                            let (btn_rect, btn_resp) =
                                ui.allocate_exact_size(egui::vec2(24.0, 24.0), egui::Sense::click());
                            let center = btn_rect.center();
                            let bg = if btn_resp.hovered() {
                                VS_WIDGET_HOVER
                            } else {
                                VS_WIDGET_IDLE
                            };
                            let p = ui.painter();
                            p.circle(
                                center,
                                11.0,
                                bg,
                                Stroke::new(1.0, VS_BORDER_CONTROL),
                            );
                            let x_col = if btn_resp.hovered() {
                                TEXT_PRIMARY
                            } else {
                                TEXT_SECONDARY
                            };
                            let r = 4.0;
                            p.line_segment(
                                [center + egui::vec2(-r, -r), center + egui::vec2(r, r)],
                                Stroke::new(1.5, x_col),
                            );
                            p.line_segment(
                                [center + egui::vec2(r, -r), center + egui::vec2(-r, r)],
                                Stroke::new(1.5, x_col),
                            );
                            if btn_resp.on_hover_text("Close (Esc)").clicked() {
                                close_clicked = true;
                            }

                            ui.add_space(6.0);
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(title)
                                        .strong()
                                        .size(14.5)
                                        .color(TEXT_PRIMARY),
                                )
                                .truncate(),
                            );

                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                header_extra(ui);
                            });
                        });
                    });

                // Header divider
                let (hsep, _) =
                    ui.allocate_exact_size(egui::vec2(drawer_rect.width(), 1.0), egui::Sense::hover());
                ui.painter().rect_filled(hsep, 0.0, VS_BORDER);

                // --- Scrollable Body ---
                Frame::new()
                    .fill(BG_CANVAS)
                    .inner_margin(Margin::symmetric(16, 12))
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing.y = 5.0;
                        ui.set_min_size(egui::vec2(drawer_rect.width() - 32.0, body_h - 24.0));
                        ui.set_max_size(egui::vec2(drawer_rect.width() - 32.0, body_h - 24.0));
                        egui::ScrollArea::vertical()
                            .id_salt((id, "drawer_body_scroll"))
                            .auto_shrink([false, false])
                            .show(ui, |ui| {
                                body(ui);
                            });
                    });

                // Footer divider
                let (fsep, _) =
                    ui.allocate_exact_size(egui::vec2(drawer_rect.width(), 1.0), egui::Sense::hover());
                ui.painter().rect_filled(fsep, 0.0, VS_BORDER);

                // --- Sticky Footer ---
                Frame::new()
                    .fill(VS_SURFACE)
                    .inner_margin(Margin::symmetric(16, 10))
                    .show(ui, |ui| {
                        ui.set_min_size(egui::vec2(drawer_rect.width() - 32.0, footer_h - 20.0));
                        ui.horizontal(|ui| {
                            footer(ui);
                        });
                    });
            });
        });

    if close_clicked {
        *open = false;
    }
}
