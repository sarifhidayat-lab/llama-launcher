use crate::ui::{theme, LlamaLauncherApp};
use chrono::{DateTime, Local};
use eframe::egui::{self, Color32};
use std::collections::VecDeque;

pub const MAX_NOTIFICATIONS: usize = 200;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum NotificationLevel {
    Info,
    Success,
    Warning,
    Error,
}

impl NotificationLevel {
    pub fn badge(self) -> &'static str {
        match self {
            Self::Info => "INFO",
            Self::Success => "OK",
            Self::Warning => "WARN",
            Self::Error => "ERR",
        }
    }

    pub fn color(self) -> Color32 {
        match self {
            Self::Info => theme::ACCENT_CYAN,
            Self::Success => theme::ACCENT_GREEN,
            Self::Warning => theme::ACCENT_AMBER,
            Self::Error => theme::ACCENT_RED,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NotificationCategory {
    System,
    Download,
    Server,
    Benchmark,
    Skills,
    Router,
}

impl NotificationCategory {
    pub fn label(self) -> &'static str {
        match self {
            Self::System => "System",
            Self::Download => "Download",
            Self::Server => "Server",
            Self::Benchmark => "Benchmark",
            Self::Skills => "Skills",
            Self::Router => "Router",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NotificationFilter {
    #[default]
    All,
    Unread,
    Errors,
    Downloads,
    Server,
}

impl NotificationFilter {
    pub const ALL: [Self; 5] = [
        Self::All,
        Self::Unread,
        Self::Errors,
        Self::Downloads,
        Self::Server,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::Unread => "Unread",
            Self::Errors => "Errors",
            Self::Downloads => "Downloads",
            Self::Server => "Server",
        }
    }

    pub fn matches(self, entry: &NotificationEntry) -> bool {
        match self {
            Self::All => true,
            Self::Unread => !entry.read,
            Self::Errors => matches!(
                entry.level,
                NotificationLevel::Error | NotificationLevel::Warning
            ),
            Self::Downloads => entry.category == NotificationCategory::Download,
            Self::Server => matches!(
                entry.category,
                NotificationCategory::Server | NotificationCategory::Router
            ),
        }
    }
}

#[derive(Debug, Clone)]
pub struct NotificationEntry {
    pub id: u64,
    pub timestamp: DateTime<Local>,
    pub level: NotificationLevel,
    pub category: NotificationCategory,
    pub message: String,
    pub read: bool,
}

#[derive(Debug, Default)]
pub struct NotificationCenterState {
    pub entries: VecDeque<NotificationEntry>,
    pub next_id: u64,
    pub drawer_open: bool,
    pub filter: NotificationFilter,
    pub search: String,
}

impl NotificationCenterState {
    pub fn push(
        &mut self,
        level: NotificationLevel,
        category: NotificationCategory,
        message: String,
    ) -> u64 {
        self.next_id = self.next_id.wrapping_add(1).max(1);
        let id = self.next_id;
        // Mark read immediately only if the user is actively viewing the Notification Center
        let read = self.drawer_open;
        self.entries.push_front(NotificationEntry {
            id,
            timestamp: Local::now(),
            level,
            category,
            message,
            read,
        });
        while self.entries.len() > MAX_NOTIFICATIONS {
            self.entries.pop_back();
        }
        id
    }

    pub fn unread_count(&self) -> usize {
        self.entries.iter().filter(|e| !e.read).count()
    }

    pub fn highest_unread_level(&self) -> Option<NotificationLevel> {
        self.entries
            .iter()
            .filter(|e| !e.read)
            .map(|e| e.level)
            .max()
    }

    pub fn mark_read(&mut self, id: u64) {
        if let Some(e) = self.entries.iter_mut().find(|e| e.id == id) {
            e.read = true;
        }
    }

    pub fn mark_all_read(&mut self) {
        for e in &mut self.entries {
            e.read = true;
        }
    }

    pub fn dismiss(&mut self, id: u64) {
        self.entries.retain(|e| e.id != id);
    }

    pub fn clear_all(&mut self) {
        self.entries.clear();
    }

    pub fn filtered_ids(&self) -> Vec<u64> {
        let q = self.search.trim().to_ascii_lowercase();
        self.entries
            .iter()
            .filter(|e| self.filter.matches(e))
            .filter(|e| {
                q.is_empty()
                    || e.message.to_ascii_lowercase().contains(&q)
                    || e.category.label().to_ascii_lowercase().contains(&q)
            })
            .map(|e| e.id)
            .collect()
    }
}

/// Infer sensible level and category for legacy `set_toast(...)` calls.
pub fn infer_notification_meta(msg: &str) -> (NotificationLevel, NotificationCategory) {
    let low = msg.to_ascii_lowercase();

    let level = if low.contains("error")
        || low.contains("failed")
        || low.contains("not installed")
        || low.contains("invalid ")
    {
        NotificationLevel::Error
    } else if low.contains("cancelled")
        || low.contains("warn")
        || low.contains("setup required")
        || low.contains("already in progress")
    {
        NotificationLevel::Warning
    } else if low.contains("complete")
        || low.contains("installed")
        || low.contains("saved")
        || low.contains("synced")
        || low.contains("imported")
        || low.contains("cleaned")
        || low.contains("exported")
        || low.contains("applied winner")
    {
        NotificationLevel::Success
    } else {
        NotificationLevel::Info
    };

    let category = if low.contains("download")
        || low.contains("magnitude")
        || low.contains("llama-server")
        || low.contains("hf ")
    {
        NotificationCategory::Download
    } else if low.contains("router") {
        NotificationCategory::Router
    } else if low.contains("benchmark") {
        NotificationCategory::Benchmark
    } else if low.contains("skill") {
        NotificationCategory::Skills
    } else if low.contains("instance :") || low.contains("server") {
        NotificationCategory::Server
    } else {
        NotificationCategory::System
    };

    (level, category)
}

impl LlamaLauncherApp {
    pub fn draw_notification_center_drawer(&mut self, ctx: &egui::Context) {
        if !self.notifications.drawer_open {
            return;
        }

        let mut open = self.notifications.drawer_open;
        let mut mark_all_read = false;
        let mut clear_all = false;
        let mut mark_read_id: Option<u64> = None;
        let mut dismiss_id: Option<u64> = None;
        let mut copy_text: Option<String> = None;

        let total_count = self.notifications.entries.len();
        let unread_count = self.notifications.unread_count();
        let visible_ids = self.notifications.filtered_ids();
        let visible_entries: Vec<NotificationEntry> = visible_ids
            .iter()
            .filter_map(|id| self.notifications.entries.iter().find(|e| e.id == *id))
            .cloned()
            .collect();

        theme::draw_side_drawer(
            ctx,
            "notification_center_drawer",
            theme::DrawerSide::Right,
            "Notification Center",
            &mut open,
            |ui| {
                ui.horizontal_wrapped(|ui| {
                    let summary = if unread_count > 0 {
                        format!("{total_count} total  |  {unread_count} unread")
                    } else {
                        format!("{total_count} total  |  All caught up")
                    };
                    ui.weak(summary);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if total_count > 0 && ui.small_button("Clear All").clicked() {
                            clear_all = true;
                        }
                        if unread_count > 0 && ui.small_button("Mark All Read").clicked() {
                            mark_all_read = true;
                        }
                    });
                });
            },
            |ui| {
                // Filter chips + search input
                ui.horizontal_wrapped(|ui| {
                    for f in NotificationFilter::ALL {
                        let lbl = if f == NotificationFilter::Unread && unread_count > 0 {
                            format!("Unread ({unread_count})")
                        } else {
                            f.label().to_string()
                        };
                        ui.selectable_value(&mut self.notifications.filter, f, lbl);
                    }
                });
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut self.notifications.search)
                            .hint_text("Filter notifications...")
                            .desired_width(ui.available_width() - 54.0),
                    );
                    if !self.notifications.search.is_empty() && ui.small_button("Clear").clicked() {
                        self.notifications.search.clear();
                    }
                });
                ui.add_space(8.0);

                if visible_entries.is_empty() {
                    egui::Frame::new()
                        .fill(theme::VS_SURFACE)
                        .stroke(egui::Stroke::new(1.0, theme::VS_BORDER))
                        .corner_radius(6.0)
                        .inner_margin(egui::Margin::same(16))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            let empty_msg = if total_count == 0 {
                                "No notifications yet. Download, server, benchmark, and system events will appear here."
                            } else {
                                "No notifications match the current filter."
                            };
                            ui.weak(empty_msg);
                        });
                    return;
                }

                for entry in &visible_entries {
                    let accent = entry.level.color();
                    let bg = if entry.read {
                        theme::VS_SURFACE
                    } else {
                        theme::VS_SURFACE_ACTIVE
                    };
                    let resp = egui::Frame::new()
                        .fill(bg)
                        .stroke(egui::Stroke::new(1.0, theme::VS_BORDER))
                        .corner_radius(5.0)
                        .inner_margin(egui::Margin {
                            left: 11,
                            right: 9,
                            top: 7,
                            bottom: 7,
                        })
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal(|ui| {
                                ui.colored_label(
                                    accent,
                                    egui::RichText::new(format!("[{}]", entry.level.badge()))
                                        .strong()
                                        .small(),
                                );
                                ui.label(
                                    egui::RichText::new(entry.category.label())
                                        .color(theme::TEXT_SECONDARY)
                                        .small(),
                                );
                                ui.label(
                                    egui::RichText::new(
                                        entry.timestamp.format("%H:%M:%S").to_string(),
                                    )
                                    .color(theme::TEXT_SECONDARY)
                                    .small()
                                    .monospace(),
                                );
                                if !entry.read {
                                    ui.colored_label(
                                        theme::ACCENT_BLUE,
                                        egui::RichText::new("NEW").strong().small(),
                                    );
                                }
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui
                                            .small_button("x")
                                            .on_hover_text("Dismiss notification")
                                            .clicked()
                                        {
                                            dismiss_id = Some(entry.id);
                                        }
                                        if ui
                                            .small_button("Copy")
                                            .on_hover_text("Copy message to clipboard")
                                            .clicked()
                                        {
                                            copy_text = Some(entry.message.clone());
                                        }
                                    },
                                );
                            });
                            ui.add_space(3.0);
                            ui.label(
                                egui::RichText::new(&entry.message).color(theme::TEXT_PRIMARY),
                            );
                        });

                    // Paint left semantic accent bar (bright when unread, muted when read)
                    let rect = resp.response.rect;
                    let bar_rect = egui::Rect::from_min_max(
                        rect.left_top() + egui::vec2(1.0, 2.0),
                        egui::pos2(rect.left() + 4.0, rect.bottom() - 2.0),
                    );
                    let bar_col = if entry.read {
                        Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 110)
                    } else {
                        accent
                    };
                    ui.painter().rect_filled(bar_rect, 2.0, bar_col);

                    if !entry.read && resp.response.interact(egui::Sense::click()).clicked() {
                        mark_read_id = Some(entry.id);
                    }
                    ui.add_space(5.0);
                }
            },
            |_ui| {},
        );

        self.notifications.drawer_open = open;
        if mark_all_read {
            self.notifications.mark_all_read();
        }
        if clear_all {
            self.notifications.clear_all();
        }
        if let Some(id) = mark_read_id {
            self.notifications.mark_read(id);
        }
        if let Some(id) = dismiss_id {
            self.notifications.dismiss(id);
        }
        if let Some(txt) = copy_text {
            ctx.copy_text(txt);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn notification_state_bounds_and_unread_tracking() {
        let mut st = NotificationCenterState::default();
        let id1 = st.push(
            NotificationLevel::Info,
            NotificationCategory::System,
            "Saved config".into(),
        );
        let id2 = st.push(
            NotificationLevel::Error,
            NotificationCategory::Download,
            "Download error: timeout".into(),
        );
        assert_eq!(st.unread_count(), 2);
        assert_eq!(st.highest_unread_level(), Some(NotificationLevel::Error));

        st.mark_read(id2);
        assert_eq!(st.unread_count(), 1);
        assert_eq!(st.highest_unread_level(), Some(NotificationLevel::Info));

        st.mark_all_read();
        assert_eq!(st.unread_count(), 0);
        assert_eq!(st.highest_unread_level(), None);

        st.dismiss(id1);
        assert_eq!(st.entries.len(), 1);

        for i in 0..(MAX_NOTIFICATIONS + 25) {
            st.push(
                NotificationLevel::Info,
                NotificationCategory::System,
                format!("msg {i}"),
            );
        }
        assert_eq!(st.entries.len(), MAX_NOTIFICATIONS);
    }

    #[test]
    fn notification_filtering_and_meta_inference() {
        let mut st = NotificationCenterState::default();
        st.push(
            NotificationLevel::Error,
            NotificationCategory::Download,
            "HF download failed: 404".into(),
        );
        st.push(
            NotificationLevel::Info,
            NotificationCategory::Server,
            "Instance :8080 started".into(),
        );

        st.filter = NotificationFilter::Errors;
        assert_eq!(st.filtered_ids().len(), 1);

        st.filter = NotificationFilter::Server;
        assert_eq!(st.filtered_ids().len(), 1);

        st.filter = NotificationFilter::All;
        st.search = "404".into();
        assert_eq!(st.filtered_ids().len(), 1);

        assert_eq!(
            infer_notification_meta("Download error: HTTP 500"),
            (NotificationLevel::Error, NotificationCategory::Download)
        );
        assert_eq!(
            infer_notification_meta("Benchmark complete!"),
            (NotificationLevel::Success, NotificationCategory::Benchmark)
        );
        assert_eq!(
            infer_notification_meta("Download cancelled"),
            (NotificationLevel::Warning, NotificationCategory::Download)
        );
    }
}
