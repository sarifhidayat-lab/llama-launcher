use crate::hf::DownloadJobStatus;
use crate::store;
use crate::ui::hf_view::{format_bytes, format_eta, paint_segmented_progress_bar};
use crate::ui::{theme, LlamaLauncherApp, WorkspaceView};
use chrono::{DateTime, Local};
use eframe::egui;
use std::path::PathBuf;
use tokio_util::sync::CancellationToken;

pub const MAX_BINARY_DOWNLOAD_HISTORY: usize = 30;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryDownloadKind {
    LlamaServer,
    Magnitude,
}

impl BinaryDownloadKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::LlamaServer => "llama.cpp",
            Self::Magnitude => "Magnitude",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BinaryDownloadStatus {
    Downloading,
    Extracting,
    Completed,
    Failed(String),
    Cancelled,
}

impl BinaryDownloadStatus {
    pub fn is_active(&self) -> bool {
        matches!(self, Self::Downloading | Self::Extracting)
    }

    pub fn is_finished(&self) -> bool {
        matches!(self, Self::Completed | Self::Cancelled)
    }

    pub fn to_hf_bar_status(&self) -> DownloadJobStatus {
        match self {
            Self::Downloading | Self::Extracting => DownloadJobStatus::Downloading,
            Self::Completed => DownloadJobStatus::Completed,
            Self::Failed(e) => DownloadJobStatus::Failed(e.clone()),
            Self::Cancelled => DownloadJobStatus::Paused,
        }
    }
}

pub struct BinaryDownloadJob {
    pub id: u64,
    pub kind: BinaryDownloadKind,
    pub dedup_key: String,
    pub label: String,
    pub status: BinaryDownloadStatus,
    pub status_detail: String,
    pub downloaded: u64,
    pub total: u64,
    pub speed_bps: f64,
    pub chunk_ratios: Vec<f32>,
    pub connections: u8,
    pub started_at: DateTime<Local>,
    pub dest_path: Option<PathBuf>,
    pub cancel: Option<CancellationToken>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DownloadFilter {
    #[default]
    All,
    Active,
    PausedOrFailed,
    Completed,
}

impl DownloadFilter {
    pub const ALL: [Self; 4] = [
        Self::All,
        Self::Active,
        Self::PausedOrFailed,
        Self::Completed,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::Active => "Active",
            Self::PausedOrFailed => "Paused / Failed",
            Self::Completed => "Completed",
        }
    }

    pub fn matches_hf(self, status: &DownloadJobStatus) -> bool {
        match self {
            Self::All => true,
            Self::Active => {
                matches!(status, DownloadJobStatus::Downloading | DownloadJobStatus::Queued)
            }
            Self::PausedOrFailed => {
                matches!(status, DownloadJobStatus::Paused | DownloadJobStatus::Failed(_))
            }
            Self::Completed => matches!(status, DownloadJobStatus::Completed),
        }
    }

    pub fn matches_binary(self, status: &BinaryDownloadStatus) -> bool {
        match self {
            Self::All => true,
            Self::Active => status.is_active(),
            Self::PausedOrFailed => {
                matches!(
                    status,
                    BinaryDownloadStatus::Failed(_) | BinaryDownloadStatus::Cancelled
                )
            }
            Self::Completed => matches!(status, BinaryDownloadStatus::Completed),
        }
    }
}

impl LlamaLauncherApp {
    pub fn draw_downloads_manager_drawer(&mut self, ctx: &egui::Context) {
        if !self.downloads_drawer_open {
            return;
        }

        let mut open = self.downloads_drawer_open;
        let mut pause_hf_id: Option<String> = None;
        let mut resume_hf_id: Option<String> = None;
        let mut remove_hf_id: Option<String> = None;
        let mut cancel_bin_id: Option<u64> = None;
        let mut remove_bin_id: Option<u64> = None;
        let mut pause_all = false;
        let mut resume_all = false;
        let mut clear_completed = false;
        let mut open_folder: Option<PathBuf> = None;
        let mut nav_view: Option<WorkspaceView> = None;
        let mut new_conns: Option<u8> = None;
        let mut copy_error_log: Option<String> = None;

        let active_count = self.active_download_count();
        let total_speed_bps = self.aggregate_download_speed_bps();
        let total_jobs = self.binary_downloads.len() + self.hf_ui.jobs.len();
        let any_hf_active = self.hf_ui.jobs.iter().any(|j| {
            matches!(
                j.record.status,
                DownloadJobStatus::Downloading | DownloadJobStatus::Queued
            )
        });
        let any_hf_paused = self
            .hf_ui
            .jobs
            .iter()
            .any(|j| matches!(j.record.status, DownloadJobStatus::Paused));
        let any_completed = self
            .hf_ui
            .jobs
            .iter()
            .any(|j| matches!(j.record.status, DownloadJobStatus::Completed))
            || self.binary_downloads.iter().any(|b| b.status.is_finished());

        let cur_conns = self.config.hf_parallel_connections.clamp(1, 8);
        let models_dir = self.config.models_dir.clone();
        let binaries_dir = store::binaries_dir();

        theme::draw_side_drawer(
            ctx,
            "downloads_manager_drawer",
            theme::DrawerSide::Right,
            "Download Manager",
            &mut open,
            |ui| {
                ui.horizontal_wrapped(|ui| {
                    let speed_mb = total_speed_bps / (1024.0 * 1024.0);
                    let summary = if active_count > 0 {
                        format!("{active_count} active  |  {speed_mb:.1} MB/s  |  {total_jobs} total")
                    } else {
                        format!("{total_jobs} item(s)  |  Idle")
                    };
                    ui.weak(summary);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        egui::ComboBox::from_id_salt("dl_mgr_connections")
                            .width(74.0)
                            .selected_text(format!("{cur_conns}x chunks"))
                            .show_ui(ui, |ui| {
                                for n in [1u8, 2, 4, 6, 8] {
                                    if ui
                                        .selectable_label(cur_conns == n, format!("{n}x parallel"))
                                        .clicked()
                                    {
                                        new_conns = Some(n);
                                    }
                                }
                            });
                    });
                });
            },
            |ui| {
                // Filter tabs + bulk actions
                ui.horizontal_wrapped(|ui| {
                    for f in DownloadFilter::ALL {
                        ui.selectable_value(&mut self.downloads_filter, f, f.label());
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if any_completed && ui.small_button("Clear Completed").clicked() {
                            clear_completed = true;
                        }
                        if any_hf_paused && ui.small_button("Resume All").clicked() {
                            resume_all = true;
                        }
                        if any_hf_active && ui.small_button("Pause All").clicked() {
                            pause_all = true;
                        }
                    });
                });
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    if ui.small_button("Open Models Folder").clicked() {
                        open_folder = Some(models_dir.clone());
                    }
                    if ui.small_button("Open Binaries Folder").clicked() {
                        open_folder = Some(binaries_dir.clone());
                    }
                });
                ui.separator();

                let filter = self.downloads_filter;
                let visible_bins: Vec<usize> = self
                    .binary_downloads
                    .iter()
                    .enumerate()
                    .filter(|(_, b)| filter.matches_binary(&b.status))
                    .map(|(i, _)| i)
                    .collect();
                let visible_hfs: Vec<usize> = self
                    .hf_ui
                    .jobs
                    .iter()
                    .enumerate()
                    .filter(|(_, j)| filter.matches_hf(&j.record.status))
                    .map(|(i, _)| i)
                    .collect();

                if visible_bins.is_empty() && visible_hfs.is_empty() {
                    egui::Frame::new()
                        .fill(theme::VS_SURFACE)
                        .stroke(egui::Stroke::new(1.0, theme::VS_BORDER))
                        .corner_radius(6.0)
                        .inner_margin(egui::Margin::same(16))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            if total_jobs == 0 {
                                ui.weak(
                                    "No downloads yet. All Hugging Face GGUF models, llama.cpp builds, and Magnitude binaries download here with parallel multi-chunk acceleration.",
                                );
                                ui.add_space(8.0);
                                ui.horizontal_wrapped(|ui| {
                                    if ui.button("Browse HF Catalog").clicked() {
                                        nav_view = Some(WorkspaceView::Catalog);
                                    }
                                    if ui.button("Runtime Downloads (Settings)").clicked() {
                                        nav_view = Some(WorkspaceView::Settings);
                                    }
                                });
                            } else {
                                ui.weak("No downloads match the current filter.");
                            }
                        });
                    return;
                }

                // 1. Runtime Binary Downloads (llama.cpp & Magnitude)
                if !visible_bins.is_empty() {
                    ui.label(
                        egui::RichText::new("Runtime Binaries")
                            .color(theme::TEXT_SECONDARY)
                            .strong()
                            .small(),
                    );
                    ui.add_space(4.0);
                    for idx in visible_bins {
                        let job = &self.binary_downloads[idx];
                        let pct = match &job.status {
                            BinaryDownloadStatus::Completed => 1.0,
                            BinaryDownloadStatus::Extracting => 1.0,
                            _ if job.total > 0 => {
                                (job.downloaded as f64 / job.total as f64).clamp(0.0, 1.0) as f32
                            }
                            _ => 0.0,
                        };
                        let (status_txt, status_col) = match &job.status {
                            BinaryDownloadStatus::Downloading => {
                                (format!("{}x", job.connections), theme::ACCENT_BLUE)
                            }
                            BinaryDownloadStatus::Extracting => {
                                ("Extract".to_string(), theme::ACCENT_CYAN)
                            }
                            BinaryDownloadStatus::Completed => {
                                ("Done".to_string(), theme::ACCENT_GREEN)
                            }
                            BinaryDownloadStatus::Failed(_) => {
                                ("Failed".to_string(), theme::ACCENT_RED)
                            }
                            BinaryDownloadStatus::Cancelled => {
                                ("Cancelled".to_string(), theme::ACCENT_AMBER)
                            }
                        };

                        egui::Frame::new()
                            .fill(theme::VS_SURFACE)
                            .stroke(egui::Stroke::new(1.0, theme::VS_BORDER))
                            .corner_radius(5.0)
                            .inner_margin(egui::Margin::same(9))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.horizontal(|ui| {
                                    ui.colored_label(
                                        status_col,
                                        egui::RichText::new(format!("[{status_txt}]")).strong(),
                                    );
                                    ui.label(
                                        egui::RichText::new(job.kind.label())
                                            .color(theme::ACCENT_CYAN)
                                            .small(),
                                    );
                                    ui.label(
                                        egui::RichText::new(
                                            job.started_at.format("%H:%M:%S").to_string(),
                                        )
                                        .color(theme::TEXT_SECONDARY)
                                        .small()
                                        .monospace(),
                                    );
                                    ui.add(egui::Label::new(&job.label).truncate());
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if job.status.is_active() {
                                                if ui.small_button("Cancel").clicked() {
                                                    cancel_bin_id = Some(job.id);
                                                }
                                            } else {
                                                if ui.small_button("Remove").clicked() {
                                                    remove_bin_id = Some(job.id);
                                                }
                                                if let Some(ref p) = job.dest_path {
                                                    if ui.small_button("Folder").clicked() {
                                                        let dir = p
                                                            .parent()
                                                            .map(|d| d.to_path_buf())
                                                            .unwrap_or_else(|| p.clone());
                                                        open_folder = Some(dir);
                                                    }
                                                }
                                            }
                                        },
                                    );
                                });

                                ui.horizontal(|ui| {
                                    if !job.status_detail.is_empty() {
                                        ui.weak(&job.status_detail);
                                    }
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if matches!(
                                                job.status,
                                                BinaryDownloadStatus::Downloading
                                            ) {
                                                let mb_s = job.speed_bps / (1024.0 * 1024.0);
                                                let eta = if job.speed_bps > 1024.0
                                                    && job.total > job.downloaded
                                                {
                                                    let secs = ((job.total - job.downloaded) as f64
                                                        / job.speed_bps)
                                                        as u64;
                                                    format!(" | ETA {}", format_eta(secs))
                                                } else {
                                                    String::new()
                                                };
                                                ui.weak(format!("{mb_s:.1} MB/s{eta}"));
                                            }
                                            if job.total > 0 {
                                                ui.weak(format!(
                                                    "{} / {} ({:.0}%)",
                                                    format_bytes(job.downloaded),
                                                    format_bytes(job.total),
                                                    pct * 100.0
                                                ));
                                            }
                                        },
                                    );
                                });

                                // 1 dedicated progress bar per download (segmented multi-chunk)
                                ui.add_space(3.0);
                                paint_segmented_progress_bar(
                                    ui,
                                    &job.chunk_ratios,
                                    pct,
                                    &job.status.to_hf_bar_status(),
                                );

                                if let BinaryDownloadStatus::Failed(ref err) = job.status {
                                    ui.add_space(4.0);
                                    ui.horizontal(|ui| {
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::TOP),
                                            |ui| {
                                                if ui
                                                    .small_button("Copy Error")
                                                    .on_hover_text("Copy download error log to clipboard")
                                                    .clicked()
                                                {
                                                    copy_error_log = Some(format!(
                                                        "[{}] {} ({})\nError: {}",
                                                        job.kind.label(),
                                                        job.label,
                                                        job.started_at.format("%Y-%m-%d %H:%M:%S"),
                                                        err
                                                    ));
                                                }
                                                ui.with_layout(
                                                    egui::Layout::left_to_right(egui::Align::TOP),
                                                    |ui| {
                                                        ui.colored_label(theme::ACCENT_RED, err);
                                                    },
                                                );
                                            },
                                        );
                                    });
                                }
                            });
                        ui.add_space(6.0);
                    }
                }

                // 2. Hugging Face GGUF Model Downloads
                if !visible_hfs.is_empty() {
                    ui.label(
                        egui::RichText::new("Hugging Face Models")
                            .color(theme::TEXT_SECONDARY)
                            .strong()
                            .small(),
                    );
                    ui.add_space(4.0);
                    for idx in visible_hfs {
                        let job = &self.hf_ui.jobs[idx];
                        let rec = &job.record;
                        let pct = if rec.total_bytes > 0 {
                            (rec.downloaded_bytes as f64 / rec.total_bytes as f64).clamp(0.0, 1.0)
                                as f32
                        } else {
                            0.0
                        };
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

                        egui::Frame::new()
                            .fill(theme::VS_SURFACE)
                            .stroke(egui::Stroke::new(1.0, theme::VS_BORDER))
                            .corner_radius(5.0)
                            .inner_margin(egui::Margin::same(9))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.horizontal(|ui| {
                                    ui.colored_label(
                                        status_col,
                                        egui::RichText::new(format!("[{status_txt}]")).strong(),
                                    );
                                    let title = if !job.current_file_label.is_empty()
                                        && matches!(rec.status, DownloadJobStatus::Downloading)
                                    {
                                        format!("{} — {}", rec.repo_id, job.current_file_label)
                                    } else {
                                        format!("{} — {}", rec.repo_id, rec.display_name)
                                    };
                                    ui.add(egui::Label::new(title).truncate());

                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| match &rec.status {
                                            DownloadJobStatus::Downloading
                                            | DownloadJobStatus::Queued => {
                                                if ui.small_button("Cancel").clicked() {
                                                    remove_hf_id = Some(rec.id.clone());
                                                }
                                                if ui.small_button("Pause").clicked() {
                                                    pause_hf_id = Some(rec.id.clone());
                                                }
                                            }
                                            DownloadJobStatus::Paused
                                            | DownloadJobStatus::Failed(_) => {
                                                if ui.small_button("Delete").clicked() {
                                                    remove_hf_id = Some(rec.id.clone());
                                                }
                                                if ui.small_button("Resume").clicked() {
                                                    resume_hf_id = Some(rec.id.clone());
                                                }
                                            }
                                            DownloadJobStatus::Completed => {
                                                if ui.small_button("Remove").clicked() {
                                                    remove_hf_id = Some(rec.id.clone());
                                                }
                                                if ui.small_button("Folder").clicked() {
                                                    open_folder = Some(rec.dest_dir.clone());
                                                }
                                            }
                                        },
                                    );
                                });

                                ui.horizontal(|ui| {
                                    ui.weak(format!(
                                        "{} / {} ({:.0}%)",
                                        format_bytes(rec.downloaded_bytes),
                                        format_bytes(rec.total_bytes),
                                        pct * 100.0
                                    ));
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if matches!(rec.status, DownloadJobStatus::Downloading)
                                            {
                                                let mb_s = job.speed_bps / (1024.0 * 1024.0);
                                                let eta = if job.speed_bps > 1024.0
                                                    && rec.total_bytes > rec.downloaded_bytes
                                                {
                                                    let secs = ((rec.total_bytes
                                                        - rec.downloaded_bytes)
                                                        as f64
                                                        / job.speed_bps)
                                                        as u64;
                                                    format!(" | ETA {}", format_eta(secs))
                                                } else {
                                                    String::new()
                                                };
                                                ui.weak(format!("{mb_s:.1} MB/s{eta}"));
                                            }
                                        },
                                    );
                                });

                                // 1 dedicated progress bar per download (segmented multi-chunk)
                                ui.add_space(3.0);
                                paint_segmented_progress_bar(
                                    ui,
                                    &job.chunk_ratios,
                                    pct,
                                    &rec.status,
                                );

                                if let DownloadJobStatus::Failed(ref err) = rec.status {
                                    ui.add_space(4.0);
                                    ui.horizontal(|ui| {
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::TOP),
                                            |ui| {
                                                if ui
                                                    .small_button("Copy Error")
                                                    .on_hover_text("Copy download error log to clipboard")
                                                    .clicked()
                                                {
                                                    copy_error_log = Some(format!(
                                                        "[HF] {} — {}\nDest: {}\nError: {}",
                                                        rec.repo_id,
                                                        rec.display_name,
                                                        rec.dest_dir.display(),
                                                        err
                                                    ));
                                                }
                                                ui.with_layout(
                                                    egui::Layout::left_to_right(egui::Align::TOP),
                                                    |ui| {
                                                        ui.colored_label(theme::ACCENT_RED, err);
                                                    },
                                                );
                                            },
                                        );
                                    });
                                }
                            });
                        ui.add_space(6.0);
                    }
                }
            },
            |_ui| {},
        );

        self.downloads_drawer_open = open;

        if let Some(n) = new_conns {
            self.config.hf_parallel_connections = n;
            self.save_config_quiet();
        }
        if let Some(id) = pause_hf_id {
            self.pause_hf_download_job(&id);
        }
        if let Some(id) = resume_hf_id {
            self.resume_hf_download_job(&id);
        }
        if let Some(id) = remove_hf_id {
            self.cancel_and_remove_hf_download_job(&id);
        }
        if let Some(id) = cancel_bin_id {
            self.cancel_binary_download(id);
        }
        if let Some(id) = remove_bin_id {
            self.remove_binary_download(id);
        }
        if pause_all {
            self.pause_all_hf_downloads();
        }
        if resume_all {
            self.resume_all_hf_downloads();
        }
        if clear_completed {
            self.clear_completed_downloads();
        }
        if let Some(path) = open_folder {
            self.open_folder_in_explorer(&path);
        }
        if let Some(v) = nav_view {
            self.active_view = v;
            self.downloads_drawer_open = false;
        }
        if let Some(err_log) = copy_error_log {
            ctx.copy_text(err_log);
            self.set_toast("Copied download error log to clipboard");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn download_filter_matches_binary_and_hf_statuses() {
        assert!(DownloadFilter::Active.matches_binary(&BinaryDownloadStatus::Downloading));
        assert!(DownloadFilter::Active.matches_binary(&BinaryDownloadStatus::Extracting));
        assert!(!DownloadFilter::Active.matches_binary(&BinaryDownloadStatus::Completed));

        assert!(DownloadFilter::PausedOrFailed
            .matches_binary(&BinaryDownloadStatus::Failed("err".into())));
        assert!(DownloadFilter::PausedOrFailed.matches_binary(&BinaryDownloadStatus::Cancelled));
        assert!(DownloadFilter::Completed.matches_binary(&BinaryDownloadStatus::Completed));

        assert!(DownloadFilter::Active.matches_hf(&DownloadJobStatus::Downloading));
        assert!(DownloadFilter::Active.matches_hf(&DownloadJobStatus::Queued));
        assert!(DownloadFilter::PausedOrFailed.matches_hf(&DownloadJobStatus::Paused));
        assert!(DownloadFilter::Completed.matches_hf(&DownloadJobStatus::Completed));
    }
}
