use crate::hardware::{self, GpuInfo, LlamaCapabilities};
use crate::magnitude::MagnitudeCapabilities;
use crate::model::{AppConfig, ModelEntry, LaunchProfile, RuntimeBackend};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadinessStatus {
    Ready,
    OptionalMissing,
    Blocking,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadinessAction {
    None,
    DownloadLlamaCpp,
    DownloadMagnitude,
    OpenSettings,
}

#[derive(Debug, Clone)]
pub struct ReadinessItem {
    pub id: &'static str,
    pub label: &'static str,
    pub category: &'static str,
    pub status: ReadinessStatus,
    pub detail: String,
    pub action: ReadinessAction,
}

#[derive(Debug, Clone, Default)]
pub struct ReadinessReport {
    pub items: Vec<ReadinessItem>,
}

impl ReadinessReport {
    pub fn has_blocking(&self) -> bool {
        self.items.iter().any(|i| i.status == ReadinessStatus::Blocking)
    }

    pub fn has_required_startup_issue(&self) -> bool {
        self.items
            .iter()
            .any(|i| i.status == ReadinessStatus::Blocking && i.id == "llama_server")
    }

    pub fn summary_badge(&self) -> &'static str {
        if self.has_blocking() {
            "Setup Required"
        } else if self
            .items
            .iter()
            .any(|i| i.status == ReadinessStatus::OptionalMissing)
        {
            "Ready (Optional Missing)"
        } else {
            "All Ready"
        }
    }
}

/// Pure, testable evaluator checking all runtimes, engines, CLIs, shared libs, tools, and active model files.
pub fn evaluate_readiness(
    cfg: &AppConfig,
    llama_caps: &LlamaCapabilities,
    mag_caps: &MagnitudeCapabilities,
    gpus: &[GpuInfo],
    target_runtime: Option<RuntimeBackend>,
    selected_model: Option<(&ModelEntry, &LaunchProfile)>,
    running_ports: &[u16],
) -> ReadinessReport {
    let mut items = Vec::new();

    // 1. llama-server CLI & Capabilities
    let llama_exe = hardware::resolve_executable(&cfg.llama_server_path);
    let llama_required = target_runtime != Some(RuntimeBackend::Magnitude);
    match &llama_exe {
        Some(path) => {
            let cap_note = if llama_caps.probed {
                "probed"
            } else {
                "not probed yet"
            };
            items.push(ReadinessItem {
                id: "llama_server",
                label: "llama-server CLI",
                category: "Runtime",
                status: ReadinessStatus::Ready,
                detail: format!("{} ({cap_note})", path.display()),
                action: ReadinessAction::None,
            });
        }
        None => {
            items.push(ReadinessItem {
                id: "llama_server",
                label: "llama-server CLI",
                category: "Runtime",
                status: if llama_required {
                    ReadinessStatus::Blocking
                } else {
                    ReadinessStatus::OptionalMissing
                },
                detail: format!("Not found at '{}' or on PATH.", cfg.llama_server_path.display()),
                action: ReadinessAction::DownloadLlamaCpp,
            });
        }
    }

    // 2. llama-bench Tool (Optional)
    let bench_exe =
        hardware::find_sibling_llama_bench(&cfg.llama_server_path, cfg.llama_bench_path.as_deref());
    items.push(match bench_exe {
        Some(p) => ReadinessItem {
            id: "llama_bench",
            label: "llama-bench Tool",
            category: "Tools",
            status: ReadinessStatus::Ready,
            detail: p.display().to_string(),
            action: ReadinessAction::None,
        },
        None => ReadinessItem {
            id: "llama_bench",
            label: "llama-bench Tool",
            category: "Tools",
            status: ReadinessStatus::OptionalMissing,
            detail: "Optional — used for fast raw-kernel benchmark sweeps (falls back to HTTP sweep).".to_string(),
            action: ReadinessAction::DownloadLlamaCpp,
        },
    });

    // 3. GPU & Shared Runtime Libraries
    let gpu_detail = if !gpus.is_empty() {
        format!(
            "{} GPU(s) detected: {}",
            gpus.len(),
            gpus.iter()
                .map(|g| format!("{} ({} MiB)", g.name, g.total_mib))
                .collect::<Vec<_>>()
                .join(", ")
        )
    } else {
        "No dedicated GPU detected (CPU mode available).".to_string()
    };
    let lib_note = check_runtime_libs_note(llama_exe.as_deref());
    items.push(ReadinessItem {
        id: "gpu_libs",
        label: "GPU & Runtime Libraries",
        category: "Libraries",
        status: ReadinessStatus::Ready,
        detail: if lib_note.is_empty() {
            gpu_detail
        } else {
            format!("{gpu_detail} | {lib_note}")
        },
        action: ReadinessAction::None,
    });

    // 4. Magnitude CLI + Engine (`magnitude` & `magnitude-acn`)
    let mag_required = target_runtime == Some(RuntimeBackend::Magnitude);
    let mag_status = if mag_caps.installed && mag_caps.engine_present {
        let ver = mag_caps.version.as_deref().unwrap_or("installed");
        let fam = if mag_caps.supported_families.is_empty() {
            String::new()
        } else {
            format!(", {} families", mag_caps.supported_families.len())
        };
        let guard = if crate::magnitude::has_auto_update_disabled_config() {
            "auto-update off"
        } else {
            "default config"
        };
        ReadinessItem {
            id: "magnitude",
            label: "Magnitude CLI + Engine",
            category: "Runtime",
            status: ReadinessStatus::Ready,
            detail: format!("{ver} ({guard}{fam})"),
            action: ReadinessAction::None,
        }
    } else if mag_caps.installed && !mag_caps.engine_present {
        ReadinessItem {
            id: "magnitude",
            label: "Magnitude CLI + Engine",
            category: "Runtime",
            status: if mag_required {
                ReadinessStatus::Blocking
            } else {
                ReadinessStatus::OptionalMissing
            },
            detail: "CLI found, but sibling magnitude-acn engine binary is missing.".to_string(),
            action: ReadinessAction::DownloadMagnitude,
        }
    } else {
        ReadinessItem {
            id: "magnitude",
            label: "Magnitude CLI + Engine",
            category: "Runtime",
            status: if mag_required {
                ReadinessStatus::Blocking
            } else {
                ReadinessStatus::OptionalMissing
            },
            detail: "Optional (~140–160 MB) — enables dynamic VRAM/RAM/SSD expert streaming for oversized MoEs."
                .to_string(),
            action: ReadinessAction::DownloadMagnitude,
        }
    };
    items.push(mag_status);

    // 5. Storage / Models Directory & Active Model Files
    let dir_ok = cfg.models_dir.exists() && cfg.models_dir.is_dir();
    items.push(ReadinessItem {
        id: "models_dir",
        label: "Models Directory",
        category: "Storage",
        status: if dir_ok {
            ReadinessStatus::Ready
        } else {
            ReadinessStatus::OptionalMissing
        },
        detail: if dir_ok {
            cfg.models_dir.display().to_string()
        } else {
            format!("{} (does not exist yet)", cfg.models_dir.display())
        },
        action: if dir_ok {
            ReadinessAction::None
        } else {
            ReadinessAction::OpenSettings
        },
    });

    if let Some((model, profile)) = selected_model {
        let mut missing = Vec::new();
        if !model.gguf_path.exists() {
            missing.push(format!("GGUF: {}", model.gguf_path.display()));
        }
        if let Some(ref mm) = profile.params.mmproj_path {
            if !mm.exists() {
                missing.push(format!("mmproj: {}", mm.display()));
            }
        }
        if let Some(ref dm) = profile.params.draft_model_path {
            if !dm.exists() {
                missing.push(format!("draft: {}", dm.display()));
            }
        }
        items.push(ReadinessItem {
            id: "active_model_files",
            label: "Active Model Files",
            category: "Storage",
            status: if missing.is_empty() {
                ReadinessStatus::Ready
            } else {
                ReadinessStatus::Blocking
            },
            detail: if missing.is_empty() {
                format!("{} ready", model.name)
            } else {
                format!("Missing: {}", missing.join(", "))
            },
            action: ReadinessAction::None,
        });

        if target_runtime == Some(RuntimeBackend::Magnitude) && model.gguf_path.exists() {
            let kind = hardware::detect_storage_kind(&model.gguf_path);
            items.push(ReadinessItem {
                id: "model_storage_speed",
                label: "Model Storage Speed",
                category: "Storage",
                status: if kind.is_slow() {
                    ReadinessStatus::OptionalMissing
                } else {
                    ReadinessStatus::Ready
                },
                detail: if kind.is_slow() {
                    format!(
                        "{} detected — move GGUF to NVMe/SSD for usable Magnitude expert streaming.",
                        kind.label()
                    )
                } else {
                    format!(
                        "{} — suitable for Magnitude SSD expert streaming.",
                        kind.label()
                    )
                },
                action: ReadinessAction::None,
            });
        }
    }

    // 6. External Magnitude Daemon Conflict Check (:10100)
    let mag_port = crate::magnitude::MAGNITUDE_PORT;
    if mag_caps.serve_running && !running_ports.contains(&mag_port) {
        items.push(ReadinessItem {
            id: "magnitude_port_conflict",
            label: "Port 10100 (Magnitude)",
            category: "Ports",
            status: if mag_required {
                ReadinessStatus::Blocking
            } else {
                ReadinessStatus::OptionalMissing
            },
            detail: "External Magnitude app/daemon is already running on :10100. Quit it before launching via llama-launcher.".to_string(),
            action: ReadinessAction::None,
        });
    }

    ReadinessReport { items }
}

fn check_runtime_libs_note(llama_exe: Option<&Path>) -> String {
    let Some(dir) = llama_exe.and_then(hardware::executable_dir) else {
        return String::new();
    };
    let mut found = Vec::new();
    if let Ok(entries) = std::fs::read_dir(dir) {
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().to_ascii_lowercase();
            #[cfg(windows)]
            let is_lib = name.starts_with("cudart64")
                || name.starts_with("cublas64")
                || name.starts_with("ggml")
                || name.starts_with("llama.dll");
            #[cfg(not(windows))]
            let is_lib = (name.starts_with("libllama.") || name.starts_with("libggml."))
                && (name.contains(".so") || name.contains(".dylib"));
            if is_lib {
                found.push(name);
            }
        }
    }
    if found.is_empty() {
        String::new()
    } else {
        format!("{} runtime lib(s) beside binary", found.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store;

    #[test]
    fn evaluates_blocking_vs_optional_correctly() {
        let mut cfg = store::seed_default_config();
        cfg.llama_server_path = std::path::PathBuf::from("/nonexistent/llama-server-xyz");
        let llama_caps = LlamaCapabilities::default();
        let mag_missing = MagnitudeCapabilities::default();

        // Missing llama-server is Blocking for LlamaServer target
        let r = evaluate_readiness(
            &cfg,
            &llama_caps,
            &mag_missing,
            &[],
            Some(RuntimeBackend::LlamaServer),
            None,
            &[],
        );
        assert!(r.has_blocking());
        assert!(r.has_required_startup_issue());
        let mag_item = r.items.iter().find(|i| i.id == "magnitude").unwrap();
        assert_eq!(mag_item.status, ReadinessStatus::OptionalMissing);
        let bench_item = r.items.iter().find(|i| i.id == "llama_bench").unwrap();
        assert_eq!(bench_item.status, ReadinessStatus::OptionalMissing);

        // Missing magnitude is Blocking when targeting Magnitude
        let r_mag = evaluate_readiness(
            &cfg,
            &llama_caps,
            &mag_missing,
            &[],
            Some(RuntimeBackend::Magnitude),
            None,
            &[],
        );
        let mag_item2 = r_mag.items.iter().find(|i| i.id == "magnitude").unwrap();
        assert_eq!(mag_item2.status, ReadinessStatus::Blocking);
        let llama_item2 = r_mag.items.iter().find(|i| i.id == "llama_server").unwrap();
        assert_eq!(llama_item2.status, ReadinessStatus::OptionalMissing);
    }
}
