#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod benchmark;
mod cli;
mod gguf;
mod hardware;
mod hf;
mod model;
mod opencode;
mod server;
mod skills;
mod store;
mod ui;
mod updater;

use eframe::egui;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc;
use ui::{AppCommand, HardwareEvent, LlamaLauncherApp};

fn load_app_icon() -> egui::IconData {
    const ICON_RGBA: &[u8] = include_bytes!("../assets/icon_64.rgba");
    egui::IconData {
        rgba: ICON_RGBA.to_vec(),
        width: 64,
        height: 64,
    }
}

fn main() -> eframe::Result<()> {
    // Headless MCP stdio mode for Llama Chat `/prompt` integration:
    // `llama-launcher --mcp-skills --live` (or `--skills plan,grill-me`)
    let cli_args: Vec<String> = std::env::args().collect();
    if cli_args.iter().any(|a| a == "--mcp-skills") {
        let live_mode = cli_args.iter().any(|a| a == "--live");
        let filter = cli_args
            .windows(2)
            .find(|w| w[0] == "--skills")
            .map(|w| {
                w[1].split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>()
            });
        skills::run_mcp_skills_stdio(live_mode, filter.as_deref());
        return Ok(());
    }

    // Headless CLI companion mode: `list`, `status`, `launch <query>`, `stop <port|all>`, `help`
    if let Some(code) = cli::try_run_cli(&cli_args) {
        std::process::exit(code);
    }

    let config = store::load_config();

    // Lean 2-thread Tokio runtime for all async I/O, process monitoring, and benchmarks
    let rt = Arc::new(
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("Failed to start tokio runtime"),
    );

    let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel::<AppCommand>();
    let (exit_tx, mut exit_rx) = mpsc::unbounded_channel::<(u16, String)>();
    let (srv_tx, srv_rx) = mpsc::channel(512);
    let (bench_tx, bench_rx) = mpsc::unbounded_channel();
    let (hw_tx, hw_rx) = mpsc::channel(32);

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 720.0])
            .with_min_inner_size([920.0, 600.0])
            .with_title("llama-launcher — GGUF Profile Manager & Optimizer")
            .with_icon(load_app_icon()),
        ..Default::default()
    };

    eframe::run_native(
        "llama-launcher",
        native_options,
        Box::new(move |cc| {
            ui::theme::apply_liquid_glass_theme(&cc.egui_ctx);
            let egui_ctx = cc.egui_ctx.clone();

            // 1. Spawn InstanceManager actor + startup re-attach for detached servers
            let initial_exe = config.llama_server_path.clone();
            let hw_tx_dev = hw_tx.clone();
            let ctx_mgr = egui_ctx.clone();
            rt.spawn(async move {
                let ctx_rep = ctx_mgr.clone();
                let mut mgr = server::InstanceManager::new(srv_tx, exit_tx, move || {
                    ctx_rep.request_repaint()
                });
                mgr.reattach_detached().await;

                // Initial device & build check
                let devs = hardware::list_llama_devices(&initial_exe).await;
                let build = updater::detect_local_build(&initial_exe).await;
                let _ = hw_tx_dev.try_send(HardwareEvent::Devices(devs));
                let _ = hw_tx_dev.try_send(HardwareEvent::LocalBuild(build));
                ctx_mgr.request_repaint();

                loop {
                    tokio::select! {
                        Some((port, reason)) = exit_rx.recv() => {
                            mgr.handle_process_exit(port, reason);
                        }
                        cmd_opt = cmd_rx.recv() => {
                            let Some(cmd) = cmd_opt else { break; };
                            match cmd {
                                AppCommand::Launch {
                                    llama_exe,
                                    model,
                                    profile,
                                    mode,
                                    webui_config_path,
                                    mcp_config_path,
                                } => {
                                    if let Err(e) = mgr
                                        .launch(
                                            &llama_exe,
                                            &model,
                                            &profile,
                                            mode,
                                            webui_config_path.as_deref(),
                                            mcp_config_path.as_deref(),
                                        )
                                        .await
                                    {
                                        mgr.emit_error(e);
                                    }
                                }
                                AppCommand::Stop { port } => {
                                    let _ = mgr.stop(port);
                                }
                                AppCommand::StopAll { done } => {
                                    mgr.stop_all();
                                    if let Some(tx) = done {
                                        let _ = tx.send(());
                                    }
                                }
                                AppCommand::RefreshDevices { llama_exe } => {
                                    let devs = hardware::list_llama_devices(&llama_exe).await;
                                    let build = updater::detect_local_build(&llama_exe).await;
                                    let _ = hw_tx_dev.try_send(HardwareEvent::Devices(devs));
                                    let _ = hw_tx_dev.try_send(HardwareEvent::LocalBuild(build));
                                    ctx_mgr.request_repaint();
                                }
                                AppCommand::ShutdownManaged => {
                                    mgr.shutdown_managed_only();
                                    break;
                                }
                            }
                        }
                    }
                }
            });

            // 2. Spawn low-frequency GPU VRAM + System RAM poller (every 2.5s; only repaints on change)
            let ctx_hw = egui_ctx.clone();
            rt.spawn(async move {
                let mut last_gpu_sig: Option<Vec<u32>> = None;
                let mut last_ram_used: Option<u64> = None;
                let mut interval = tokio::time::interval(Duration::from_millis(2500));
                loop {
                    interval.tick().await;
                    let gpus = hardware::query_gpus().await;
                    let ram = hardware::query_system_ram();
                    let gpu_sig: Vec<u32> = gpus.iter().map(|g| g.used_mib).collect();
                    let ram_used = ram.as_ref().map(|r| r.used_mib / 64); // bucket to 64 MiB to avoid jitter repaints
                    let mut changed = false;
                    if last_gpu_sig.as_ref() != Some(&gpu_sig) {
                        last_gpu_sig = Some(gpu_sig);
                        let _ = hw_tx.try_send(HardwareEvent::Gpus(gpus));
                        changed = true;
                    }
                    if last_ram_used != ram_used {
                        last_ram_used = ram_used;
                        let _ = hw_tx.try_send(HardwareEvent::Ram(ram));
                        changed = true;
                    }
                    if changed {
                        ctx_hw.request_repaint();
                    }
                }
            });

            Ok(Box::new(LlamaLauncherApp::new(
                config, rt, cmd_tx, srv_rx, bench_tx, bench_rx, hw_rx, egui_ctx,
            )))
        }),
    )
}
