#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod benchmark;
mod cli;
mod clients;
mod gguf;
mod hardware;
mod hf;
mod magnitude;
mod model;
mod opencode;
mod proxy;
mod readiness;
mod server;
mod skills;
mod store;
mod tray;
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

    // Headless CLI companion mode: `list`, `status`, `launch <query>`, `stop <port|all>`, `router`, `help`
    if let Some(code) = cli::try_run_cli(&cli_args) {
        std::process::exit(code);
    }

    let config = store::load_config();

    // 4-thread Tokio runtime so proxy streaming, log tailing, and downloads never starve
    let rt = Arc::new(
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(4)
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

            // Helper to probe devices, build number, and CLI capabilities off the main command loop
            let spawn_binary_probe =
                |rt_handle: &Arc<tokio::runtime::Runtime>,
                 exe: std::path::PathBuf,
                 tx: mpsc::Sender<HardwareEvent>,
                 ctx: egui::Context| {
                    rt_handle.spawn(async move {
                        let (devs, build, caps) = tokio::join!(
                            hardware::list_llama_devices(&exe),
                            updater::detect_local_build(&exe),
                            hardware::probe_llama_capabilities(&exe),
                        );
                        let _ = tx.try_send(HardwareEvent::Devices(devs));
                        let _ = tx.try_send(HardwareEvent::LocalBuild(build));
                        let _ = tx.try_send(HardwareEvent::Capabilities(caps));
                        ctx.request_repaint();
                    });
                };

            // Initial non-blocking probe
            spawn_binary_probe(
                &rt,
                config.llama_server_path.clone(),
                hw_tx.clone(),
                egui_ctx.clone(),
            );
            {
                let mag_override = config.magnitude_path.clone();
                let tx_mag = hw_tx.clone();
                let ctx_mag = egui_ctx.clone();
                rt.spawn(async move {
                    let exe = magnitude::detect_magnitude_binary(mag_override.as_deref());
                    let caps = magnitude::probe_magnitude(exe.as_deref()).await;
                    let _ = tx_mag.try_send(HardwareEvent::MagnitudeCaps(caps));
                    ctx_mag.request_repaint();
                });
            }

            // 1. Spawn InstanceManager actor + startup re-attach for detached servers
            let hw_tx_dev = hw_tx.clone();
            let ctx_mgr = egui_ctx.clone();
            let rt_for_probe = rt.clone();
            rt.spawn(async move {
                let ctx_rep = ctx_mgr.clone();
                let mut mgr = server::InstanceManager::new(srv_tx, exit_tx, move || {
                    ctx_rep.request_repaint()
                });
                mgr.reattach_detached().await;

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
                                    caps,
                                } => {
                                    if let Err(e) = mgr
                                        .launch(
                                            &llama_exe,
                                            &model,
                                            &profile,
                                            mode,
                                            webui_config_path.as_deref(),
                                            mcp_config_path.as_deref(),
                                            Some(&caps),
                                        )
                                        .await
                                    {
                                        mgr.emit_error(e);
                                    }
                                }
                                AppCommand::LaunchMagnitude {
                                    mag_exe,
                                    model,
                                    profile,
                                    mode,
                                } => {
                                    if let Err(e) = mgr
                                        .launch_magnitude(&mag_exe, &model, &profile, mode)
                                        .await
                                    {
                                        mgr.emit_error(e);
                                    }
                                }
                                AppCommand::Stop { port } => {
                                    let _ = mgr.stop_async(port).await;
                                }
                                AppCommand::StopAll { done } => {
                                    mgr.stop_all();
                                    if let Some(tx) = done {
                                        let _ = tx.send(());
                                    }
                                }
                                AppCommand::RefreshDevices { llama_exe } => {
                                    let tx = hw_tx_dev.clone();
                                    let ctx = ctx_mgr.clone();
                                    rt_for_probe.spawn(async move {
                                        let (devs, build, caps) = tokio::join!(
                                            hardware::list_llama_devices(&llama_exe),
                                            updater::detect_local_build(&llama_exe),
                                            hardware::probe_llama_capabilities(&llama_exe),
                                        );
                                        let _ = tx.try_send(HardwareEvent::Devices(devs));
                                        let _ = tx.try_send(HardwareEvent::LocalBuild(build));
                                        let _ = tx.try_send(HardwareEvent::Capabilities(caps));
                                        ctx.request_repaint();
                                    });
                                }
                                AppCommand::RefreshMagnitude { mag_override } => {
                                    let tx = hw_tx_dev.clone();
                                    let ctx = ctx_mgr.clone();
                                    rt_for_probe.spawn(async move {
                                        let exe = magnitude::detect_magnitude_binary(
                                            mag_override.as_deref(),
                                        );
                                        let caps = magnitude::probe_magnitude(exe.as_deref()).await;
                                        let _ = tx.try_send(HardwareEvent::MagnitudeCaps(caps));
                                        ctx.request_repaint();
                                    });
                                }
                                AppCommand::ShutdownManaged { done } => {
                                    mgr.shutdown_managed_only();
                                    if let Some(tx) = done {
                                        let _ = tx.send(());
                                    }
                                    break;
                                }
                            }
                        }
                    }
                }
            });

            // 2. Spawn on-demand hardware & Hybrid Offload telemetry poller.
            // Performs ONE startup snapshot (GPU + RAM), then sleeps at 0% CPU on `Notify`
            // whenever the Resource Monitor is closed/hidden/off.
            let monitor_active = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let monitor_interval_ms = Arc::new(std::sync::atomic::AtomicU64::new(
                config.monitor_interval_ms.clamp(1000, 10_000),
            ));
            let monitor_notify = Arc::new(tokio::sync::Notify::new());
            let monitor_pid = Arc::new(std::sync::atomic::AtomicU32::new(0));
            let monitor_mag_target: Arc<
                std::sync::Mutex<Option<(std::path::PathBuf, Option<String>, u64)>>,
            > = Arc::new(std::sync::Mutex::new(None));

            let ctx_hw = egui_ctx.clone();
            let mon_active = monitor_active.clone();
            let mon_interval = monitor_interval_ms.clone();
            let mon_notify = monitor_notify.clone();
            let mon_pid = monitor_pid.clone();
            let mon_mag = monitor_mag_target.clone();
            rt.spawn(async move {
                // One-shot startup snapshot for Status Bar, HF catalog & Auto-Configure
                let init_gpus = hardware::query_gpus().await;
                let init_ram = hardware::query_system_ram_async().await;
                let _ = hw_tx.try_send(HardwareEvent::Gpus(init_gpus));
                let _ = hw_tx.try_send(HardwareEvent::Ram(init_ram));
                ctx_hw.request_repaint();

                let mut prev_disk: Option<(hardware::DiskIoSample, std::time::Instant)> = None;
                let mut last_mag_query: Option<std::time::Instant> = None;

                loop {
                    if !mon_active.load(std::sync::atomic::Ordering::Acquire) {
                        prev_disk = None;
                        last_mag_query = None;
                        // Sleep indefinitely at 0% CPU until the monitor is opened & enabled
                        mon_notify.notified().await;
                        continue;
                    }

                    let pid = mon_pid.load(std::sync::atomic::Ordering::Acquire);
                    let gpus = hardware::query_gpus().await;
                    let ram = hardware::query_system_ram_async().await;
                    let now = std::time::Instant::now();
                    let disk_now = hardware::query_disk_io_counters();
                    let disk_rates = match (&prev_disk, &disk_now) {
                        (Some((p, pt)), Some(n)) => {
                            let elapsed = now.duration_since(*pt).as_secs_f32();
                            hardware::DiskIoRates::from_delta(*p, *n, elapsed)
                        }
                        _ => hardware::DiskIoRates::default(),
                    };
                    prev_disk = disk_now.map(|s| (s, now));
                    let proc_rss_mib = if pid > 0 {
                        hardware::query_process_rss_mib(pid)
                    } else {
                        None
                    };

                    // Throttled (>=3s) live Magnitude placement query when Magnitude is active
                    let mag_target = mon_mag.lock().ok().and_then(|g| g.clone());
                    let mag_placement = if let Some((exe, mid, total_mib)) = mag_target {
                        if last_mag_query
                            .is_none_or(|t| t.elapsed() >= Duration::from_secs(3))
                        {
                            last_mag_query = Some(std::time::Instant::now());
                            magnitude::query_live_placement(&exe, mid.as_deref(), total_mib).await
                        } else {
                            None
                        }
                    } else {
                        last_mag_query = None;
                        None
                    };

                    let _ = hw_tx.try_send(HardwareEvent::Telemetry {
                        gpus,
                        ram,
                        disk: disk_rates,
                        process_rss_mib: proc_rss_mib,
                        mag_placement,
                    });
                    ctx_hw.request_repaint();

                    let sleep_ms = mon_interval
                        .load(std::sync::atomic::Ordering::Acquire)
                        .clamp(1000, 10_000);
                    tokio::select! {
                        _ = tokio::time::sleep(Duration::from_millis(sleep_ms)) => {}
                        _ = mon_notify.notified() => {}
                    }
                }
            });

            Ok(Box::new(LlamaLauncherApp::new(
                config,
                rt,
                cmd_tx,
                srv_rx,
                bench_tx,
                bench_rx,
                hw_rx,
                egui_ctx,
                monitor_active,
                monitor_interval_ms,
                monitor_notify,
                monitor_pid,
                monitor_mag_target,
            )))
        }),
    )
}
