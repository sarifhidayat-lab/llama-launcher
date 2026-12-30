use crate::model::{AppConfig, LaunchMode, LaunchProfile, ModelEntry};
use crate::server::{self, InstanceManager};
use crate::{skills, store};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

/// Attach to parent console on Windows release builds (`windows_subsystem = "windows"`)
/// so CLI output prints cleanly in PowerShell/CMD when invoked from a terminal.
#[cfg(windows)]
fn attach_parent_console() {
    use windows_sys::Win32::System::Console::{AttachConsole, ATTACH_PARENT_PROCESS};
    unsafe {
        let _ = AttachConsole(ATTACH_PARENT_PROCESS);
    }
}

#[cfg(not(windows))]
fn attach_parent_console() {}

/// Handle headless CLI companion subcommands.
/// Returns `Some(exit_code)` when a CLI subcommand was matched, or `None` to launch the GUI.
pub fn try_run_cli(args: &[String]) -> Option<i32> {
    let first = args.get(1)?.as_str();
    match first {
        "help" | "-h" | "--help" => {
            attach_parent_console();
            print_help();
            Some(0)
        }
        "list" | "ls" => {
            attach_parent_console();
            Some(cmd_list())
        }
        "status" | "ps" => {
            attach_parent_console();
            Some(cmd_status())
        }
        "launch" | "start" => {
            attach_parent_console();
            Some(cmd_launch(&args[2..]))
        }
        "stop" | "kill" => {
            attach_parent_console();
            Some(cmd_stop(&args[2..]))
        }
        "router" | "proxy" => {
            attach_parent_console();
            Some(cmd_router(&args[2..]))
        }
        _ => None,
    }
}

fn print_help() {
    println!("llama-launcher — GGUF Profile Manager & Optimizer");
    println!();
    println!("Usage:");
    println!("  llama-launcher                           Launch GUI");
    println!("  llama-launcher list                      List configured models & profiles");
    println!("  llama-launcher status                    Show running llama-server instances");
    println!("  llama-launcher launch <query> [options]  Launch a model/profile detached");
    println!("  llama-launcher stop <port|all>           Stop running instance(s)");
    println!("  llama-launcher router [options]          Start headless Auto-Model Router proxy");
    println!("  llama-launcher --mcp-skills [--live]     Run headless MCP skills server (stdio)");
    println!();
    println!("Launch options:");
    println!("  --port <port>   Override the profile's port");
    println!("  --wait          Wait until /health responds (up to 120s)");
    println!();
    println!("Router options:");
    println!("  --port <port>         Listen port (default: configured router port, e.g. 8000)");
    println!("  --host <host>         Bind host (default: 127.0.0.1, or 0.0.0.0 for LAN)");
    println!("  --idle-unload <secs>  Auto-unload idle models after N seconds (0 = disabled)");
    println!("  --api-key <key>       Require Bearer / x-api-key authentication");
    println!();
    println!("Query matching:");
    println!("  Matches profile ID, model ID, profile name, model name, or alias (case-insensitive).");
}

fn cmd_list() -> i32 {
    let config = store::load_config();
    if config.models.is_empty() {
        println!("No models configured. Add models in the GUI first.");
        return 0;
    }

    println!("Configured models & profiles ({}):", config.models.len());
    for model in &config.models {
        println!("  {}", model.name);
        if model.profiles.is_empty() {
            println!("    (no profiles)");
            continue;
        }
        for p in &model.profiles {
            let active = model.active_profile_id.as_deref() == Some(p.id.as_str());
            let marker = if active { "*" } else { " " };
            let alias = if p.params.alias.trim().is_empty() {
                "-"
            } else {
                p.params.alias.as_str()
            };
            println!(
                "   {marker} {:<32}  port:{:<5}  ctx:{:<6}  alias:{}",
                p.name, p.params.port, p.params.context_size, alias
            );
        }
    }
    if !config.active_skills.is_empty() {
        println!();
        println!("Active skills on launch: {}", config.active_skills.join(", "));
    }
    0
}

fn build_runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("Failed to create tokio runtime")
}

fn cmd_status() -> i32 {
    let rt = build_runtime();
    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
        .unwrap_or_default();

    let records = store::load_running_records();
    let mut alive = Vec::new();
    let mut pruned = 0usize;

    rt.block_on(async {
        for rec in records {
            if !server::is_llama_server_pid(rec.pid) && rec.backend != crate::model::RuntimeBackend::Magnitude {
                pruned += 1;
                continue;
            }
            let healthy = if rec.backend == crate::model::RuntimeBackend::Magnitude {
                crate::magnitude::probe_magnitude_http(&http).await
            } else {
                server::probe_health(&http, &rec.host, rec.port).await
            };
            alive.push((rec, healthy));
        }
    });

    if pruned > 0 {
        let keep: Vec<_> = alive.iter().map(|(r, _)| r.clone()).collect();
        let _ = store::save_running_records(&keep);
    }

    if alive.is_empty() {
        println!("No running instances.");
        return 0;
    }

    println!("Running instances ({}):", alive.len());
    for (rec, healthy) in alive {
        let state = if healthy { "RUNNING" } else { "STARTING" };
        let engine = if rec.backend == crate::model::RuntimeBackend::Magnitude {
            "Magnitude"
        } else {
            "llama"
        };
        let host = server::local_connect_host(&rec.host);
        println!(
            "  [{state:<8}] [{engine:<9}] :{:<5} pid:{:<7} {:<24} {} ({})",
            rec.port,
            rec.pid,
            rec.alias,
            rec.profile_name,
            format!("http://{host}:{}", rec.port)
        );
    }
    0
}

fn cmd_launch(args: &[String]) -> i32 {
    let mut query: Option<String> = None;
    let mut port_override: Option<u16> = None;
    let mut wait_healthy = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--port" | "-p" => {
                let Some(val) = args.get(i + 1) else {
                    eprintln!("Error: --port requires a port number.");
                    return 2;
                };
                match val.parse::<u16>() {
                    Ok(p) if p > 0 => port_override = Some(p),
                    _ => {
                        eprintln!("Error: invalid port '{val}'.");
                        return 2;
                    }
                }
                i += 2;
            }
            "--wait" | "-w" => {
                wait_healthy = true;
                i += 1;
            }
            flag if flag.starts_with('-') => {
                eprintln!("Error: unknown flag '{flag}'.");
                return 2;
            }
            val => {
                if query.is_none() {
                    query = Some(val.to_string());
                } else {
                    query = Some(format!("{} {val}", query.unwrap()));
                }
                i += 1;
            }
        }
    }

    let Some(query) = query else {
        eprintln!("Error: missing profile/model query. Usage: llama-launcher launch <query>");
        return 2;
    };

    let config = store::load_config();
    let (model, profile) = match resolve_profile(&config, &query) {
        Ok(pair) => pair,
        Err(msg) => {
            eprintln!("Error: {msg}");
            return 1;
        }
    };

    let mut launch_profile = profile.clone();
    if let Some(p) = port_override {
        launch_profile.params.port = p;
    }
    let port = launch_profile.params.port;

    // Prepare active skills config files identically to the GUI
    let mcp_cfg = if config.enable_mcp_skills_injection {
        skills::write_llama_chat_mcp_config(port).ok()
    } else {
        None
    };
    let webui_cfg = if !config.active_skills.is_empty() {
        let selected: Vec<_> = skills::load_skills()
            .into_iter()
            .filter(|s| config.active_skills.iter().any(|slug| slug == &s.slug))
            .collect();
        if selected.is_empty() {
            None
        } else {
            skills::write_llama_chat_webui_config(port, &selected).ok()
        }
    } else {
        None
    };

    let rt = build_runtime();
    let result: Result<(bool, u16, crate::model::RuntimeBackend), String> = rt.block_on(async {
        let caps = crate::hardware::probe_llama_capabilities(&config.llama_server_path).await;
        let gguf_meta = crate::gguf::parse_gguf_metadata(&model.gguf_path).ok();
        let gpus = crate::hardware::query_gpus().await;
        let ram = crate::hardware::query_system_ram_async().await;
        let host_spec = crate::hf::HostSpec {
            vram_mib: crate::hardware::aggregate_gpu_vram(&gpus)
                .map(|g| g.total_mib)
                .unwrap_or(0),
            ram_mib: ram.map(|r| r.total_mib).unwrap_or(0),
        };
        let mag_exe_opt = crate::magnitude::detect_magnitude_binary(config.magnitude_path.as_deref());
        let mag_caps = crate::magnitude::probe_magnitude(mag_exe_opt.as_deref()).await;
        let resolved = crate::magnitude::resolve_runtime_backend(
            launch_profile.params.runtime,
            launch_profile.params.server_mode,
            gguf_meta.as_ref(),
            &model.name,
            model.size_bytes,
            host_spec,
            &mag_caps,
        );

        let (srv_tx, _srv_rx) = mpsc::channel(32);
        let (exit_tx, _exit_rx) = mpsc::unbounded_channel();
        let mut mgr = InstanceManager::new(srv_tx, exit_tx, || {});
        mgr.reattach_detached().await;

        let effective_port = if resolved.backend == crate::model::RuntimeBackend::Magnitude {
            let mag_exe = mag_exe_opt.ok_or_else(|| {
                "Magnitude CLI is not installed. Run the Pre-Run Readiness Check in the GUI or install Magnitude CLI.".to_string()
            })?;
            mgr.launch_magnitude(&mag_exe, model, &launch_profile, LaunchMode::Detached)
                .await?;
            crate::magnitude::MAGNITUDE_PORT
        } else {
            mgr.launch(
                &config.llama_server_path,
                model,
                &launch_profile,
                LaunchMode::Detached,
                webui_cfg.as_deref(),
                mcp_cfg.as_deref(),
                Some(&caps),
            )
            .await?;
            port
        };

        if wait_healthy && resolved.backend != crate::model::RuntimeBackend::Magnitude {
            let http = reqwest::Client::builder()
                .timeout(Duration::from_secs(2))
                .build()
                .unwrap_or_default();
            let host = server::local_connect_host(&launch_profile.params.host).to_string();
            let deadline = Instant::now() + Duration::from_secs(120);
            println!("Waiting for http://{host}:{effective_port}/health ...");
            while Instant::now() < deadline {
                if server::probe_health(&http, &host, effective_port).await {
                    return Ok((true, effective_port, resolved.backend));
                }
                tokio::time::sleep(Duration::from_millis(750)).await;
            }
            return Ok((false, effective_port, resolved.backend));
        }
        Ok((true, effective_port, resolved.backend))
    });

    match result {
        Ok((healthy, effective_port, backend)) => {
            let host = server::local_connect_host(&launch_profile.params.host);
            let url = if backend == crate::model::RuntimeBackend::Magnitude {
                format!("http://127.0.0.1:{effective_port}/inference/v1")
            } else {
                format!("http://{host}:{effective_port}")
            };
            println!(
                "Launched '{}' ({}) [{}] detached on {url}",
                model.name,
                launch_profile.name,
                backend.label()
            );
            if wait_healthy && !healthy {
                eprintln!("Warning: timed out waiting for /health after 120s (process still running).");
                return 1;
            }
            0
        }
        Err(e) => {
            eprintln!("Error: {e}");
            1
        }
    }
}

fn cmd_stop(args: &[String]) -> i32 {
    let Some(target) = args.first() else {
        eprintln!("Error: missing target. Usage: llama-launcher stop <port|all>");
        return 2;
    };

    let records = store::load_running_records();
    let stop_all = target.eq_ignore_ascii_case("all");
    let target_port: Option<u16> = if stop_all {
        None
    } else {
        match target.parse::<u16>() {
            Ok(p) => Some(p),
            Err(_) => {
                eprintln!("Error: invalid target '{target}'. Expected a port number or 'all'.");
                return 2;
            }
        }
    };

    let mut remaining = Vec::new();
    let mut stopped = 0usize;

    for rec in records {
        let alive = server::is_llama_server_pid(rec.pid);
        let should_stop = stop_all || target_port == Some(rec.port);
        if should_stop {
            if alive {
                server::terminate_pid(rec.pid);
                println!("Stopped port {} (pid {}, {})", rec.port, rec.pid, rec.alias);
                stopped += 1;
            }
        } else if alive {
            remaining.push(rec);
        }
    }

    let _ = store::save_running_records(&remaining);

    if stopped == 0 {
        if let Some(p) = target_port {
            println!("No running llama-server found on port {p}.");
        } else {
            println!("No running llama-server instances to stop.");
        }
    }
    0
}

fn cmd_router(args: &[String]) -> i32 {
    let config = store::load_config();
    let mut rcfg = config.router.clone();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--port" | "-p" => {
                let Some(val) = args.get(i + 1) else {
                    eprintln!("Error: --port requires a port number.");
                    return 2;
                };
                match val.parse::<u16>() {
                    Ok(p) if p > 0 => rcfg.port = p,
                    _ => {
                        eprintln!("Error: invalid port '{val}'.");
                        return 2;
                    }
                }
                i += 2;
            }
            "--host" => {
                let Some(val) = args.get(i + 1) else {
                    eprintln!("Error: --host requires a bind address.");
                    return 2;
                };
                rcfg.host = val.clone();
                i += 2;
            }
            "--idle-unload" => {
                let Some(val) = args.get(i + 1) else {
                    eprintln!("Error: --idle-unload requires seconds.");
                    return 2;
                };
                match val.parse::<u64>() {
                    Ok(s) => rcfg.idle_unload_secs = s,
                    Err(_) => {
                        eprintln!("Error: invalid --idle-unload '{val}'.");
                        return 2;
                    }
                }
                i += 2;
            }
            "--api-key" => {
                let Some(val) = args.get(i + 1) else {
                    eprintln!("Error: --api-key requires a value.");
                    return 2;
                };
                rcfg.api_key = val.clone();
                i += 2;
            }
            flag => {
                eprintln!("Error: unknown flag '{flag}'.");
                return 2;
            }
        }
    }

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .expect("Failed to create tokio runtime");

    rt.block_on(async move {
        let caps = crate::hardware::probe_llama_capabilities(&config.llama_server_path).await;
        let shared_cfg = std::sync::Arc::new(tokio::sync::RwLock::new(config));
        let shared_caps = std::sync::Arc::new(tokio::sync::RwLock::new(caps));
        let cancel = tokio_util::sync::CancellationToken::new();
        let (evt_tx, mut evt_rx) = mpsc::unbounded_channel();

        let printer = tokio::spawn(async move {
            while let Some(ev) = evt_rx.recv().await {
                match ev {
                    crate::proxy::RouterEvent::Started { addr } => {
                        println!("Auto-Model Router listening on http://{addr}/v1");
                    }
                    crate::proxy::RouterEvent::Swapping { alias } => {
                        println!("[router] Loading model '{alias}'...");
                    }
                    crate::proxy::RouterEvent::ActiveModel { alias, port, backend } => {
                        println!("[router] Active model '{alias}' [{}] on internal :{port}", backend.label());
                    }
                    crate::proxy::RouterEvent::IdleUnloaded { alias } => {
                        println!("[router] Unloaded idle model '{alias}'");
                    }
                    crate::proxy::RouterEvent::Error(e) => {
                        eprintln!("[router] Error: {e}");
                    }
                    crate::proxy::RouterEvent::Stopped => {
                        println!("[router] Stopped.");
                        break;
                    }
                }
            }
        });

        let cancel_sig = cancel.clone();
        tokio::spawn(async move {
            let _ = tokio::signal::ctrl_c().await;
            cancel_sig.cancel();
        });

        crate::proxy::run_router_server(
            shared_cfg,
            rcfg,
            shared_caps,
            cancel,
            evt_tx,
            std::sync::Arc::new(|| {}),
        )
        .await;
        let _ = printer.await;
    });
    0
}

/// Resolve a user query to a `(ModelEntry, LaunchProfile)` pair.
/// Priority:
/// 1. Exact profile ID or model ID (uses active profile for model ID)
/// 2. Exact case-insensitive match on profile name, alias, or model name
/// 3. Unique substring match on profile name, alias, or model name
pub fn resolve_profile<'a>(
    config: &'a AppConfig,
    query: &str,
) -> Result<(&'a ModelEntry, &'a LaunchProfile), String> {
    let q = query.trim();
    if q.is_empty() {
        return Err("Empty query.".to_string());
    }
    let ql = q.to_ascii_lowercase();

    // 1. Exact ID match
    for m in &config.models {
        for p in &m.profiles {
            if p.id == q {
                return Ok((m, p));
            }
        }
        if m.id == q {
            if let Some(p) = m.active_profile() {
                return Ok((m, p));
            }
        }
    }

    // 2. Exact case-insensitive match (profile name, alias, model name)
    let mut exact = Vec::new();
    for m in &config.models {
        for p in &m.profiles {
            if p.name.to_ascii_lowercase() == ql || p.params.alias.to_ascii_lowercase() == ql {
                exact.push((m, p));
            }
        }
        if m.name.to_ascii_lowercase() == ql {
            if let Some(p) = m.active_profile() {
                exact.push((m, p));
            }
        }
    }
    if exact.len() == 1 {
        return Ok(exact[0]);
    }
    if exact.len() > 1 {
        let names = exact
            .iter()
            .map(|(m, p)| format!("{} / {}", m.name, p.name))
            .collect::<Vec<_>>()
            .join(", ");
        return Err(format!("Ambiguous query '{q}'. Matches: {names}"));
    }

    // 3. Substring match on profile name, alias, or model name
    let mut fuzzy = Vec::new();
    for m in &config.models {
        let mut matched_profile = false;
        for p in &m.profiles {
            if p.name.to_ascii_lowercase().contains(&ql)
                || p.params.alias.to_ascii_lowercase().contains(&ql)
            {
                fuzzy.push((m, p));
                matched_profile = true;
            }
        }
        if !matched_profile && m.name.to_ascii_lowercase().contains(&ql) {
            if let Some(p) = m.active_profile() {
                fuzzy.push((m, p));
            }
        }
    }
    if fuzzy.len() == 1 {
        return Ok(fuzzy[0]);
    }
    if fuzzy.is_empty() {
        return Err(format!(
            "No model or profile matches '{q}'. Run `llama-launcher list` to see available entries."
        ));
    }
    let names = fuzzy
        .iter()
        .map(|(m, p)| format!("{} / {}", m.name, p.name))
        .collect::<Vec<_>>()
        .join(", ");
    Err(format!("Ambiguous query '{q}'. Matches: {names}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ServerParams;
    use std::path::PathBuf;

    fn sample_config() -> AppConfig {
        let mut p1_params = ServerParams::default();
        p1_params.alias = "qwen-fast".to_string();
        let p1 = LaunchProfile::new("OpenCode 64K Fast", p1_params);

        let mut p2_params = ServerParams::default();
        p2_params.alias = "qwen-safe".to_string();
        let p2 = LaunchProfile::new("Low-VRAM 32K", p2_params);

        let mut m = ModelEntry::new("Qwen3.5 9B", PathBuf::from("qwen.gguf"), 5_000_000_000);
        m.active_profile_id = Some(p1.id.clone());
        m.profiles = vec![p1, p2];

        AppConfig {
            llama_server_path: PathBuf::from("llama-server"),
            llama_bench_path: None,
            magnitude_path: None,
            llama_installations: Vec::new(),
            models_dir: PathBuf::from("."),
            opencode_config_path: PathBuf::from("opencode.json"),
            openwebui_url: "http://127.0.0.1:3000".to_string(),
            openwebui_api_key: String::new(),
            hf_token: String::new(),
            github_token: String::new(),
            hf_parallel_connections: 4,
            enable_mcp_skills_injection: true,
            minimize_to_tray: false,
            skip_prerun_check_on_startup: false,
            monitor_interval_ms: 2000,
            router: crate::model::RouterConfig::default(),
            active_skills: Vec::new(),
            default_launch_mode: LaunchMode::Detached,
            models: vec![m],
            selected_model_id: None,
        }
    }

    #[test]
    fn resolve_profile_matches_id_alias_name_and_model() {
        let cfg = sample_config();
        let m = &cfg.models[0];
        let p1 = &m.profiles[0];
        let p2 = &m.profiles[1];

        assert_eq!(resolve_profile(&cfg, &p2.id).unwrap().1.id, p2.id);
        assert_eq!(resolve_profile(&cfg, "qwen-safe").unwrap().1.id, p2.id);
        assert_eq!(resolve_profile(&cfg, "opencode 64k").unwrap().1.id, p1.id);
        assert_eq!(resolve_profile(&cfg, "qwen3.5").unwrap().1.id, p1.id);
        assert!(resolve_profile(&cfg, "nonexistent").is_err());
        assert!(resolve_profile(&cfg, "qwen-").is_err());
    }
}
