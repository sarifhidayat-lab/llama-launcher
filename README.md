<div align="center">
  <img src="assets/icon.png" alt="llama-launcher icon" width="96" height="96" />
  <h1>llama-launcher</h1>
  <p><strong>Lightweight native Rust GUI launcher, benchmark optimizer, skill manager, and CLI companion for <code>llama-server</code>.</strong></p>
  <p>Built with <code>eframe</code>/<code>egui</code> in a Visual Studio 2026 Fluent Dark layout — runs natively on Windows, Linux, and macOS.</p>
</div>

---

## Screenshots

### 1. Models Workspace (Idle)
![llama-launcher Models workspace](assets/screenshots/models.png)

*Main **Models** workspace with the dockable **Models Explorer**, **Profile Editor** (GGUF v2/v3 header bar, **Auto-Configure**, OpenCode live sync badge), dockable **Output** console, and real-time GPU VRAM / System RAM meters.*

### 2. Models Workspace (Running)
![llama-launcher running llama-server](assets/screenshots/running.png)

*Live server view while `llama-server` runs detached on `:8080`: running status bar (`Running 1 llama-server instance(s)`), quick **Chat** & **Stop** toolbar controls, `/slots` KV telemetry (`Slots 0/1 | KV 0/65536 (0%)`), live streaming `llama-server` logs, and real-time VRAM load (`7717/8188 MiB`).*

### 3. Benchmark Optimizer
![llama-launcher Benchmark Optimizer](assets/screenshots/benchmark.png)

*Deterministic sweep presets (**Quick Smart Sweep** / **Full Sweep**), asymmetric KV cache testing (`Q8K/Q4V`), MTP speculation comparison, uBatch tuning, and multi-K prompt fill (`2K/8K/16K`).*

### 4. Skills Catalog
![llama-launcher Skills Catalog](assets/screenshots/skills.png)

*Decoupled global **Skills** workspace with responsive card grid, search & category filters, **Active on Launch** bar, multi-target install selector (**OpenCode**, **Claude Code**, **Antigravity**, **Cursor**), and universal Import / Export.*

### 5. Skill Details Popup
![llama-launcher Skill Details popup](assets/screenshots/skill-details.png)

*Centered modal editor for inspecting and editing skill metadata, slash commands, Cursor globs, Markdown instructions, and performing **Update Installed**, **Uninstall**, **Export**, and **Delete** actions.*

### 6. Settings & `llama-server` Downloader
![llama-launcher Settings workspace](assets/screenshots/settings.png)

*Cross-platform `llama-server` build selector, GitHub Releases binary downloader, models directory, OpenCode/Open WebUI/Hugging Face configuration, and live local data path display.*

---

## Features

### Visual Studio 2026 Fluent Dark Workspace
- **Dockable Tool Windows**: Pin, unpin (auto-hide), float, close, and drag-and-drop reposition **Models Explorer** and **Output**.
- **Three Clean Workspaces**: Equal-width top-level tabs for **Models**, **Skills**, and **Settings**.
- **Live Status Bar**: Color-coded IDE state bar with multi-GPU VRAM (`nvidia-smi`) and System RAM utilization meters.
- **Native OS Typography & Rocket Icon**: Uses native system fonts and ships with an embedded cross-platform window/taskbar icon plus a multi-size Windows `.exe` icon (`16×16` to `256×256`).

### Model & Profile Management
- **Smart GGUF Scanner & Drag-and-Drop**: Scans directories recursively, deduplicates split shards (`-00001-of-NNNNN.gguf`), and automatically pairs `mmproj` vision adapters.
- **Pure-Rust GGUF v2/v3 Header Parser**: Reads architecture, quantization, layer count, max context, MoE, and MTP metadata directly from the file — with 1-click **Auto-Configure**.
- **Full Modern `llama-server` Controls**:
  - Context, batch/ubatch, flash attention, KV cache quantization (`F16`, `Q8_0`, `Q4_0`, etc.)
  - MoE & tensor offload (`-ncmoe`, `-ot`), `--mmproj`, `--cache-reuse`, `-fit on`, `--no-mmap`, `--mlock`
  - Threading (`-t`, `-tb`), device/split controls (`-dev`, `-sm`, `-ts`)
  - Speculative decoding (`--spec-type`, `-md`, `-ngld`, draft max)
  - Real-time validation warnings for conflicting flags (e.g., `-fa` / `-ctv` combinations)
- **Detached & Managed Launch Modes**: Keep `llama-server` alive across launcher restarts (**Detached**) or close it with the GUI (**Managed**). Re-attaches automatically on startup with OS PID-reuse protection.
- **Hugging Face Pull (`+ HF`)**: Download GGUF models directly into your models directory.
- **Export `.bat` & Copy CLI**: Generate reproducible launch scripts or copy the exact `llama-server` command line.

### Benchmark Optimizer
- Automated deterministic sweeps (`temp=0`, `seed=42`) covering asymmetric KV types (`Q8K/Q4V`), MTP settings, and multi-K prompt fill (`2K/8K/16K`).
- Live streaming progress and stderr output.
- Ranks winners prioritizing safe VRAM headroom against WDDM spill detection and stores the best profile metrics (`TG t/s`, `PP t/s`, `TTFT`, `VRAM free`, `MTP %`).

### Universal Skill & Plugin Catalog
- **Global & Decoupled**: Enable skills once in the **Skills** tab — active skills automatically load whenever **any** model starts.
- **Starter Workflows Included**: `/plan`, `/grill-me`, `/compact`, `/goal`, `/learn`, `/egm`, and `local-coding-agent`.
- **Responsive Card Grid & Details Popup**: Browse skills as clean cards and open a centered popup window for full editing, preview, install, and export actions.
- **Multi-Target Install**: Install to **OpenCode**, **Claude Code**, **Antigravity**, and **Cursor** (Global & Project targets).
- **Universal Import / Export**: Supports `SKILL.md`, Cursor `.mdc`, Open WebUI Prompts JSON, Plugin Bundles, folder import, and GitHub/raw URL import.
- **Live Llama Chat Integration**: Generates per-port `--webui-config-file` (injecting active skills into `systemMessage`) and wires a built-in headless MCP stdio server (`--mcp-skills --live`) for `/prompt` commands.

### OpenCode Live Sync
- 1-click **Register / Update OC / Unregister** directly inside the Profile Editor.
- Multi-port safe: preserves existing MCP servers and unrelated provider entries in `opencode.json`.
- Shows live `[OC]` badges right inside **Models Explorer**.

### Cross-Platform `llama-server` Selector & Downloader
- Manage multiple installed `llama-server` builds (CUDA, Vulkan, ROCm, SYCL, Metal, CPU) from the toolbar selector or **Settings**.
- Download official `llama.cpp` release binaries for Windows, Linux, and macOS (with automatic Windows `cudart` pairing).

---

## CLI Companion Mode

Run `llama-launcher` headlessly from any terminal for scripts, shortcuts, or automation. On Windows release builds, the CLI automatically attaches to the parent console so output prints directly in PowerShell/CMD.

```text
llama-launcher                           Launch GUI
llama-launcher list                      List configured models & profiles
llama-launcher status                    Show running llama-server instances
llama-launcher launch <query> [options]  Launch a model/profile detached
llama-launcher stop <port|all>           Stop running instance(s)
llama-launcher --mcp-skills [--live]     Run headless MCP skills server (stdio)
```

### Launch Options
| Flag | Description |
|---|---|
| `--port <port>` | Override the saved profile's port |
| `--wait` | Poll `http://<host>:<port>/health` until ready (up to 120s) |

### Examples
```powershell
# List all saved models, profiles, ports, and active skills
llama-launcher list

# Launch a profile by name, alias, model name, or ID and wait until healthy
llama-launcher launch qwen-fast --wait

# Launch on a custom port
llama-launcher launch "Optimal 64K" --port 8081

# Check running instances (auto-prunes dead PIDs)
llama-launcher status

# Stop one port or all managed/detached instances
llama-launcher stop 8080
llama-launcher stop all
```

*CLI `launch` generates the exact same `--webui-config-file` and `--mcp-servers-config` files as the GUI, and detached instances appear seamlessly in both `llama-launcher status` and the GUI **Output** console.*

---

## Building from Source

### Prerequisites
- [Rust](https://rustup.rs/) (stable, edition 2021)
- On Windows: MSVC Build Tools + Windows SDK (for `winresource` icon embedding)

### Commands
```bash
# Run unit tests
cargo test

# Build optimized release binary
cargo build --release
```

The release binary is output to `target/release/llama-launcher.exe` (Windows) or `target/release/llama-launcher` (Linux/macOS).

---

## Data & Configuration Paths

`llama-launcher` stores its state inside your OS local application data directory (`%LOCALAPPDATA%\local\llama-launcher\data` on Windows, `~/.local/share/llama-launcher` on Linux, `~/Library/Application Support/com.local.llama-launcher` on macOS):

| Path | Purpose |
|---|---|
| `store.json` | Saved models, launch profiles, active skills, installations, and settings |
| `running.json` | Registry of active managed/detached `llama-server` PIDs and ports |
| `logs/port-<N>.log` | Per-port stdout/stderr logs tailed asynchronously by the Output console |
| `binaries/` | Downloaded `llama-server` builds managed by the built-in updater |

---

## Project Structure

```text
src/
├── main.rs            # Entrypoint, icon loading, Tokio runtime, CLI/MCP dispatch
├── cli.rs             # Headless CLI companion (list, status, launch, stop)
├── model.rs           # Config, ModelEntry, LaunchProfile, ServerParams, CLI arg builder
├── store.rs           # Atomic JSON persistence, GGUF scanner, shard & mmproj pairing
├── gguf.rs            # Pure-Rust GGUF v2/v3 header parser & Auto-Configure
├── server.rs          # InstanceManager, log tailer, /health & /slots polling, PID guards
├── benchmark.rs       # Deterministic benchmark sweep runner & VRAM-safe ranking
├── hardware.rs        # GPU VRAM (nvidia-smi), device listing, System RAM telemetry
├── opencode.rs        # Safe multi-port opencode.json register/unregister
├── skills.rs          # Skill catalog, import/export, multi-target install, MCP stdio server
├── updater.rs         # Cross-platform llama.cpp release selector & downloader
└── ui/
    ├── mod.rs         # Top-level shell, menus, toolbar, status bar, state wiring
    ├── dock.rs        # Dockable/pinnable/floating/drag-and-drop tool window engine
    ├── theme.rs       # Visual Studio 2026 Fluent Dark palette & styling
    ├── sidebar.rs     # Models Explorer tree
    ├── editor.rs      # Profile Editor, GGUF bar, OpenCode sync, CLI/bat export
    ├── benchmark_view.rs # Benchmark sweep UI & live progress table
    ├── console.rs     # Streaming Output console & /slots telemetry
    └── skills_view.rs # Responsive Skills card grid & centered Details popup
assets/
├── icon.svg           # Vector source for the rocket application icon
├── icon.png           # 256×256 rendered PNG icon
├── icon.ico           # Multi-size Windows executable icon (16/32/48/256)
├── icon_64.rgba       # Raw 64×64 RGBA bitmap embedded for window/taskbar icon
└── screenshots/
    ├── models.png         # Models workspace (idle)
    ├── running.png        # Models workspace (llama-server running)
    ├── benchmark.png      # Benchmark Optimizer tab
    ├── skills.png         # Skills catalog card grid
    ├── skill-details.png  # Skill Details popup window
    └── settings.png       # Settings & llama-server downloader
```
