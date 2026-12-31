<div align="center">
  <img src="assets/icon.png" alt="llama-launcher icon" width="96" height="96" />
  <h1>llama-launcher</h1>
  <p><strong>Lightweight native Rust GUI launcher, Hybrid Offload &amp; Magnitude runtime orchestrator, Hugging Face GGUF catalog, benchmark optimizer, skill manager, and CLI companion for <code>llama-server</code> &amp; <code>magnitude</code>.</strong></p>
  <p>Built with <code>eframe</code>/<code>egui</code> in a Visual Studio 2026 Fluent Dark layout — runs natively on Windows, Linux, and macOS.</p>
</div>

---

## Screenshots

### 1. Models Workspace (Auto-Runtime Selector & Collapsible Cards)
![llama-launcher Models workspace](assets/screenshots/models.png)

*Main **Models** workspace featuring dockable **Models Explorer** & **Output** tool windows, **Profile Editor** with **Auto-Runtime Selector** (`Auto → llama-server` or `Magnitude`), **Connect Client** drawer, GGUF v2/v3 header bar, **Auto-Configure**, live VRAM estimator, and pixel-aligned Visual Studio collapsible parameter cards.*

### 2. Running Server & Hybrid Offload Resource Monitor (`:8080`)
![llama-launcher running llama-server](assets/screenshots/running.png)

*Live server view while `llama-server` runs on `:8080`: dynamic purple running status bar (`Running 1 llama-server instance(s)`), quick **Chat** & **Stop** toolbar controls, `/slots` KV telemetry (`Slots 0/1 | KV 0/65536 (0%)`), streaming logs, and the on-demand **Hybrid Offload Monitor** showing per-model **VRAM / RAM / SSD** placement alongside live Task-Manager-style area charts.*

### 3. Hugging Face GGUF Catalog & Hybrid Offload Filter
![llama-launcher Hugging Face Catalog](assets/screenshots/catalog.png)

*Integrated **Catalog** workspace with live Hugging Face GGUF search, sort & category filters, detected host spec (`Host: 8.0 GB VRAM | 16 GB RAM`), **`Fits My PC`**, **`Hybrid Offload`**, and **`Full GPU`** filters, color-coded **Full GPU / Hybrid Offload (Magnitude) / Too Large** badges, right-edge **Model Details** slide-over drawer, and multi-connection (`1x / 2x / 4x / 8x`) crash-resumable downloads.*

### 4. Split Skills Workspace (Local Skills | Online Skills)
![llama-launcher Skills Catalog](assets/screenshots/skills.png)

*Side-by-side **Local Skills** and **Online Skills** card grids with category filter pills, **Active on Launch** bar, 1-click **Verify Loaded** 4-layer checker, multi-target install (**OpenCode**, **Claude Code**, **Antigravity**, **Cursor**), live GitHub skill registries (`Anthropic`, `Vercel`, `Microsoft`, `GitHub Search`), and **Open MCP Market** + Quick URL import.*

### 5. Benchmark Optimizer (`llama-bench` & Magnitude Sweeps)
![llama-launcher Benchmark Optimizer](assets/screenshots/benchmark.png)

*Deterministic sweep presets (**Quick Smart Sweep** / **Full Sweep**), fast raw-kernel **`llama-bench`** acceleration, asymmetric KV cache testing (`Q8K/Q4V`), **NgramCache** & **MTP** speculation comparison, uBatch tuning, multi-K prompt fill (`2K/8K/16K`), and **Magnitude** KV/context sweeps.*

### 6. Settings, Magnitude CLI Backend & Auto-Model Router
![llama-launcher Settings workspace](assets/screenshots/settings.png)

*Uniform full-width collapsible cards for the `llama-server` build selector & `llama-bench` detection, **Magnitude CLI + Engine** backend manager, dynamic `ggml-org/llama.cpp` GitHub release downloader, paths/tokens, parallel HF connections, and the embedded **Auto-Model Router** reverse proxy (`:8000`).*

### 7. Pre-Run Readiness Check
![llama-launcher Pre-Run Readiness Check](assets/screenshots/readiness.png)

*One-click environment check verifying `llama-server`, `llama-bench`, GPU & runtime libraries, **Magnitude CLI + Engine**, models directory, and active model files before launching — with direct **Download / Install CLI / Settings** actions for any missing component.*

---

## Features

### Dual-Runtime Orchestration (`llama-server` + `Magnitude` CLI)
- **Auto-Runtime Selector**: Automatically picks **`llama-server`** when a model fits in VRAM (or uses dense CPU offload) and switches to **`Magnitude` CLI** (`magnitude serve`) when a large MoE model exceeds VRAM and benefits from dynamic **VRAM / RAM / SSD** expert streaming — with manual per-profile override (`Auto` / `llama-server` / `Magnitude`).
- **Auto-Tuned Memory Reserves & Optimizations**: Scales Magnitude's VRAM/RAM headroom to your host spec, supports KV cache quantization (`Q8_0`/`Q4_0`/`F16`), flash attention, context length tuning, and NVMe/SSD storage speed checks before streaming weights.
- **VRAM Mutual Exclusion & Safe Swapping**: Prompts or stops conflicting GPU processes cleanly when switching between `llama-server` and `Magnitude`.
- **One-Click Pre-Run Readiness Check**: Verifies all required and optional runtimes, CLI tools, libraries, and model directories on startup or from the status bar.

### Auto-Model Router & Direct Client Integration
- **Embedded Auto-Model Router (`:8000/v1`)**: Unified OpenAI- and Anthropic-compatible reverse proxy that transparently routes requests across `llama-server` and `Magnitude` (translating `/v1/*` and `/v1/messages`, rewriting model IDs, enforcing optional API key auth, and auto-unloading idle backends).
- **Connect Client Drawer**: Ready-to-copy snippets for **OpenCode**, **Claude Code**, **Cline**, **Cursor**, **Open WebUI**, and `curl` — supporting both **Unified Auto-Model Router (`:8000`)** and **Direct-to-Backend** (`:8080` or Magnitude `:10100` for zero proxy hop).

### On-Demand Hybrid Offload Resource Monitor
- **Zero-Overhead When Off**: Background telemetry polling is completely paused (`0% CPU`) when the monitor panel is closed or toggled off, with configurable refresh intervals (`1s / 2s / 3s / 5s / 10s`).
- **Model Placement Breakdown**: Displays exactly how much of the active model is loaded in **VRAM**, **System RAM**, and **SSD** (parsed from `llama-server` buffer logs and `magnitude placement --json`), plus live Task-Manager-style GPU VRAM, System RAM, and Disk I/O area charts.

### Visual Studio 2026 Fluent Dark Workspace
- **Dockable Tool Windows**: Pin, unpin (auto-hide into vector icon rails), float, close, and drag-and-drop reposition **Models Explorer**, **Output**, and **Hybrid Offload Monitor** — with immediate atomic persistence (`layout.json`) and **Save Current Layout as Default**.
- **Four Clean Workspaces**: Equal-width top-level tabs for **Models**, **Skills**, **Catalog**, and **Settings**.
- **Right-Edge Slide-Over Drawers**: Consistent full-height drawers with dimmed backdrop scrim (`Esc` / click-outside to close) for **Model Details**, **Skill Details**, **Skill Loaded Checker**, and **Connect Client**.
- **Live Dynamic Status Bar**: Shifts color by IDE state (`#007ACC` Ready, `#68217A` Running, `#CA5100` Busy/Downloading) with multi-GPU VRAM, System RAM, Monitor toggle, and Readiness badge.

### Hugging Face GGUF Catalog & Parallel Resumable Downloader
- **Live Hub Search & Host-Spec Recommendations**: Browse trending/most-downloaded/recent GGUF models with automatic `PARAMS` (`35B-A3B`, `9B`, `7B`), `ARCH`, and `CAPABILITIES` (`Vision`, `Tool Use`, `Reasoning`, `Coding`, `MoE`) extraction, **`Fits My PC`** / **`Hybrid Offload`** / **`Full GPU`** filters, and automatic optimal quantization recommendation for your GPU VRAM + System RAM.
- **Parallel Chunked Resumable Engine**: Uses HTTP `Range` requests across `1x / 2x / 4x / 8x` parallel workers writing to pre-allocated `.part` files with crash-safe `.dlstate.json` persistence, ETag validation across restarts, **Pause / Resume / Cancel**, segmented chunk progress bars, live `MB/s` & `ETA`, paired `mmproj` support, and automatic model scanning on completion.
- **Clean Native README Renderer**: Strips YAML frontmatter, HTML tags, and author promo bars while natively rendering headings, callouts, fenced code blocks, and striped Markdown tables.

### Model & Profile Management
- **Smart GGUF Scanner & Drag-and-Drop**: Scans directories recursively, deduplicates split shards (`-00001-of-NNNNN.gguf`), and automatically pairs `mmproj` vision adapters.
- **Pure-Rust GGUF v2/v3 Header Parser**: Reads architecture, quantization, layer count, max context, MoE, and MTP metadata directly from the file — with 1-click **Auto-Configure** and real-time VRAM estimation.
- **Full Modern `llama-server` Controls**: Context, batch/ubatch, flash attention, KV cache quantization, MoE/tensor offload (`-ncmoe`, `-ot`), `--mmproj`, `--cache-reuse`, `-fit on`, `--no-mmap`, `--mlock`, threading (`-t`/`-tb`), device/split (`-dev`/`-sm`/`-ts`), speculative decoding (`--spec-type`, `-md`, `-ngld`), and real-time validation warnings.
- **Detached & Managed Launch Modes**: Keep `llama-server` alive across launcher restarts (**Detached**) or close it with the GUI (**Managed**), with OS PID-reuse protection on re-attach.

### Split Skills Manager, Online Discovery & 4-Layer Verifier
- **Local Skills (Left)**: Starter workflows (`/plan`, `/grill-me`, `/compact`, `/goal`, `/learn`, `/egm`, `local-coding-agent`), decoupled global **Active on Launch**, multi-target install (**OpenCode**, **Claude Code**, **Antigravity**, **Cursor**), and universal Import/Export (`SKILL.md`, `.mdc`, Open WebUI JSON, Plugin Bundles).
- **Online Skills (Right)**: Browse and 1-click install from `Anthropic Skills`, `Vercel Agent Skills`, `Microsoft Skills`, or live `GitHub Search` with category filters, plus **Open MCP Market** + Quick URL paste import.
- **4-Layer Skill Loaded Checker**: Verify with 1 click (from **Skills → Verify Loaded** or **Output → Check Skills**) across Active Catalog, live `llama-server` `/props` `webui_settings.systemMessage`, live MCP `--mcp-skills --live` `prompts/list`, and target filesystem sync — with 1-click **Resync Missing**.

### Benchmark Optimizer, OpenCode Sync & Binary Downloaders
- **Benchmark Optimizer**: Deterministic sweeps (`temp=0`, `seed=42`, `Q8K/Q4V`, MTP, NgramCache, `2K/8K/16K`), fast **`llama-bench`** raw-kernel sweeps, **Magnitude** KV/context sweeps, live progress, and VRAM-safe winner ranking.
- **OpenCode Live Sync**: Multi-port safe register/unregister with live `[OC]` badges.
- **Dynamic Binary Downloaders**: Fetches the newest `ggml-org/llama.cpp` release assets (with automatic `cudart` pairing) and installs/updates **Magnitude CLI + Engine** from GitHub Releases.

---

## CLI Companion Mode

Run `llama-launcher` headlessly from any terminal for scripts, shortcuts, or automation.

```text
llama-launcher                           Launch GUI
llama-launcher list                      List configured models & profiles
llama-launcher status                    Show running llama-server instances
llama-launcher launch <query> [options]  Launch a model/profile detached
llama-launcher stop <port|all>           Stop running instance(s)
llama-launcher --mcp-skills [--live]     Run headless MCP skills server (stdio)
```

### Examples
```powershell
llama-launcher list
llama-launcher launch qwen-fast --wait
llama-launcher launch "Optimal 64K" --port 8081
llama-launcher status
llama-launcher stop 8080
```

---

## Building from Source

### Prerequisites
- [Rust](https://rustup.rs/) (stable, edition 2021)
- On Windows: MSVC Build Tools + Windows SDK (for `winresource` icon embedding)

### Commands
```bash
cargo test
cargo build --release
```

---

## Data & Configuration Paths

Stored inside your OS local application data directory (`%LOCALAPPDATA%\local\llama-launcher\data` on Windows, `~/.local/share/llama-launcher` on Linux, `~/Library/Application Support/com.local.llama-launcher` on macOS):

| Path | Purpose |
|---|---|
| `store.json` | Saved models, launch profiles, active skills, installations, router, and settings |
| `layout.json` / `layout_default.json` | Saved dock/pin/size window layout and user-defined default layout |
| `downloads.json` | Persistent Hugging Face download queue & resume metadata |
| `running.json` | Registry of active managed/detached `llama-server` & `magnitude` PIDs and ports |
| `logs/port-<N>.log` | Per-port stdout/stderr logs tailed asynchronously by the Output console |
| `binaries/` | Downloaded `llama-server` and `magnitude` builds managed by the built-in updater |

---

## Project Structure

```text
src/
├── main.rs               # Entrypoint, icon loading, Tokio runtime, CLI/MCP dispatch
├── cli.rs                # Headless CLI companion (list, status, launch, stop)
├── clients.rs            # Client connection snippet generator (OpenCode, Claude Code, Cline, Cursor, etc.)
├── hf.rs                 # Hugging Face GGUF catalog, Hybrid Offload & host-fit recommender, resumable downloader
├── magnitude.rs          # Magnitude CLI/engine detection, auto-runtime selector, reserves & placement parser
├── model.rs              # Config, ModelEntry, LaunchProfile, ServerParams, CLI arg builder
├── proxy.rs              # Embedded Auto-Model Router reverse proxy (OpenAI & Anthropic path/model translation)
├── readiness.rs          # Pre-Run Readiness Check evaluator (runtimes, tools, GPU libs, storage)
├── store.rs              # Atomic JSON persistence, GGUF scanner, shard & mmproj pairing
├── gguf.rs               # Pure-Rust GGUF v2/v3 header parser, VRAM estimator & Auto-Configure
├── server.rs             # InstanceManager, log tailer, /health & /slots polling, PID guards
├── benchmark.rs          # Deterministic benchmark sweep runner (HTTP, llama-bench, Magnitude) & ranking
├── hardware.rs           # GPU VRAM, device listing, System RAM, Disk I/O & model placement breakdown
├── opencode.rs           # Safe multi-port opencode.json register/unregister
├── skills.rs             # Skill catalog, online GitHub discovery, 4-layer verifier & MCP stdio server
├── tray.rs               # Optional system tray integration
├── updater.rs            # Dynamic llama.cpp & Magnitude GitHub release downloader & cudart pairing
└── ui/
    ├── mod.rs            # Top-level app state, initialization & eframe::App shell
    ├── actions.rs        # Async task triggers & launch/benchmark/download workflows
    ├── events.rs         # Background event drain loop, monitor poller sync & drag-and-drop
    ├── top_bar.rs        # Menu bar, toolbar, first-run setup banner & dynamic status bar
    ├── workspace.rs      # Docked Models IDE workspace (rails, pinned groups, flyouts, floating windows)
    ├── modals.rs         # Pre-Run Readiness dialog & confirmation modals
    ├── monitor_view.rs   # On-demand Hybrid Offload Resource Monitor & batched area charts
    ├── settings_view.rs  # Settings cards (llama.cpp, Magnitude, paths/tokens, Auto-Model Router)
    ├── connect_drawer.rs # Right-edge Connect Client slide-over drawer (Router & Direct modes)
    ├── dock.rs           # Dockable/pinnable/floating/drag-and-drop tool window engine & vector icon rails
    ├── theme.rs          # Visual Studio 2026 Fluent Dark palette & right-edge slide-over drawer
    ├── sidebar.rs        # Models Explorer tree
    ├── editor.rs         # Profile Editor with Auto-Runtime Selector, Magnitude card & GGUF Auto-Configure
    ├── hf_view.rs        # Hugging Face Catalog grid, Model Details drawer & Downloads manager
    ├── benchmark_view.rs # Benchmark sweep UI & live progress table
    ├── console.rs        # Streaming Output console, /slots telemetry & Check Skills trigger
    └── skills_view.rs    # Split Local/Online Skills card grids, Skill Details & Checker drawers
assets/
├── icon.svg / icon.png / icon.ico / icon_64.rgba
└── screenshots/
    ├── models.png
    ├── running.png
    ├── catalog.png
    ├── skills.png
    ├── benchmark.png
    ├── settings.png
    └── readiness.png
```
