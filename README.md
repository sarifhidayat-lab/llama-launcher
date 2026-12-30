<div align="center">
  <img src="assets/icon.png" alt="llama-launcher icon" width="96" height="96" />
  <h1>llama-launcher</h1>
  <p><strong>Lightweight native Rust GUI launcher, Hugging Face GGUF catalog, benchmark optimizer, skill manager, and CLI companion for <code>llama-server</code>.</strong></p>
  <p>Built with <code>eframe</code>/<code>egui</code> in a Visual Studio 2026 Fluent Dark layout — runs natively on Windows, Linux, and macOS.</p>
</div>

---

## Screenshots

### 1. Models Workspace (Aligned Collapsible Cards)
![llama-launcher Models workspace](assets/screenshots/models.png)

*Main **Models** workspace featuring dockable **Models Explorer** & **Output** tool windows (with collapsed icon rails and persistent layout), **Profile Editor** with GGUF v2/v3 header bar, **Auto-Configure**, OpenCode live sync badge, and pixel-aligned Visual Studio collapsible parameter cards.*

### 2. Models Workspace (Running `:8080`)
![llama-launcher running llama-server](assets/screenshots/running.png)

*Live server view while `llama-server` runs detached on `:8080`: running status bar (`Running 1 llama-server instance(s)`), quick **Chat** & **Stop** toolbar controls, **Check Skills** verifier, `/slots` KV telemetry (`Slots 0/1 | KV 0/65536 (0%)`), live streaming logs, and real-time VRAM load (`7717/8188 MiB`).*

### 3. Hugging Face GGUF Catalog & Parallel Resumable Downloader
![llama-launcher Hugging Face Catalog](assets/screenshots/catalog.png)

*Integrated **Catalog** workspace with live Hugging Face GGUF search, sort & category filters, detected host spec (`Host: 8.0 GB VRAM | 64 GB RAM`), **`Fits My PC`** recommender, color-coded **Full GPU / Partial GPU / Too Large** badges, right-edge **Model Details** slide-over drawer (quant selector, Markdown/table README preview), and multi-connection (`1x / 2x / 4x / 8x`) crash-resumable downloads.*

### 4. Split Skills Workspace (Local Skills | Online Skills)
![llama-launcher Skills Catalog](assets/screenshots/skills.png)

*Side-by-side **Local Skills** and **Online Skills** card grids with category filter pills, **Active on Launch** bar, 1-click **Verify Loaded** 4-layer checker, multi-target install (**OpenCode**, **Claude Code**, **Antigravity**, **Cursor**), live GitHub skill registries (`Anthropic`, `Vercel`, `Microsoft`, `GitHub Search`), and **Open MCP Market** + Quick URL import.*

### 5. Benchmark Optimizer
![llama-launcher Benchmark Optimizer](assets/screenshots/benchmark.png)

*Deterministic sweep presets (**Quick Smart Sweep** / **Full Sweep**), asymmetric KV cache testing (`Q8K/Q4V`), MTP speculation comparison, uBatch tuning, and multi-K prompt fill (`2K/8K/16K`).*

### 6. Settings & `llama.cpp` Binary Downloader
![llama-launcher Settings workspace](assets/screenshots/settings.png)

*Uniform full-width collapsible cards for the `llama-server` build selector, dynamic `ggml-org/llama.cpp` GitHub prerelease binary downloader (pattern-matched across OS/backend/arch with automatic `cudart` pairing), paths/tokens, parallel HF connections, and local data paths.*

---

## Features

### Visual Studio 2026 Fluent Dark Workspace
- **Dockable Tool Windows**: Pin, unpin (auto-hide into sleek vector icon rails), float, close, and drag-and-drop reposition **Models Explorer** and **Output** — with immediate atomic persistence (`layout.json`) and **Save Current Layout as Default**.
- **Four Clean Workspaces**: Equal-width top-level tabs for **Models**, **Skills**, **Catalog**, and **Settings**.
- **Right-Edge Slide-Over Drawers**: Consistent full-height drawers with dimmed backdrop scrim (`Esc` / click-outside to close), sticky headers, and pinned bottom action bars for **Model Details**, **Skill Details**, and **Skill Loaded Checker**.
- **Live Dynamic Status Bar**: Shifts color by IDE state (`#007ACC` Ready, `#68217A` Running, `#CA5100` Busy/Downloading) with multi-GPU VRAM (`nvidia-smi`) and System RAM meters.

### Hugging Face GGUF Catalog & Parallel Resumable Downloader
- **Live Hub Search & Host-Spec Recommendations**: Browse trending/most-downloaded/recent GGUF models with automatic `PARAMS` (`35B-A3B`, `9B`, `7B`), `ARCH`, and `CAPABILITIES` (`Vision`, `Tool Use`, `Reasoning`, `Coding`, `MoE`) extraction, **`Fits My PC`** filtering, and automatic optimal quantization recommendation for your GPU VRAM + System RAM.
- **Parallel Chunked Resumable Engine**: Uses HTTP `Range` requests across `1x / 2x / 4x / 8x` parallel workers writing to pre-allocated `.part` files with crash-safe `.dlstate.json` persistence, ETag validation across restarts, **Pause / Resume / Cancel**, segmented chunk progress bars, live `MB/s` & `ETA`, paired `mmproj` support, and automatic model scanning on completion.
- **Clean Native README Renderer**: Strips YAML frontmatter, HTML tags, and author promo bars while natively rendering headings, callouts, fenced code blocks, and striped Markdown tables.

### Model & Profile Management
- **Smart GGUF Scanner & Drag-and-Drop**: Scans directories recursively, deduplicates split shards (`-00001-of-NNNNN.gguf`), and automatically pairs `mmproj` vision adapters.
- **Pure-Rust GGUF v2/v3 Header Parser**: Reads architecture, quantization, layer count, max context, MoE, and MTP metadata directly from the file — with 1-click **Auto-Configure**.
- **Full Modern `llama-server` Controls**: Context, batch/ubatch, flash attention, KV cache quantization, MoE/tensor offload (`-ncmoe`, `-ot`), `--mmproj`, `--cache-reuse`, `-fit on`, `--no-mmap`, `--mlock`, threading (`-t`/`-tb`), device/split (`-dev`/`-sm`/`-ts`), speculative decoding (`--spec-type`, `-md`, `-ngld`), and real-time validation warnings.
- **Detached & Managed Launch Modes**: Keep `llama-server` alive across launcher restarts (**Detached**) or close it with the GUI (**Managed**), with OS PID-reuse protection on re-attach.

### Split Skills Manager, Online Discovery & 4-Layer Verifier
- **Local Skills (Left)**: Starter workflows (`/plan`, `/grill-me`, `/compact`, `/goal`, `/learn`, `/egm`, `local-coding-agent`), decoupled global **Active on Launch**, multi-target install (**OpenCode**, **Claude Code**, **Antigravity**, **Cursor**), and universal Import/Export (`SKILL.md`, `.mdc`, Open WebUI JSON, Plugin Bundles).
- **Online Skills (Right)**: Browse and 1-click install from `Anthropic Skills`, `Vercel Agent Skills`, `Microsoft Skills`, or live `GitHub Search` with category filters, plus **Open MCP Market** + Quick URL paste import.
- **4-Layer Skill Loaded Checker**: Verify with 1 click (from **Skills → Verify Loaded** or **Output → Check Skills**) across Active Catalog, live `llama-server` `/props` `webui_settings.systemMessage`, live MCP `--mcp-skills --live` `prompts/list`, and target filesystem sync — with 1-click **Resync Missing**.

### Benchmark Optimizer, OpenCode Sync & `llama.cpp` Downloader
- **Benchmark Optimizer**: Deterministic sweeps (`temp=0`, `seed=42`, `Q8K/Q4V`, MTP, `2K/8K/16K`) with live progress and VRAM-safe winner ranking.
- **OpenCode Live Sync**: Multi-port safe register/unregister with live `[OC]` badges.
- **Dynamic `llama.cpp` Binary Downloader**: Fetches the newest `ggml-org/llama.cpp` build with prebuilt platform assets (`bNNNNN` prereleases), dynamically parses `*-bin-<os>[-<variant>]-<arch>` variants, and auto-pairs matching `cudart` archives.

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
| `store.json` | Saved models, launch profiles, active skills, installations, and settings |
| `layout.json` / `layout_default.json` | Saved dock/pin/size window layout and user-defined default layout |
| `downloads.json` | Persistent Hugging Face download queue & resume metadata |
| `running.json` | Registry of active managed/detached `llama-server` PIDs and ports |
| `logs/port-<N>.log` | Per-port stdout/stderr logs tailed asynchronously by the Output console |
| `binaries/` | Downloaded `llama-server` builds managed by the built-in updater |

---

## Project Structure

```text
src/
├── main.rs            # Entrypoint, icon loading, Tokio runtime, CLI/MCP dispatch
├── cli.rs             # Headless CLI companion (list, status, launch, stop)
├── hf.rs              # Hugging Face GGUF catalog, host-fit recommender & parallel resumable downloader
├── model.rs           # Config, ModelEntry, LaunchProfile, ServerParams, CLI arg builder
├── store.rs           # Atomic JSON persistence, GGUF scanner, shard & mmproj pairing
├── gguf.rs            # Pure-Rust GGUF v2/v3 header parser & Auto-Configure
├── server.rs          # InstanceManager, log tailer, /health & /slots polling, PID guards
├── benchmark.rs       # Deterministic benchmark sweep runner & VRAM-safe ranking
├── hardware.rs        # GPU VRAM (nvidia-smi), device listing, System RAM telemetry
├── opencode.rs        # Safe multi-port opencode.json register/unregister
├── skills.rs          # Skill catalog, online GitHub discovery, 4-layer verifier & MCP stdio server
├── updater.rs         # Dynamic llama.cpp GitHub release downloader & cudart pairing
└── ui/
    ├── mod.rs         # Top-level shell, menus, toolbar, Settings cards, status bar
    ├── dock.rs        # Dockable/pinnable/floating/drag-and-drop tool window engine & vector icon rails
    ├── theme.rs       # Visual Studio 2026 Fluent Dark palette & right-edge slide-over drawer
    ├── sidebar.rs     # Models Explorer tree
    ├── editor.rs      # Profile Editor with pixel-aligned collapsible cards & GGUF Auto-Configure
    ├── hf_view.rs     # Hugging Face Catalog grid, Model Details drawer & Downloads manager
    ├── benchmark_view.rs # Benchmark sweep UI & live progress table
    ├── console.rs     # Streaming Output console, /slots telemetry & Check Skills trigger
    └── skills_view.rs # Split Local/Online Skills card grids, Skill Details & Checker drawers
assets/
├── icon.svg / icon.png / icon.ico / icon_64.rgba
└── screenshots/
    ├── models.png
    ├── running.png
    ├── catalog.png
    ├── skills.png
    ├── benchmark.png
    └── settings.png
```
