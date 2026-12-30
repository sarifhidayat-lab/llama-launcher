use crate::hardware;
use crate::model::{
    BenchmarkMetrics, FlashAttn, KvCacheType, LaunchProfile, ServerParams, SpecType,
};
use crate::server::probe_health;
use chrono::Utc;
use serde_json::json;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

pub const BENCH_TEMP_PORT: u16 = 18080;
pub const MIN_SAFE_FREE_VRAM_MIB: u32 = 300;
const HEALTH_TIMEOUT_SECS: u64 = 120;
const STDERR_RING_MAX: usize = 40;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

const CODE_SNIPPET: &str = r#"
class TaskScheduler:
    """Priority-based async task scheduler with retry and backoff support."""
    def __init__(self, max_workers: int = 4, default_timeout: float = 30.0):
        self.max_workers = max_workers
        self.default_timeout = default_timeout
        self.queue = []
        self.results = {}
        self.errors = {}

    def submit(self, task_id: str, fn, priority: int = 0, retries: int = 3):
        entry = {"id": task_id, "fn": fn, "priority": priority, "retries": retries, "attempts": 0}
        self.queue.append(entry)
        self.queue.sort(key=lambda x: x["priority"], reverse=True)
        return task_id

    def run_next(self):
        if not self.queue:
            return None
        entry = self.queue.pop(0)
        entry["attempts"] += 1
        try:
            res = entry["fn"]()
            self.results[entry["id"]] = res
            return res
        except Exception as exc:
            if entry["attempts"] < entry["retries"]:
                self.queue.append(entry)
            else:
                self.errors[entry["id"]] = str(exc)
            return None
"#;

/// Build a coding prompt scaled approximately to `target_k` thousand tokens (~10 modules ≈ 2K tokens).
pub fn build_coding_prompt(target_k: u32) -> String {
    let repeats = match target_k {
        0..=2 => 10,
        3..=8 => 40,
        _ => 80,
    };
    let mut s = String::from(
        "You are an expert Python engineer in OpenCode. Review these repository modules:\n\n",
    );
    for i in 1..=repeats {
        s.push_str(&format!("# --- module_{i}.py ---\n{CODE_SNIPPET}\n"));
    }
    s.push_str("\nWrite a clean, thread-safe refactored `TaskScheduler` using `heapq` and `threading.Lock` with exponential backoff metadata.");
    s
}

#[derive(Debug, Clone)]
pub struct BenchmarkGrid {
    pub ctx_32k: bool,
    pub ctx_48k: bool,
    pub ctx_64k: bool,
    pub kv_f16: bool,
    pub kv_q8: bool,
    pub kv_q8_q4: bool,
    pub kv_q4: bool,
    pub spec_none: bool,
    pub spec_mtp_3: bool,
    pub spec_mtp_5: bool,
    pub spec_mtp_7: bool,
    pub ub_512: bool,
    pub ub_1024: bool,
    pub max_gen_tokens: u32,
    pub prompt_target_k: u32,
}

impl Default for BenchmarkGrid {
    fn default() -> Self {
        Self::quick_preset()
    }
}

impl BenchmarkGrid {
    /// Focused sweep covering safe baseline (no MTP), asymmetric KV, and high-leverage knobs.
    pub fn quick_preset() -> Self {
        Self {
            ctx_32k: true,
            ctx_48k: false,
            ctx_64k: true,
            kv_f16: false,
            kv_q8: true,
            kv_q8_q4: true,
            kv_q4: false,
            spec_none: true,
            spec_mtp_3: false,
            spec_mtp_5: true,
            spec_mtp_7: false,
            ub_512: true,
            ub_1024: false,
            max_gen_tokens: 256,
            prompt_target_k: 2,
        }
    }

    pub fn full_preset() -> Self {
        Self {
            ctx_32k: true,
            ctx_48k: true,
            ctx_64k: true,
            kv_f16: true,
            kv_q8: true,
            kv_q8_q4: true,
            kv_q4: true,
            spec_none: true,
            spec_mtp_3: true,
            spec_mtp_5: true,
            spec_mtp_7: true,
            ub_512: true,
            ub_1024: true,
            max_gen_tokens: 256,
            prompt_target_k: 2,
        }
    }

    pub fn expand(&self, base: &ServerParams) -> Vec<(String, ServerParams)> {
        let mut ctxs = Vec::new();
        if self.ctx_32k {
            ctxs.push((32768u32, "32K"));
        }
        if self.ctx_48k {
            ctxs.push((49152u32, "48K"));
        }
        if self.ctx_64k {
            ctxs.push((65536u32, "64K"));
        }

        let mut kvs = Vec::new();
        if self.kv_f16 {
            kvs.push((KvCacheType::F16, KvCacheType::F16, "F16"));
        }
        if self.kv_q8 {
            kvs.push((KvCacheType::Q8_0, KvCacheType::Q8_0, "Q8"));
        }
        if self.kv_q8_q4 {
            kvs.push((KvCacheType::Q8_0, KvCacheType::Q4_0, "Q8K4V"));
        }
        if self.kv_q4 {
            kvs.push((KvCacheType::Q4_0, KvCacheType::Q4_0, "Q4"));
        }

        let mut specs = Vec::new();
        if self.spec_none {
            specs.push((SpecType::None, 0u32, "NoMTP"));
        }
        if self.spec_mtp_3 {
            specs.push((SpecType::DraftMtp, 3u32, "MTP3"));
        }
        if self.spec_mtp_5 {
            specs.push((SpecType::DraftMtp, 5u32, "MTP5"));
        }
        if self.spec_mtp_7 {
            specs.push((SpecType::DraftMtp, 7u32, "MTP7"));
        }

        let mut ubs = Vec::new();
        if self.ub_512 {
            ubs.push(512u32);
        }
        if self.ub_1024 {
            ubs.push(1024u32);
        }

        let mut out = Vec::new();
        for &(ctx, ctx_lbl) in &ctxs {
            for &(ctk, ctv, kv_lbl) in &kvs {
                for &(spec, nmax, spec_lbl) in &specs {
                    for &ub in &ubs {
                        let mut p = base.clone();
                        p.context_size = ctx;
                        p.parallel_slots = 1;
                        p.flash_attn = FlashAttn::On;
                        p.cache_type_k = ctk;
                        p.cache_type_v = ctv;
                        p.spec_type = spec;
                        p.spec_draft_n_max = nmax;
                        p.ubatch_size = ub;
                        let label = format!("{ctx_lbl}_{kv_lbl}_{spec_lbl}_ub{ub}");
                        out.push((label, p));
                    }
                }
            }
        }
        out
    }
}

#[derive(Debug, Clone)]
pub struct BenchmarkRunResult {
    pub label: String,
    pub params: ServerParams,
    pub status: BenchmarkRunStatus,
    pub metrics: Option<BenchmarkMetrics>,
    pub score: f64,
    pub stderr_tail: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BenchmarkRunStatus {
    Ok,
    LowVramHeadroom,
    Failed(String),
}

#[derive(Debug, Clone)]
pub enum BenchEvent {
    Started { total: usize },
    Progress {
        index: usize,
        total: usize,
        current_label: String,
    },
    LogLine(String),
    RowFinished(BenchmarkRunResult),
    Finished { cancelled: bool },
}

/// Rank results and return index of optimal config (prefers safe VRAM headroom >= 300 MiB).
pub fn score_and_pick_winner(results: &mut [BenchmarkRunResult]) -> Option<usize> {
    let max_tg = results
        .iter()
        .filter_map(|r| r.metrics.as_ref().map(|m| m.tg_tps))
        .fold(0.0_f64, f64::max)
        .max(1.0);
    let max_pp = results
        .iter()
        .filter_map(|r| r.metrics.as_ref().map(|m| m.pp_tps))
        .fold(0.0_f64, f64::max)
        .max(1.0);

    let mut best_safe: Option<(usize, f64)> = None;
    let mut best_any: Option<(usize, f64)> = None;

    for (idx, r) in results.iter_mut().enumerate() {
        let Some(m) = &r.metrics else {
            r.score = 0.0;
            continue;
        };
        let tg_norm = m.tg_tps / max_tg;
        let pp_norm = m.pp_tps / max_pp;
        let ctx_bonus = ((r.params.context_size as f64) / 65536.0).min(1.0) * 0.05;
        let spill_penalty = if m.vram_spill_suspected { 0.25 } else { 0.0 };
        let score = (0.70 * tg_norm + 0.30 * pp_norm + ctx_bonus - spill_penalty).max(0.0);
        r.score = score;

        if r.status == BenchmarkRunStatus::Ok && !m.vram_spill_suspected {
            if best_safe.map_or(true, |(_, s)| score > s) {
                best_safe = Some((idx, score));
            }
        }
        if best_any.map_or(true, |(_, s)| score > s) {
            best_any = Some((idx, score));
        }
    }

    best_safe.or(best_any).map(|(i, _)| i)
}

pub fn build_profile_from_winner(winner: &BenchmarkRunResult, target_port: u16) -> LaunchProfile {
    let mut params = winner.params.clone();
    params.port = target_port;
    let name = format!("Optimal {}", winner.label);
    let mut profile = LaunchProfile::new(name, params);
    profile.last_bench = winner.metrics.clone();
    profile.notes = format!("Auto-benchmarked winner (score {:.3})", winner.score);
    profile
}

fn summarize_stderr(lines: &VecDeque<String>) -> Option<String> {
    if lines.is_empty() {
        return None;
    }
    let joined = lines.iter().cloned().collect::<Vec<_>>().join("\n");
    Some(joined)
}

fn pick_error_line(lines: &VecDeque<String>) -> Option<String> {
    lines
        .iter()
        .rev()
        .find(|l| {
            let low = l.to_ascii_lowercase();
            low.contains("error")
                || low.contains("failed")
                || low.contains("invalid")
                || low.contains("unknown")
                || low.contains("out of memory")
        })
        .cloned()
        .or_else(|| lines.back().cloned())
}

fn detect_vram_spill(stderr_lines: &VecDeque<String>, expected_gpu_layers: i32) -> bool {
    if expected_gpu_layers <= 0 {
        return false;
    }
    for line in stderr_lines {
        let low = line.to_ascii_lowercase();
        if low.contains("offloaded") && low.contains("layers to gpu") {
            // e.g. "load_tensors: offloaded 24/33 layers to GPU"
            if let Some(after) = low.split("offloaded").nth(1) {
                let token = after.trim().split_whitespace().next().unwrap_or("");
                if let Some((got, total)) = token.split_once('/') {
                    if let (Ok(g), Ok(t)) = (got.parse::<i32>(), total.parse::<i32>()) {
                        if g < t && expected_gpu_layers >= t {
                            return true;
                        }
                    }
                }
            }
        }
        if low.contains("shared gpu memory") || low.contains("out of memory") {
            return true;
        }
    }
    false
}

pub async fn run_benchmark_sweep(
    llama_exe: PathBuf,
    model_path: PathBuf,
    base_params: ServerParams,
    grid: BenchmarkGrid,
    cancel: CancellationToken,
    tx: mpsc::UnboundedSender<BenchEvent>,
    repaint: impl Fn() + Send + Sync + 'static,
) {
    let repaint = Arc::new(repaint);
    let candidates = grid.expand(&base_params);
    let total = candidates.len();
    let _ = tx.send(BenchEvent::Started { total });
    let _ = tx.send(BenchEvent::LogLine(format!(
        "[bench] Starting sweep: {total} config(s) | prompt={}K | max_gen={} | port=:{BENCH_TEMP_PORT}",
        grid.prompt_target_k, grid.max_gen_tokens
    )));
    repaint();

    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(180))
        .build()
        .unwrap_or_default();
    let prompt = build_coding_prompt(grid.prompt_target_k);

    for (idx, (label, mut candidate)) in candidates.into_iter().enumerate() {
        if cancel.is_cancelled() {
            let _ = tx.send(BenchEvent::LogLine("[bench] Cancelled by user.".into()));
            let _ = tx.send(BenchEvent::Finished { cancelled: true });
            repaint();
            return;
        }

        let _ = tx.send(BenchEvent::Progress {
            index: idx + 1,
            total,
            current_label: label.clone(),
        });
        let _ = tx.send(BenchEvent::LogLine(format!(
            "[{}/{}] Launching {label} (ctx={}, kv={}/{}, spec={}, ub={})",
            idx + 1,
            total,
            candidate.context_size,
            candidate.cache_type_k.as_str(),
            candidate.cache_type_v.as_str(),
            candidate.spec_type.as_str(),
            candidate.ubatch_size,
        )));
        repaint();

        let original_port = candidate.port;
        candidate.port = BENCH_TEMP_PORT;
        candidate.host = "127.0.0.1".to_string();

        let res = run_single_candidate(
            &llama_exe,
            &model_path,
            idx + 1,
            total,
            &label,
            &candidate,
            original_port,
            grid.max_gen_tokens,
            &prompt,
            &http,
            &cancel,
            &tx,
            &repaint,
        )
        .await;

        let summary_line = match (&res.status, &res.metrics) {
            (BenchmarkRunStatus::Failed(err), _) => {
                format!("[{}/{}] FAILED {label}: {err}", idx + 1, total)
            }
            (st, Some(m)) => {
                let tag = if m.vram_spill_suspected {
                    "SPILL?"
                } else if *st == BenchmarkRunStatus::LowVramHeadroom {
                    "LOW_VRAM"
                } else {
                    "OK"
                };
                format!(
                    "[{}/{}] {tag} {label} → TG {:.1} t/s | PP {:.0} t/s | TTFT {:.2}s | tok={} | VRAM {} MiB ({} free) | MTP {:.1}%",
                    idx + 1,
                    total,
                    m.tg_tps,
                    m.pp_tps,
                    m.ttft_ms / 1000.0,
                    m.predicted_n,
                    m.vram_used_mib,
                    m.vram_free_mib,
                    m.draft_acc_pct,
                )
            }
            (_, None) => format!("[{}/{}] Finished {label}", idx + 1, total),
        };
        let _ = tx.send(BenchEvent::LogLine(summary_line));
        let _ = tx.send(BenchEvent::RowFinished(res));
        repaint();

        // Brief pause so GPU VRAM fully releases between runs
        tokio::select! {
            _ = cancel.cancelled() => {
                let _ = tx.send(BenchEvent::LogLine("[bench] Cancelled by user.".into()));
                let _ = tx.send(BenchEvent::Finished { cancelled: true });
                repaint();
                return;
            }
            _ = tokio::time::sleep(Duration::from_millis(700)) => {}
        }
    }

    let _ = tx.send(BenchEvent::LogLine("[bench] Sweep complete.".into()));
    let _ = tx.send(BenchEvent::Finished { cancelled: false });
    repaint();
}

#[allow(clippy::too_many_arguments)]
async fn run_single_candidate(
    llama_exe: &Path,
    model_path: &Path,
    idx: usize,
    total: usize,
    label: &str,
    params: &ServerParams,
    original_port: u16,
    max_gen_tokens: u32,
    prompt: &str,
    http: &reqwest::Client,
    cancel: &CancellationToken,
    tx: &mpsc::UnboundedSender<BenchEvent>,
    repaint: &Arc<impl Fn() + Send + Sync + 'static>,
) -> BenchmarkRunResult {
    let mut restored_params = params.clone();
    restored_params.port = original_port;

    let args = params.to_cli_args(model_path);
    let mut cmd = tokio::process::Command::new(llama_exe);
    cmd.args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    if let Some(dir) = llama_exe.parent() {
        cmd.current_dir(dir);
        hardware::apply_shared_lib_env_tokio(&mut cmd, dir);
    }
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return BenchmarkRunResult {
                label: label.to_string(),
                params: restored_params,
                status: BenchmarkRunStatus::Failed(format!("Spawn failed: {e}")),
                metrics: None,
                score: 0.0,
                stderr_tail: None,
            };
        }
    };

    let stderr_ring: Arc<Mutex<VecDeque<String>>> =
        Arc::new(Mutex::new(VecDeque::with_capacity(STDERR_RING_MAX)));
    if let Some(stderr) = child.stderr.take() {
        let ring = stderr_ring.clone();
        let tx_log = tx.clone();
        let rep_log = repaint.clone();
        tokio::spawn(async move {
            let mut reader = BufReader::new(stderr).lines();
            while let Ok(Some(line)) = reader.next_line().await {
                if let Ok(mut buf) = ring.lock() {
                    if buf.len() >= STDERR_RING_MAX {
                        buf.pop_front();
                    }
                    buf.push_back(line.clone());
                }
                let trimmed = line.trim();
                if !trimmed.is_empty() {
                    let _ = tx_log.send(BenchEvent::LogLine(format!("  | {trimmed}")));
                    rep_log();
                }
            }
        });
    }

    // Wait for /health == ok (up to 120s for cold-loaded large models)
    let load_start = Instant::now();
    let mut ready = false;
    let deadline = Instant::now() + Duration::from_secs(HEALTH_TIMEOUT_SECS);
    while Instant::now() < deadline {
        if cancel.is_cancelled() {
            let _ = child.kill().await;
            let _ = child.wait().await;
            return BenchmarkRunResult {
                label: label.to_string(),
                params: restored_params,
                status: BenchmarkRunStatus::Failed("Cancelled".into()),
                metrics: None,
                score: 0.0,
                stderr_tail: None,
            };
        }
        if let Ok(Some(status)) = child.try_wait() {
            tokio::time::sleep(Duration::from_millis(80)).await;
            let (err_msg, tail) = {
                let buf = stderr_ring.lock().unwrap();
                let summary = pick_error_line(&buf)
                    .map(|l| format!("Exited ({status}): {}", truncate_chars(&l, 60)))
                    .unwrap_or_else(|| format!("Exited early ({status})"));
                (summary, summarize_stderr(&buf))
            };
            return BenchmarkRunResult {
                label: label.to_string(),
                params: restored_params,
                status: BenchmarkRunStatus::Failed(err_msg),
                metrics: None,
                score: 0.0,
                stderr_tail: tail,
            };
        }
        if probe_health(http, "127.0.0.1", BENCH_TEMP_PORT).await {
            ready = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(350)).await;
    }

    if !ready {
        let _ = child.kill().await;
        let _ = child.wait().await;
        let tail = summarize_stderr(&stderr_ring.lock().unwrap());
        return BenchmarkRunResult {
            label: label.to_string(),
            params: restored_params,
            status: BenchmarkRunStatus::Failed(format!("Health timeout ({HEALTH_TIMEOUT_SECS}s)")),
            metrics: None,
            score: 0.0,
            stderr_tail: tail,
        };
    }

    let _ = tx.send(BenchEvent::LogLine(format!(
        "[{idx}/{total}] Ready in {:.1}s — running warmup...",
        load_start.elapsed().as_secs_f64()
    )));
    repaint();

    let url = format!("http://127.0.0.1:{BENCH_TEMP_PORT}/v1/chat/completions");
    let alias = if params.alias.is_empty() {
        "model"
    } else {
        params.alias.as_str()
    };

    // Warmup
    let warmup_body = json!({
        "model": alias,
        "messages": [{"role": "user", "content": "Say OK."}],
        "max_tokens": 16,
        "temperature": 0.0,
        "seed": 42
    });
    let _ = http.post(&url).json(&warmup_body).send().await;

    let _ = tx.send(BenchEvent::LogLine(format!(
        "[{idx}/{total}] Running timed inference (max_tokens={max_gen_tokens}, temp=0, seed=42)..."
    )));
    repaint();

    // Deterministic timed benchmark run
    let bench_body = json!({
        "model": alias,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_gen_tokens,
        "temperature": 0.0,
        "seed": 42
    });

    let t0 = Instant::now();
    let resp_fut = http.post(&url).json(&bench_body).send();
    let resp_res = tokio::select! {
        _ = cancel.cancelled() => {
            let _ = child.kill().await;
            let _ = child.wait().await;
            return BenchmarkRunResult {
                label: label.to_string(),
                params: restored_params,
                status: BenchmarkRunStatus::Failed("Cancelled".into()),
                metrics: None,
                score: 0.0,
                stderr_tail: None,
            };
        }
        r = resp_fut => r,
    };

    let wall_s = t0.elapsed().as_secs_f64();

    // Sample VRAM after warmup + generation to capture peak allocation
    let gpu = hardware::query_gpu_vram().await;
    let (vram_used, vram_free) = gpu.map(|g| (g.used_mib, g.free_mib)).unwrap_or((0, 0));
    let (vram_spill_suspected, stderr_tail) = {
        let buf = stderr_ring.lock().unwrap();
        (
            detect_vram_spill(&buf, params.gpu_layers),
            summarize_stderr(&buf),
        )
    };

    let result = match resp_res {
        Ok(resp) if resp.status().is_success() => match resp.json::<serde_json::Value>().await {
            Ok(val) => {
                let timings = &val["timings"];
                let pp_tps = timings["prompt_per_second"].as_f64().unwrap_or(0.0);
                let tg_tps = timings["predicted_per_second"].as_f64().unwrap_or(0.0);
                let ttft_ms = timings["prompt_ms"].as_f64().unwrap_or(0.0);
                let prompt_n = timings["prompt_n"].as_u64().unwrap_or(0) as u32;
                let predicted_n = timings["predicted_n"].as_u64().unwrap_or(0) as u32;
                let dn = timings["draft_n"].as_f64().unwrap_or(0.0);
                let da = timings["draft_n_accepted"].as_f64().unwrap_or(0.0);
                let draft_acc_pct = if dn > 0.0 { 100.0 * da / dn } else { 0.0 };

                let status = if vram_used > 0 && vram_free < MIN_SAFE_FREE_VRAM_MIB {
                    BenchmarkRunStatus::LowVramHeadroom
                } else {
                    BenchmarkRunStatus::Ok
                };

                BenchmarkRunResult {
                    label: label.to_string(),
                    params: restored_params,
                    status,
                    metrics: Some(BenchmarkMetrics {
                        pp_tps,
                        tg_tps,
                        ttft_ms,
                        vram_used_mib: vram_used,
                        vram_free_mib: vram_free,
                        draft_acc_pct,
                        wall_s,
                        timestamp: Utc::now().format("%Y-%m-%d %H:%M").to_string(),
                        prompt_n,
                        predicted_n,
                        vram_spill_suspected,
                    }),
                    score: 0.0,
                    stderr_tail,
                }
            }
            Err(e) => BenchmarkRunResult {
                label: label.to_string(),
                params: restored_params,
                status: BenchmarkRunStatus::Failed(format!("JSON parse error: {e}")),
                metrics: None,
                score: 0.0,
                stderr_tail,
            },
        },
        Ok(resp) => BenchmarkRunResult {
            label: label.to_string(),
            params: restored_params,
            status: BenchmarkRunStatus::Failed(format!("HTTP {}", resp.status())),
            metrics: None,
            score: 0.0,
            stderr_tail,
        },
        Err(e) => BenchmarkRunResult {
            label: label.to_string(),
            params: restored_params,
            status: BenchmarkRunStatus::Failed(format!("Request error: {e}")),
            metrics: None,
            score: 0.0,
            stderr_tail,
        },
    };

    let _ = child.kill().await;
    let _ = child.wait().await;
    result
}

fn truncate_chars(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max).collect();
        out.push('…');
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_result(label: &str, ctx: u32, pp: f64, tg: f64, free: u32) -> BenchmarkRunResult {
        let mut p = ServerParams::default();
        p.context_size = ctx;
        BenchmarkRunResult {
            label: label.into(),
            params: p,
            status: if free < MIN_SAFE_FREE_VRAM_MIB {
                BenchmarkRunStatus::LowVramHeadroom
            } else {
                BenchmarkRunStatus::Ok
            },
            metrics: Some(BenchmarkMetrics {
                pp_tps: pp,
                tg_tps: tg,
                ttft_ms: 2000.0,
                vram_used_mib: 7400,
                vram_free_mib: free,
                draft_acc_pct: 60.0,
                wall_s: 7.5,
                timestamp: "2026-12-29".into(),
                prompt_n: 2048,
                predicted_n: 256,
                vram_spill_suspected: false,
            }),
            score: 0.0,
            stderr_tail: None,
        }
    }

    #[test]
    fn winner_prefers_safe_vram_over_faster_unsafe() {
        let mut rows = vec![
            mk_result("unsafe_fast", 65536, 2000.0, 95.0, 150),
            mk_result("safe_64k_q4", 65536, 1900.0, 74.0, 510),
            mk_result("safe_32k_q8", 32768, 1700.0, 42.0, 1300),
        ];
        let winner = score_and_pick_winner(&mut rows);
        assert_eq!(winner, Some(1));
    }

    #[test]
    fn quick_grid_includes_nomtp_and_asymmetric_kv() {
        let grid = BenchmarkGrid::quick_preset();
        let list = grid.expand(&ServerParams::default());
        assert_eq!(list.len(), 2 * 2 * 2 * 1); // 2 ctx * 2 kv (Q8, Q8K4V) * 2 spec (NoMTP, MTP5) * 1 ub
        assert!(list.iter().any(|(lbl, _)| lbl.contains("NoMTP")));
        assert!(list.iter().any(|(lbl, _)| lbl.contains("Q8K4V")));
    }

    #[test]
    fn prompt_scaling_grows_with_target_k() {
        let p2 = build_coding_prompt(2);
        let p8 = build_coding_prompt(8);
        let p16 = build_coding_prompt(16);
        assert!(p8.len() > p2.len());
        assert!(p16.len() > p8.len());
    }
}
