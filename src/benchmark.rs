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
    pub ctx_8k: bool,
    pub ctx_16k: bool,
    pub ctx_32k: bool,
    pub ctx_48k: bool,
    pub ctx_64k: bool,
    pub kv_f16: bool,
    pub kv_q8: bool,
    pub kv_q8_q4: bool,
    pub kv_q4: bool,
    pub spec_none: bool,
    pub spec_ngram_cache: bool,
    pub spec_mtp_3: bool,
    pub spec_mtp_5: bool,
    pub spec_mtp_7: bool,
    pub ub_512: bool,
    pub ub_1024: bool,
    pub sweep_ncmoe: bool,
    /// Use sibling `llama-bench` by default for 3x-5x faster raw kernel sweeps (pp512/tg128).
    /// Disable to run HTTP sweeps testing MTP / NgramCache / TTFT.
    pub use_llama_bench: bool,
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
            ctx_8k: false,
            ctx_16k: false,
            ctx_32k: true,
            ctx_48k: false,
            ctx_64k: true,
            kv_f16: false,
            kv_q8: true,
            kv_q8_q4: true,
            kv_q4: false,
            spec_none: true,
            spec_ngram_cache: false,
            spec_mtp_3: false,
            spec_mtp_5: true,
            spec_mtp_7: false,
            ub_512: true,
            ub_1024: false,
            sweep_ncmoe: false,
            use_llama_bench: true,
            max_gen_tokens: 256,
            prompt_target_k: 2,
        }
    }

    pub fn full_preset() -> Self {
        Self {
            ctx_8k: false,
            ctx_16k: true,
            ctx_32k: true,
            ctx_48k: true,
            ctx_64k: true,
            kv_f16: true,
            kv_q8: true,
            kv_q8_q4: true,
            kv_q4: true,
            spec_none: true,
            spec_ngram_cache: true,
            spec_mtp_3: true,
            spec_mtp_5: true,
            spec_mtp_7: true,
            ub_512: true,
            ub_1024: true,
            sweep_ncmoe: false,
            use_llama_bench: true,
            max_gen_tokens: 256,
            prompt_target_k: 2,
        }
    }

    #[cfg(test)]
    pub fn expand(&self, base: &ServerParams) -> Vec<(String, ServerParams)> {
        self.expand_for_model(base, None)
    }

    /// Expand benchmark matrix while auto-skipping MTP when `meta` confirms the model lacks MTP heads,
    /// scoping out speculative modes when `use_llama_bench` is enabled, and optionally sweeping `-ncmoe` for MoE.
    pub fn expand_for_model(
        &self,
        base: &ServerParams,
        meta: Option<&crate::gguf::GgufMetadata>,
    ) -> Vec<(String, ServerParams)> {
        let mut ctxs = Vec::new();
        if self.ctx_8k {
            ctxs.push((8192u32, "8K"));
        }
        if self.ctx_16k {
            ctxs.push((16384u32, "16K"));
        }
        if self.ctx_32k {
            ctxs.push((32768u32, "32K"));
        }
        if self.ctx_48k {
            ctxs.push((49152u32, "48K"));
        }
        if self.ctx_64k {
            ctxs.push((65536u32, "64K"));
        }
        if self.use_llama_bench {
            // llama-bench sweeps raw kernel knobs (pp512/tg128) independently of context length
            if let Some(&first) = ctxs.first() {
                ctxs = vec![first];
            } else {
                ctxs = vec![(base.context_size.max(4096), "Base")];
            }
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
        if self.use_llama_bench {
            specs.push((SpecType::None, 0u32, "Kernel"));
        } else {
            let allow_mtp = meta.map_or(true, |m| m.supports_mtp());
            if self.spec_none {
                specs.push((SpecType::None, 0u32, "NoMTP"));
            }
            if self.spec_ngram_cache {
                specs.push((SpecType::NgramCache, 0u32, "Ngram"));
            }
            if allow_mtp {
                if self.spec_mtp_3 {
                    specs.push((SpecType::DraftMtp, 3u32, "MTP3"));
                }
                if self.spec_mtp_5 {
                    specs.push((SpecType::DraftMtp, 5u32, "MTP5"));
                }
                if self.spec_mtp_7 {
                    specs.push((SpecType::DraftMtp, 7u32, "MTP7"));
                }
            }
            if specs.is_empty() && (self.spec_mtp_3 || self.spec_mtp_5 || self.spec_mtp_7) {
                specs.push((SpecType::None, 0u32, "NoMTP"));
            }
        }

        let mut ubs = Vec::new();
        if self.ub_512 {
            ubs.push(512u32);
        }
        if self.ub_1024 {
            ubs.push(1024u32);
        }

        let ncmoe_opts: Vec<(Option<u32>, String)> =
            if self.sweep_ncmoe && meta.is_some_and(|m| m.is_moe()) {
                let layers = meta.and_then(|m| m.block_count).unwrap_or(32).max(4);
                vec![
                    (None, String::new()),
                    (Some((layers / 4).max(1)), format!("_ncmoe{}", (layers / 4).max(1))),
                    (Some((layers / 2).max(1)), format!("_ncmoe{}", (layers / 2).max(1))),
                ]
            } else {
                vec![(base.n_cpu_moe, String::new())]
            };

        let mut out = Vec::new();
        for &(ctx, ctx_lbl) in &ctxs {
            for &(ctk, ctv, kv_lbl) in &kvs {
                for &(spec, nmax, spec_lbl) in &specs {
                    for &ub in &ubs {
                        for (ncmoe, nc_tag) in &ncmoe_opts {
                            let mut p = base.clone();
                            p.context_size = ctx;
                            p.parallel_slots = 1;
                            p.flash_attn = FlashAttn::On;
                            p.cache_type_k = ctk;
                            p.cache_type_v = ctv;
                            p.spec_type = spec;
                            p.spec_draft_n_max = nmax;
                            p.ubatch_size = ub;
                            p.n_cpu_moe = *ncmoe;
                            let label = format!("{ctx_lbl}_{kv_lbl}_{spec_lbl}_ub{ub}{nc_tag}");
                            out.push((label, p));
                        }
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

/// Parse `llama-bench -o json` output array extracting `(pp_tps, tg_tps)`.
pub fn parse_llama_bench_json(json_str: &str) -> Result<(f64, f64), String> {
    let trimmed = json_str.trim();
    let start = trimmed.find('[').ok_or_else(|| "No JSON array in llama-bench output".to_string())?;
    let val: serde_json::Value = serde_json::from_str(&trimmed[start..])
        .map_err(|e| format!("Invalid llama-bench JSON: {e}"))?;
    let arr = val
        .as_array()
        .ok_or_else(|| "llama-bench output is not a JSON array".to_string())?;
    let mut pp_tps = 0.0_f64;
    let mut tg_tps = 0.0_f64;
    for row in arr {
        let n_prompt = row.get("n_prompt").and_then(|v| v.as_u64()).unwrap_or(0);
        let n_gen = row.get("n_gen").and_then(|v| v.as_u64()).unwrap_or(0);
        let avg_ts = row.get("avg_ts").and_then(|v| v.as_f64()).unwrap_or(0.0);
        if n_prompt > 0 && n_gen == 0 {
            pp_tps = avg_ts;
        } else if n_gen > 0 && n_prompt == 0 {
            tg_tps = avg_ts;
        }
    }
    if pp_tps <= 0.0 && tg_tps <= 0.0 {
        return Err("llama-bench JSON contained no valid pp/tg rows".to_string());
    }
    Ok((pp_tps, tg_tps))
}

#[allow(clippy::too_many_arguments)]
async fn run_single_llama_bench(
    bench_exe: &Path,
    model_path: &Path,
    label: &str,
    params: &ServerParams,
    original_port: u16,
    cancel: &CancellationToken,
) -> BenchmarkRunResult {
    let mut restored_params = params.clone();
    restored_params.port = original_port;

    let mut args = vec![
        "-m".to_string(),
        model_path.to_string_lossy().to_string(),
        "-o".to_string(),
        "json".to_string(),
        "-p".to_string(),
        "512".to_string(),
        "-n".to_string(),
        "128".to_string(),
        "-r".to_string(),
        "2".to_string(),
        "-ngl".to_string(),
        params.gpu_layers.to_string(),
        "-ub".to_string(),
        params.ubatch_size.to_string(),
        "-fa".to_string(),
        if params.flash_attn == FlashAttn::On {
            "1".to_string()
        } else {
            "0".to_string()
        },
        "-ctk".to_string(),
        params.cache_type_k.as_str().to_string(),
        "-ctv".to_string(),
        params.cache_type_v.as_str().to_string(),
    ];
    if let Some(t) = params.threads {
        if t > 0 {
            args.push("-t".to_string());
            args.push(t.to_string());
        }
    }
    if let Some(nc) = params.n_cpu_moe {
        if nc > 0 {
            args.push("-ncmoe".to_string());
            args.push(nc.to_string());
        }
    }
    if !params.override_tensor.trim().is_empty() {
        args.push("-ot".to_string());
        args.push(params.override_tensor.trim().to_string());
    }

    let mut cmd = tokio::process::Command::new(bench_exe);
    cmd.args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if params.strict_vram {
        cmd.env("GGML_CUDA_ENABLE_UNIFIED_MEMORY", "0");
    }
    if let Some(dir) = hardware::executable_dir(bench_exe) {
        cmd.current_dir(dir);
        hardware::apply_shared_lib_env_tokio(&mut cmd, dir);
    }
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let start = Instant::now();
    let child_out = tokio::select! {
        _ = cancel.cancelled() => {
            return BenchmarkRunResult {
                label: label.to_string(),
                params: restored_params,
                status: BenchmarkRunStatus::Failed("Cancelled".into()),
                metrics: None,
                score: 0.0,
                stderr_tail: None,
            };
        }
        res = cmd.output() => res,
    };

    let out = match child_out {
        Ok(o) => o,
        Err(e) => {
            return BenchmarkRunResult {
                label: label.to_string(),
                params: restored_params,
                status: BenchmarkRunStatus::Failed(format!("llama-bench spawn failed: {e}")),
                metrics: None,
                score: 0.0,
                stderr_tail: None,
            };
        }
    };
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    if !out.status.success() {
        return BenchmarkRunResult {
            label: label.to_string(),
            params: restored_params,
            status: BenchmarkRunStatus::Failed(format!("llama-bench exited ({})", out.status)),
            metrics: None,
            score: 0.0,
            stderr_tail: Some(stderr.trim().to_string()).filter(|s| !s.is_empty()),
        };
    }

    match parse_llama_bench_json(&stdout) {
        Ok((pp_tps, tg_tps)) => {
            let gpu = hardware::query_gpu_vram().await;
            let (vram_used, vram_free) = gpu.map(|g| (g.used_mib, g.free_mib)).unwrap_or((0, 0));
            let metrics = BenchmarkMetrics {
                pp_tps,
                tg_tps,
                ttft_ms: if pp_tps > 0.0 {
                    (512.0 / pp_tps) * 1000.0
                } else {
                    0.0
                },
                vram_used_mib: vram_used,
                vram_free_mib: vram_free,
                draft_acc_pct: 0.0,
                wall_s: start.elapsed().as_secs_f64(),
                timestamp: Utc::now().format("%Y-%m-%d %H:%M").to_string(),
                prompt_n: 512,
                predicted_n: 128,
                vram_spill_suspected: false,
                placement_vram_mib: None,
                placement_ram_mib: None,
                placement_ssd_mib: None,
            };
            BenchmarkRunResult {
                label: label.to_string(),
                params: restored_params,
                status: BenchmarkRunStatus::Ok,
                metrics: Some(metrics),
                score: 0.0,
                stderr_tail: None,
            }
        }
        Err(e) => BenchmarkRunResult {
            label: label.to_string(),
            params: restored_params,
            status: BenchmarkRunStatus::Failed(e),
            metrics: None,
            score: 0.0,
            stderr_tail: Some(stderr.trim().to_string()).filter(|s| !s.is_empty()),
        },
    }
}

pub async fn run_benchmark_sweep(
    llama_exe: PathBuf,
    llama_bench_override: Option<PathBuf>,
    model_path: PathBuf,
    base_params: ServerParams,
    meta: Option<crate::gguf::GgufMetadata>,
    grid: BenchmarkGrid,
    cancel: CancellationToken,
    tx: mpsc::UnboundedSender<BenchEvent>,
    repaint: impl Fn() + Send + Sync + 'static,
) {
    let repaint = Arc::new(repaint);
    let bench_exe = if grid.use_llama_bench {
        hardware::find_sibling_llama_bench(&llama_exe, llama_bench_override.as_deref())
    } else {
        None
    };
    let effective_grid = {
        let mut g = grid.clone();
        if g.use_llama_bench && bench_exe.is_none() {
            g.use_llama_bench = false;
        }
        g
    };
    let candidates = effective_grid.expand_for_model(&base_params, meta.as_ref());
    let total = candidates.len();
    let _ = tx.send(BenchEvent::Started { total });
    if let Some(ref b) = bench_exe {
        let _ = tx.send(BenchEvent::LogLine(format!(
            "[bench] Fast llama-bench mode ({}): {total} config(s) | pp512 / tg128",
            b.display()
        )));
    } else {
        let _ = tx.send(BenchEvent::LogLine(format!(
            "[bench] Starting HTTP sweep: {total} config(s) | prompt={}K | max_gen={} | port=:{BENCH_TEMP_PORT}",
            effective_grid.prompt_target_k, effective_grid.max_gen_tokens
        )));
    }
    repaint();

    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(180))
        .build()
        .unwrap_or_default();
    let prompt = build_coding_prompt(effective_grid.prompt_target_k);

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
            "[{}/{}] Running {label} (ctx={}, kv={}/{}, spec={}, ub={})",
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

        let res = if let Some(ref b_exe) = bench_exe {
            run_single_llama_bench(b_exe, &model_path, &label, &candidate, original_port, &cancel)
                .await
        } else {
            run_single_candidate(
                &llama_exe,
                &model_path,
                idx + 1,
                total,
                &label,
                &candidate,
                original_port,
                effective_grid.max_gen_tokens,
                &prompt,
                &http,
                &cancel,
                &tx,
                &repaint,
            )
            .await
        };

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

    let Some(resolved_exe) = hardware::resolve_executable(llama_exe) else {
        return BenchmarkRunResult {
            label: label.to_string(),
            params: restored_params,
            status: BenchmarkRunStatus::Failed(format!(
                "llama-server not found: {}",
                llama_exe.display()
            )),
            metrics: None,
            score: 0.0,
            stderr_tail: None,
        };
    };

    let args = params.to_cli_args(model_path);
    let mut cmd = tokio::process::Command::new(&resolved_exe);
    cmd.args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    if let Some(dir) = hardware::executable_dir(&resolved_exe) {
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
                let buf = stderr_ring.lock().unwrap_or_else(|e| e.into_inner());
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
        let tail = summarize_stderr(&stderr_ring.lock().unwrap_or_else(|e| e.into_inner()));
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
        let buf = stderr_ring.lock().unwrap_or_else(|e| e.into_inner());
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
                        placement_vram_mib: None,
                        placement_ram_mib: None,
                        placement_ssd_mib: None,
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

/// Grid configuration for benchmarking a profile on the Magnitude CLI runtime.
#[derive(Debug, Clone)]
pub struct MagnitudeBenchmarkGrid {
    pub ctx_32k: bool,
    pub ctx_64k: bool,
    pub ctx_128k: bool,
    pub drafter_auto: bool,
    pub drafter_none: bool,
    /// Opt-in comparison against a llama-server baseline (unchecked by default).
    pub compare_llama_baseline: bool,
    pub max_gen_tokens: u32,
    pub prompt_target_k: u32,
}

impl Default for MagnitudeBenchmarkGrid {
    fn default() -> Self {
        Self {
            ctx_32k: true,
            ctx_64k: true,
            ctx_128k: false,
            drafter_auto: true,
            drafter_none: true,
            compare_llama_baseline: false,
            max_gen_tokens: 128,
            prompt_target_k: 2,
        }
    }
}

impl MagnitudeBenchmarkGrid {
    pub fn selected_context_sizes(&self) -> Vec<(&'static str, u32)> {
        let mut out = Vec::new();
        if self.ctx_32k {
            out.push(("32K", 32768));
        }
        if self.ctx_64k {
            out.push(("64K", 65536));
        }
        if self.ctx_128k {
            out.push(("128K", 131072));
        }
        if out.is_empty() {
            out.push(("32K", 32768));
        }
        out
    }

    pub fn expand(&self, base: &ServerParams) -> Vec<(String, ServerParams)> {
        let ctxs = self.selected_context_sizes();

        let mut drafters = Vec::new();
        if self.drafter_auto {
            drafters.push("auto");
        }
        if self.drafter_none {
            drafters.push("none");
        }
        if drafters.is_empty() {
            drafters.push("auto");
        }

        let mut out = Vec::new();
        for (ctx_lbl, ctx_tokens) in &ctxs {
            for dr in &drafters {
                let mut p = base.clone();
                p.runtime = crate::model::RuntimeBackend::Magnitude;
                p.context_size = *ctx_tokens;
                p.magnitude.context = ctx_lbl.to_ascii_lowercase();
                p.magnitude.drafter = (*dr).to_string();
                let dr_lbl = if *dr == "none" { "NoDraft" } else { "AutoDraft" };
                out.push((format!("Mag_{ctx_lbl}_{dr_lbl}"), p));
            }
        }
        out
    }

    pub fn total_configs(&self, base: &ServerParams) -> usize {
        let mag = self.expand(base).len();
        let baseline = if self.compare_llama_baseline {
            self.selected_context_sizes().len()
        } else {
            0
        };
        mag + baseline
    }
}

/// Append a unique per-run nonce so Magnitude's prefix cache does not produce inflated PP t/s.
pub fn build_coding_prompt_with_nonce(target_k: u32, run_idx: usize) -> String {
    format!(
        "# bench_run_id: {run_idx}\n{}",
        build_coding_prompt(target_k)
    )
}

/// Rough token count fallback (~4 chars/token) when a streaming endpoint omits `usage`.
pub fn estimate_tokens_from_text(text: &str) -> u64 {
    let chars = text.chars().count() as u64;
    if chars == 0 {
        0
    } else {
        (chars + 3) / 4
    }
}

/// Extract non-empty streamed delta text across standard `content` and thinking-model `reasoning_content`/`reasoning`.
pub fn extract_stream_delta_text(v: &serde_json::Value) -> Option<&str> {
    for ptr in [
        "/choices/0/delta/content",
        "/choices/0/delta/reasoning_content",
        "/choices/0/delta/reasoning",
    ] {
        if let Some(s) = v.pointer(ptr).and_then(|c| c.as_str()) {
            if !s.is_empty() {
                return Some(s);
            }
        }
    }
    None
}

/// Compute (ttft_ms, pp_tps, tg_tps) from streaming timestamps and token counts.
pub fn compute_streaming_metrics(
    ttft_ms: f64,
    total_ms: f64,
    prompt_tokens: u64,
    completion_tokens: u64,
) -> (f64, f64, f64) {
    let ttft_s = (ttft_ms / 1000.0).max(0.001);
    let decode_s = ((total_ms - ttft_ms) / 1000.0).max(0.001);
    let pp_tps = if prompt_tokens > 0 {
        prompt_tokens as f64 / ttft_s
    } else {
        0.0
    };
    let tg_tps = if completion_tokens > 0 {
        completion_tokens as f64 / decode_s
    } else {
        0.0
    };
    (ttft_ms, pp_tps, tg_tps)
}

/// Run a streaming OpenAI-compatible benchmark sweep against Magnitude CLI (`:10100`),
/// reusing a single daemon across rows and optionally running an apples-to-apples `llama-server` baseline matrix.
#[allow(clippy::too_many_arguments)]
pub async fn run_magnitude_benchmark_sweep(
    mag_exe: PathBuf,
    llama_exe: PathBuf,
    model_path: PathBuf,
    model_size_bytes: u64,
    base_params: ServerParams,
    meta: Option<crate::gguf::GgufMetadata>,
    host_spec: crate::hf::HostSpec,
    grid: MagnitudeBenchmarkGrid,
    cancel: CancellationToken,
    tx: mpsc::UnboundedSender<BenchEvent>,
    repaint: Arc<dyn Fn() + Send + Sync>,
) {
    let configs = grid.expand(&base_params);
    let baseline_ctxs = if grid.compare_llama_baseline {
        grid.selected_context_sizes()
    } else {
        Vec::new()
    };
    let total = configs.len() + baseline_ctxs.len();
    let emit = |ev: BenchEvent| {
        let _ = tx.send(ev);
        repaint();
    };
    emit(BenchEvent::Started { total });

    if crate::magnitude::probe_magnitude_http(&reqwest::Client::new()).await {
        emit(BenchEvent::LogLine(
            "An external Magnitude daemon is already running on :10100. Quit it first to run benchmarks.".to_string(),
        ));
        emit(BenchEvent::Finished { cancelled: true });
        return;
    }

    let model_dir = model_path.parent().unwrap_or_else(|| Path::new("."));
    let _ = crate::magnitude::ensure_folder_registered(&mag_exe, model_dir).await;

    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(180))
        .build()
        .unwrap_or_default();

    // Spawn a single `magnitude serve` daemon and reuse it across all Magnitude configs
    let mut cmd = tokio::process::Command::new(&mag_exe);
    cmd.arg("serve")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    let Ok(mut child) = cmd.spawn() else {
        emit(BenchEvent::LogLine(
            "[bench] Failed to spawn magnitude serve".to_string(),
        ));
        emit(BenchEvent::Finished { cancelled: true });
        return;
    };

    let mut ready = false;
    let start_wait = Instant::now();
    while start_wait.elapsed() < Duration::from_secs(45) {
        if cancel.is_cancelled() {
            let _ = child.kill().await;
            emit(BenchEvent::Finished { cancelled: true });
            return;
        }
        if crate::magnitude::probe_magnitude_http(&http).await {
            ready = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(400)).await;
    }

    if !ready {
        let _ = child.kill().await;
        emit(BenchEvent::LogLine(
            "[bench] Magnitude daemon timed out on :10100".to_string(),
        ));
        emit(BenchEvent::Finished { cancelled: true });
        return;
    }

    let model_id = match crate::magnitude::resolve_magnitude_model_id(
        &mag_exe,
        &model_path,
        base_params.magnitude.model_id_override.as_str(),
    )
    .await
    {
        Ok(id) => id,
        Err(e) => {
            let _ = child.kill().await;
            emit(BenchEvent::LogLine(format!("[bench] {e}")));
            emit(BenchEvent::Finished { cancelled: true });
            return;
        }
    };

    let url = format!(
        "http://127.0.0.1:{}/inference/v1/chat/completions",
        crate::magnitude::MAGNITUDE_PORT
    );

    let model_total_mib = std::fs::metadata(&model_path)
        .map(|m| m.len() / (1024 * 1024))
        .unwrap_or(0);

    for (idx, (label, params)) in configs.into_iter().enumerate() {
        if cancel.is_cancelled() {
            let _ = crate::magnitude::stop_model(&mag_exe, Some(&model_id)).await;
            crate::magnitude::reset_memory_settings(&mag_exe).await;
            if let Some(pid) = child.id() {
                crate::server::terminate_process_tree(pid);
            }
            let _ = child.kill().await;
            emit(BenchEvent::Finished { cancelled: true });
            return;
        }
        emit(BenchEvent::Progress {
            index: idx + 1,
            total,
            current_label: label.clone(),
        });

        if idx > 0 {
            let _ = crate::magnitude::stop_model(&mag_exe, Some(&model_id)).await;
        }
        if let Err(e) = crate::magnitude::apply_memory_and_model_settings_with_host(
            &mag_exe,
            &model_id,
            &params.magnitude,
            host_spec,
        )
        .await
        {
            emit(BenchEvent::LogLine(format!(
                "[bench] Warning: failed to apply Magnitude settings: {e}"
            )));
        }

        let load_res = tokio::time::timeout(
            Duration::from_secs(crate::magnitude::MAGNITUDE_LOAD_TIMEOUT_SECS),
            crate::magnitude::load_model(&mag_exe, &model_id),
        )
        .await
        .unwrap_or_else(|_| Err("Timed out loading model in Magnitude".to_string()));
        if let Err(e) = load_res {
            emit(BenchEvent::RowFinished(BenchmarkRunResult {
                label,
                params,
                status: BenchmarkRunStatus::Failed(e),
                metrics: None,
                score: 0.0,
                stderr_tail: None,
            }));
            continue;
        }

        // Unrelated 2-word warm-up so CUDA/Metal kernels warm without polluting coding prompt prefix cache
        let warmup_body = json!({
            "model": model_id,
            "messages": [{"role": "user", "content": "Reply OK."}],
            "max_tokens": 1,
            "temperature": 0.0,
            "stream": false
        });
        let _ = http.post(&url).json(&warmup_body).send().await;

        // Sample post-load GPU VRAM and Magnitude VRAM/RAM/SSD tensor placement
        let gpu_before = hardware::query_gpu_vram().await;
        let placement = crate::magnitude::query_live_placement(
            &mag_exe,
            Some(&model_id),
            model_total_mib,
        )
        .await;
        if let Some(ref p) = placement {
            emit(BenchEvent::LogLine(format!(
                "[bench] {label} placement: VRAM {} MiB | RAM {} MiB | SSD {} MiB",
                p.vram_mib, p.ram_mib, p.ssd_mib
            )));
        }

        let prompt = build_coding_prompt_with_nonce(grid.prompt_target_k, idx + 1);
        let body = json!({
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": grid.max_gen_tokens,
            "temperature": 0.0,
            "stream": true,
            "stream_options": { "include_usage": true }
        });

        let req_start = Instant::now();
        let mut ttft_ms: Option<f64> = None;
        let mut prompt_n: u64 = 0;
        let mut predicted_n: u64 = 0;
        let mut streamed_text = String::new();
        let mut run_err: Option<String> = None;

        match http.post(&url).json(&body).send().await {
            Ok(resp) if resp.status().is_success() => {
                use futures_util::StreamExt;
                let mut stream = resp.bytes_stream();
                let mut buf = String::new();
                while let Some(chunk_res) = stream.next().await {
                    if cancel.is_cancelled() {
                        let _ = crate::magnitude::stop_model(&mag_exe, Some(&model_id)).await;
                        crate::magnitude::reset_memory_settings(&mag_exe).await;
                        if let Some(pid) = child.id() {
                            crate::server::terminate_process_tree(pid);
                        }
                        let _ = child.kill().await;
                        emit(BenchEvent::Finished { cancelled: true });
                        return;
                    }
                    match chunk_res {
                        Ok(bytes) => {
                            buf.push_str(&String::from_utf8_lossy(&bytes));
                            while let Some(pos) = buf.find('\n') {
                                let line = buf[..pos].trim().to_string();
                                buf.drain(..=pos);
                                if let Some(data) = line.strip_prefix("data:") {
                                    let data = data.trim();
                                    if data == "[DONE]" || data.is_empty() {
                                        continue;
                                    }
                                    if let Ok(v) = serde_json::from_str::<serde_json::Value>(data) {
                                        if let Some(delta) = extract_stream_delta_text(&v) {
                                            if ttft_ms.is_none() {
                                                ttft_ms =
                                                    Some(req_start.elapsed().as_secs_f64() * 1000.0);
                                            }
                                            streamed_text.push_str(delta);
                                        }
                                        if let Some(u) = v.get("usage") {
                                            if let Some(pt) =
                                                u.get("prompt_tokens").and_then(|x| x.as_u64())
                                            {
                                                prompt_n = pt;
                                            }
                                            if let Some(ct) =
                                                u.get("completion_tokens").and_then(|x| x.as_u64())
                                            {
                                                predicted_n = ct;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            run_err = Some(format!("Stream error: {e}"));
                            break;
                        }
                    }
                }
            }
            Ok(resp) => {
                run_err = Some(format!("HTTP {}", resp.status()));
            }
            Err(e) => {
                run_err = Some(format!("Request error: {e}"));
            }
        }

        let total_ms = req_start.elapsed().as_secs_f64() * 1000.0;

        // Sample peak GPU VRAM while model is still loaded, then unload cleanly
        let gpu_after = hardware::query_gpu_vram().await;
        let (vram_used, vram_free, has_gpu_sample) = match (gpu_before, gpu_after) {
            (Some(a), Some(b)) => (a.used_mib.max(b.used_mib), a.free_mib.min(b.free_mib), true),
            (Some(g), None) | (None, Some(g)) => (g.used_mib, g.free_mib, true),
            (None, None) => (
                placement.as_ref().map(|p| p.vram_mib as u32).unwrap_or(0),
                MIN_SAFE_FREE_VRAM_MIB + 512,
                false,
            ),
        };
        let _ = crate::magnitude::stop_model(&mag_exe, Some(&model_id)).await;

        let res = if let Some(err) = run_err {
            BenchmarkRunResult {
                label,
                params,
                status: BenchmarkRunStatus::Failed(err),
                metrics: None,
                score: 0.0,
                stderr_tail: None,
            }
        } else {
            if prompt_n == 0 {
                prompt_n = estimate_tokens_from_text(&prompt);
            }
            if predicted_n == 0 {
                predicted_n = estimate_tokens_from_text(&streamed_text);
            }
            let first_ms = ttft_ms.unwrap_or(total_ms);
            let (ttft_final, pp_tps, tg_tps) =
                compute_streaming_metrics(first_ms, total_ms, prompt_n, predicted_n);
            let status = if has_gpu_sample && vram_free < MIN_SAFE_FREE_VRAM_MIB {
                BenchmarkRunStatus::LowVramHeadroom
            } else {
                BenchmarkRunStatus::Ok
            };
            BenchmarkRunResult {
                label,
                params,
                status,
                metrics: Some(BenchmarkMetrics {
                    pp_tps,
                    tg_tps,
                    ttft_ms: ttft_final,
                    vram_used_mib: vram_used,
                    vram_free_mib: vram_free,
                    draft_acc_pct: 0.0,
                    wall_s: total_ms / 1000.0,
                    timestamp: Utc::now().format("%Y-%m-%d %H:%M").to_string(),
                    prompt_n: prompt_n as u32,
                    predicted_n: predicted_n as u32,
                    vram_spill_suspected: false,
                    placement_vram_mib: placement.as_ref().map(|p| p.vram_mib),
                    placement_ram_mib: placement.as_ref().map(|p| p.ram_mib),
                    placement_ssd_mib: placement.as_ref().map(|p| p.ssd_mib),
                }),
                score: 0.0,
                stderr_tail: None,
            }
        };

        emit(BenchEvent::RowFinished(res));
    }

    // Tear down Magnitude daemon cleanly and reset GPU/RAM reserves before optional llama-server baseline rows
    crate::magnitude::reset_memory_settings(&mag_exe).await;
    if let Some(pid) = child.id() {
        crate::server::terminate_process_tree(pid);
    }
    let _ = child.kill().await;
    let _ = child.wait().await;

    if !baseline_ctxs.is_empty() && !cancel.is_cancelled() {
        tokio::time::sleep(Duration::from_millis(800)).await;
        let mut tuned_base = base_params.clone();
        tuned_base.runtime = crate::model::RuntimeBackend::LlamaServer;
        tuned_base.fit_mode = true;
        if let Some(ref m) = meta {
            if m.is_moe() && tuned_base.n_cpu_moe.is_none() {
                let gpus = hardware::query_gpus().await;
                let ram = hardware::query_system_ram_async().await;
                let cpu = hardware::query_cpu_topology();
                let _ = crate::gguf::auto_configure_params(
                    m,
                    model_size_bytes,
                    &gpus,
                    &[],
                    ram.as_ref(),
                    Some(&cpu),
                    &mut tuned_base,
                );
            }
        }

        let prompt = build_coding_prompt(grid.prompt_target_k);
        let mag_count = total - baseline_ctxs.len();
        let rep_wrap = Arc::new(move || repaint());
        for (b_idx, (ctx_lbl, ctx_tokens)) in baseline_ctxs.into_iter().enumerate() {
            if cancel.is_cancelled() {
                let _ = tx.send(BenchEvent::Finished { cancelled: true });
                return;
            }
            let overall_idx = mag_count + b_idx;
            let lbl = format!("Llama_{ctx_lbl}_Base");
            let _ = tx.send(BenchEvent::Progress {
                index: overall_idx + 1,
                total,
                current_label: lbl.clone(),
            });
            let mut cand = tuned_base.clone();
            cand.context_size = ctx_tokens;
            cand.port = BENCH_TEMP_PORT;
            let res = run_single_candidate(
                &llama_exe,
                &model_path,
                overall_idx,
                total,
                &lbl,
                &cand,
                base_params.port,
                grid.max_gen_tokens,
                &prompt,
                &http,
                &cancel,
                &tx,
                &rep_wrap,
            )
            .await;
            let failed = matches!(res.status, BenchmarkRunStatus::Failed(_));
            let _ = tx.send(BenchEvent::RowFinished(res));
            if failed {
                let _ = tx.send(BenchEvent::LogLine(format!(
                    "[bench] Skipping larger llama-server baseline contexts after {lbl} failed."
                )));
                break;
            }
            tokio::time::sleep(Duration::from_millis(700)).await;
        }
    }

    let _ = tx.send(BenchEvent::Finished { cancelled: false });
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
                placement_vram_mib: None,
                placement_ram_mib: None,
                placement_ssd_mib: None,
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
        let mut grid = BenchmarkGrid::quick_preset();
        grid.use_llama_bench = false;
        let list = grid.expand(&ServerParams::default());
        assert_eq!(list.len(), 2 * 2 * 2 * 1); // 2 ctx * 2 kv (Q8, Q8K4V) * 2 spec (NoMTP, MTP5) * 1 ub
        assert!(list.iter().any(|(lbl, _)| lbl.contains("NoMTP")));
        assert!(list.iter().any(|(lbl, _)| lbl.contains("Q8K4V")));

        grid.spec_ngram_cache = true;
        let list_ng = grid.expand(&ServerParams::default());
        assert!(list_ng.iter().any(|(lbl, _)| lbl.contains("Ngram")));
    }

    #[test]
    fn llama_bench_grid_scopes_out_speculative_flags() {
        let mut grid = BenchmarkGrid::quick_preset();
        grid.use_llama_bench = true;
        grid.spec_ngram_cache = true;
        let list = grid.expand(&ServerParams::default());
        assert_eq!(list.len(), 1 * 2 * 1 * 1); // 1 ctx * 2 kv * 1 Kernel * 1 ub
        assert!(list.iter().all(|(lbl, _)| lbl.contains("Kernel")));
        assert!(!list.iter().any(|(lbl, _)| lbl.contains("MTP") || lbl.contains("Ngram")));
    }

    #[test]
    fn parses_llama_bench_json_output() {
        let sample = r#"[
            {"n_prompt": 512, "n_gen": 0, "avg_ts": 1420.5},
            {"n_prompt": 0, "n_gen": 128, "avg_ts": 64.25}
        ]"#;
        let (pp, tg) = parse_llama_bench_json(sample).expect("should parse");
        assert!((pp - 1420.5).abs() < 1e-3);
        assert!((tg - 64.25).abs() < 1e-3);
    }

    #[test]
    fn prompt_scaling_grows_with_target_k() {
        let p2 = build_coding_prompt(2);
        let p8 = build_coding_prompt(8);
        let p16 = build_coding_prompt(16);
        assert!(p8.len() > p2.len());
        assert!(p16.len() > p8.len());
    }

    #[test]
    fn magnitude_grid_expands_and_nonce_is_unique() {
        let grid = MagnitudeBenchmarkGrid::default();
        assert!(!grid.compare_llama_baseline);
        let expanded = grid.expand(&ServerParams::default());
        assert_eq!(expanded.len(), 4); // 2 ctx * 2 drafter
        assert!(expanded.iter().any(|(l, _)| l.contains("32K")));
        assert!(expanded.iter().any(|(l, _)| l.contains("NoDraft")));

        let p1 = build_coding_prompt_with_nonce(2, 1);
        let p2 = build_coding_prompt_with_nonce(2, 2);
        assert_ne!(p1, p2);
        assert!(p1.starts_with("# bench_run_id: 1\n"));
        assert!(p2.starts_with("# bench_run_id: 2\n"));

        let (ttft, pp, tg) = compute_streaming_metrics(500.0, 2500.0, 1000, 100);
        assert!((ttft - 500.0).abs() < 1e-3);
        assert!((pp - 2000.0).abs() < 1e-3);
        assert!((tg - 50.0).abs() < 1e-3);

        assert_eq!(estimate_tokens_from_text(""), 0);
        assert_eq!(estimate_tokens_from_text("abcd"), 1);
        assert_eq!(estimate_tokens_from_text("abcdefgh"), 2);

        let think_chunk = json!({"choices":[{"delta":{"reasoning_content":"step 1"}}]});
        assert_eq!(extract_stream_delta_text(&think_chunk), Some("step 1"));
        let content_chunk = json!({"choices":[{"delta":{"content":"hello"}}]});
        assert_eq!(extract_stream_delta_text(&content_chunk), Some("hello"));

        let mut with_base = grid.clone();
        with_base.compare_llama_baseline = true;
        assert_eq!(with_base.total_configs(&ServerParams::default()), 6); // 4 Mag + 2 baseline ctxs
    }
}
