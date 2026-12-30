use crate::hardware::{aggregate_gpu_vram, GpuInfo, RamInfo};
use crate::model::{FlashAttn, KvCacheType, ServerParams, SpecType};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const MAX_STRING_BYTES: u64 = 1024 * 1024; // 1 MiB safety cap per string

#[allow(dead_code)]
#[derive(Debug, Clone, Default)]
pub struct GgufMetadata {
    pub architecture: String,
    pub name: Option<String>,
    pub file_type: Option<u32>,
    pub quant_label: Option<String>,
    pub block_count: Option<u32>,
    pub context_length: Option<u32>,
    pub embedding_length: Option<u32>,
    pub head_count: Option<u32>,
    pub head_count_kv: Option<u32>,
    pub key_length: Option<u32>,
    pub value_length: Option<u32>,
    pub expert_count: Option<u32>,
    pub expert_used_count: Option<u32>,
    pub mtp_layers: Option<u32>,
    pub has_mtp_tensors: bool,
}

impl GgufMetadata {
    pub fn is_moe(&self) -> bool {
        self.expert_count.unwrap_or(0) > 1
    }

    pub fn supports_mtp(&self) -> bool {
        self.mtp_layers.unwrap_or(0) > 0 || self.has_mtp_tensors
    }

    pub fn summary_badge(&self) -> String {
        let mut parts = Vec::new();
        if !self.architecture.is_empty() {
            parts.push(self.architecture.clone());
        }
        if let Some(ref q) = self.quant_label {
            parts.push(q.clone());
        }
        if let Some(layers) = self.block_count {
            parts.push(format!("{layers}L"));
        }
        if let Some(ctx) = self.context_length {
            if ctx >= 1024 {
                parts.push(format!("{}K ctx", ctx / 1024));
            } else {
                parts.push(format!("{ctx} ctx"));
            }
        }
        if let Some(exp) = self.expert_count {
            if exp > 1 {
                if let Some(used) = self.expert_used_count {
                    parts.push(format!("MoE {exp}x (A{used})"));
                } else {
                    parts.push(format!("MoE {exp}x"));
                }
            }
        }
        if self.supports_mtp() {
            parts.push("MTP".to_string());
        }
        parts.join("  |  ")
    }
}

#[derive(Debug, Clone)]
enum ScalarVal {
    U32(u32),
    I32(i32),
    U64(u64),
    Str(String),
}

impl ScalarVal {
    fn as_u32(&self) -> Option<u32> {
        match self {
            ScalarVal::U32(v) => Some(*v),
            ScalarVal::I32(v) if *v >= 0 => Some(*v as u32),
            ScalarVal::U64(v) => u32::try_from(*v).ok(),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            ScalarVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| format!("EOF reading u32: {e}"))?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| format!("EOF reading u64: {e}"))?;
    Ok(u64::from_le_bytes(b))
}

fn read_gguf_string(r: &mut BufReader<File>) -> Result<String, String> {
    let len = read_u64(r)?;
    if len > MAX_STRING_BYTES {
        return Err(format!("GGUF string too large ({len} bytes)"));
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf)
        .map_err(|e| format!("EOF reading string: {e}"))?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn skip_bytes(r: &mut BufReader<File>, n: u64) -> Result<(), String> {
    let mut rem = n;
    while rem > 0 {
        let step = rem.min(i64::MAX as u64) as i64;
        r.seek_relative(step)
            .map_err(|e| format!("Seek failed: {e}"))?;
        rem -= step as u64;
    }
    Ok(())
}

fn scalar_byte_width(vtype: u32) -> Option<u64> {
    match vtype {
        0 | 1 | 7 => Some(1),  // UINT8, INT8, BOOL
        2 | 3 => Some(2),      // UINT16, INT16
        4 | 5 | 6 => Some(4),  // UINT32, INT32, FLOAT32
        10 | 11 | 12 => Some(8), // UINT64, INT64, FLOAT64
        _ => None,
    }
}

fn skip_value(r: &mut BufReader<File>, vtype: u32) -> Result<(), String> {
    if let Some(w) = scalar_byte_width(vtype) {
        return skip_bytes(r, w);
    }
    match vtype {
        8 => {
            let len = read_u64(r)?;
            skip_bytes(r, len)
        }
        9 => {
            let elem_type = read_u32(r)?;
            let count = read_u64(r)?;
            if let Some(w) = scalar_byte_width(elem_type) {
                let total = count.checked_mul(w).ok_or("Array size overflow")?;
                skip_bytes(r, total)
            } else {
                for _ in 0..count {
                    skip_value(r, elem_type)?;
                }
                Ok(())
            }
        }
        other => Err(format!("Unknown GGUF value type {other}")),
    }
}

fn read_or_skip_value(
    r: &mut BufReader<File>,
    vtype: u32,
    keep: bool,
) -> Result<Option<ScalarVal>, String> {
    if !keep {
        skip_value(r, vtype)?;
        return Ok(None);
    }
    match vtype {
        4 => Ok(Some(ScalarVal::U32(read_u32(r)?))),
        5 => {
            let mut b = [0u8; 4];
            r.read_exact(&mut b).map_err(|e| format!("EOF i32: {e}"))?;
            Ok(Some(ScalarVal::I32(i32::from_le_bytes(b))))
        }
        10 => Ok(Some(ScalarVal::U64(read_u64(r)?))),
        8 => Ok(Some(ScalarVal::Str(read_gguf_string(r)?))),
        _ => {
            skip_value(r, vtype)?;
            Ok(None)
        }
    }
}

fn is_interesting_key(key: &str) -> bool {
    key == "general.architecture"
        || key == "general.name"
        || key == "general.file_type"
        || key.ends_with(".block_count")
        || key.ends_with(".context_length")
        || key.ends_with(".embedding_length")
        || key.ends_with(".attention.head_count")
        || key.ends_with(".attention.head_count_kv")
        || key.ends_with(".attention.key_length")
        || key.ends_with(".attention.value_length")
        || key.ends_with(".expert_count")
        || key.ends_with(".expert_used_count")
        || key.ends_with(".nextn_predict_layers")
        || key.contains("mtp")
}

pub fn file_type_to_label(ft: u32) -> Option<&'static str> {
    Some(match ft {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        _ => return None,
    })
}

/// Parse GGUF v2/v3 header metadata and scan tensor names for MTP indicators in ~5ms.
pub fn parse_gguf_metadata(path: &Path) -> Result<GgufMetadata, String> {
    let file = File::open(path).map_err(|e| format!("Failed to open GGUF: {e}"))?;
    let mut r = BufReader::with_capacity(64 * 1024, file);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)
        .map_err(|e| format!("Failed to read magic: {e}"))?;
    if &magic != GGUF_MAGIC {
        return Err("Not a valid GGUF file (bad magic)".to_string());
    }

    let version = read_u32(&mut r)?;
    if version < 2 || version > 3 {
        return Err(format!("Unsupported GGUF version {version}"));
    }

    let tensor_count = read_u64(&mut r)?;
    let kv_count = read_u64(&mut r)?;
    if kv_count > 100_000 {
        return Err(format!("Unreasonable GGUF KV count ({kv_count})"));
    }

    let mut kvs: HashMap<String, ScalarVal> = HashMap::new();
    for _ in 0..kv_count {
        let key = read_gguf_string(&mut r)?;
        let vtype = read_u32(&mut r)?;
        let keep = is_interesting_key(&key);
        if let Some(val) = read_or_skip_value(&mut r, vtype, keep)? {
            kvs.insert(key, val);
        }
    }

    // Quickly scan tensor names for MTP heads (e.g. "mtp.0..." or "blk.N.mtp...")
    let mut has_mtp_tensors = false;
    let scan_limit = tensor_count.min(20_000);
    for _ in 0..scan_limit {
        let Ok(tname) = read_gguf_string(&mut r) else {
            break;
        };
        let low = tname.to_ascii_lowercase();
        if low.starts_with("mtp.") || low.contains(".mtp.") || low.contains("_mtp_") {
            has_mtp_tensors = true;
        }
        let Ok(n_dims) = read_u32(&mut r) else {
            break;
        };
        // Skip dims (n_dims * 8) + ggml_type (4) + offset (8)
        let skip = (n_dims as u64) * 8 + 12;
        if skip_bytes(&mut r, skip).is_err() {
            break;
        }
    }

    let arch = kvs
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let get_arch_u32 = |suffix: &str| -> Option<u32> {
        if !arch.is_empty() {
            if let Some(v) = kvs.get(&format!("{arch}.{suffix}")).and_then(|v| v.as_u32()) {
                return Some(v);
            }
        }
        kvs.iter()
            .find(|(k, _)| k.ends_with(&format!(".{suffix}")))
            .and_then(|(_, v)| v.as_u32())
    };

    let file_type = kvs.get("general.file_type").and_then(|v| v.as_u32());
    let quant_label = file_type.and_then(file_type_to_label).map(|s| s.to_string());
    let block_count = get_arch_u32("block_count");
    let context_length = get_arch_u32("context_length");
    let embedding_length = get_arch_u32("embedding_length");
    let head_count = get_arch_u32("attention.head_count");
    let head_count_kv = get_arch_u32("attention.head_count_kv");
    let key_length = get_arch_u32("attention.key_length");
    let value_length = get_arch_u32("attention.value_length");
    let expert_count = get_arch_u32("expert_count");
    let expert_used_count = get_arch_u32("expert_used_count");
    let mtp_layers = get_arch_u32("nextn_predict_layers");

    Ok(GgufMetadata {
        architecture: arch,
        name: kvs
            .get("general.name")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string()),
        file_type,
        quant_label,
        block_count,
        context_length,
        embedding_length,
        head_count,
        head_count_kv,
        key_length,
        value_length,
        expert_count,
        expert_used_count,
        mtp_layers,
        has_mtp_tensors,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VramFitStatus {
    Comfortable,
    Tight,
    LikelyOom,
    CpuOnly,
}

#[derive(Debug, Clone, Copy)]
pub struct VramEstimate {
    pub weights_gpu_mib: u64,
    pub kv_cache_mib: u64,
    pub compute_overhead_mib: u64,
    pub total_mib: u64,
    pub fit_status: VramFitStatus,
}

fn kv_bytes_per_elem(ct: KvCacheType) -> f64 {
    match ct {
        KvCacheType::F16 => 2.0,
        KvCacheType::Q8_0 => 1.0625,
        KvCacheType::Q4_0 => 0.5625,
    }
}

/// Live pre-launch VRAM + KV-cache estimator using parsed GGUF geometry and `ServerParams`.
/// All arithmetic uses guarded `u64`/`f64` to prevent division-by-zero or integer overflow.
/// Build an explicit layer-list `llama.cpp` `-ot` regex offloading only upper-layer FFN tensors to CPU RAM
/// (e.g. `blk\.(24|25|26|27)\.ffn_.*=CPU`), avoiding compressed digit-range off-by-one bugs.
pub fn build_ffn_offload_regex(start_layer: u32, total_layers: u32) -> String {
    if total_layers == 0 || start_layer >= total_layers {
        return String::new();
    }
    let list: Vec<String> = (start_layer..total_layers).map(|l| l.to_string()).collect();
    if list.is_empty() {
        return String::new();
    }
    format!(r"blk\.({})\.ffn_.*=CPU", list.join("|"))
}

/// Estimate the fraction of total dense layers whose FFN tensors are offloaded to CPU via `-ot`.
pub fn parse_ffn_offload_fraction(override_tensor: &str, total_layers: u32) -> f64 {
    let s = override_tensor.trim();
    if s.is_empty() || total_layers == 0 {
        return 0.0;
    }
    let low = s.to_ascii_lowercase();
    if !low.contains("ffn_") || !low.contains("=cpu") {
        return 0.0;
    }
    if let (Some(open), Some(close)) = (s.find("blk\\.("), s.find(")\\.ffn_")) {
        let inner = &s[open + 6..close];
        if inner.contains('|') || inner.chars().all(|c| c.is_ascii_digit()) {
            let count = inner
                .split('|')
                .filter(|tok| !tok.is_empty() && tok.chars().all(|c| c.is_ascii_digit()))
                .count();
            return (count as f64 / total_layers as f64).clamp(0.0, 1.0);
        }
    }
    // Wildcard FFN offload (e.g. `.ffn_.*_exps.=CPU`)
    if low.contains("ffn_.*") {
        return 0.75;
    }
    0.0
}

/// Live pre-launch VRAM + KV-cache estimator using parsed GGUF geometry and `ServerParams`.
/// All arithmetic uses guarded `u64`/`f64` to prevent division-by-zero or integer overflow.
pub fn estimate_vram_usage(
    meta: Option<&GgufMetadata>,
    model_size_bytes: u64,
    params: &ServerParams,
    free_vram_mib: u64,
) -> VramEstimate {
    if params.gpu_layers <= 0 {
        return VramEstimate {
            weights_gpu_mib: 0,
            kv_cache_mib: 0,
            compute_overhead_mib: 0,
            total_mib: 0,
            fit_status: VramFitStatus::CpuOnly,
        };
    }

    let model_mib = (model_size_bytes / (1024 * 1024)).max(1) as f64;
    let layers_u32 = meta.and_then(|m| m.block_count).unwrap_or(32).max(1);
    let layers = layers_u32 as f64;
    let gpu_layers = (params.gpu_layers as f64).clamp(0.0, layers);
    let layer_frac = (gpu_layers / layers).clamp(0.0, 1.0);

    // Account for MoE CPU expert offload (-ncmoe) or Dense Hybrid FFN offload (-ot)
    let offload_gpu_factor = if meta.is_some_and(|m| m.is_moe()) {
        if let Some(ncmoe) = params.n_cpu_moe {
            let cpu_frac = (ncmoe as f64 / layers).clamp(0.0, 1.0);
            (1.0 - 0.70 * cpu_frac).clamp(0.25, 1.0)
        } else {
            1.0
        }
    } else {
        let ffn_cpu_frac = parse_ffn_offload_fraction(&params.override_tensor, layers_u32);
        // FFN/MLP matrices represent ~68% of dense transformer layer weights
        (1.0 - 0.68 * ffn_cpu_frac).clamp(0.28, 1.0)
    };
    let weights_gpu_mib = (model_mib * layer_frac * offload_gpu_factor).round() as u64;

    // KV Cache estimate: layers * head_count_kv * (k_dim * k_bytes + v_dim * v_bytes) * ctx * slots
    let kv_cache_mib = if params.no_kv_offload {
        0
    } else {
        let head_count = meta.and_then(|m| m.head_count).unwrap_or(32).max(1) as f64;
        let head_count_kv = meta.and_then(|m| m.head_count_kv).unwrap_or(8).max(1) as f64;
        let embd = meta
            .and_then(|m| m.embedding_length)
            .unwrap_or(4096)
            .max(256) as f64;
        let default_head_dim = (embd / head_count).clamp(32.0, 512.0);
        let k_dim = meta
            .and_then(|m| m.key_length)
            .map(|v| v as f64)
            .unwrap_or(default_head_dim);
        let v_dim = meta
            .and_then(|m| m.value_length)
            .map(|v| v as f64)
            .unwrap_or(default_head_dim);

        let ctx = (params.context_size as f64).max(512.0);
        let slots = (params.parallel_slots as f64).max(1.0);
        let bytes_per_tok_layer = head_count_kv
            * (k_dim * kv_bytes_per_elem(params.cache_type_k)
                + v_dim * kv_bytes_per_elem(params.cache_type_v));
        let kv_bytes = gpu_layers * bytes_per_tok_layer * ctx * slots;
        (kv_bytes / (1024.0 * 1024.0)).ceil() as u64
    };

    // Compute buffer + CUDA/Vulkan graph overhead (~320-640 MiB)
    let batch_extra = ((params.batch_size as u64) / 1024).saturating_mul(64);
    let compute_overhead_mib = (320 + batch_extra).min(1024);

    let total_mib = weights_gpu_mib
        .saturating_add(kv_cache_mib)
        .saturating_add(compute_overhead_mib);

    let fit_status = if free_vram_mib == 0 {
        VramFitStatus::Tight
    } else if total_mib + 600 <= free_vram_mib {
        VramFitStatus::Comfortable
    } else if total_mib <= free_vram_mib {
        VramFitStatus::Tight
    } else {
        VramFitStatus::LikelyOom
    };

    VramEstimate {
        weights_gpu_mib,
        kv_cache_mib,
        compute_overhead_mib,
        total_mib,
        fit_status,
    }
}

/// Auto-tune `ServerParams` based on parsed GGUF metadata, model size, live GPU VRAM, System RAM, and CPU topology.
/// Returns a concise human-readable summary of applied recommendations.
pub fn auto_configure_params(
    meta: &GgufMetadata,
    model_size_bytes: u64,
    gpus: &[GpuInfo],
    devices: &[String],
    ram: Option<&RamInfo>,
    cpu: Option<&crate::hardware::CpuTopology>,
    params: &mut ServerParams,
) -> String {
    let model_mib = (model_size_bytes / (1024 * 1024)).max(1);
    let native_ctx = meta.context_length.unwrap_or(32768).clamp(4096, 131072);
    let layers = meta.block_count.unwrap_or(32).max(1);

    // Determine usable GPU VRAM budget (with Apple Silicon Metal unified-memory fallback)
    let is_metal = devices.iter().any(|d| d.starts_with("Metal"));
    let free_vram_mib: u64 = if let Some(g) = aggregate_gpu_vram(gpus) {
        g.free_mib as u64
    } else if is_metal {
        ram.map(|r| (r.free_mib * 3) / 4).unwrap_or(0)
    } else {
        0
    };

    params.flash_attn = FlashAttn::On;
    params.parallel_slots = 1;
    if params.cache_reuse == 0 {
        params.cache_reuse = 256;
    }

    let mut notes = Vec::new();
    let is_chat_single_slot =
        params.server_mode == crate::model::ServerMode::Chat && params.parallel_slots == 1;

    // Strict priority: DraftMtp (if model supports) -> preserve external draft -> NgramCache (Chat + single slot only)
    if meta.supports_mtp() {
        params.spec_type = SpecType::DraftMtp;
        params.spec_draft_n_max = 5;
        notes.push("MTP-5 enabled".to_string());
    } else {
        if params.spec_type == SpecType::DraftMtp {
            params.spec_type = SpecType::None;
        }
        if is_chat_single_slot && params.spec_type == SpecType::None {
            params.spec_type = SpecType::NgramCache;
            notes.push("ngram-cache enabled (0 VRAM coding boost)".to_string());
        }
    }

    let apply_hybrid_cpu_tuning = |p: &mut ServerParams, out: &mut Vec<String>| {
        p.slot_save_enabled = true;
        if let Some(c) = cpu {
            p.threads = Some(c.recommended_gen_threads);
            p.threads_batch = Some(c.recommended_batch_threads);
            p.process_priority = 2;
            out.push(format!(
                "P-core -t {} / -tb {} + --prio 2 + SSD slot cache",
                c.recommended_gen_threads, c.recommended_batch_threads
            ));
        } else {
            p.process_priority = 2;
            out.push("--prio 2 + SSD slot cache".to_string());
        }
    };

    if free_vram_mib == 0 {
        // CPU-only fallback
        params.gpu_layers = 0;
        params.n_cpu_moe = None;
        params.override_tensor.clear();
        params.fit_mode = false;
        params.context_size = native_ctx.min(16384);
        params.cache_type_k = KvCacheType::Q8_0;
        params.cache_type_v = KvCacheType::Q8_0;
        apply_hybrid_cpu_tuning(params, &mut notes);
        notes.insert(0, "CPU mode (-ngl 0, 16K Q8 KV)".to_string());
    } else if meta.is_moe() && model_mib + 1500 > free_vram_mib {
        // Large MoE exceeding VRAM: keep attention + KV on GPU, offload MoE experts to CPU RAM
        params.gpu_layers = 999;
        params.override_tensor.clear();
        params.fit_mode = true;
        params.no_kv_offload = false;
        params.cache_type_k = KvCacheType::Q8_0;
        params.cache_type_v = KvCacheType::Q4_0;
        params.context_size = native_ctx.min(32768);
        let deficit_ratio =
            ((model_mib + 1500 - free_vram_mib) as f64 / model_mib as f64).clamp(0.15, 1.0);
        let ncmoe = ((layers as f64) * deficit_ratio).ceil() as u32;
        params.n_cpu_moe = Some(ncmoe.clamp(1, layers));
        notes.insert(
            0,
            format!(
                "MoE Hybrid Offload (-ngl 999, -ncmoe {}, -fit on, {}K Q8K/Q4V)",
                params.n_cpu_moe.unwrap(),
                params.context_size / 1024
            ),
        );
        apply_hybrid_cpu_tuning(params, &mut notes);
    } else if model_mib + 2000 < free_vram_mib {
        // Comfortable full GPU fit
        params.gpu_layers = 999;
        params.n_cpu_moe = None;
        params.override_tensor.clear();
        params.fit_mode = false;
        params.no_kv_offload = false;
        params.cache_type_k = KvCacheType::Q8_0;
        params.cache_type_v = KvCacheType::Q8_0;
        params.context_size = native_ctx.min(65536);
        notes.insert(
            0,
            format!(
                "Full GPU (-ngl 999, {}K Q8 KV)",
                params.context_size / 1024
            ),
        );
    } else if model_mib + 700 < free_vram_mib {
        // Tight full GPU fit -> asymmetric Q8K/Q4V + --fit on
        params.gpu_layers = 999;
        params.n_cpu_moe = None;
        params.override_tensor.clear();
        params.fit_mode = true;
        params.no_kv_offload = false;
        params.cache_type_k = KvCacheType::Q8_0;
        params.cache_type_v = KvCacheType::Q4_0;
        params.context_size = native_ctx.min(32768);
        notes.insert(
            0,
            format!(
                "Tight GPU (-ngl 999, -fit on, {}K Q8K/Q4V)",
                params.context_size / 1024
            ),
        );
    } else {
        // Dense model larger than VRAM
        let spill_mib = model_mib.saturating_add(1200).saturating_sub(free_vram_mib);
        params.n_cpu_moe = None;
        params.no_kv_offload = false;
        params.cache_type_k = KvCacheType::Q8_0;
        params.cache_type_v = KvCacheType::Q4_0;

        if spill_mib <= 4608 {
            // Mild spill (<= 4.5 GB): Dense Hybrid Offload — keep Attention + KV in VRAM, offload upper FFN to RAM
            // Keep -fit off so llama-server honors exact explicit -ot placement.
            let ffn_mib_total = (model_mib as f64) * 0.68;
            let ffn_mib_per_layer = (ffn_mib_total / layers as f64).max(1.0);
            let offload_layers =
                ((spill_mib as f64 / ffn_mib_per_layer).ceil() as u32).clamp(1, layers);
            let start_layer = layers.saturating_sub(offload_layers);
            params.gpu_layers = 999;
            params.fit_mode = false;
            params.override_tensor = build_ffn_offload_regex(start_layer, layers);
            params.context_size = native_ctx.min(24576);
            notes.insert(
                0,
                format!(
                    "Dense Hybrid Offload (-ngl 999, -ot FFN L{start_layer}-L{}, {}K Q8K/Q4V, ~{:.1} GB RAM spill)",
                    layers.saturating_sub(1),
                    params.context_size / 1024,
                    spill_mib as f64 / 1024.0
                ),
            );
            apply_hybrid_cpu_tuning(params, &mut notes);
        } else {
            // Heavy spill (> 4.5 GB): blunt partial offload with clear warning for coding agents
            let mib_per_layer = (model_mib as f64 / layers as f64).max(1.0);
            let usable = free_vram_mib.saturating_sub(1024) as f64;
            let est_ngl = ((usable / mib_per_layer).floor() as i32).clamp(0, layers as i32);
            params.gpu_layers = est_ngl;
            params.override_tensor.clear();
            params.fit_mode = true;
            params.context_size = native_ctx.min(16384);
            notes.insert(
                0,
                format!(
                    "Heavy spill (~{:.1} GB) — partial offload (-ngl {est_ngl}/{layers}, 16K Q8K/Q4V); prefer smaller quant or MoE model for coding agents",
                    spill_mib as f64 / 1024.0
                ),
            );
            apply_hybrid_cpu_tuning(params, &mut notes);
        }
    }

    format!("Auto-configured: {}", notes.join(" + "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn parses_synthetic_gguf_v3_with_moe_and_mtp_and_skips_arrays() {
        let mut data = Vec::new();
        data.extend_from_slice(b"GGUF");
        data.extend_from_slice(&3u32.to_le_bytes()); // version 3
        data.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
        data.extend_from_slice(&6u64.to_le_bytes()); // 6 KV entries

        // 1. general.architecture = "qwen3moe"
        write_gguf_str(&mut data, "general.architecture");
        data.extend_from_slice(&8u32.to_le_bytes());
        write_gguf_str(&mut data, "qwen3moe");

        // 2. general.file_type = 15 (Q4_K_M)
        write_gguf_str(&mut data, "general.file_type");
        data.extend_from_slice(&4u32.to_le_bytes());
        data.extend_from_slice(&15u32.to_le_bytes());

        // 3. qwen3moe.block_count = 48
        write_gguf_str(&mut data, "qwen3moe.block_count");
        data.extend_from_slice(&4u32.to_le_bytes());
        data.extend_from_slice(&48u32.to_le_bytes());

        // 4. qwen3moe.context_length = 65536
        write_gguf_str(&mut data, "qwen3moe.context_length");
        data.extend_from_slice(&4u32.to_le_bytes());
        data.extend_from_slice(&65536u32.to_le_bytes());

        // 5. qwen3moe.expert_count = 128
        write_gguf_str(&mut data, "qwen3moe.expert_count");
        data.extend_from_slice(&4u32.to_le_bytes());
        data.extend_from_slice(&128u32.to_le_bytes());

        // 6. tokenizer.ggml.tokens = array of 2 strings (should be skipped cleanly)
        write_gguf_str(&mut data, "tokenizer.ggml.tokens");
        data.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        data.extend_from_slice(&8u32.to_le_bytes()); // STRING
        data.extend_from_slice(&2u64.to_le_bytes()); // count = 2
        write_gguf_str(&mut data, "hello");
        write_gguf_str(&mut data, "world");

        // Tensor 0: "mtp.0.weight" (1 dim, f16, offset 0)
        write_gguf_str(&mut data, "mtp.0.weight");
        data.extend_from_slice(&1u32.to_le_bytes());
        data.extend_from_slice(&16u64.to_le_bytes());
        data.extend_from_slice(&1u32.to_le_bytes());
        data.extend_from_slice(&0u64.to_le_bytes());

        let tmp = std::env::temp_dir().join(format!("test_gguf_{}.gguf", uuid::Uuid::new_v4()));
        let mut f = File::create(&tmp).unwrap();
        f.write_all(&data).unwrap();

        let meta = parse_gguf_metadata(&tmp).expect("parse synthetic GGUF");
        assert_eq!(meta.architecture, "qwen3moe");
        assert_eq!(meta.quant_label.as_deref(), Some("Q4_K_M"));
        assert_eq!(meta.block_count, Some(48));
        assert_eq!(meta.context_length, Some(65536));
        assert_eq!(meta.expert_count, Some(128));
        assert!(meta.is_moe());
        assert!(meta.supports_mtp());

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn auto_configure_handles_moe_and_dense_scenarios() {
        let moe = GgufMetadata {
            architecture: "qwen3moe".into(),
            block_count: Some(48),
            context_length: Some(65536),
            expert_count: Some(128),
            expert_used_count: Some(8),
            ..Default::default()
        };
        let gpu_8gb = vec![GpuInfo {
            index: 0,
            name: "RTX 4060".into(),
            used_mib: 600,
            free_mib: 7500,
            total_mib: 8192,
        }];
        let mut p = ServerParams::default();
        auto_configure_params(&moe, 18 * 1024 * 1024 * 1024, &gpu_8gb, &[], None, None, &mut p);
        assert!(p.n_cpu_moe.unwrap_or(0) > 0);
        assert!(p.fit_mode);
        assert_eq!(p.cache_type_k, KvCacheType::Q8_0);
        assert_eq!(p.cache_type_v, KvCacheType::Q4_0);
    }

    #[test]
    fn vram_estimator_scales_with_kv_quant_slots_and_moe() {
        let meta = GgufMetadata {
            architecture: "qwen3".into(),
            block_count: Some(36),
            context_length: Some(65536),
            embedding_length: Some(4096),
            head_count: Some(32),
            head_count_kv: Some(8),
            ..Default::default()
        };
        let mut p_f16 = ServerParams::default();
        p_f16.gpu_layers = 99;
        p_f16.context_size = 32768;
        p_f16.cache_type_k = KvCacheType::F16;
        p_f16.cache_type_v = KvCacheType::F16;

        let mut p_q8_q4 = p_f16.clone();
        p_q8_q4.cache_type_k = KvCacheType::Q8_0;
        p_q8_q4.cache_type_v = KvCacheType::Q4_0;

        let est_f16 = estimate_vram_usage(Some(&meta), 5 * 1024 * 1024 * 1024, &p_f16, 12000);
        let est_q = estimate_vram_usage(Some(&meta), 5 * 1024 * 1024 * 1024, &p_q8_q4, 12000);
        assert!(est_q.kv_cache_mib < est_f16.kv_cache_mib);
        assert_eq!(est_q.fit_status, VramFitStatus::Comfortable);

        let est_oom = estimate_vram_usage(Some(&meta), 5 * 1024 * 1024 * 1024, &p_f16, 4000);
        assert_eq!(est_oom.fit_status, VramFitStatus::LikelyOom);
    }
}
