use crate::store::parse_split_gguf_stem;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncSeekExt, AsyncWriteExt, SeekFrom};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

const USER_AGENT: &str = "llama-launcher/0.1 (cross-platform)";
const MIN_PARALLEL_BYTES: u64 = 8 * 1024 * 1024; // 8 MiB
const MAX_CHUNK_RETRIES: usize = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HfSortMode {
    Trending,
    Downloads,
    LastModified,
}

impl HfSortMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Trending => "Trending",
            Self::Downloads => "Most Downloaded",
            Self::LastModified => "Recent",
        }
    }

    pub fn api_param(self) -> &'static str {
        match self {
            Self::Trending => "trendingScore",
            Self::Downloads => "downloads",
            Self::LastModified => "lastModified",
        }
    }

    pub const ALL: [Self; 3] = [Self::Trending, Self::Downloads, Self::LastModified];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HfCategoryFilter {
    All,
    Coding,
    Reasoning,
    Vision,
    MoE,
}

impl HfCategoryFilter {
    pub fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::Coding => "Coding",
            Self::Reasoning => "Reasoning",
            Self::Vision => "Vision",
            Self::MoE => "MoE",
        }
    }

    pub fn query_hint(self) -> &'static str {
        match self {
            Self::All => "",
            Self::Coding => "coder",
            Self::Reasoning => "reasoning",
            Self::Vision => "vl",
            Self::MoE => "moe",
        }
    }

    pub const ALL: [Self; 5] = [
        Self::All,
        Self::Coding,
        Self::Reasoning,
        Self::Vision,
        Self::MoE,
    ];
}

#[derive(Debug, Clone)]
pub struct HfModelSummary {
    pub id: String,
    pub author: String,
    pub name: String,
    pub likes: u64,
    pub downloads: u64,
    pub last_modified: String,
    pub gated: bool,
    pub pipeline_tag: String,
    pub params_label: Option<String>,
    pub params_billions: Option<f32>,
    pub active_params_billions: Option<f32>,
    pub arch_label: String,
    pub capabilities: Vec<String>,
}

impl HfModelSummary {
    pub fn is_moe(&self) -> bool {
        self.active_params_billions.is_some()
            || self.capabilities.iter().any(|c| c.eq_ignore_ascii_case("MoE"))
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct HostSpec {
    pub vram_mib: u32,
    pub ram_mib: u64,
}

/// Realistic OS-reserve RAM budget: leaves ~4.5 GiB for OS/browser/editor,
/// capped at 88% of total RAM for large systems.
pub fn usable_ram_mib(total_ram_mib: u64) -> u64 {
    if total_ram_mib == 0 {
        return 0;
    }
    let reserve_applied = total_ram_mib.saturating_sub(4608);
    let pct_cap = (total_ram_mib as f64 * 0.88).round() as u64;
    reserve_applied.min(pct_cap)
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostFit {
    FullGpu,
    PartialGpu,
    CpuOnly,
    TooLarge,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HybridOffloadTier {
    /// Fits entirely inside GPU VRAM with compute/KV headroom.
    FullGpu,
    /// MoE model spilling inactive experts to RAM (-ngl 999 -ncmoe). Fast decode.
    MoeHybridFast,
    /// MoE model exceeding VRAM + usable RAM that passes the active-expert VRAM floor for Magnitude SSD streaming.
    MoeSsdStream,
    /// Dense model spilling <= 4.5 GiB of FFN weights to RAM (-ot FFN). Usable decode.
    DenseHybridMild,
    /// Heavy VRAM spill (> 4.5 GiB dense or very large MoE) that fits in VRAM + RAM. Slow decode.
    HybridSlow,
    /// No dedicated GPU; fits inside usable system RAM.
    CpuOnly,
    /// Exceeds realistic VRAM + usable RAM budget (would thrash SSD swap).
    TooLarge,
    Unknown,
}

impl HybridOffloadTier {
    pub fn label(self, is_estimate: bool) -> &'static str {
        match self {
            Self::FullGpu => {
                if is_estimate {
                    "Full GPU (est.)"
                } else {
                    "Full GPU"
                }
            }
            Self::MoeHybridFast => {
                if is_estimate {
                    "Hybrid Offload: MoE Fast (est.)"
                } else {
                    "Hybrid Offload: MoE Fast"
                }
            }
            Self::MoeSsdStream => {
                if is_estimate {
                    "Hybrid Offload: SSD (Magnitude, est.)"
                } else {
                    "Hybrid Offload: SSD (Magnitude)"
                }
            }
            Self::DenseHybridMild => {
                if is_estimate {
                    "Hybrid Offload: Mild (est.)"
                } else {
                    "Hybrid Offload: Mild"
                }
            }
            Self::HybridSlow => {
                if is_estimate {
                    "Hybrid Offload: Slow (est.)"
                } else {
                    "Hybrid Offload: Slow"
                }
            }
            Self::CpuOnly => "CPU / RAM Fit",
            Self::TooLarge => "Too Large",
            Self::Unknown => "",
        }
    }

    pub fn tooltip(self) -> &'static str {
        match self {
            Self::FullGpu => "Fits completely in GPU VRAM at Q4_K_M with room for KV cache.",
            Self::MoeHybridFast => "MoE model: active experts stay in GPU VRAM while inactive experts sit in RAM (-ngl 999 -ncmoe). Practical coding speed.",
            Self::MoeSsdStream => "MoE model exceeds VRAM + usable RAM, but active experts fit in VRAM. Magnitude CLI can stream cold experts from SSD.",
            Self::DenseHybridMild => "Dense model with mild spill (<= 4.5 GiB). Auto-Configure offloads top FFN layers to RAM (-ot FFN) to avoid severe slowdown.",
            Self::HybridSlow => "Exceeds VRAM by > 4.5 GiB. Fits in RAM, but expect slower token generation due to PCIe/RAM bandwidth limits.",
            Self::CpuOnly => "No GPU detected; model fits in usable system RAM (with 4.5 GiB OS reserve).",
            Self::TooLarge => "Exceeds VRAM + usable RAM budget (4.5 GiB OS reserve) at Q4_K_M. Would thrash SSD swap. Inspect Model Details for smaller quants.",
            Self::Unknown => "Model size could not be estimated from repo metadata. Inspect Model Details for exact file sizes.",
        }
    }

    pub fn is_hybrid(self) -> bool {
        matches!(
            self,
            Self::MoeHybridFast | Self::MoeSsdStream | Self::DenseHybridMild | Self::HybridSlow
        )
    }

    pub fn fits_pc_with_magnitude(self, mag_installed: bool) -> bool {
        match self {
            Self::TooLarge => false,
            Self::MoeSsdStream => mag_installed,
            _ => true,
        }
    }

    pub fn sort_rank(self) -> u8 {
        match self {
            Self::FullGpu => 0,
            Self::MoeHybridFast => 1,
            Self::MoeSsdStream => 2,
            Self::DenseHybridMild => 3,
            Self::HybridSlow => 4,
            Self::CpuOnly => 5,
            Self::Unknown => 6,
            Self::TooLarge => 7,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HfFitFilter {
    All,
    FitsMyPc,
    HybridOffload,
    FullGpuOnly,
}

impl HfFitFilter {
    pub fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::FitsMyPc => "Fits My PC",
            Self::HybridOffload => "Hybrid Offload",
            Self::FullGpuOnly => "Full GPU",
        }
    }

    pub const ALL: [Self; 3] = [Self::FitsMyPc, Self::HybridOffload, Self::FullGpuOnly];
}

/// Classify Hybrid Offload feasibility for a specific GGUF file size using realistic OS-reserve RAM.
pub fn classify_hybrid_offload(
    size_bytes: u64,
    is_moe: bool,
    active_params_b: Option<f32>,
    host: HostSpec,
) -> HybridOffloadTier {
    if size_bytes == 0 || (host.vram_mib == 0 && host.ram_mib == 0) {
        return HybridOffloadTier::Unknown;
    }
    let est_needed_bytes = (size_bytes as f64) * 1.15;
    let vram_bytes = (host.vram_mib as f64) * 1024.0 * 1024.0;
    let usable_ram_bytes = (usable_ram_mib(host.ram_mib) as f64) * 1024.0 * 1024.0;

    if host.vram_mib == 0 {
        return if est_needed_bytes <= usable_ram_bytes {
            HybridOffloadTier::CpuOnly
        } else {
            HybridOffloadTier::TooLarge
        };
    }

    if est_needed_bytes <= vram_bytes * 0.92 {
        return HybridOffloadTier::FullGpu;
    }

    if est_needed_bytes > vram_bytes * 0.85 + usable_ram_bytes {
        if is_moe {
            let floor_mib = crate::magnitude::estimated_active_vram_floor_mib(active_params_b);
            if host.vram_mib >= floor_mib {
                return HybridOffloadTier::MoeSsdStream;
            }
        }
        return HybridOffloadTier::TooLarge;
    }

    let spill_bytes = (est_needed_bytes - vram_bytes * 0.85).max(0.0);
    if is_moe {
        // MoE is fast when active parameters are small (e.g. <= 8B active) and RAM holds inactive experts.
        if active_params_b.map_or(true, |a| a <= 8.0) {
            HybridOffloadTier::MoeHybridFast
        } else {
            HybridOffloadTier::HybridSlow
        }
    } else if spill_bytes <= 4.5 * 1024.0 * 1024.0 * 1024.0 {
        HybridOffloadTier::DenseHybridMild
    } else {
        HybridOffloadTier::HybridSlow
    }
}

/// Score a catalog card strictly at Q4_K_M (~0.62 GiB/B).
/// Exact per-file fit (including Q3/Q2 quants) is shown inside Model Details.
pub fn classify_model_hybrid_offload(m: &HfModelSummary, host: HostSpec) -> HybridOffloadTier {
    let Some(b) = m.params_billions else {
        return HybridOffloadTier::Unknown;
    };
    let est_q4_bytes = (b as f64 * 0.62 * 1024.0 * 1024.0 * 1024.0) as u64;
    classify_hybrid_offload(est_q4_bytes, m.is_moe(), m.active_params_billions, host)
}

/// Evaluate how well a GGUF file size fits the user's GPU VRAM + System RAM.
#[cfg(test)]
pub fn estimate_host_fit(size_bytes: u64, host: HostSpec) -> HostFit {
    if size_bytes == 0 || (host.vram_mib == 0 && host.ram_mib == 0) {
        return HostFit::Unknown;
    }
    let est_needed_bytes = (size_bytes as f64) * 1.15;
    let vram_bytes = (host.vram_mib as f64) * 1024.0 * 1024.0;
    let ram_budget_bytes = (usable_ram_mib(host.ram_mib) as f64) * 1024.0 * 1024.0;

    if host.vram_mib > 0 {
        if est_needed_bytes <= vram_bytes * 0.92 {
            return HostFit::FullGpu;
        }
        if est_needed_bytes <= (vram_bytes * 0.85 + ram_budget_bytes) {
            return HostFit::PartialGpu;
        }
        return HostFit::TooLarge;
    }
    if est_needed_bytes <= ram_budget_bytes {
        HostFit::CpuOnly
    } else {
        HostFit::TooLarge
    }
}

/// Estimate Q4_K_M footprint from parameter count (billions) to score catalog cards before file fetch.
#[cfg(test)]
pub fn estimate_model_fit_from_params(params_b: Option<f32>, host: HostSpec) -> HostFit {
    let Some(b) = params_b else {
        return HostFit::Unknown;
    };
    // Typical Q4_K_M GGUF is ~0.62 GiB per billion parameters
    let est_q4_bytes = (b as f64 * 0.62 * 1024.0 * 1024.0 * 1024.0) as u64;
    estimate_host_fit(est_q4_bytes, host)
}

fn quant_quality_rank(quant: &str) -> i32 {
    let u = quant.to_ascii_uppercase();
    if u.contains("Q4_K_M") || u.contains("UD-Q4_K_XL") {
        90
    } else if u.contains("Q5_K_M") {
        88
    } else if u.contains("Q6_K") {
        86
    } else if u.contains("Q8_0") {
        84
    } else if u.contains("IQ4_XS") || u.contains("Q4_K_S") || u.contains("Q4_0") {
        80
    } else if u.contains("Q5_K_S") {
        78
    } else if u.contains("Q3_K_M") || u.contains("IQ3_M") {
        65
    } else if u.contains("Q2_K") || u.contains("IQ2") {
        45
    } else if u.contains("F16") || u.contains("BF16") {
        40
    } else {
        50
    }
}

/// Pick the best recommended quantization index for the user's host VRAM + RAM.
pub fn pick_recommended_quant(items: &[HfGgufItem], host: HostSpec) -> Option<usize> {
    pick_recommended_quant_with_moe(items, false, None, host)
}

pub fn pick_recommended_quant_with_moe(
    items: &[HfGgufItem],
    is_moe: bool,
    active_params_b: Option<f32>,
    host: HostSpec,
) -> Option<usize> {
    let mut best: Option<(i32, usize)> = None;
    for (idx, it) in items.iter().enumerate() {
        if it.is_mmproj || it.total_bytes == 0 {
            continue;
        }
        let tier = classify_hybrid_offload(it.total_bytes, is_moe, active_params_b, host);
        let fit_bonus = match tier {
            HybridOffloadTier::FullGpu => 1000,
            HybridOffloadTier::MoeHybridFast => 700,
            HybridOffloadTier::MoeSsdStream => 600,
            HybridOffloadTier::DenseHybridMild => 550,
            HybridOffloadTier::HybridSlow => 420,
            HybridOffloadTier::CpuOnly => 350,
            HybridOffloadTier::Unknown => 300,
            HybridOffloadTier::TooLarge => 0,
        };
        let score = fit_bonus + quant_quality_rank(&it.quant_label);
        if best.is_none_or(|(bs, _)| score > bs) {
            best = Some((score, idx));
        }
    }
    best.map(|(_, idx)| idx)
}

/// Parse parameter count label & billions from model name (e.g. `Qwen4-35B-A3B` -> `("35B-A3B", 35.0)`).
pub fn parse_model_params(name: &str) -> (Option<String>, Option<f32>) {
    let tokens: Vec<&str> = name.split(['-', '_', ' ', '/']).collect();
    for (i, tok) in tokens.iter().enumerate() {
        let up = tok.to_ascii_uppercase();
        if let Some(num_str) = up.strip_suffix('B') {
            if !num_str.is_empty()
                && num_str.chars().all(|c| c.is_ascii_digit() || c == '.')
                && num_str.chars().any(|c| c.is_ascii_digit())
            {
                if let Ok(val) = num_str.parse::<f32>() {
                    if (0.1..=2000.0).contains(&val) {
                        // Check if followed by active-param MoE suffix like `A3B` or `A22B`
                        if let Some(next) = tokens.get(i + 1) {
                            let nu = next.to_ascii_uppercase();
                            if nu.starts_with('A')
                                && nu.ends_with('B')
                                && nu.len() >= 3
                                && nu[1..nu.len() - 1]
                                    .chars()
                                    .all(|c| c.is_ascii_digit() || c == '.')
                            {
                                return (Some(format!("{up}-{nu}")), Some(val));
                            }
                        }
                        return (Some(up), Some(val));
                    }
                }
            }
        }
    }
    (None, None)
}

/// Extract active parameter count in billions from a parsed label like `"35B-A3B"` -> `Some(3.0)`.
pub fn parse_active_params_billions(params_label: Option<&str>) -> Option<f32> {
    let lbl = params_label?;
    let (_, after) = lbl.split_once("-A")?;
    let num = after.strip_suffix('B')?;
    num.parse::<f32>().ok().filter(|v| *v > 0.0)
}

fn infer_arch_and_capabilities(
    name: &str,
    tags: &[String],
    pipeline_tag: &str,
) -> (String, Vec<String>) {
    let hay = format!("{} {} {}", name, pipeline_tag, tags.join(" ")).to_ascii_lowercase();
    let arch = if hay.contains("qwen4") {
        "qwen4"
    } else if hay.contains("qwen3") {
        "qwen3"
    } else if hay.contains("qwen2") || hay.contains("qwen") {
        "qwen"
    } else if hay.contains("deepseek") {
        "deepseek"
    } else if hay.contains("gemma") {
        "gemma"
    } else if hay.contains("llama") {
        "llama"
    } else if hay.contains("mistral") || hay.contains("mixtral") || hay.contains("devstral") {
        "mistral"
    } else if hay.contains("phi") {
        "phi"
    } else if hay.contains("glm") {
        "glm"
    } else {
        "llm"
    }
    .to_string();

    let mut caps = Vec::new();
    if hay.contains("vision")
        || hay.contains("-vl")
        || hay.contains("multimodal")
        || hay.contains("image-text-to-text")
    {
        caps.push("Vision".to_string());
    }
    if hay.contains("tool") || hay.contains("function") || hay.contains("agent") || hay.contains("coder") {
        caps.push("Tool Use".to_string());
    }
    if hay.contains("reason") || hay.contains("think") || hay.contains("r1") || hay.contains("distill") {
        caps.push("Reasoning".to_string());
    }
    if hay.contains("coder") || hay.contains("code") || hay.contains("devstral") {
        caps.push("Coding".to_string());
    }
    if hay.contains("moe") || hay.contains("-a3b") || hay.contains("-a22b") || hay.contains("mixtral") {
        caps.push("MoE".to_string());
    }
    (arch, caps)
}

/// Strip YAML frontmatter, HTML comments/tags, and decode common HTML entities from a HF README.
#[cfg_attr(not(test), allow(dead_code))]
pub fn strip_readme_frontmatter(raw: &str) -> String {
    let trimmed = raw.trim_start_matches('\u{feff}').trim_start();
    let body = if let Some(rest) = trimmed.strip_prefix("---") {
        if let Some(end) = rest.find("\n---") {
            rest[end + 4..].trim_start()
        } else {
            trimmed
        }
    } else {
        trimmed
    };

    let cleaned = strip_html_tags(body);
    if cleaned.len() > 8000 {
        let mut cut = 8000;
        while !cleaned.is_char_boundary(cut) && cut > 0 {
            cut -= 1;
        }
        format!("{}\n\n... (truncated)", &cleaned[..cut])
    } else {
        cleaned
    }
}

/// Strip HTML tags/comments while preserving fenced code blocks and decoding basic HTML entities.
#[cfg_attr(not(test), allow(dead_code))]
pub fn strip_html_tags(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_code_fence = false;
    let mut prev_was_nav = false;

    for raw_line in input.lines() {
        let trimmed = raw_line.trim_start();
        if trimmed.starts_with("```") {
            in_code_fence = !in_code_fence;
            prev_was_nav = false;
            out.push_str(raw_line);
            out.push('\n');
            continue;
        }
        if in_code_fence {
            out.push_str(raw_line);
            out.push('\n');
            continue;
        }

        // Remove HTML tags on non-code lines (e.g. <div align="center">, </div>, <img ...>, <br/>)
        let mut line_clean = String::with_capacity(raw_line.len());
        let bytes = raw_line.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'<' {
                if let Some(rel_end) = raw_line[i + 1..].find('>') {
                    let tag_inner = raw_line[i + 1..i + 1 + rel_end].trim();
                    let is_html_tag = tag_inner.starts_with('!')
                        || tag_inner.starts_with('/')
                        || tag_inner
                            .bytes()
                            .next()
                            .is_some_and(|b| b.is_ascii_alphabetic());
                    if is_html_tag {
                        let tag_low = tag_inner
                            .trim_start_matches('/')
                            .split_whitespace()
                            .next()
                            .unwrap_or("")
                            .to_ascii_lowercase();
                        if matches!(tag_low.as_str(), "br" | "br/" | "p" | "div" | "li" | "tr")
                            && !line_clean.ends_with('\n')
                            && !line_clean.trim().is_empty()
                        {
                            line_clean.push('\n');
                        }
                        i += rel_end + 2;
                        continue;
                    }
                }
            }
            if let Some(ch) = raw_line[i..].chars().next() {
                line_clean.push(ch);
                i += ch.len_utf8();
            } else {
                break;
            }
        }

        let decoded = decode_html_entities(&line_clean);
        let no_emoji = strip_unsupported_emojis(&decoded);
        let t = no_emoji.trim();
        // Skip empty lines that were purely HTML tags (e.g., <div> or <img>), keep real paragraph breaks
        if t.is_empty() && !raw_line.trim().is_empty() {
            continue;
        }
        // Skip structural pipe/link navigation bars & their wrapped `| ...` continuation lines
        if is_structural_nav_bar(t, prev_was_nav) {
            prev_was_nav = true;
            continue;
        }
        prev_was_nav = false;
        out.push_str(&no_emoji);
        out.push('\n');
    }

    // Collapse 3+ consecutive blank lines into 2
    let mut final_out = String::with_capacity(out.len());
    let mut blanks = 0usize;
    for line in out.lines() {
        if line.trim().is_empty() {
            blanks += 1;
            if blanks <= 1 {
                final_out.push('\n');
            }
        } else {
            blanks = 0;
            final_out.push_str(line.trim_end());
            final_out.push('\n');
        }
    }
    final_out.trim().to_string()
}

fn decode_html_entities(s: &str) -> String {
    s.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&nbsp;", " ")
        .replace("&middot;", "·")
        .replace("&mdash;", "—")
        .replace("&ndash;", "–")
}

/// Remove emoji & symbol glyphs that render poorly in native egui fonts while keeping Latin/math symbols.
fn strip_unsupported_emojis(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        let cp = ch as u32;
        let is_emoji = (0x1F000..=0x1FAFF).contains(&cp)
            || (0x2600..=0x27BF).contains(&cp)
            || cp == 0xFE0F
            || cp == 0x200D;
        if !is_emoji {
            out.push(ch);
        }
    }
    // Clean up empty parentheses left behind after stripping an emoji like "(☕)" -> ""
    out.replace("()", "").replace("( )", "")
}

/// Structurally detect pipe-delimited navigation / badge link bars without hardcoded keywords.
/// Never matches Markdown tables (`| col1 | col2 |`).
fn is_structural_nav_bar(trimmed: &str, prev_was_nav: bool) -> bool {
    if trimmed.is_empty() {
        return false;
    }
    // Never drop real Markdown tables (which start AND end with '|')
    if trimmed.starts_with('|') && trimmed.ends_with('|') {
        return false;
    }

    // Leftover empty pipe/link punctuation after stripping HTML/image badges
    let alnum_count = trimmed.chars().filter(|c| c.is_alphanumeric()).count();
    if alnum_count == 0 && (trimmed.contains('|') || trimmed.contains('[') || trimmed.contains(']')) {
        return true;
    }

    // Wrapped continuation line right after a nav bar (e.g. "| [Support](url)" or "| Item")
    if prev_was_nav && trimmed.starts_with('|') && trimmed.len() <= 120 {
        return true;
    }

    // Pattern: pipe-delimited horizontal menu with >= 3 short non-prose segments
    let segments: Vec<&str> = trimmed
        .split('|')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if segments.len() >= 3 {
        let mut short_nav_segments = 0usize;
        for seg in &segments {
            let is_md_link = seg.contains("](");
            let word_count = seg.split_whitespace().count();
            let looks_like_sentence = seg.contains(". ") || word_count > 6;
            if is_md_link || (!looks_like_sentence && seg.len() <= 32) {
                short_nav_segments += 1;
            }
        }
        if short_nav_segments * 4 >= segments.len() * 3 {
            return true;
        }
    }

    false
}

/// Structured YAML frontmatter metadata extracted from a Hugging Face model card.
#[derive(Debug, Clone, Default)]
pub struct HfReadmeMeta {
    pub license: Option<String>,
    pub license_link: Option<String>,
    pub pipeline_tag: Option<String>,
    pub library_name: Option<String>,
    pub languages: Vec<String>,
    pub tags: Vec<String>,
    pub datasets: Vec<String>,
}

/// Native representation of a `shields.io` badge extracted from a model card.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfReadmeBadge {
    pub label: String,
    pub message: String,
    pub color_hex: Option<String>,
    pub link_url: Option<String>,
}

/// Parsed Hugging Face model card ready for lightweight native egui rendering.
#[derive(Debug, Clone)]
pub struct HfReadmeDoc {
    pub repo_id: String,
    pub meta: HfReadmeMeta,
    pub badges: Vec<HfReadmeBadge>,
    pub markdown: String,
    pub image_urls: Vec<String>,
}

/// Decoded RGBA image ready to upload to an egui TextureHandle.
#[derive(Debug, Clone)]
pub struct DecodedReadmeImage {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
}

const MAX_README_IMAGE_BYTES: usize = 4 * 1024 * 1024;
const MAX_README_IMAGE_WIDTH: u32 = 880;
const MAX_README_IMAGES_PER_DOC: usize = 6;

fn parse_yaml_frontmatter(yaml: &str) -> HfReadmeMeta {
    let mut meta = HfReadmeMeta::default();
    let mut current_list_key: Option<&str> = None;

    for raw_line in yaml.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some(item) = trimmed.strip_prefix("- ") {
            let val = item.trim().trim_matches('"').trim_matches('\'').to_string();
            if !val.is_empty() {
                match current_list_key {
                    Some("language") => meta.languages.push(val),
                    Some("tags") => meta.tags.push(val),
                    Some("datasets") => meta.datasets.push(val),
                    _ => {}
                }
            }
            continue;
        }

        if let Some((k_raw, v_raw)) = trimmed.split_once(':') {
            let key = k_raw.trim().to_ascii_lowercase();
            let val = v_raw.trim().trim_matches('"').trim_matches('\'');
            current_list_key = None;

            match key.as_str() {
                "license_name" if !val.is_empty() => meta.license = Some(val.to_string()),
                "license" if !val.is_empty() && meta.license.is_none() && val != "other" => {
                    meta.license = Some(val.to_string());
                }
                "license_link" if !val.is_empty() => meta.license_link = Some(val.to_string()),
                "pipeline_tag" if !val.is_empty() => meta.pipeline_tag = Some(val.to_string()),
                "library_name" if !val.is_empty() => meta.library_name = Some(val.to_string()),
                "language" => {
                    if val.is_empty() {
                        current_list_key = Some("language");
                    } else if val.starts_with('[') && val.ends_with(']') {
                        for item in val[1..val.len() - 1].split(',') {
                            let s = item.trim().trim_matches('"').trim_matches('\'');
                            if !s.is_empty() {
                                meta.languages.push(s.to_string());
                            }
                        }
                    } else {
                        meta.languages.push(val.to_string());
                    }
                }
                "tags" => {
                    if val.is_empty() {
                        current_list_key = Some("tags");
                    } else if val.starts_with('[') && val.ends_with(']') {
                        for item in val[1..val.len() - 1].split(',') {
                            let s = item.trim().trim_matches('"').trim_matches('\'');
                            if !s.is_empty() {
                                meta.tags.push(s.to_string());
                            }
                        }
                    }
                }
                "datasets" => {
                    if val.is_empty() {
                        current_list_key = Some("datasets");
                    } else if val.starts_with('[') && val.ends_with(']') {
                        for item in val[1..val.len() - 1].split(',') {
                            let s = item.trim().trim_matches('"').trim_matches('\'');
                            if !s.is_empty() {
                                meta.datasets.push(s.to_string());
                            }
                        }
                    } else {
                        meta.datasets.push(val.to_string());
                    }
                }
                _ => {}
            }
        }
    }
    meta
}

fn percent_decode_simple(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(val) = u8::from_str_radix(hex, 16) {
                    out.push(val);
                    i += 3;
                    continue;
                }
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).to_string()
}

/// Parse a `https://img.shields.io/badge/<label>-<message>-<color>` URL into a native badge.
pub fn parse_shields_badge(img_url: &str, link_url: Option<String>) -> Option<HfReadmeBadge> {
    let low = img_url.to_ascii_lowercase();
    let idx = low.find("img.shields.io/badge/")?;
    let after = &img_url[idx + "img.shields.io/badge/".len()..];
    let (path_part, query_part) = after.split_once('?').unwrap_or((after, ""));

    // Extract optional ?color=HEX query parameter
    let mut query_color: Option<String> = None;
    for pair in query_part.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k.eq_ignore_ascii_case("color") && !v.is_empty() {
                query_color = Some(percent_decode_simple(v).trim_start_matches('#').to_string());
            }
        }
    }

    // Shields.io escapes literal '-' as '--' and '_' as '__' (single '_' = space)
    let decoded = percent_decode_simple(path_part);
    let sentinel = "\x01";
    let escaped = decoded.replace("--", sentinel);
    let parts: Vec<&str> = escaped.split('-').collect();
    if parts.len() < 2 {
        return None;
    }

    let clean_tok = |s: &str| {
        let restored = s.replace(sentinel, "-").replace('_', " ");
        strip_unsupported_emojis(&restored).trim().to_string()
    };

    let (label, message, color_hex) = if parts.len() >= 3 {
        let col = parts[parts.len() - 1].replace(sentinel, "-");
        let msg = clean_tok(&parts[1..parts.len() - 1].join("-"));
        let lbl = clean_tok(parts[0]);
        (lbl, msg, query_color.or(Some(col)))
    } else {
        (clean_tok(parts[0]), clean_tok(parts[1]), query_color)
    };

    if label.is_empty() && message.is_empty() {
        return None;
    }
    Some(HfReadmeBadge {
        label,
        message,
        color_hex,
        link_url,
    })
}

fn extract_html_attr(tag: &str, attr_name: &str) -> Option<String> {
    let low = tag.to_ascii_lowercase();
    let needle = format!("{attr_name}=");
    let pos = low.find(&needle)?;
    let rest = tag[pos + needle.len()..].trim_start();
    let mut chars = rest.chars();
    let quote = chars.next()?;
    if quote == '"' || quote == '\'' {
        let inner = &rest[1..];
        let end = inner.find(quote)?;
        Some(decode_html_entities(inner[..end].trim()))
    } else {
        let end = rest
            .find(|c: char| c.is_whitespace() || c == '>' || c == '/')
            .unwrap_or(rest.len());
        Some(decode_html_entities(rest[..end].trim()))
    }
}

fn parse_html_px(tag: &str, attr_name: &str) -> Option<u32> {
    let raw = extract_html_attr(tag, attr_name)?;
    let trimmed = raw.trim().trim_end_matches("px").trim();
    if trimmed.ends_with('%') {
        return None;
    }
    trimmed.parse::<u32>().ok().filter(|&v| v > 0)
}

fn format_img_directive(
    url: &str,
    alt: &str,
    w: Option<u32>,
    h: Option<u32>,
    link: Option<&str>,
) -> String {
    let clean_alt = strip_unsupported_emojis(alt).replace('|', " ");
    let w_s = w.map(|v| v.to_string()).unwrap_or_default();
    let h_s = h.map(|v| v.to_string()).unwrap_or_default();
    let l_s = link.unwrap_or("").trim();
    format!(":::img {url}|{}|{w_s}|{h_s}|{l_s}", clean_alt.trim())
}
/// Resolve a relative HF README asset URL to `https://huggingface.co/{repo}/resolve/main/{path}`.
pub fn resolve_hf_asset_url(repo_id: &str, raw_src: &str) -> Option<String> {
    let s = raw_src.trim();
    if s.is_empty() || s.starts_with("data:") {
        return None;
    }
    if s.starts_with("https://") || s.starts_with("http://") {
        return Some(s.to_string());
    }
    let clean = s.trim_start_matches("./").trim_start_matches('/');
    if clean.is_empty() {
        return None;
    }
    Some(format!(
        "https://huggingface.co/{}/resolve/main/{}",
        normalize_repo_id(repo_id),
        clean
    ))
}

fn is_supported_raster_image_url(url: &str) -> bool {
    let base = url.split('?').next().unwrap_or(url).to_ascii_lowercase();
    base.ends_with(".png")
        || base.ends_with(".jpg")
        || base.ends_with(".jpeg")
        || base.ends_with(".webp")
        || base.ends_with(".gif")
}

/// Strip multiline HTML comments `<!-- ... -->` outside fenced code blocks.
fn strip_multiline_html_comments(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_code = false;
    let mut in_comment = false;

    for line in input.lines() {
        let trimmed = line.trim_start();
        if !in_comment && trimmed.starts_with("```") {
            in_code = !in_code;
            out.push_str(line);
            out.push('\n');
            continue;
        }
        if in_code {
            out.push_str(line);
            out.push('\n');
            continue;
        }

        let mut rest = line;
        let mut line_buf = String::new();
        while !rest.is_empty() {
            if in_comment {
                if let Some(end) = rest.find("-->") {
                    in_comment = false;
                    rest = &rest[end + 3..];
                } else {
                    rest = "";
                }
            } else if let Some(start) = rest.find("<!--") {
                line_buf.push_str(&rest[..start]);
                in_comment = true;
                rest = &rest[start + 4..];
            } else {
                line_buf.push_str(rest);
                rest = "";
            }
        }
        if !in_comment || !line_buf.trim().is_empty() {
            out.push_str(&line_buf);
            out.push('\n');
        }
    }
    out
}

/// Parse a raw Hugging Face `README.md` into structured metadata, native shields.io badges,
/// resolved raster image URLs, and clean Markdown with preserved links/images/details.
pub fn parse_hf_readme(repo_id: &str, raw: &str) -> HfReadmeDoc {
    let repo = normalize_repo_id(repo_id);
    let trimmed = raw.trim_start_matches('\u{feff}').trim_start();
    let (meta, body_raw) = if let Some(rest) = trimmed.strip_prefix("---") {
        if let Some(end) = rest.find("\n---") {
            let yaml = &rest[..end];
            let body = rest[end + 4..].trim_start();
            (parse_yaml_frontmatter(yaml), body)
        } else {
            (HfReadmeMeta::default(), trimmed)
        }
    } else {
        (HfReadmeMeta::default(), trimmed)
    };

    let no_comments = strip_multiline_html_comments(body_raw);
    let mut badges: Vec<HfReadmeBadge> = Vec::new();
    let mut image_urls: Vec<String> = Vec::new();
    let mut out = String::with_capacity(no_comments.len());

    let mut in_code_fence = false;
    let mut prev_was_nav = false;
    let mut active_href: Option<String> = None;
    let mut active_link_text = String::new();
    let mut in_summary = false;
    let mut summary_buf = String::new();

    for raw_line in no_comments.lines() {
        let trimmed_start = raw_line.trim_start();
        if trimmed_start.starts_with("```") {
            in_code_fence = !in_code_fence;
            prev_was_nav = false;
            out.push_str(raw_line);
            out.push('\n');
            continue;
        }
        if in_code_fence {
            out.push_str(raw_line);
            out.push('\n');
            continue;
        }

        // Handle pure Markdown image lines `![alt](src)` or linked badge `[![alt](img)](url)`
        let t_line = raw_line.trim();
        if t_line.starts_with("![") && t_line.ends_with(')') {
            if let Some(mid) = t_line.find("](") {
                let alt = &t_line[2..mid];
                let src = &t_line[mid + 2..t_line.len() - 1];
                if let Some(badge) = parse_shields_badge(src, None) {
                    badges.push(badge);
                    continue;
                }
                if let Some(resolved) = resolve_hf_asset_url(&repo, src) {
                    if is_supported_raster_image_url(&resolved) {
                        if !image_urls.contains(&resolved)
                            && image_urls.len() < MAX_README_IMAGES_PER_DOC
                        {
                            image_urls.push(resolved.clone());
                        }
                        out.push_str(&format_img_directive(&resolved, alt, None, None, None));
                        out.push('\n');
                        continue;
                    }
                }
            }
        }

        // Walk characters on non-code lines to convert safe HTML tags into lightweight directives
        let mut line_clean = String::with_capacity(raw_line.len());
        let bytes = raw_line.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'<' {
                if let Some(rel_end) = raw_line[i + 1..].find('>') {
                    let tag_inner = raw_line[i + 1..i + 1 + rel_end].trim();
                    let is_html_tag = tag_inner.starts_with('!')
                        || tag_inner.starts_with('/')
                        || tag_inner
                            .bytes()
                            .next()
                            .is_some_and(|b| b.is_ascii_alphabetic());
                    if is_html_tag {
                        let is_closing = tag_inner.starts_with('/');
                        let tag_low = tag_inner
                            .trim_start_matches('/')
                            .split_whitespace()
                            .next()
                            .unwrap_or("")
                            .trim_end_matches('/')
                            .to_ascii_lowercase();

                        match (is_closing, tag_low.as_str()) {
                            (false, "a") => {
                                active_href = extract_html_attr(tag_inner, "href");
                                active_link_text.clear();
                            }
                            (true, "a") => {
                                if let Some(href) = active_href.take() {
                                    let txt = active_link_text.trim();
                                    if !txt.is_empty() {
                                        line_clean.push_str(&format!("[{txt}]({href})"));
                                    }
                                }
                                active_link_text.clear();
                            }
                            (false, "img") => {
                                if let Some(src) = extract_html_attr(tag_inner, "src") {
                                    let alt = extract_html_attr(tag_inner, "alt")
                                        .unwrap_or_default();
                                    let html_w = parse_html_px(tag_inner, "width");
                                    let html_h = parse_html_px(tag_inner, "height");
                                    if let Some(badge) =
                                        parse_shields_badge(&src, active_href.clone())
                                    {
                                        badges.push(badge);
                                    } else if let Some(resolved) =
                                        resolve_hf_asset_url(&repo, &src)
                                    {
                                        if is_supported_raster_image_url(&resolved) {
                                            if !image_urls.contains(&resolved)
                                                && image_urls.len() < MAX_README_IMAGES_PER_DOC
                                            {
                                                image_urls.push(resolved.clone());
                                            }
                                            if !line_clean.ends_with('\n')
                                                && !line_clean.trim().is_empty()
                                            {
                                                line_clean.push('\n');
                                            }
                                            line_clean.push_str(&format_img_directive(
                                                &resolved,
                                                &alt,
                                                html_w,
                                                html_h,
                                                active_href.as_deref(),
                                            ));
                                            line_clean.push('\n');
                                        }
                                    }
                                }
                            }
                            (false, "details") => {
                                if !line_clean.ends_with('\n') && !line_clean.trim().is_empty() {
                                    line_clean.push('\n');
                                }
                                line_clean.push_str(":::details Details\n");
                            }
                            (true, "details") => {
                                if !line_clean.ends_with('\n') && !line_clean.trim().is_empty() {
                                    line_clean.push('\n');
                                }
                                line_clean.push_str(":::enddetails\n");
                            }
                            (false, "summary") => {
                                in_summary = true;
                                summary_buf.clear();
                            }
                            (true, "summary") => {
                                in_summary = false;
                                let title = strip_unsupported_emojis(&decode_html_entities(
                                    summary_buf.trim(),
                                ));
                                if !title.is_empty() {
                                    line_clean.push_str(&format!(":::summary {title}\n"));
                                }
                                summary_buf.clear();
                            }
                            (false, "em" | "i") | (true, "em" | "i") => {
                                if active_href.is_some() {
                                    active_link_text.push('*');
                                } else {
                                    line_clean.push('*');
                                }
                            }
                            (false, "strong" | "b") | (true, "strong" | "b") => {
                                if active_href.is_some() {
                                    active_link_text.push_str("**");
                                } else {
                                    line_clean.push_str("**");
                                }
                            }
                            (false, "code") | (true, "code") => {
                                if active_href.is_some() {
                                    active_link_text.push('`');
                                } else {
                                    line_clean.push('`');
                                }
                            }
                            (false, "sup") => line_clean.push('^'),
                            (false, "sub") => line_clean.push('_'),
                            (_, "br" | "p" | "div" | "li" | "tr") => {
                                if !line_clean.ends_with('\n') && !line_clean.trim().is_empty() {
                                    line_clean.push('\n');
                                }
                            }
                            _ => {}
                        }

                        i += rel_end + 2;
                        continue;
                    }
                }
            }

            if let Some(ch) = raw_line[i..].chars().next() {
                if in_summary {
                    summary_buf.push(ch);
                } else if active_href.is_some() {
                    active_link_text.push(ch);
                } else {
                    line_clean.push(ch);
                }
                i += ch.len_utf8();
            } else {
                break;
            }
        }

        let decoded = decode_html_entities(&line_clean);
        let no_emoji = strip_unsupported_emojis(&decoded);
        let t = no_emoji.trim();
        if t.is_empty() && !raw_line.trim().is_empty() {
            continue;
        }
        if !t.starts_with(":::") && is_structural_nav_bar(t, prev_was_nav) {
            prev_was_nav = true;
            continue;
        }
        prev_was_nav = false;
        out.push_str(&no_emoji);
        out.push('\n');
    }

    // Collapse consecutive blank lines and attach `:::summary <title>` directly onto `:::details`
    let mut lines_merged: Vec<String> = Vec::new();
    let mut blanks = 0usize;
    for line in out.lines() {
        let t = line.trim();
        if let Some(title) = t.strip_prefix(":::summary ") {
            while lines_merged.last().is_some_and(|l| l.is_empty()) {
                lines_merged.pop();
            }
            if let Some(last) = lines_merged.last_mut() {
                if last.starts_with(":::details ") {
                    *last = format!(":::details {title}");
                    blanks = 0;
                    continue;
                }
            }
        }
        if t.is_empty() {
            blanks += 1;
            if blanks <= 1 {
                lines_merged.push(String::new());
            }
        } else {
            blanks = 0;
            lines_merged.push(line.trim_end().to_string());
        }
    }

    HfReadmeDoc {
        repo_id: repo,
        meta,
        badges,
        markdown: lines_merged.join("\n").trim().to_string(),
        image_urls,
    }
}

/// Fetch and parse `README.md` for a Hugging Face model repository.
pub async fn fetch_hf_readme(repo_id: &str, token: Option<&str>) -> Result<HfReadmeDoc, String> {
    let repo = normalize_repo_id(repo_id);
    if !repo.contains('/') {
        return Err("Invalid repo ID".to_string());
    }
    let http = reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .timeout(Duration::from_secs(15))
        .build()
        .map_err(|e| format!("HTTP error: {e}"))?;
    let url = format!("https://huggingface.co/{repo}/raw/main/README.md");
    let mut req = http.get(&url);
    if let Some(tok) = token {
        let t = tok.trim();
        if !t.is_empty() {
            req = req.bearer_auth(t);
        }
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("README fetch failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("No README available (HTTP {})", resp.status()));
    }
    let text = resp
        .text()
        .await
        .map_err(|e| format!("README read failed: {e}"))?;
    Ok(parse_hf_readme(&repo, &text))
}

/// Download and decode a raster image (PNG/JPEG/WebP/GIF) for a README with strict size and dimension caps.
pub async fn fetch_and_decode_readme_image(
    url: &str,
    token: Option<&str>,
) -> Result<DecodedReadmeImage, String> {
    let http = reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .timeout(Duration::from_secs(15))
        .build()
        .map_err(|e| format!("HTTP error: {e}"))?;
    let mut req = http.get(url);
    if url.starts_with("https://huggingface.co/") {
        if let Some(tok) = token {
            let t = tok.trim();
            if !t.is_empty() {
                req = req.bearer_auth(t);
            }
        }
    }
    let mut resp = req
        .send()
        .await
        .map_err(|e| format!("Image fetch failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("Image HTTP {}", resp.status()));
    }
    if resp.content_length().is_some_and(|len| len as usize > MAX_README_IMAGE_BYTES) {
        return Err("Image exceeds 4 MB limit".to_string());
    }
    let mut buf: Vec<u8> = Vec::with_capacity(
        resp.content_length()
            .unwrap_or(64 * 1024)
            .min(MAX_README_IMAGE_BYTES as u64) as usize,
    );
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|e| format!("Image read failed: {e}"))?
    {
        if buf.len().saturating_add(chunk.len()) > MAX_README_IMAGE_BYTES {
            return Err("Image exceeds 4 MB limit".to_string());
        }
        buf.extend_from_slice(&chunk);
    }

    // Decode & downscale on blocking pool so Tokio worker threads stay responsive
    tokio::task::spawn_blocking(move || {
        let mut img =
            image::load_from_memory(&buf).map_err(|e| format!("Image decode failed: {e}"))?;
        if img.width() > MAX_README_IMAGE_WIDTH {
            let new_h = ((img.height() as f64 / img.width() as f64) * MAX_README_IMAGE_WIDTH as f64)
                .round()
                .max(1.0) as u32;
            img = img.resize(
                MAX_README_IMAGE_WIDTH,
                new_h,
                image::imageops::FilterType::Triangle,
            );
        }
        let rgba_img = img.to_rgba8();
        let (w, h) = rgba_img.dimensions();
        Ok(DecodedReadmeImage {
            width: w as usize,
            height: h as usize,
            rgba: rgba_img.into_raw(),
        })
    })
    .await
    .map_err(|e| format!("Image decode task failed: {e}"))?
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfFileEntry {
    pub path: String,
    pub size_bytes: u64,
    #[serde(default)]
    pub sha256: Option<String>,
}

#[derive(Debug, Clone)]
pub struct HfGgufItem {
    pub display_name: String,
    pub quant_label: String,
    pub files: Vec<HfFileEntry>,
    pub total_bytes: u64,
    pub is_mmproj: bool,
}

/// Extract a clean quantization label from a GGUF filename (e.g. `Q4_K_M`, `IQ4_XS`, `UD-Q4_K_XL`, `mmproj`).
pub fn extract_quant_label(name: &str) -> String {
    let low = name.to_ascii_lowercase();
    if low.contains("mmproj") {
        return "mmproj".to_string();
    }
    let stem = Path::new(name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(name);
    // Strip split shard suffix if present
    let clean = parse_split_gguf_stem(stem)
        .map(|(base, _, _)| base)
        .unwrap_or_else(|| stem.to_string());

    let upper = clean.to_ascii_uppercase();
    // Check hyphenated Unsloth dynamic quants like UD-Q4_K_XL, UD-IQ2_XXS first
    if let Some(pos) = upper.find("UD-") {
        let rest = &upper[pos..];
        let end = rest.find(['.', ' ']).unwrap_or(rest.len()).min(12);
        return rest[..end].to_string();
    }
    // Match strict quant tokens (second char after Q/F or third after IQ/BF/FP must be a digit)
    for token in upper.split(['-', '.', ' ']) {
        let bytes = token.as_bytes();
        let is_quant = match bytes {
            [b'Q', d, ..] if d.is_ascii_digit() => true,
            [b'I', b'Q', d, ..] if d.is_ascii_digit() => true,
            [b'B', b'F', d, ..] if d.is_ascii_digit() => true,
            [b'F', b'P', d, ..] if d.is_ascii_digit() => true,
            [b'F', d, ..] if d.is_ascii_digit() => true,
            _ => false,
        };
        if is_quant && token.len() <= 10 {
            return token.to_string();
        }
    }
    "GGUF".to_string()
}

/// Sanitize a relative path from Hugging Face API (reject `..` and root prefixes).
pub fn sanitize_rel_path(rel: &str) -> Result<PathBuf, String> {
    let mut clean = PathBuf::new();
    for comp in Path::new(rel).components() {
        match comp {
            Component::Normal(p) => clean.push(p),
            Component::CurDir => {}
            _ => return Err(format!("Unsafe file path in repo: {rel}")),
        }
    }
    if clean.as_os_str().is_empty() {
        return Err("Empty file path".to_string());
    }
    Ok(clean)
}

pub fn normalize_repo_id(repo_id: &str) -> String {
    repo_id
        .trim()
        .trim_start_matches("https://huggingface.co/")
        .trim_start_matches("http://huggingface.co/")
        .trim_end_matches('/')
        .to_string()
}

fn encode_query_component(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            b' ' => out.push_str("%20"),
            _ => out.push_str(&format!("%{:02X}", b)),
        }
    }
    out
}

/// Search Hugging Face Hub for GGUF repositories.
pub async fn search_hf_gguf_models(
    query: &str,
    sort: HfSortMode,
    category: HfCategoryFilter,
    limit: usize,
    token: Option<&str>,
) -> Result<Vec<HfModelSummary>, String> {
    let http = reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .timeout(Duration::from_secs(20))
        .build()
        .map_err(|e| format!("HTTP error: {e}"))?;

    let combined_search = match (query.trim(), category.query_hint()) {
        ("", "") => String::new(),
        (q, "") => q.to_string(),
        ("", hint) => hint.to_string(),
        (q, hint) => format!("{q} {hint}"),
    };

    let mut url = format!(
        "https://huggingface.co/api/models?filter=gguf&sort={}&direction=-1&limit={}",
        sort.api_param(),
        limit.clamp(1, 60)
    );
    if !combined_search.is_empty() {
        url.push_str("&search=");
        url.push_str(&encode_query_component(&combined_search));
    }

    let mut req = http.get(&url);
    if let Some(tok) = token {
        let t = tok.trim();
        if !t.is_empty() {
            req = req.bearer_auth(t);
        }
    }

    let resp = req
        .send()
        .await
        .map_err(|e| format!("Hugging Face search failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("Hugging Face API returned HTTP {}", resp.status()));
    }

    let arr: Vec<serde_json::Value> = resp
        .json()
        .await
        .map_err(|e| format!("Invalid HF catalog JSON: {e}"))?;

    let mut out = Vec::with_capacity(arr.len());
    for entry in arr {
        let Some(id) = entry["id"].as_str().or_else(|| entry["modelId"].as_str()) else {
            continue;
        };
        let (author, name) = id
            .split_once('/')
            .map(|(a, n)| (a.to_string(), n.to_string()))
            .unwrap_or_else(|| ("unknown".to_string(), id.to_string()));
        let likes = entry["likes"].as_u64().unwrap_or(0);
        let downloads = entry["downloads"].as_u64().unwrap_or(0);
        let last_modified = entry["lastModified"]
            .as_str()
            .unwrap_or("")
            .chars()
            .take(10)
            .collect();
        let gated = match &entry["gated"] {
            serde_json::Value::Bool(b) => *b,
            serde_json::Value::String(s) => !s.is_empty() && s != "false",
            _ => false,
        };
        let tags: Vec<String> = entry["tags"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();
        let pipeline_tag = entry["pipeline_tag"].as_str().unwrap_or("").to_string();

        let (params_label, params_billions) = parse_model_params(&name);
        let active_params_billions = parse_active_params_billions(params_label.as_deref());
        let (arch_label, capabilities) = infer_arch_and_capabilities(&name, &tags, &pipeline_tag);

        out.push(HfModelSummary {
            id: id.to_string(),
            author,
            name,
            likes,
            downloads,
            last_modified,
            gated,
            pipeline_tag,
            params_label,
            params_billions,
            active_params_billions,
            arch_label,
            capabilities,
        });
    }
    Ok(out)
}

/// Fetch all `.gguf` files (grouping split shards and flagging `mmproj` adapters) from a HF repo.
pub async fn fetch_hf_gguf_files(
    repo_id: &str,
    token: Option<&str>,
) -> Result<Vec<HfGgufItem>, String> {
    let repo = normalize_repo_id(repo_id);
    if !repo.contains('/') {
        return Err("Repo must be in 'owner/model-name' format".to_string());
    }

    let http = reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .timeout(Duration::from_secs(20))
        .build()
        .map_err(|e| format!("HTTP error: {e}"))?;

    let url = format!("https://huggingface.co/api/models/{repo}/tree/main?recursive=true");
    let mut req = http.get(&url);
    if let Some(tok) = token {
        let t = tok.trim();
        if !t.is_empty() {
            req = req.bearer_auth(t);
        }
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("HF request failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("Hugging Face API returned HTTP {}", resp.status()));
    }

    let arr: Vec<serde_json::Value> = resp
        .json()
        .await
        .map_err(|e| format!("Invalid HF JSON: {e}"))?;

    let mut groups: BTreeMap<String, Vec<HfFileEntry>> = BTreeMap::new();
    for entry in arr {
        if entry["type"].as_str() != Some("file") {
            continue;
        }
        let Some(path) = entry["path"].as_str() else {
            continue;
        };
        if !path.to_ascii_lowercase().ends_with(".gguf") {
            continue;
        }
        let size_bytes = entry["lfs"]["size"]
            .as_u64()
            .or_else(|| entry["size"].as_u64())
            .unwrap_or(0);
        let sha256 = entry["lfs"]["oid"].as_str().map(String::from);

        let stem = Path::new(path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(path);
        let group_key = if let Some((base, _idx, total)) = parse_split_gguf_stem(stem) {
            format!("{base} ({total} shards)")
        } else {
            path.to_string()
        };
        groups.entry(group_key).or_default().push(HfFileEntry {
            path: path.to_string(),
            size_bytes,
            sha256,
        });
    }

    let mut items = Vec::new();
    for (display_name, mut files) in groups {
        files.sort_by(|a, b| a.path.cmp(&b.path));
        let total_bytes: u64 = files.iter().map(|f| f.size_bytes).sum();
        let is_mmproj = display_name.to_ascii_lowercase().contains("mmproj");
        let quant_label = extract_quant_label(&display_name);
        items.push(HfGgufItem {
            display_name,
            quant_label,
            files,
            total_bytes,
            is_mmproj,
        });
    }

    // Sort main model quants by size ascending, with mmproj adapters grouped at the bottom
    items.sort_by(|a, b| {
        a.is_mmproj
            .cmp(&b.is_mmproj)
            .then_with(|| a.total_bytes.cmp(&b.total_bytes))
    });

    if items.is_empty() {
        return Err(format!("No .gguf files found in '{repo}'"));
    }
    Ok(items)
}

// ---------------------------------------------------------------------------
// Parallel Chunked Resumable Download Engine
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChunkState {
    pub index: usize,
    pub start: u64,
    pub end: u64, // inclusive
    pub downloaded: u64,
}

impl ChunkState {
    pub fn total_len(&self) -> u64 {
        if self.end >= self.start {
            self.end - self.start + 1
        } else {
            0
        }
    }

    pub fn is_complete(&self) -> bool {
        self.downloaded >= self.total_len()
    }

    pub fn fill_ratio(&self) -> f32 {
        let len = self.total_len();
        if len == 0 {
            1.0
        } else {
            (self.downloaded as f64 / len as f64).clamp(0.0, 1.0) as f32
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DownloadFileState {
    pub url: String,
    pub etag: Option<String>,
    pub total_bytes: u64,
    pub chunks: Vec<ChunkState>,
}

impl DownloadFileState {
    pub fn total_downloaded(&self) -> u64 {
        self.chunks.iter().map(|c| c.downloaded).sum()
    }

    pub fn is_complete(&self) -> bool {
        self.total_bytes > 0
            && !self.chunks.is_empty()
            && self.chunks.iter().all(|c| c.is_complete())
    }

    pub fn chunk_ratios(&self) -> Vec<f32> {
        self.chunks.iter().map(|c| c.fill_ratio()).collect()
    }
}

/// Partition `total_bytes` into `num_chunks` contiguous, non-overlapping inclusive ranges.
pub fn build_chunk_plan(total_bytes: u64, num_chunks: usize) -> Vec<ChunkState> {
    if total_bytes == 0 {
        return Vec::new();
    }
    let count = num_chunks.clamp(1, 16).min(total_bytes as usize);
    let base = total_bytes / count as u64;
    let rem = total_bytes % count as u64;
    let mut chunks = Vec::with_capacity(count);
    let mut cursor = 0u64;
    for idx in 0..count {
        let len = base + if (idx as u64) < rem { 1 } else { 0 };
        let start = cursor;
        let end = cursor + len - 1;
        chunks.push(ChunkState {
            index: idx,
            start,
            end,
            downloaded: 0,
        });
        cursor = end + 1;
    }
    chunks
}

pub fn part_file_path(dest: &Path) -> PathBuf {
    let mut s = dest.as_os_str().to_os_string();
    s.push(".part");
    PathBuf::from(s)
}

pub fn state_file_path(dest: &Path) -> PathBuf {
    let mut s = dest.as_os_str().to_os_string();
    s.push(".dlstate.json");
    PathBuf::from(s)
}

pub fn load_file_state(dest: &Path) -> Option<DownloadFileState> {
    let raw = std::fs::read_to_string(state_file_path(dest)).ok()?;
    serde_json::from_str(&raw).ok()
}

pub fn save_file_state(dest: &Path, state: &DownloadFileState) -> Result<(), String> {
    let path = state_file_path(dest);
    let tmp = path.with_extension("json.tmp");
    let data = serde_json::to_string_pretty(state).map_err(|e| e.to_string())?;
    std::fs::write(&tmp, data).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, &path).map_err(|e| e.to_string())?;
    Ok(())
}

/// Check if a partial resumable download already exists on disk for any file in `files`.
pub fn has_resumable_state(dest_dir: &Path, files: &[HfFileEntry]) -> bool {
    files.iter().any(|f| {
        if let Ok(rel) = sanitize_rel_path(&f.path) {
            let dest = dest_dir.join(rel);
            part_file_path(&dest).exists() && state_file_path(&dest).exists()
        } else {
            false
        }
    })
}

/// Delete `.part` and `.dlstate.json` files for a cancelled download job.
pub fn cleanup_job_partial_files(dest_dir: &Path, files: &[HfFileEntry]) {
    for f in files {
        if let Ok(rel) = sanitize_rel_path(&f.path) {
            let dest = dest_dir.join(rel);
            let _ = std::fs::remove_file(part_file_path(&dest));
            let _ = std::fs::remove_file(state_file_path(&dest));
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum DownloadJobStatus {
    Queued,
    Downloading,
    Paused,
    Completed,
    Failed(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadJobRecord {
    pub id: String,
    pub repo_id: String,
    pub display_name: String,
    pub files: Vec<HfFileEntry>,
    pub dest_dir: PathBuf,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub connections: u8,
    pub status: DownloadJobStatus,
}

impl DownloadJobRecord {
    pub fn new(
        repo_id: String,
        display_name: String,
        files: Vec<HfFileEntry>,
        models_root: &Path,
        connections: u8,
    ) -> Result<Self, String> {
        let repo = normalize_repo_id(&repo_id);
        let rel = sanitize_rel_path(&repo)?;
        let dest_dir = models_root.join(rel);
        let total_bytes: u64 = files.iter().map(|f| f.size_bytes).sum();
        Ok(Self {
            id: Uuid::new_v4().to_string(),
            repo_id: repo,
            display_name,
            files,
            dest_dir,
            downloaded_bytes: 0,
            total_bytes,
            connections: connections.clamp(1, 8),
            status: DownloadJobStatus::Queued,
        })
    }
}

#[derive(Debug, Clone)]
pub enum HfDownloadEvent {
    Progress {
        job_id: String,
        file_label: String,
        downloaded: u64,
        total: u64,
        speed_bps: f64,
        chunk_ratios: Vec<f32>,
    },
    Paused {
        job_id: String,
        downloaded: u64,
        total: u64,
    },
    Completed {
        job_id: String,
        dest_dir: PathBuf,
        files_count: usize,
    },
    Failed {
        job_id: String,
        error: String,
        downloaded: u64,
        total: u64,
    },
}

#[derive(Debug, Clone)]
struct ProbeInfo {
    total_bytes: u64,
    accepts_ranges: bool,
    etag: Option<String>,
}

async fn probe_url(
    http: &reqwest::Client,
    url: &str,
    auth_token: Option<&str>,
) -> Result<ProbeInfo, String> {
    let mut req = http.head(url);
    if let Some(tok) = auth_token {
        let t = tok.trim();
        if !t.is_empty() {
            req = req.bearer_auth(t);
        }
    }
    if let Ok(resp) = req.send().await {
        if resp.status().is_success() {
            let headers = resp.headers();
            let accepts_ranges = headers
                .get(reqwest::header::ACCEPT_RANGES)
                .and_then(|v| v.to_str().ok())
                .is_some_and(|s| s.to_ascii_lowercase().contains("bytes"));
            let etag = headers
                .get("x-linked-etag")
                .or_else(|| headers.get(reqwest::header::ETAG))
                .and_then(|v| v.to_str().ok())
                .map(|s| s.trim_matches('"').to_string());
            let total_bytes = headers
                .get("x-linked-size")
                .or_else(|| headers.get(reqwest::header::CONTENT_LENGTH))
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            if total_bytes > 0 {
                return Ok(ProbeInfo {
                    total_bytes,
                    accepts_ranges,
                    etag,
                });
            }
        }
    }

    // Fallback: GET Range: bytes=0-0
    let mut req = http.get(url).header(reqwest::header::RANGE, "bytes=0-0");
    if let Some(tok) = auth_token {
        let t = tok.trim();
        if !t.is_empty() {
            req = req.bearer_auth(t);
        }
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("Probe request failed: {e}"))?;
    if !resp.status().is_success() && resp.status() != reqwest::StatusCode::PARTIAL_CONTENT {
        return Err(format!("Server returned HTTP {}", resp.status()));
    }
    let status = resp.status();
    let headers = resp.headers();
    let etag = headers
        .get("x-linked-etag")
        .or_else(|| headers.get(reqwest::header::ETAG))
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim_matches('"').to_string());

    if status == reqwest::StatusCode::PARTIAL_CONTENT {
        if let Some(cr) = headers
            .get(reqwest::header::CONTENT_RANGE)
            .and_then(|v| v.to_str().ok())
        {
            if let Some(total_str) = cr.rsplit('/').next() {
                if let Ok(total_bytes) = total_str.parse::<u64>() {
                    return Ok(ProbeInfo {
                        total_bytes,
                        accepts_ranges: true,
                        etag,
                    });
                }
            }
        }
    }

    let total_bytes = headers
        .get(reqwest::header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);
    Ok(ProbeInfo {
        total_bytes,
        accepts_ranges: false,
        etag,
    })
}

/// Check if an existing `.dlstate.json` is still valid against remote `ProbeInfo`.
pub fn can_resume_state(state: &DownloadFileState, expected_size: u64, remote_etag: Option<&str>) -> bool {
    if state.total_bytes == 0 || state.total_bytes != expected_size || state.chunks.is_empty() {
        return false;
    }
    match (&state.etag, remote_etag) {
        (Some(a), Some(b)) => a == b,
        _ => true,
    }
}

/// Download a single file using N parallel HTTP Range workers with crash-safe `.dlstate.json` resume.
#[allow(clippy::too_many_arguments)]
pub async fn download_file_parallel_resumable(
    http: &reqwest::Client,
    url: &str,
    dest: &Path,
    auth_token: Option<&str>,
    connections: u8,
    base_offset: u64,
    job_total: u64,
    job_id: &str,
    file_label: &str,
    cancel: &CancellationToken,
    tx: &mpsc::UnboundedSender<HfDownloadEvent>,
    repaint: &Arc<dyn Fn() + Send + Sync>,
) -> Result<u64, String> {
    if let Some(parent) = dest.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .map_err(|e| format!("Create dir failed: {e}"))?;
    }

    let probe = probe_url(http, url, auth_token).await?;

    // If final file already exists with exact expected size, skip cleanly
    if probe.total_bytes > 0 {
        if let Ok(meta) = tokio::fs::metadata(dest).await {
            if meta.len() == probe.total_bytes && !state_file_path(dest).exists() {
                return Ok(probe.total_bytes);
            }
        }
    }

    let part_path = part_file_path(dest);
    let use_parallel = probe.accepts_ranges && probe.total_bytes >= MIN_PARALLEL_BYTES && connections > 1;
    let worker_count = if use_parallel {
        connections.clamp(1, 8) as usize
    } else {
        1
    };

    // Load or initialize chunk state
    let file_state = if probe.accepts_ranges && probe.total_bytes > 0 {
        match load_file_state(dest) {
            Some(existing)
                if part_path.exists()
                    && can_resume_state(&existing, probe.total_bytes, probe.etag.as_deref()) =>
            {
                existing
            }
            _ => {
                // Fresh pre-allocated .part file
                let f = tokio::fs::OpenOptions::new()
                    .create(true)
                    .write(true)
                    .truncate(true)
                    .open(&part_path)
                    .await
                    .map_err(|e| format!("Create part file failed: {e}"))?;
                f.set_len(probe.total_bytes)
                    .await
                    .map_err(|e| format!("Pre-allocate failed: {e}"))?;
                drop(f);
                let fresh = DownloadFileState {
                    url: url.to_string(),
                    etag: probe.etag.clone(),
                    total_bytes: probe.total_bytes,
                    chunks: build_chunk_plan(probe.total_bytes, worker_count),
                };
                let _ = save_file_state(dest, &fresh);
                fresh
            }
        }
    } else {
        // Fallback single-stream non-range download
        return download_file_single_stream(
            http,
            url,
            dest,
            auth_token,
            base_offset,
            job_total.max(probe.total_bytes),
            job_id,
            file_label,
            cancel,
            tx,
            repaint,
        )
        .await;
    };

    let initial_done = file_state.total_downloaded();
    let shared_state = Arc::new(Mutex::new(file_state));
    let downloaded_counter = Arc::new(AtomicU64::new(initial_done));
    let start_instant = Instant::now();
    let effective_job_total = job_total.max(base_offset + probe.total_bytes);

    // Emit initial progress immediately so resumed bytes show up right away
    {
        let ratios = shared_state.lock().unwrap_or_else(|e| e.into_inner()).chunk_ratios();
        let _ = tx.send(HfDownloadEvent::Progress {
            job_id: job_id.to_string(),
            file_label: file_label.to_string(),
            downloaded: base_offset + initial_done,
            total: effective_job_total,
            speed_bps: 0.0,
            chunk_ratios: ratios,
        });
        repaint();
    }

    // Spawn periodic progress & state-save reporter
    let rep_cancel = CancellationToken::new();
    let rep_cancel_child = rep_cancel.clone();
    let rep_state = shared_state.clone();
    let rep_counter = downloaded_counter.clone();
    let rep_dest = dest.to_path_buf();
    let rep_tx = tx.clone();
    let rep_repaint = repaint.clone();
    let rep_job_id = job_id.to_string();
    let rep_label = file_label.to_string();
    let reporter = tokio::spawn(async move {
        let mut tick = tokio::time::interval(Duration::from_millis(180));
        let mut last_save = Instant::now();
        let mut last_bytes = initial_done;
        let mut last_sample = Instant::now();
        let mut smooth_bps: f64 = 0.0;
        loop {
            tokio::select! {
                _ = rep_cancel_child.cancelled() => break,
                _ = tick.tick() => {
                    let cur = rep_counter.load(Ordering::Relaxed);
                    let dt = last_sample.elapsed().as_secs_f64();
                    if dt >= 0.25 {
                        let inst_bps = cur.saturating_sub(last_bytes) as f64 / dt;
                        smooth_bps = if smooth_bps <= 1.0 {
                            inst_bps
                        } else {
                            smooth_bps * 0.65 + inst_bps * 0.35
                        };
                        last_bytes = cur;
                        last_sample = Instant::now();
                    }
                    let (ratios, snap_for_save) = {
                        let st = rep_state.lock().unwrap_or_else(|e| e.into_inner());
                        let save = if last_save.elapsed() >= Duration::from_secs(1) {
                            last_save = Instant::now();
                            Some(st.clone())
                        } else {
                            None
                        };
                        (st.chunk_ratios(), save)
                    };
                    if let Some(s) = snap_for_save {
                        let _ = save_file_state(&rep_dest, &s);
                    }
                    let _ = rep_tx.send(HfDownloadEvent::Progress {
                        job_id: rep_job_id.clone(),
                        file_label: rep_label.clone(),
                        downloaded: base_offset + cur,
                        total: effective_job_total,
                        speed_bps: smooth_bps,
                        chunk_ratios: ratios,
                    });
                    rep_repaint();
                }
            }
        }
    });

    // Spawn one worker per incomplete chunk using a child token so a fatal error
    // immediately cancels sibling workers instead of leaking bandwidth/handles.
    let chunk_indices: Vec<usize> = {
        let st = shared_state.lock().unwrap_or_else(|e| e.into_inner());
        st.chunks
            .iter()
            .filter(|c| !c.is_complete())
            .map(|c| c.index)
            .collect()
    };

    let worker_cancel = cancel.child_token();
    let mut join_set = tokio::task::JoinSet::new();
    for chunk_idx in chunk_indices {
        let http = http.clone();
        let url = url.to_string();
        let part_path = part_path.clone();
        let token = auth_token.map(String::from);
        let st_arc = shared_state.clone();
        let counter = downloaded_counter.clone();
        let w_cancel = worker_cancel.clone();

        join_set.spawn(async move {
            download_single_chunk(
                &http,
                &url,
                &part_path,
                token.as_deref(),
                chunk_idx,
                st_arc,
                counter,
                w_cancel,
            )
            .await
        });
    }

    let mut first_err: Option<String> = None;
    while let Some(res) = join_set.join_next().await {
        match res {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                if first_err.is_none() && e != "PAUSED" {
                    first_err = Some(e);
                    worker_cancel.cancel();
                } else if first_err.is_none() {
                    first_err = Some(e);
                }
            }
            Err(e) => {
                if first_err.is_none() {
                    first_err = Some(format!("Worker panicked: {e}"));
                    worker_cancel.cancel();
                }
            }
        }
    }

    rep_cancel.cancel();
    let _ = reporter.await;

    // Always persist latest state before returning
    let final_snap = shared_state.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let _ = save_file_state(dest, &final_snap);

    if cancel.is_cancelled() {
        return Err("PAUSED".to_string());
    }
    if let Some(err) = first_err {
        return Err(err);
    }

    if !final_snap.is_complete() {
        return Err(format!(
            "Incomplete download ({}/{})",
            final_snap.total_downloaded(),
            final_snap.total_bytes
        ));
    }

    let elapsed = start_instant.elapsed().as_secs_f64().max(0.01);
    let avg_bps = (final_snap.total_bytes.saturating_sub(initial_done)) as f64 / elapsed;
    let _ = tx.send(HfDownloadEvent::Progress {
        job_id: job_id.to_string(),
        file_label: file_label.to_string(),
        downloaded: base_offset + final_snap.total_bytes,
        total: effective_job_total,
        speed_bps: avg_bps,
        chunk_ratios: final_snap.chunk_ratios(),
    });
    repaint();

    // Atomic finalize: remove existing dest on Windows before rename if needed
    if dest.exists() {
        let _ = tokio::fs::remove_file(dest).await;
    }
    tokio::fs::rename(&part_path, dest)
        .await
        .map_err(|e| format!("Finalize rename failed: {e}"))?;
    let _ = tokio::fs::remove_file(state_file_path(dest)).await;
    Ok(final_snap.total_bytes)
}

#[allow(clippy::too_many_arguments)]
async fn download_single_chunk(
    http: &reqwest::Client,
    url: &str,
    part_path: &Path,
    auth_token: Option<&str>,
    chunk_idx: usize,
    shared_state: Arc<Mutex<DownloadFileState>>,
    counter: Arc<AtomicU64>,
    cancel: CancellationToken,
) -> Result<(), String> {
    let mut attempt = 0usize;
    loop {
        if cancel.is_cancelled() {
            return Err("PAUSED".to_string());
        }
        let (range_start, range_end) = {
            let st = shared_state.lock().unwrap_or_else(|e| e.into_inner());
            let c = &st.chunks[chunk_idx];
            if c.is_complete() {
                return Ok(());
            }
            (c.start + c.downloaded, c.end)
        };

        let res = stream_chunk_once(
            http,
            url,
            part_path,
            auth_token,
            chunk_idx,
            range_start,
            range_end,
            &shared_state,
            &counter,
            &cancel,
        )
        .await;

        match res {
            Ok(()) => return Ok(()),
            Err(e) if e == "PAUSED" => return Err(e),
            Err(e) => {
                attempt += 1;
                if attempt >= MAX_CHUNK_RETRIES || cancel.is_cancelled() {
                    return Err(format!("Chunk #{chunk_idx} failed after {attempt} tries: {e}"));
                }
                let backoff = Duration::from_millis(600 * (1u64 << (attempt - 1)));
                tokio::select! {
                    _ = cancel.cancelled() => return Err("PAUSED".to_string()),
                    _ = tokio::time::sleep(backoff) => {}
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn stream_chunk_once(
    http: &reqwest::Client,
    url: &str,
    part_path: &Path,
    auth_token: Option<&str>,
    chunk_idx: usize,
    range_start: u64,
    range_end: u64,
    shared_state: &Arc<Mutex<DownloadFileState>>,
    counter: &Arc<AtomicU64>,
    cancel: &CancellationToken,
) -> Result<(), String> {
    let mut req = http
        .get(url)
        .header(reqwest::header::RANGE, format!("bytes={range_start}-{range_end}"));
    if let Some(tok) = auth_token {
        let t = tok.trim();
        if !t.is_empty() {
            req = req.bearer_auth(t);
        }
    }

    let mut resp = tokio::select! {
        _ = cancel.cancelled() => return Err("PAUSED".to_string()),
        r = req.send() => r.map_err(|e| format!("Request error: {e}"))?,
    };
    if range_start > 0 && resp.status() != reqwest::StatusCode::PARTIAL_CONTENT {
        return Err(format!(
            "Server ignored Range header (expected HTTP 206, got HTTP {})",
            resp.status()
        ));
    }
    if resp.status() != reqwest::StatusCode::PARTIAL_CONTENT && !resp.status().is_success() {
        return Err(format!("HTTP {}", resp.status()));
    }

    let mut file = tokio::fs::OpenOptions::new()
        .write(true)
        .open(part_path)
        .await
        .map_err(|e| format!("Open part file failed: {e}"))?;
    file.seek(SeekFrom::Start(range_start))
        .await
        .map_err(|e| format!("Seek failed: {e}"))?;

    let mut expected_remaining = range_end - range_start + 1;
    loop {
        tokio::select! {
            _ = cancel.cancelled() => {
                let _ = file.flush().await;
                return Err("PAUSED".to_string());
            }
            chunk_res = resp.chunk() => {
                match chunk_res {
                    Ok(Some(bytes)) => {
                        let take = (bytes.len() as u64).min(expected_remaining) as usize;
                        if take == 0 {
                            break;
                        }
                        file.write_all(&bytes[..take])
                            .await
                            .map_err(|e| format!("Write failed: {e}"))?;
                        expected_remaining -= take as u64;
                        counter.fetch_add(take as u64, Ordering::Relaxed);
                        {
                            let mut st = shared_state.lock().unwrap_or_else(|e| e.into_inner());
                            st.chunks[chunk_idx].downloaded += take as u64;
                        }
                        if expected_remaining == 0 {
                            break;
                        }
                    }
                    Ok(None) => break,
                    Err(e) => {
                        let _ = file.flush().await;
                        return Err(format!("Stream error: {e}"));
                    }
                }
            }
        }
    }

    file.flush()
        .await
        .map_err(|e| format!("Flush failed: {e}"))?;
    if expected_remaining > 0 {
        return Err(format!("Unexpected EOF ({expected_remaining} bytes remaining)"));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn download_file_single_stream(
    http: &reqwest::Client,
    url: &str,
    dest: &Path,
    auth_token: Option<&str>,
    base_offset: u64,
    job_total: u64,
    job_id: &str,
    file_label: &str,
    cancel: &CancellationToken,
    tx: &mpsc::UnboundedSender<HfDownloadEvent>,
    repaint: &Arc<dyn Fn() + Send + Sync>,
) -> Result<u64, String> {
    let part_path = part_file_path(dest);
    let mut req = http.get(url);
    if let Some(tok) = auth_token {
        let t = tok.trim();
        if !t.is_empty() {
            req = req.bearer_auth(t);
        }
    }
    let mut resp = req
        .send()
        .await
        .map_err(|e| format!("Download request failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("Download HTTP {}", resp.status()));
    }
    let total = resp.content_length().unwrap_or(0);
    let mut file = tokio::fs::File::create(&part_path)
        .await
        .map_err(|e| format!("Create file failed: {e}"))?;

    let mut downloaded: u64 = 0;
    let mut last_emit = Instant::now();
    let start = Instant::now();

    loop {
        tokio::select! {
            _ = cancel.cancelled() => {
                let _ = file.flush().await;
                return Err("PAUSED".to_string());
            }
            chunk_res = resp.chunk() => {
                match chunk_res {
                    Ok(Some(bytes)) => {
                        file.write_all(&bytes).await.map_err(|e| format!("Write failed: {e}"))?;
                        downloaded += bytes.len() as u64;
                        if last_emit.elapsed() >= Duration::from_millis(160) {
                            last_emit = Instant::now();
                            let speed = downloaded as f64 / start.elapsed().as_secs_f64().max(0.05);
                            let ratio = if total > 0 {
                                (downloaded as f64 / total as f64).clamp(0.0, 1.0) as f32
                            } else {
                                0.0
                            };
                            let _ = tx.send(HfDownloadEvent::Progress {
                                job_id: job_id.to_string(),
                                file_label: file_label.to_string(),
                                downloaded: base_offset + downloaded,
                                total: job_total.max(base_offset + total.max(downloaded)),
                                speed_bps: speed,
                                chunk_ratios: vec![ratio],
                            });
                            repaint();
                        }
                    }
                    Ok(None) => break,
                    Err(e) => return Err(format!("Stream error: {e}")),
                }
            }
        }
    }

    file.flush()
        .await
        .map_err(|e| format!("Flush failed: {e}"))?;
    drop(file);
    if dest.exists() {
        let _ = tokio::fs::remove_file(dest).await;
    }
    tokio::fs::rename(&part_path, dest)
        .await
        .map_err(|e| format!("Rename failed: {e}"))?;
    Ok(downloaded)
}

/// Run a multi-file `DownloadJobRecord` (e.g., split GGUF shards + optional `mmproj`) with parallel resumable downloads.
pub async fn run_download_job(
    job: DownloadJobRecord,
    token: Option<String>,
    cancel: CancellationToken,
    tx: mpsc::UnboundedSender<HfDownloadEvent>,
    repaint: Arc<dyn Fn() + Send + Sync>,
) {
    let http = match reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .connect_timeout(Duration::from_secs(20))
        .build()
    {
        Ok(c) => c,
        Err(e) => {
            let _ = tx.send(HfDownloadEvent::Failed {
                job_id: job.id,
                error: format!("HTTP client error: {e}"),
                downloaded: job.downloaded_bytes,
                total: job.total_bytes,
            });
            repaint();
            return;
        }
    };

    let total_files = job.files.len();
    let mut completed_bytes: u64 = 0;

    for (idx, f) in job.files.iter().enumerate() {
        let rel = match sanitize_rel_path(&f.path) {
            Ok(p) => p,
            Err(e) => {
                let _ = tx.send(HfDownloadEvent::Failed {
                    job_id: job.id,
                    error: e,
                    downloaded: completed_bytes,
                    total: job.total_bytes,
                });
                repaint();
                return;
            }
        };
        let dest = job.dest_dir.join(rel);
        let url = format!("https://huggingface.co/{}/resolve/main/{}", job.repo_id, f.path);
        let file_label = format!("({}/{}) {}", idx + 1, total_files, f.path);

        match download_file_parallel_resumable(
            &http,
            &url,
            &dest,
            token.as_deref(),
            job.connections,
            completed_bytes,
            job.total_bytes,
            &job.id,
            &file_label,
            &cancel,
            &tx,
            &repaint,
        )
        .await
        {
            Ok(file_bytes) => {
                completed_bytes += file_bytes;
            }
            Err(e) if e == "PAUSED" => {
                let partial = load_file_state(&dest)
                    .map(|s| s.total_downloaded())
                    .unwrap_or(0);
                let _ = tx.send(HfDownloadEvent::Paused {
                    job_id: job.id,
                    downloaded: completed_bytes + partial,
                    total: job.total_bytes,
                });
                repaint();
                return;
            }
            Err(e) => {
                let partial = load_file_state(&dest)
                    .map(|s| s.total_downloaded())
                    .unwrap_or(0);
                let _ = tx.send(HfDownloadEvent::Failed {
                    job_id: job.id,
                    error: e,
                    downloaded: completed_bytes + partial,
                    total: job.total_bytes,
                });
                repaint();
                return;
            }
        }
    }

    let _ = tx.send(HfDownloadEvent::Completed {
        job_id: job.id,
        dest_dir: job.dest_dir,
        files_count: total_files,
    });
    repaint();
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn chunk_plan_partitions_without_gaps_or_overlaps() {
        for &size in &[1u64, 7, 100, 1024 * 1024 + 13, 99_999_999] {
            for workers in 1..=8 {
                let plan = build_chunk_plan(size, workers);
                assert!(!plan.is_empty());
                assert_eq!(plan.first().unwrap().start, 0);
                assert_eq!(plan.last().unwrap().end, size - 1);
                let mut sum = 0u64;
                for w in plan.windows(2) {
                    assert_eq!(w[0].end + 1, w[1].start);
                }
                for c in &plan {
                    sum += c.total_len();
                }
                assert_eq!(sum, size);
            }
        }
    }

    #[test]
    fn quant_extraction_and_host_fit_work() {
        assert_eq!(extract_quant_label("Qwen3.5-9B-Q4_K_M.gguf"), "Q4_K_M");
        assert_eq!(extract_quant_label("model-IQ4_XS-00001-of-00002.gguf"), "IQ4_XS");
        assert_eq!(extract_quant_label("mmproj-model-f16.gguf"), "mmproj");

        // Model param parsing & host fit recommendation
        assert_eq!(
            parse_model_params("Qwen4-35B-A3B-GGUF"),
            (Some("35B-A3B".to_string()), Some(35.0))
        );
        assert_eq!(
            parse_model_params("Qwen2.5-Coder-7B-Instruct-GGUF"),
            (Some("7B".to_string()), Some(7.0))
        );
        let host = HostSpec {
            vram_mib: 8192,
            ram_mib: 65536,
        };
        assert_eq!(estimate_host_fit(4 * 1024 * 1024 * 1024, host), HostFit::FullGpu);
        assert_eq!(estimate_host_fit(20 * 1024 * 1024 * 1024, host), HostFit::PartialGpu);
        assert_eq!(estimate_host_fit(90 * 1024 * 1024 * 1024, host), HostFit::TooLarge);
        assert_eq!(estimate_host_fit(4 * 1024 * 1024 * 1024, HostSpec::default()), HostFit::Unknown);
        assert_eq!(estimate_model_fit_from_params(Some(7.0), host), HostFit::FullGpu);
        assert_eq!(estimate_model_fit_from_params(Some(35.0), host), HostFit::PartialGpu);
        assert_eq!(estimate_model_fit_from_params(Some(200.0), host), HostFit::TooLarge);

        // README HTML tag stripping preserves code blocks and removes wrapper tags + promo nav bars
        let raw_md = "---\ntags: [gguf]\n---\n<div align=\"center\">\n[DavidAU] FOLLOW | ALL MODELS | COLLECTIONS | TRENDING | FAQs | SUPPORT | Buy Me A Coffee (☕)\n# Title\n</div>\n```bash\necho \"<keep>\"\n```";
        let clean = strip_readme_frontmatter(raw_md);
        assert!(!clean.contains("<div"));
        assert!(!clean.contains("</div>"));
        assert!(!clean.contains("Buy Me A Coffee"));
        assert!(!clean.contains("FOLLOW | ALL MODELS"));
        assert!(clean.contains("# Title"));
        assert!(clean.contains("echo \"<keep>\""));
    }

    #[test]
    fn hybrid_offload_classification_for_6gb_and_8gb_hosts() {
        assert_eq!(parse_active_params_billions(Some("35B-A3B")), Some(3.0));
        assert_eq!(parse_active_params_billions(Some("7B")), None);

        // OS-reserve RAM budget: 16 GB -> 11.5 GB usable; 32 GB -> 27.5 GB; 64 GB -> 56.3 GB
        assert_eq!(usable_ram_mib(16384), 11776);
        assert_eq!(usable_ram_mib(32768), 28160);
        assert_eq!(usable_ram_mib(65536), 57672);

        let host_6_16 = HostSpec {
            vram_mib: 6144,
            ram_mib: 16384,
        };
        let host_8_32 = HostSpec {
            vram_mib: 8192,
            ram_mib: 32768,
        };
        let gib = 1024u64 * 1024 * 1024;

        // 6 GB VRAM + 16 GB RAM: 4 GB fits GPU, 8 GB dense is mild spill, 13 GB dense is slow, 20 GB exceeds usable RAM
        assert_eq!(
            classify_hybrid_offload(4 * gib, false, None, host_6_16),
            HybridOffloadTier::FullGpu
        );
        assert_eq!(
            classify_hybrid_offload(8 * gib, false, None, host_6_16),
            HybridOffloadTier::DenseHybridMild
        );
        assert_eq!(
            classify_hybrid_offload(13 * gib, false, None, host_6_16),
            HybridOffloadTier::HybridSlow
        );
        let moe_20g = classify_hybrid_offload(20 * gib, true, Some(3.0), host_6_16);
        assert_eq!(moe_20g, HybridOffloadTier::MoeSsdStream);
        assert!(moe_20g.is_hybrid());
        assert!(!moe_20g.fits_pc_with_magnitude(false));
        assert!(moe_20g.fits_pc_with_magnitude(true));
        assert_eq!(
            classify_hybrid_offload(20 * gib, false, None, host_6_16),
            HybridOffloadTier::TooLarge
        );

        // 8 GB VRAM + 32 GB RAM: 35B-A3B MoE (~19 GiB Q4) is MoeHybridFast
        assert_eq!(
            classify_hybrid_offload(19 * gib, true, Some(3.0), host_8_32),
            HybridOffloadTier::MoeHybridFast
        );
        assert_eq!(
            classify_hybrid_offload(19 * gib, false, None, host_8_32),
            HybridOffloadTier::HybridSlow
        );
    }

    #[test]
    fn resume_validation_checks_size_and_etag() {
        let st = DownloadFileState {
            url: "https://example.com/a.gguf".to_string(),
            etag: Some("abc123".to_string()),
            total_bytes: 1000,
            chunks: build_chunk_plan(1000, 4),
        };
        assert!(can_resume_state(&st, 1000, Some("abc123")));
        assert!(!can_resume_state(&st, 1000, Some("different")));
        assert!(!can_resume_state(&st, 2000, Some("abc123")));
    }

    #[tokio::test]
    async fn parallel_resumable_download_roundtrip_over_local_http() {
        // Synthetic 10 MiB payload (> MIN_PARALLEL_BYTES so 4 parallel workers engage)
        let payload_len = 10 * 1024 * 1024usize;
        let payload: Arc<Vec<u8>> = Arc::new(
            (0..payload_len)
                .map(|i| ((i.wrapping_mul(31) ^ (i >> 7)) & 0xFF) as u8)
                .collect(),
        );

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_payload = payload.clone();
        let srv_cancel = CancellationToken::new();
        let srv_cancel_c = srv_cancel.clone();

        tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = srv_cancel_c.cancelled() => break,
                    Ok((mut sock, _)) = listener.accept() => {
                        let data = server_payload.clone();
                        tokio::spawn(async move {
                            let mut buf = [0u8; 2048];
                            let n = match sock.read(&mut buf).await {
                                Ok(n) if n > 0 => n,
                                _ => return,
                            };
                            let req = String::from_utf8_lossy(&buf[..n]);
                            let is_head = req.starts_with("HEAD ");
                            let mut range: Option<(usize, usize)> = None;
                            for line in req.lines() {
                                if let Some(v) = line.strip_prefix("Range: bytes=").or_else(|| line.strip_prefix("range: bytes=")) {
                                    if let Some((a, b)) = v.trim().split_once('-') {
                                        if let (Ok(s), Ok(e)) = (a.parse::<usize>(), b.parse::<usize>()) {
                                            range = Some((s, e.min(data.len() - 1)));
                                        }
                                    }
                                }
                            }
                            if is_head {
                                let hdr = format!(
                                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nETag: \"test-etag-1\"\r\nConnection: close\r\n\r\n",
                                    data.len()
                                );
                                let _ = sock.write_all(hdr.as_bytes()).await;
                            } else if let Some((s, e)) = range {
                                let slice = &data[s..=e];
                                let hdr = format!(
                                    "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {}-{}/{}\r\nAccept-Ranges: bytes\r\nETag: \"test-etag-1\"\r\nConnection: close\r\n\r\n",
                                    slice.len(),
                                    s,
                                    e,
                                    data.len()
                                );
                                let _ = sock.write_all(hdr.as_bytes()).await;
                                // Stream in small chunks so mid-flight pause/resume can be exercised
                                for chunk in slice.chunks(64 * 1024) {
                                    if sock.write_all(chunk).await.is_err() {
                                        return;
                                    }
                                }
                            }
                        });
                    }
                }
            }
        });

        let tmp_dir = std::env::temp_dir().join(format!("llama_launcher_hf_test_{}", Uuid::new_v4()));
        let dest = tmp_dir.join("test-model.gguf");
        let url = format!("http://{addr}/test-model.gguf");
        let http = reqwest::Client::new();
        let (tx, _rx) = mpsc::unbounded_channel();
        let repaint: Arc<dyn Fn() + Send + Sync> = Arc::new(|| {});

        // Seed partial state (chunk 0 half-done, rest untouched) to verify true resume
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let part = part_file_path(&dest);
        {
            let mut f = std::fs::File::create(&part).unwrap();
            f.set_len(payload.len() as u64).unwrap();
            use std::io::Write;
            f.write_all(&payload[..512 * 1024]).unwrap();
        }
        let mut init_chunks = build_chunk_plan(payload.len() as u64, 4);
        init_chunks[0].downloaded = 512 * 1024;
        save_file_state(
            &dest,
            &DownloadFileState {
                url: url.clone(),
                etag: Some("test-etag-1".to_string()),
                total_bytes: payload.len() as u64,
                chunks: init_chunks,
            },
        )
        .unwrap();

        let cancel = CancellationToken::new();
        let got = download_file_parallel_resumable(
            &http,
            &url,
            &dest,
            None,
            4,
            0,
            payload.len() as u64,
            "job-1",
            "test-model.gguf",
            &cancel,
            &tx,
            &repaint,
        )
        .await
        .expect("resumed parallel download should succeed");

        assert_eq!(got, payload.len() as u64);
        assert!(!part.exists());
        assert!(!state_file_path(&dest).exists());
        let written = std::fs::read(&dest).unwrap();
        assert_eq!(written, *payload);

        srv_cancel.cancel();
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn parses_hf_readme_frontmatter_badges_images_and_details() {
        let raw = r#"---
library_name: llama.cpp
license: other
license_name: openmdw-1.1
license_link: https://openmdw.ai/license/1-1/
pipeline_tag: text-generation
language:
- en
tags:
- nvidia
- gguf
datasets:
- nvidia/nemotron-post-training-v3
---

# NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF

<div align="center">
  <a href="https://openmdw.ai/license/1-1/">
    <img alt="License" src="https://img.shields.io/badge/License-OpenMDW--1.1-f5de53"/>
  </a>
</div>

<!--
Multiline comment should be stripped
-->

<div align="center">
  <img src="./dory_arch_overview.png" alt="Dory2.0 architecture" width="800">
</div>

<details>
<summary>Benchmarks</summary>
Some benchmark details.
</details>

**Paper:** [One Model to Loop Them All](https://arxiv.org/abs/2610.12582)
"#;

        let doc = parse_hf_readme("nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF", raw);
        assert_eq!(doc.meta.library_name.as_deref(), Some("llama.cpp"));
        assert_eq!(doc.meta.license.as_deref(), Some("openmdw-1.1"));
        assert_eq!(
            doc.meta.license_link.as_deref(),
            Some("https://openmdw.ai/license/1-1/")
        );
        assert_eq!(doc.meta.pipeline_tag.as_deref(), Some("text-generation"));
        assert_eq!(doc.meta.languages, vec!["en"]);
        assert_eq!(doc.meta.tags, vec!["nvidia", "gguf"]);
        assert_eq!(doc.meta.datasets, vec!["nvidia/nemotron-post-training-v3"]);

        assert_eq!(doc.badges.len(), 1);
        assert_eq!(doc.badges[0].label, "License");
        assert_eq!(doc.badges[0].message, "OpenMDW-1.1");
        assert_eq!(doc.badges[0].color_hex.as_deref(), Some("f5de53"));
        assert_eq!(
            doc.badges[0].link_url.as_deref(),
            Some("https://openmdw.ai/license/1-1/")
        );

        assert_eq!(
            doc.image_urls,
            vec!["https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF/resolve/main/dory_arch_overview.png"]
        );
        assert!(!doc.markdown.contains("Multiline comment"));
        assert!(doc.markdown.contains(":::img https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF/resolve/main/dory_arch_overview.png|Dory2.0 architecture"));
        assert!(doc.markdown.contains(":::details Benchmarks"));
        assert!(doc.markdown.contains(":::enddetails"));
        assert!(doc.markdown.contains("[One Model to Loop Them All](https://arxiv.org/abs/2610.12582)"));
    }
}
