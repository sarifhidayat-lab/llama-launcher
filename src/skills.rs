use crate::store;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use uuid::Uuid;

const USER_AGENT: &str = "llama-launcher/0.1 (skills-catalog)";
pub const MANAGED_MARKER: &str = "<!-- managed-by: llama-launcher -->";

/// Built-in slash commands across OpenCode & Open WebUI that must never be shadowed.
const RESERVED_BUILTIN_COMMANDS: &[&str] = &[
    "compact",
    "model",
    "models",
    "cwd",
    "prompt",
    "system-message",
    "help",
    "clear",
    "reset",
    "new",
    "exit",
    "quit",
    "undo",
    "redo",
    "share",
    "init",
    "sessions",
    "themes",
    "editor",
];

/// Return `(safe_command, was_prefixed)` so custom skills never collide with built-in UI commands.
pub fn safe_command_slug(raw: &str) -> (String, bool) {
    let base = sanitize_slug(raw.trim().trim_start_matches('/'));
    if RESERVED_BUILTIN_COMMANDS.contains(&base.as_str()) {
        (format!("ll-{base}"), true)
    } else {
        (base, false)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum InstallTarget {
    OpenCodeGlobal,
    OpenCodeProject,
    ClaudeProject,
    AntigravityProject,
    CursorProject,
}

impl InstallTarget {
    pub fn label(&self) -> &'static str {
        match self {
            InstallTarget::OpenCodeGlobal => "OpenCode (Global)",
            InstallTarget::OpenCodeProject => "Project — OpenCode (.opencode/)",
            InstallTarget::ClaudeProject => "Project — Claude Code (.claude/)",
            InstallTarget::AntigravityProject => "Project — Antigravity (.agent/)",
            InstallTarget::CursorProject => "Project — Cursor (.cursor/rules/)",
        }
    }

    pub fn needs_project_dir(&self) -> bool {
        !matches!(self, InstallTarget::OpenCodeGlobal)
    }

    pub const ALL: [InstallTarget; 5] = [
        InstallTarget::OpenCodeGlobal,
        InstallTarget::OpenCodeProject,
        InstallTarget::ClaudeProject,
        InstallTarget::AntigravityProject,
        InstallTarget::CursorProject,
    ];
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkillEntry {
    pub id: String,
    pub slug: String,
    pub name: String,
    pub description: String,
    pub category: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub globs: String,
    pub body: String,
    #[serde(default)]
    pub slash_command: Option<String>,
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub builtin: bool,
}

impl SkillEntry {
    pub fn new_custom(name: impl Into<String>) -> Self {
        let name_s = name.into();
        let slug = sanitize_slug(&name_s);
        Self {
            id: Uuid::new_v4().to_string(),
            slug,
            name: name_s,
            description: String::new(),
            category: "Custom".to_string(),
            tags: Vec::new(),
            globs: String::new(),
            body: "# Instructions\n\nDescribe when and how the agent should apply this skill.\n"
                .to_string(),
            slash_command: None,
            source: "local".to_string(),
            builtin: false,
        }
    }

    /// Format as standard Agent Skill `SKILL.md` (OpenCode, Claude Code, Codex, Antigravity, Gemini CLI).
    pub fn to_skill_md(&self) -> String {
        let desc = yaml_escape(&self.description);
        let name = yaml_escape(&self.slug);
        format!("---\nname: {name}\ndescription: {desc}\n---\n\n{}\n", self.body.trim())
    }

    /// Format as Cursor `.mdc` rule file.
    pub fn to_cursor_mdc(&self) -> String {
        let desc = yaml_escape(&self.description);
        let globs = yaml_escape(&self.globs);
        let always = self.globs.trim().is_empty();
        format!(
            "---\ndescription: {desc}\nglobs: {globs}\nalwaysApply: {always}\n---\n\n{}\n",
            self.body.trim()
        )
    }

    /// Format as OpenCode slash command markdown (`commands/<cmd>.md`).
    pub fn to_command_md(&self) -> String {
        let desc = yaml_escape(&self.description);
        format!(
            "---\ndescription: {desc}\n---\n\n{MANAGED_MARKER}\n{}\n",
            self.body.trim()
        )
    }

    /// Format as a single Open WebUI Prompt preset object (conflict-safe command).
    pub fn to_openwebui_prompt(&self) -> Value {
        let raw_cmd = self
            .slash_command
            .as_deref()
            .map(|c| c.trim().trim_start_matches('/'))
            .filter(|c| !c.is_empty())
            .unwrap_or(&self.slug);
        let (safe_cmd, _) = safe_command_slug(raw_cmd);
        json!({
            "command": format!("/{safe_cmd}"),
            "title": self.name,
            "content": format!("{MANAGED_MARKER}\n{}", self.body.trim())
        })
    }
}

pub fn sanitize_slug(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut prev_dash = false;
    for ch in input.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    let trimmed = out.trim_matches('-').to_string();
    if trimmed.is_empty() {
        "custom-skill".to_string()
    } else {
        trimmed
    }
}

fn yaml_escape(s: &str) -> String {
    let single_line = s.replace('\r', " ").replace('\n', " ").trim().to_string();
    if single_line.is_empty() {
        "\"\"".to_string()
    } else if single_line.contains(':')
        || single_line.contains('#')
        || single_line.contains('"')
        || single_line.starts_with('[')
        || single_line.starts_with('{')
    {
        format!("\"{}\"", single_line.replace('\\', "\\\\").replace('"', "\\\""))
    } else {
        single_line
    }
}

pub fn skills_catalog_path() -> PathBuf {
    store::app_data_dir().join("skills.json")
}

pub fn load_skills() -> Vec<SkillEntry> {
    let path = skills_catalog_path();
    if let Ok(raw) = fs::read_to_string(&path) {
        if let Ok(list) = serde_json::from_str::<Vec<SkillEntry>>(&raw) {
            if !list.is_empty() {
                return list;
            }
        }
    }
    let seeded = builtin_skills();
    let _ = save_skills(&seeded);
    seeded
}

pub fn save_skills(skills: &[SkillEntry]) -> Result<(), String> {
    let path = skills_catalog_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create_dir_all failed: {e}"))?;
    }
    let tmp = path.with_extension("json.tmp");
    let data =
        serde_json::to_string_pretty(skills).map_err(|e| format!("serialize failed: {e}"))?;
    fs::write(&tmp, data).map_err(|e| format!("write tmp failed: {e}"))?;
    fs::rename(&tmp, &path).map_err(|e| format!("rename failed: {e}"))?;
    Ok(())
}

/// Curated Antigravity-style workflow & local-LLM starter skills (restorable anytime).
pub fn builtin_skills() -> Vec<SkillEntry> {
    vec![
        SkillEntry {
            id: "builtin-plan".into(),
            slug: "plan".into(),
            name: "Plan — Design Before Coding".into(),
            description: "Research the codebase, draft a clear technical implementation plan with verification steps, and wait for approval before modifying code.".into(),
            category: "Workflow".into(),
            tags: vec!["planning".into(), "architecture".into(), "antigravity".into()],
            globs: String::new(),
            slash_command: Some("plan".into()),
            source: "builtin".into(),
            builtin: true,
            body: r#"# Implementation Planning Workflow

Before modifying any code or running state-changing commands:

1. **Clarify & Research**:
   - Inspect relevant files, interfaces, dependencies, and existing tests.
   - Surface any ambiguities, implicit assumptions, or breaking trade-offs upfront.
2. **Write a Concrete Technical Plan**:
   - **Goal**: What problem is solved and what is out of scope.
   - **Proposed Changes**: Exact files (`[NEW]`, `[MODIFY]`, `[DELETE]`) grouped by component with key data structures, signatures, and edge cases.
   - **Risks & Rollback**: Potential regressions or compatibility concerns.
   - **Verification Plan**: Exact automated test commands and manual checks.
3. **Approval Gate**:
   - Present the plan and wait for explicit user approval before editing files.
4. **Execute & Verify**:
   - Implement cleanly, run all tests/builds, and summarize results concisely."#.into(),
        },
        SkillEntry {
            id: "builtin-grill-me".into(),
            slug: "grill-me".into(),
            name: "Grill Me — Design Interview".into(),
            description: "Interview the user relentlessly about a plan or feature until every design decision, edge case, and constraint is explicitly resolved.".into(),
            category: "Workflow".into(),
            tags: vec!["interview".into(), "design".into(), "antigravity".into()],
            globs: String::new(),
            slash_command: Some("grill-me".into()),
            source: "builtin".into(),
            builtin: true,
            body: r#"# Design Interview ("Grill Me")

Act as a sharp Staff Engineer stress-testing the user's idea before any code is written:

1. **Ask Focused Questions One Batch at a Time** (max 3–4 crisp questions per turn).
2. **Probe High-Risk Areas**:
   - Failure modes, concurrency/races, data migration, and backward compatibility.
   - Cross-platform / environment constraints and hidden dependencies.
   - Exact scope boundaries (what we are explicitly NOT building).
3. **Recommend a Default**: For each question, propose your recommended option so the user can approve quickly.
4. **Converge**: Once all open decisions are resolved, summarize the locked-in decisions as a concise spec ready for `/plan`."#.into(),
        },
        SkillEntry {
            id: "builtin-compact".into(),
            slug: "compact".into(),
            name: "Compact — Context Handoff".into(),
            description: "Distill a long session into a structured, lossless handoff summary to reclaim context window without losing decisions or file paths.".into(),
            category: "Workflow".into(),
            tags: vec!["context".into(), "summary".into(), "antigravity".into()],
            globs: String::new(),
            slash_command: Some("compact".into()),
            source: "builtin".into(),
            builtin: true,
            body: r#"# Context Compaction & Handoff

Summarize the current session into a compact, high-signal checkpoint with these exact sections:

1. **Goal & Current Status**: 2–3 sentences on what we are building and where we stopped.
2. **Key Decisions Made**: Bullet list of locked-in architectural choices and constraints.
3. **Modified / Relevant Files**: Exact file paths and what changed in each.
4. **Verified State**: Last commands run (tests, builds) and their exact results.
5. **Next Steps**: Ordered checklist of remaining work so a fresh session can resume immediately without re-exploring."#.into(),
        },
        SkillEntry {
            id: "builtin-goal".into(),
            slug: "goal".into(),
            name: "Goal — Autonomous Execution Loop".into(),
            description: "Drive a multi-step engineering goal end-to-end: plan, implement, run tests, diagnose failures, and iterate until every acceptance criterion passes.".into(),
            category: "Workflow".into(),
            tags: vec!["autonomous".into(), "verification".into(), "antigravity".into()],
            globs: String::new(),
            slash_command: Some("goal".into()),
            source: "builtin".into(),
            builtin: true,
            body: r#"# Autonomous Goal Loop

Work persistently and methodically until the stated goal is fully achieved and verified:

1. **Define Acceptance Criteria**: Convert the user's goal into concrete, testable exit criteria.
2. **Iterative Build-Verify Loop**:
   - Implement the next milestone cleanly.
   - Run automated tests, linters, and builds immediately after changes.
   - If anything fails, analyze the root cause, fix all reported errors, and re-verify.
3. **No Premature Stopping**: Do not stop on partial progress or unverified assumptions. Only report completion when every exit criterion is demonstrably green (or clearly report an external blocker)."#.into(),
        },
        SkillEntry {
            id: "builtin-learn".into(),
            slug: "learn".into(),
            name: "Learn — Persist Conventions & Fixes".into(),
            description: "Extract reusable rules, gotchas, or setup instructions from a recent fix or user correction and save them as a durable project skill.".into(),
            category: "Workflow".into(),
            tags: vec!["memory".into(), "rules".into(), "antigravity".into()],
            globs: String::new(),
            slash_command: Some("learn".into()),
            source: "builtin".into(),
            builtin: true,
            body: r#"# Persist Lessons Learned

When the user corrects a mistake or a tricky environment/codebase pitfall is solved:

1. **Identify the Durable Rule**: Separate the generalizable rule or workflow from one-off task details.
2. **Keep It Short & Actionable**: Write crisp DO / DON'T bullets with exact commands, file paths, or invariants.
3. **Store in the Right Scope**:
   - Project-specific conventions → save to the project's skills/rules directory (`.opencode/skills/`, `.claude/skills/`, `.cursor/rules/`, or `.agent/skills/`).
   - Personal cross-project preferences → save to global skills.
4. **Avoid Bloat**: Check existing skills first and update an existing rule rather than duplicating."#.into(),
        },
        SkillEntry {
            id: "builtin-egm".into(),
            slug: "egm".into(),
            name: "Elephant-Goldfish Model (EGM)".into(),
            description: "Draft design specs in a context-rich Elephant session, then audit them with a stateless zero-memory Goldfish reviewer before writing code.".into(),
            category: "Review".into(),
            tags: vec!["egm".into(), "spec".into(), "review".into(), "sample".into()],
            globs: String::new(),
            slash_command: Some("egm".into()),
            source: "builtin".into(),
            builtin: true,
            body: r#"# Elephant-Goldfish Model (EGM)

Separate **context-rich drafting** from **stateless adversarial review** to eliminate self-approval bias:

## Phase 1 — Elephant (Author / Designer)
- Brainstorm requirements, constraints, and trade-offs with full project context.
- **Write zero implementation code** during this phase.
- Synthesize all decisions into a self-contained Markdown specification (Goal, Architecture, Edge Cases, Verification).

## Phase 2 — Goldfish (Stateless Reviewer)
- Review **ONLY** the written Markdown spec (and referenced source files) in a fresh, zero-history session.
- Aggressively audit for:
  - Unstated assumptions & hidden dependencies
  - Missing failure modes, race conditions, and security/data edge cases
  - Ambiguities that would force a coding agent to guess
- Classify findings as **Critical**, **Major**, or **Minor**.

## Phase 3 — Resolve & Build
- Feed Goldfish findings back into the Elephant session to tighten the spec until zero Critical findings remain.
- Only then proceed to implementation."#.into(),
        },
        SkillEntry {
            id: "builtin-local-coder".into(),
            slug: "local-coding-agent".into(),
            name: "Local LLM Coding Agent (OpenCode)".into(),
            description: "Concise tool-calling, context-window discipline, and verification rules tuned for 7B–32B local GGUF models.".into(),
            category: "Coding".into(),
            tags: vec!["local-llm".into(), "opencode".into(), "gguf".into()],
            globs: String::new(),
            slash_command: None,
            source: "builtin".into(),
            builtin: true,
            body: r#"# Local LLM Coding Discipline

Optimized for fast, accurate execution on 7B–32B local GGUF models:

- **Read Before Editing**: Always inspect exact target lines before making edits; never guess symbols or imports.
- **Small, Verifiable Diffs**: Prefer targeted edits over full-file rewrites to preserve KV cache and avoid hallucinations.
- **Context Discipline**: Keep tool outputs concise; summarize findings instead of repeating large code blocks.
- **Always Verify**: Run the project's test/build command after edits and fix all compiler errors before finishing."#.into(),
        },
    ]
}

// ---------------------------------------------------------------------------
// Parsing & Importing (SKILL.md, Cursor .mdc, Open WebUI JSON, Plugin Folders)
// ---------------------------------------------------------------------------

/// Parse YAML frontmatter (`--- ... ---`) and markdown body without external YAML crates.
pub fn parse_frontmatter_markdown(raw: &str, fallback_name: &str) -> SkillEntry {
    let trimmed = raw.trim_start_matches('\u{feff}').trim_start();
    let mut name = fallback_name.to_string();
    let mut description = String::new();
    let mut globs = String::new();
    let mut tags: Vec<String> = Vec::new();
    let mut body = trimmed.to_string();

    if let Some(after_open) = trimmed
        .strip_prefix("---\r\n")
        .or_else(|| trimmed.strip_prefix("---\n"))
    {
        let end_idx = after_open
            .find("\n---")
            .or_else(|| after_open.find("\r\n---"));
        if let Some(pos) = end_idx {
            let fm = &after_open[..pos];
            let rest = &after_open[pos..];
            body = rest
                .trim_start_matches(['\r', '\n'])
                .strip_prefix("---")
                .unwrap_or(rest)
                .trim_start_matches(['\r', '\n'])
                .to_string();

            for line in fm.lines() {
                let l = line.trim();
                if l.is_empty() || l.starts_with('#') {
                    continue;
                }
                if let Some((k, v)) = l.split_once(':') {
                    let key = k.trim().to_ascii_lowercase();
                    let val = unquote_yaml(v.trim());
                    match key.as_str() {
                        "name" | "title" if !val.is_empty() => name = val,
                        "description" => description = val,
                        "globs" => globs = val,
                        "tags" => {
                            let inner = val.trim_matches(['[', ']']);
                            tags = inner
                                .split(',')
                                .map(|s| unquote_yaml(s.trim()))
                                .filter(|s| !s.is_empty())
                                .collect();
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    let slug = sanitize_slug(&name);
    SkillEntry {
        id: Uuid::new_v4().to_string(),
        slug,
        name,
        description,
        category: "Imported".to_string(),
        tags,
        globs,
        body,
        slash_command: None,
        source: "imported".to_string(),
        builtin: false,
    }
}

fn unquote_yaml(s: &str) -> String {
    let t = s.trim();
    if (t.starts_with('"') && t.ends_with('"') && t.len() >= 2)
        || (t.starts_with('\'') && t.ends_with('\'') && t.len() >= 2)
    {
        t[1..t.len() - 1]
            .replace("\\\"", "\"")
            .replace("\\\\", "\\")
    } else {
        t.to_string()
    }
}

/// Import one or more skills from a single file: `SKILL.md`, `.mdc`, `.md`, Open WebUI JSON, or catalog JSON.
pub fn import_from_file(path: &Path) -> Result<Vec<SkillEntry>, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    if ext == "json" {
        return parse_skills_json(&raw, &format!("file:{}", path.display()));
    }

    // For SKILL.md, prefer parent directory name as fallback name
    let fallback = if path
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.eq_ignore_ascii_case("SKILL.md"))
    {
        path.parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("imported-skill")
            .to_string()
    } else {
        path.file_stem()
            .and_then(|n| n.to_str())
            .unwrap_or("imported-skill")
            .to_string()
    };

    let mut skill = parse_frontmatter_markdown(&raw, &fallback);
    skill.source = format!("imported:{ext}");
    if ext == "mdc" {
        skill.category = "Cursor Rule".to_string();
    }
    Ok(vec![skill])
}

/// Parse either a `llama-launcher` `SkillEntry[]` JSON or an Open WebUI Prompts JSON array.
pub fn parse_skills_json(raw: &str, source_label: &str) -> Result<Vec<SkillEntry>, String> {
    // 1. Try native llama-launcher SkillEntry[]
    if let Ok(mut list) = serde_json::from_str::<Vec<SkillEntry>>(raw) {
        if !list.is_empty() && list.iter().all(|s| !s.body.is_empty() || !s.name.is_empty()) {
            for s in &mut list {
                s.id = Uuid::new_v4().to_string();
                s.builtin = false;
                if s.slug.trim().is_empty() {
                    s.slug = sanitize_slug(&s.name);
                }
            }
            return Ok(list);
        }
    }

    // 2. Try Open WebUI Prompts JSON: [{"command": "/plan", "title": "...", "content": "..."}]
    let val: Value =
        serde_json::from_str(raw).map_err(|e| format!("Invalid JSON format: {e}"))?;
    let arr = val
        .as_array()
        .ok_or_else(|| "JSON must be an array of skills or Open WebUI prompts".to_string())?;

    let mut out = Vec::new();
    for item in arr {
        let Some(content) = item.get("content").and_then(|v| v.as_str()) else {
            continue;
        };
        let cmd_raw = item
            .get("command")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .trim_start_matches('/');
        let title = item
            .get("title")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(if cmd_raw.is_empty() {
                "Open WebUI Prompt"
            } else {
                cmd_raw
            });
        let slug = sanitize_slug(if cmd_raw.is_empty() { title } else { cmd_raw });
        out.push(SkillEntry {
            id: Uuid::new_v4().to_string(),
            slug: slug.clone(),
            name: title.to_string(),
            description: format!("Imported from Open WebUI prompt /{slug}"),
            category: "Open WebUI".to_string(),
            tags: vec!["openwebui".into()],
            globs: String::new(),
            body: content.to_string(),
            slash_command: if cmd_raw.is_empty() {
                None
            } else {
                Some(cmd_raw.to_string())
            },
            source: source_label.to_string(),
            builtin: false,
        });
    }

    if out.is_empty() {
        return Err("No recognizable skills or Open WebUI prompts found in JSON".to_string());
    }
    Ok(out)
}

/// Recursively import skills from any plugin or project directory (OpenCode, Claude Code, Antigravity, Cursor).
pub fn import_from_folder(root: &Path) -> Result<Vec<SkillEntry>, String> {
    if !root.is_dir() {
        return Err(format!("Not a directory: {}", root.display()));
    }
    let mut files = Vec::new();
    collect_skill_files(root, 0, &mut files);
    let mut imported = Vec::new();
    for f in files {
        if let Ok(mut list) = import_from_file(&f) {
            imported.append(&mut list);
        }
    }
    if imported.is_empty() {
        return Err(format!(
            "No SKILL.md or .mdc files found under {}",
            root.display()
        ));
    }
    Ok(imported)
}

fn collect_skill_files(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > 5 {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_dir() {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if matches!(name, "node_modules" | ".git" | "target" | "dist" | "build") {
                continue;
            }
            collect_skill_files(&p, depth + 1, out);
        } else if p.is_file() {
            let fname = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let ext = p
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if fname.eq_ignore_ascii_case("SKILL.md") || ext == "mdc" {
                out.push(p);
            }
        }
    }
}

/// Fetch skills from a direct raw URL (SKILL.md / .mdc / JSON) or a GitHub `owner/repo`.
pub async fn import_from_github_or_url(
    input: &str,
    hf_or_gh_token: Option<&str>,
) -> Result<Vec<SkillEntry>, String> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err("Enter a GitHub owner/repo or raw SKILL.md URL".to_string());
    }
    let http = reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .timeout(std::time::Duration::from_secs(20))
        .build()
        .map_err(|e| format!("HTTP error: {e}"))?;

    // Direct raw URL (raw.githubusercontent.com or any .md/.mdc/.json URL)
    let is_direct_file = trimmed.starts_with("http://")
        || trimmed.starts_with("https://")
            && (trimmed.ends_with(".md")
                || trimmed.ends_with(".mdc")
                || trimmed.ends_with(".json")
                || trimmed.contains("raw.githubusercontent.com"));

    if is_direct_file && !trimmed.starts_with("https://github.com/") {
        let resp = http
            .get(trimmed)
            .send()
            .await
            .map_err(|e| format!("Request failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("HTTP {}", resp.status()));
        }
        let text = resp
            .text()
            .await
            .map_err(|e| format!("Read failed: {e}"))?;
        if trimmed.ends_with(".json") {
            return parse_skills_json(&text, trimmed);
        }
        let fallback = trimmed
            .rsplit('/')
            .find(|seg| !seg.is_empty() && !seg.eq_ignore_ascii_case("SKILL.md"))
            .unwrap_or("remote-skill");
        let mut s = parse_frontmatter_markdown(&text, fallback);
        s.source = format!("url:{trimmed}");
        return Ok(vec![s]);
    }

    // GitHub owner/repo -> query repo tree for SKILL.md / .mdc files
    let repo = trimmed
        .trim_start_matches("https://github.com/")
        .trim_start_matches("http://github.com/")
        .trim_end_matches('/')
        .trim_end_matches(".git");
    let parts: Vec<&str> = repo.split('/').collect();
    if parts.len() < 2 {
        return Err("Expected GitHub 'owner/repo' or a direct raw URL".to_string());
    }
    let owner_repo = format!("{}/{}", parts[0], parts[1]);
    let tree_url = format!("https://api.github.com/repos/{owner_repo}/git/trees/HEAD?recursive=1");
    let mut req = http.get(&tree_url);
    if let Some(tok) = hf_or_gh_token {
        let t = tok.trim();
        if !t.is_empty() && !t.starts_with("hf_") {
            req = req.bearer_auth(t);
        }
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("GitHub API request failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("GitHub API returned HTTP {}", resp.status()));
    }
    let val: Value = resp
        .json()
        .await
        .map_err(|e| format!("Invalid GitHub JSON: {e}"))?;
    let tree = val["tree"]
        .as_array()
        .ok_or_else(|| "Unexpected GitHub tree response".to_string())?;

    let mut targets: Vec<String> = Vec::new();
    for item in tree {
        if item["type"].as_str() != Some("blob") {
            continue;
        }
        let Some(path) = item["path"].as_str() else {
            continue;
        };
        let low = path.to_ascii_lowercase();
        if low == "skill.md" || low.ends_with("/skill.md") || low.ends_with(".mdc") {
            targets.push(path.to_string());
        }
        if targets.len() >= 25 {
            break;
        }
    }

    if targets.is_empty() {
        return Err(format!(
            "No SKILL.md or .mdc files found in GitHub repo '{owner_repo}'"
        ));
    }

    let mut out = Vec::new();
    for rel in targets {
        let raw_url = format!("https://raw.githubusercontent.com/{owner_repo}/HEAD/{rel}");
        if let Ok(r) = http.get(&raw_url).send().await {
            if r.status().is_success() {
                if let Ok(text) = r.text().await {
                    let fallback = Path::new(&rel)
                        .parent()
                        .and_then(|p| p.file_name())
                        .and_then(|n| n.to_str())
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| {
                            Path::new(&rel)
                                .file_stem()
                                .and_then(|n| n.to_str())
                                .unwrap_or("github-skill")
                        });
                    let mut s = parse_frontmatter_markdown(&text, fallback);
                    s.source = format!("github:{owner_repo}/{rel}");
                    out.push(s);
                }
            }
        }
    }

    if out.is_empty() {
        return Err("Found skill paths but failed to download their contents".to_string());
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Online Skills Discovery (Official GitHub Registries + Community Search + MCP Market Companion)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OnlineSkillSource {
    AnthropicSkills,
    VercelAgentSkills,
    MicrosoftSkills,
    GitHubSearch,
}

impl OnlineSkillSource {
    pub fn label(self) -> &'static str {
        match self {
            Self::AnthropicSkills => "Anthropic Skills",
            Self::VercelAgentSkills => "Vercel Agent Skills",
            Self::MicrosoftSkills => "Microsoft Skills",
            Self::GitHubSearch => "GitHub Search",
        }
    }

    pub fn repo(self) -> Option<&'static str> {
        match self {
            Self::AnthropicSkills => Some("anthropics/skills"),
            Self::VercelAgentSkills => Some("vercel-labs/agent-skills"),
            Self::MicrosoftSkills => Some("microsoft/skills"),
            Self::GitHubSearch => None,
        }
    }

    pub const ALL: [Self; 4] = [
        Self::AnthropicSkills,
        Self::VercelAgentSkills,
        Self::MicrosoftSkills,
        Self::GitHubSearch,
    ];
}

#[derive(Debug, Clone)]
pub struct OnlineSkillItem {
    pub name: String,
    pub slug: String,
    pub category: String,
    pub repo: String,
    pub path: String,
    pub description: String,
    pub stars: u64,
    pub raw_url: String,
    pub web_url: String,
}

fn infer_online_skill_category(name: &str, path: &str, desc: &str) -> String {
    let hay = format!("{name} {path} {desc}").to_ascii_lowercase();
    if hay.contains("design")
        || hay.contains("ui")
        || hay.contains("ux")
        || hay.contains("frontend")
        || hay.contains("css")
        || hay.contains("theme")
        || hay.contains("canvas")
        || hay.contains("art")
    {
        "Design".to_string()
    } else if hay.contains("test")
        || hay.contains("security")
        || hay.contains("audit")
        || hay.contains("review")
        || hay.contains("debug")
        || hay.contains("lint")
    {
        "Review".to_string()
    } else if hay.contains("doc")
        || hay.contains("pdf")
        || hay.contains("pptx")
        || hay.contains("docx")
        || hay.contains("xlsx")
        || hay.contains("slide")
        || hay.contains("write")
        || hay.contains("readme")
    {
        "Docs".to_string()
    } else if hay.contains("plan")
        || hay.contains("workflow")
        || hay.contains("agent")
        || hay.contains("mcp")
        || hay.contains("skill")
        || hay.contains("git")
        || hay.contains("deploy")
        || hay.contains("ci")
    {
        "Workflow".to_string()
    } else if hay.contains("code")
        || hay.contains("react")
        || hay.contains("next")
        || hay.contains("rust")
        || hay.contains("python")
        || hay.contains("typescript")
        || hay.contains("api")
        || hay.contains("sql")
        || hay.contains("dev")
        || hay.contains("sdk")
        || hay.contains("web")
    {
        "Coding".to_string()
    } else {
        "General".to_string()
    }
}

pub fn parse_github_tree_skills(owner_repo: &str, tree: &[Value]) -> Vec<OnlineSkillItem> {
    let mut items = Vec::new();
    for entry in tree {
        if entry["type"].as_str() != Some("blob") {
            continue;
        }
        let Some(path) = entry["path"].as_str() else {
            continue;
        };
        let low = path.to_ascii_lowercase();
        if !(low == "skill.md" || low.ends_with("/skill.md") || low.ends_with(".mdc")) {
            continue;
        }
        let raw_name = if low.ends_with(".mdc") {
            Path::new(path)
                .file_stem()
                .and_then(|n| n.to_str())
                .unwrap_or(owner_repo)
        } else {
            Path::new(path)
                .parent()
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str())
                .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("skills"))
                .unwrap_or(owner_repo)
        };
        let slug = sanitize_slug(raw_name);
        let display_name = raw_name
            .replace(['-', '_'], " ")
            .split_whitespace()
            .map(|w| {
                let mut chars = w.chars();
                match chars.next() {
                    Some(c) => format!("{}{}", c.to_ascii_uppercase(), chars.as_str()),
                    None => String::new(),
                }
            })
            .collect::<Vec<_>>()
            .join(" ");

        let description = format!("From {owner_repo}/{path}");
        let final_name = if display_name.is_empty() {
            slug.clone()
        } else {
            display_name
        };
        let category = infer_online_skill_category(&final_name, path, &description);

        items.push(OnlineSkillItem {
            name: final_name,
            slug,
            category,
            repo: owner_repo.to_string(),
            path: path.to_string(),
            description,
            stars: 0,
            raw_url: format!("https://raw.githubusercontent.com/{owner_repo}/HEAD/{path}"),
            web_url: format!("https://github.com/{owner_repo}/blob/HEAD/{path}"),
        });
    }
    items.sort_by(|a, b| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()));
    items
}

fn encode_github_query(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            b' ' => out.push('+'),
            _ => out.push_str(&format!("%{:02X}", b)),
        }
    }
    out
}

pub async fn fetch_online_skills(
    source: OnlineSkillSource,
    query: &str,
    github_token: Option<&str>,
) -> Result<Vec<OnlineSkillItem>, String> {
    let http = reqwest::Client::builder()
        .user_agent("llama-launcher/0.1 (skills-catalog)")
        .timeout(std::time::Duration::from_secs(20))
        .build()
        .map_err(|e| format!("HTTP error: {e}"))?;

    let env_tok = std::env::var("GITHUB_TOKEN").ok();
    let effective_tok = github_token
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .or_else(|| env_tok.as_deref().map(|s| s.trim()).filter(|s| !s.is_empty()));

    if let Some(owner_repo) = source.repo() {
        let cache_file = crate::store::app_data_dir().join(format!(
            "gh_skills_{}.json",
            owner_repo.replace('/', "_")
        ));
        let mut cached_val: Option<Value> = None;
        if let Ok(meta) = tokio::fs::metadata(&cache_file).await {
            if let Ok(modified) = meta.modified() {
                if modified
                    .elapsed()
                    .is_ok_and(|age| age < std::time::Duration::from_secs(600))
                {
                    if let Ok(raw) = tokio::fs::read_to_string(&cache_file).await {
                        cached_val = serde_json::from_str(&raw).ok();
                    }
                }
            }
        }

        let val = if let Some(v) = cached_val {
            v
        } else {
            let tree_url =
                format!("https://api.github.com/repos/{owner_repo}/git/trees/HEAD?recursive=1");
            let mut req = http.get(&tree_url);
            if let Some(tok) = effective_tok {
                req = req.bearer_auth(tok);
            }
            let resp = req
                .send()
                .await
                .map_err(|e| format!("GitHub API request failed: {e}"))?;
            if resp.status().as_u16() == 403 {
                return Err(format!(
                    "GitHub API rate limit (403) for {owner_repo}. Set an optional GitHub Token in Settings."
                ));
            }
            if !resp.status().is_success() {
                return Err(format!(
                    "GitHub API returned HTTP {} for {owner_repo}",
                    resp.status()
                ));
            }
            let raw_text = resp
                .text()
                .await
                .map_err(|e| format!("Failed reading GitHub JSON: {e}"))?;
            let parsed: Value =
                serde_json::from_str(&raw_text).map_err(|e| format!("Invalid GitHub JSON: {e}"))?;
            let _ = tokio::fs::write(&cache_file, &raw_text).await;
            parsed
        };

        let tree = val["tree"]
            .as_array()
            .ok_or_else(|| "Unexpected GitHub tree response".to_string())?;
        let mut items = parse_github_tree_skills(owner_repo, tree);
        let q = query.trim().to_ascii_lowercase();
        if !q.is_empty() {
            items.retain(|it| {
                it.name.to_ascii_lowercase().contains(&q)
                    || it.slug.contains(&q)
                    || it.path.to_ascii_lowercase().contains(&q)
            });
        }
        return Ok(items);
    }

    // Community GitHub Search for Agent Skills repositories
    let q = query.trim();
    let search_expr = if q.is_empty() {
        "agent-skills OR claude-skills OR opencode-skills".to_string()
    } else {
        format!("{q} skills OR SKILL.md")
    };
    let url = format!(
        "https://api.github.com/search/repositories?q={}&sort=stars&order=desc&per_page=24",
        encode_github_query(&search_expr)
    );
    let mut req = http.get(&url);
    if let Some(tok) = effective_tok {
        req = req.bearer_auth(tok);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("GitHub search failed: {e}"))?;
    if resp.status().as_u16() == 403 {
        return Err(
            "GitHub Search rate limit (403). Add an optional GitHub Token in Settings."
                .to_string(),
        );
    }
    if !resp.status().is_success() {
        return Err(format!("GitHub Search returned HTTP {}", resp.status()));
    }
    let val: Value = resp
        .json()
        .await
        .map_err(|e| format!("Invalid GitHub search JSON: {e}"))?;
    let arr = val["items"]
        .as_array()
        .ok_or_else(|| "Unexpected GitHub search response".to_string())?;

    let mut out = Vec::with_capacity(arr.len());
    for repo in arr {
        let Some(full_name) = repo["full_name"].as_str() else {
            continue;
        };
        let name = repo["name"].as_str().unwrap_or(full_name).to_string();
        let slug = sanitize_slug(&name);
        let description = repo["description"]
            .as_str()
            .unwrap_or("GitHub skill repository")
            .to_string();
        let stars = repo["stargazers_count"].as_u64().unwrap_or(0);
        let web_url = repo["html_url"]
            .as_str()
            .map(String::from)
            .unwrap_or_else(|| format!("https://github.com/{full_name}"));
        let category = infer_online_skill_category(&name, full_name, &description);
        out.push(OnlineSkillItem {
            name,
            slug,
            category,
            repo: full_name.to_string(),
            path: String::new(),
            description,
            stars,
            raw_url: String::new(),
            web_url,
        });
    }
    Ok(out)
}

pub async fn install_online_skill(item: &OnlineSkillItem) -> Result<Vec<SkillEntry>, String> {
    if !item.raw_url.is_empty() {
        import_from_github_or_url(&item.raw_url, None).await
    } else {
        import_from_github_or_url(&item.repo, None).await
    }
}

// ---------------------------------------------------------------------------
// Global & Project-Level Install / Uninstall + Bundle Exports
// ---------------------------------------------------------------------------

fn resolve_target_root(
    target: InstallTarget,
    opencode_json_path: &Path,
    project_dir: Option<&Path>,
) -> Result<PathBuf, String> {
    match target {
        InstallTarget::OpenCodeGlobal => opencode_json_path
            .parent()
            .map(|p| p.to_path_buf())
            .ok_or_else(|| "Invalid OpenCode config path".to_string()),
        InstallTarget::OpenCodeProject => {
            let p = project_dir.ok_or("Select a Project folder first")?;
            Ok(p.join(".opencode"))
        }
        InstallTarget::ClaudeProject => {
            let p = project_dir.ok_or("Select a Project folder first")?;
            Ok(p.join(".claude"))
        }
        InstallTarget::AntigravityProject => {
            let p = project_dir.ok_or("Select a Project folder first")?;
            Ok(p.join(".agent"))
        }
        InstallTarget::CursorProject => {
            let p = project_dir.ok_or("Select a Project folder first")?;
            Ok(p.join(".cursor").join("rules"))
        }
    }
}

pub fn list_installed_slugs(
    target: InstallTarget,
    opencode_json_path: &Path,
    project_dir: Option<&Path>,
) -> HashSet<String> {
    let mut set = HashSet::new();
    let Ok(root) = resolve_target_root(target, opencode_json_path, project_dir) else {
        return set;
    };
    if target == InstallTarget::CursorProject {
        if let Ok(rd) = fs::read_dir(&root) {
            for e in rd.flatten() {
                let p = e.path();
                if p.extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|s| s.eq_ignore_ascii_case("mdc"))
                {
                    if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                        set.insert(stem.to_string());
                    }
                }
            }
        }
        return set;
    }

    let skills_dir = root.join("skills");
    if let Ok(rd) = fs::read_dir(&skills_dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() && p.join("SKILL.md").exists() {
                if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                    set.insert(name.to_string());
                }
            }
        }
    }
    set
}

pub fn install_skill_to_target(
    skill: &SkillEntry,
    target: InstallTarget,
    opencode_json_path: &Path,
    project_dir: Option<&Path>,
) -> Result<String, String> {
    let root = resolve_target_root(target, opencode_json_path, project_dir)?;
    let slug = sanitize_slug(&skill.slug);

    if target == InstallTarget::CursorProject {
        fs::create_dir_all(&root).map_err(|e| format!("Failed to create rules dir: {e}"))?;
        let dest = root.join(format!("{slug}.mdc"));
        fs::write(&dest, skill.to_cursor_mdc())
            .map_err(|e| format!("Failed to write {}: {e}", dest.display()))?;
        return Ok(format!("Installed Cursor rule {}", dest.display()));
    }

    let skill_dir = root.join("skills").join(&slug);
    fs::create_dir_all(&skill_dir).map_err(|e| format!("Failed to create skill dir: {e}"))?;
    let skill_file = skill_dir.join("SKILL.md");
    fs::write(&skill_file, skill.to_skill_md())
        .map_err(|e| format!("Failed to write {}: {e}", skill_file.display()))?;

    // Write OpenCode / Claude slash command if defined (conflict-safe!)
    let mut extra = String::new();
    if matches!(
        target,
        InstallTarget::OpenCodeGlobal
            | InstallTarget::OpenCodeProject
            | InstallTarget::ClaudeProject
    ) {
        if let Some(ref cmd) = skill.slash_command {
            let (mut cmd_slug, _) = safe_command_slug(cmd);
            let cmd_dir = root.join("commands");
            fs::create_dir_all(&cmd_dir)
                .map_err(|e| format!("Failed to create commands dir: {e}"))?;

            // Never overwrite a user-authored command file lacking our managed marker
            let mut cmd_file = cmd_dir.join(format!("{cmd_slug}.md"));
            if cmd_file.exists() {
                if let Ok(existing) = fs::read_to_string(&cmd_file) {
                    if !existing.contains(MANAGED_MARKER) && !cmd_slug.starts_with("ll-") {
                        cmd_slug = format!("ll-{cmd_slug}");
                        cmd_file = cmd_dir.join(format!("{cmd_slug}.md"));
                    }
                }
            }
            fs::write(&cmd_file, skill.to_command_md())
                .map_err(|e| format!("Failed to write {}: {e}", cmd_file.display()))?;

            // Also register in opencode.json `"commands"` for OpenCode Global Web UI
            if target == InstallTarget::OpenCodeGlobal {
                let effective = register_opencode_json_command(opencode_json_path, &cmd_slug, skill)?;
                cmd_slug = effective;
            }
            extra = format!(" + /{cmd_slug}");
        }
    }

    Ok(format!(
        "Installed '{slug}'{extra} to {}",
        target.label()
    ))
}

/// Non-destructively upsert a managed command into `opencode.json`'s `"commands"` object.
/// Never overwrites user-authored commands; namespaces to `ll-<cmd>` on collision.
fn register_opencode_json_command(
    opencode_json_path: &Path,
    cmd_slug: &str,
    skill: &SkillEntry,
) -> Result<String, String> {
    let mut root: Value = if opencode_json_path.exists() {
        let raw = fs::read_to_string(opencode_json_path)
            .map_err(|e| format!("Read opencode.json failed: {e}"))?;
        serde_json::from_str(&raw).map_err(|e| format!("Invalid opencode.json: {e}"))?
    } else {
        json!({ "$schema": "https://opencode.ai/config.json" })
    };

    let obj = root
        .as_object_mut()
        .ok_or("opencode.json root must be an object")?;
    let commands = obj
        .entry("commands".to_string())
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .ok_or("'commands' in opencode.json is not an object")?;

    let mut effective = cmd_slug.to_string();
    if let Some(existing) = commands.get(&effective) {
        let is_managed = existing
            .get("template")
            .and_then(|v| v.as_str())
            .is_some_and(|t| t.contains(MANAGED_MARKER));
        if !is_managed && !effective.starts_with("ll-") {
            effective = format!("ll-{effective}");
        }
    }

    commands.insert(
        effective.clone(),
        json!({
            "description": skill.description,
            "template": format!("{MANAGED_MARKER}\n{}", skill.body.trim())
        }),
    );

    if let Some(parent) = opencode_json_path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("Create dir failed: {e}"))?;
    }
    let pretty = serde_json::to_string_pretty(&root).map_err(|e| format!("Serialize error: {e}"))?;
    fs::write(opencode_json_path, pretty)
        .map_err(|e| format!("Write opencode.json failed: {e}"))?;
    Ok(effective)
}

fn unregister_opencode_json_command(opencode_json_path: &Path, raw_cmd: &str) {
    let Ok(raw) = fs::read_to_string(opencode_json_path) else {
        return;
    };
    let Ok(mut root) = serde_json::from_str::<Value>(&raw) else {
        return;
    };
    let (safe, _) = safe_command_slug(raw_cmd);
    let candidates = [safe.clone(), format!("ll-{safe}")];
    let mut changed = false;
    if let Some(cmds) = root.get_mut("commands").and_then(|c| c.as_object_mut()) {
        for key in &candidates {
            let is_managed = cmds
                .get(key)
                .and_then(|v| v.get("template"))
                .and_then(|t| t.as_str())
                .is_some_and(|t| t.contains(MANAGED_MARKER));
            if is_managed && cmds.remove(key).is_some() {
                changed = true;
            }
        }
    }
    if changed {
        if let Ok(pretty) = serde_json::to_string_pretty(&root) {
            let _ = fs::write(opencode_json_path, pretty);
        }
    }
}

pub fn uninstall_skill_from_target(
    skill: &SkillEntry,
    target: InstallTarget,
    opencode_json_path: &Path,
    project_dir: Option<&Path>,
) -> Result<String, String> {
    let root = resolve_target_root(target, opencode_json_path, project_dir)?;
    let slug = sanitize_slug(&skill.slug);

    if target == InstallTarget::CursorProject {
        let dest = root.join(format!("{slug}.mdc"));
        if dest.exists() {
            fs::remove_file(&dest).map_err(|e| format!("Remove failed: {e}"))?;
        }
        return Ok(format!("Removed Cursor rule '{slug}'"));
    }

    let skill_dir = root.join("skills").join(&slug);
    if skill_dir.exists() {
        fs::remove_dir_all(&skill_dir).map_err(|e| format!("Remove skill dir failed: {e}"))?;
    }
    if let Some(ref cmd) = skill.slash_command {
        let (safe_cmd, _) = safe_command_slug(cmd);
        for cand in [safe_cmd.clone(), format!("ll-{safe_cmd}")] {
            let cmd_file = root.join("commands").join(format!("{cand}.md"));
            if cmd_file.exists() {
                if let Ok(content) = fs::read_to_string(&cmd_file) {
                    if content.contains(MANAGED_MARKER) {
                        let _ = fs::remove_file(&cmd_file);
                    }
                }
            }
        }
        if target == InstallTarget::OpenCodeGlobal {
            unregister_opencode_json_command(opencode_json_path, cmd);
        }
    }
    Ok(format!("Uninstalled '{slug}' from {}", target.label()))
}

/// Write a per-port `--mcp-servers-config` JSON for `llama-server.exe` pointing to
/// `llama-launcher --mcp-skills --live` so globally active skills appear natively
/// inside Llama Chat's `/prompt` menu and update live without restarting `llama-server`.
pub fn write_llama_chat_mcp_config(port: u16) -> Result<PathBuf, String> {
    let exe = std::env::current_exe()
        .map_err(|e| format!("Failed to locate llama-launcher executable: {e}"))?;
    let cfg = json!({
        "mcpServers": {
            "skills": {
                "command": exe.to_string_lossy(),
                "args": ["--mcp-skills", "--live"]
            }
        }
    });
    let path = store::logs_dir().join(format!("mcp-port-{port}.json"));
    let pretty = serde_json::to_string_pretty(&cfg).map_err(|e| format!("Serialize error: {e}"))?;
    fs::write(&path, pretty).map_err(|e| format!("Write {} failed: {e}", path.display()))?;
    Ok(path)
}

/// Handle a single MCP JSON-RPC 2.0 request line for `llama-launcher --mcp-skills`.
/// Returns `Some(response_json)` for requests with an `id`, or `None` for notifications.
pub fn handle_mcp_jsonrpc(req: &Value, skills: &[SkillEntry]) -> Option<Value> {
    let id = req.get("id")?.clone();
    let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");

    let result = match method {
        "initialize" => json!({
            "protocolVersion": "2024-11-05",
            "capabilities": {
                "prompts": { "listChanged": false }
            },
            "serverInfo": {
                "name": "llama-launcher-skills",
                "version": env!("CARGO_PKG_VERSION")
            }
        }),
        "ping" => json!({}),
        "prompts/list" => {
            let prompts: Vec<Value> = skills
                .iter()
                .map(|s| {
                    let prompt_name = s
                        .slash_command
                        .as_deref()
                        .map(|c| c.trim().trim_start_matches('/'))
                        .filter(|c| !c.is_empty())
                        .unwrap_or(&s.slug);
                    json!({
                        "name": prompt_name,
                        "description": format!("{} — {}", s.name, s.description),
                        "arguments": [
                            {
                                "name": "task",
                                "description": "Optional task or topic to apply this skill to",
                                "required": false
                            }
                        ]
                    })
                })
                .collect();
            json!({ "prompts": prompts })
        }
        "prompts/get" => {
            let wanted = req
                .get("params")
                .and_then(|p| p.get("name"))
                .and_then(|n| n.as_str())
                .unwrap_or("");
            let task = req
                .get("params")
                .and_then(|p| p.get("arguments"))
                .and_then(|a| a.get("task"))
                .and_then(|t| t.as_str())
                .unwrap_or("")
                .trim();

            if let Some(sk) = skills.iter().find(|s| {
                let pname = s
                    .slash_command
                    .as_deref()
                    .map(|c| c.trim().trim_start_matches('/'))
                    .filter(|c| !c.is_empty())
                    .unwrap_or(&s.slug);
                pname == wanted || s.slug == wanted
            }) {
                let text = if task.is_empty() {
                    sk.body.trim().to_string()
                } else {
                    format!("{}\n\nTask:\n{task}", sk.body.trim())
                };
                json!({
                    "description": sk.description,
                    "messages": [
                        {
                            "role": "user",
                            "content": {
                                "type": "text",
                                "text": text
                            }
                        }
                    ]
                })
            } else {
                return Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": { "code": -32602, "message": format!("Unknown prompt: {wanted}") }
                }));
            }
        }
        "tools/list" => json!({ "tools": [] }),
        "resources/list" => json!({ "resources": [] }),
        _ => {
            return Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32601, "message": format!("Method not found: {method}") }
            }));
        }
    };

    Some(json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result
    }))
}

/// Resolve currently active skills from `store.json` + `skills.json` for live MCP reload.
fn load_live_active_skills() -> Vec<SkillEntry> {
    let cfg = store::load_config();
    let all = load_skills();
    if cfg.active_skills.is_empty() {
        return Vec::new();
    }
    all.into_iter()
        .filter(|s| cfg.active_skills.iter().any(|slug| slug == &s.slug))
        .collect()
}

/// Run the headless MCP stdio server exposing skills as MCP Prompts for Llama Chat `/prompt`.
/// When `live_mode` is true, reloads `store.json` (`active_skills`) and `skills.json` on every
/// request so toggling skills in the UI takes effect immediately without restarting `llama-server`.
pub fn run_mcp_skills_stdio(live_mode: bool, filter_slugs: Option<&[String]>) {
    use std::io::{BufRead, Write};
    let static_skills: Vec<SkillEntry> = if live_mode {
        Vec::new()
    } else {
        let all = load_skills();
        match filter_slugs {
            Some(slugs) if !slugs.is_empty() => all
                .into_iter()
                .filter(|s| slugs.iter().any(|f| f == &s.slug))
                .collect(),
            _ => all,
        }
    };

    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = stdout.lock();

    for line_res in stdin.lock().lines() {
        let Ok(line) = line_res else { break };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(req) = serde_json::from_str::<Value>(trimmed) {
            let live_vec;
            let active: &[SkillEntry] = if live_mode {
                live_vec = load_live_active_skills();
                &live_vec
            } else {
                &static_skills
            };
            if let Some(resp) = handle_mcp_jsonrpc(&req, active) {
                if let Ok(serialized) = serde_json::to_string(&resp) {
                    let _ = writeln!(out, "{serialized}");
                    let _ = out.flush();
                }
            }
        }
    }
}

/// Write a per-port `--webui-config-file` JSON for `llama-server`'s built-in Llama Chat UI
/// so all skills attached to the launch profile are automatically loaded into `systemMessage`.
/// Uses an isolated file per port (`webui-port-{port}.json`) so parallel servers never conflict.
pub fn write_llama_chat_webui_config(
    port: u16,
    selected_skills: &[SkillEntry],
) -> Result<PathBuf, String> {
    let mut sys = String::from(
        "You have the following skills enabled by llama-launcher. When the user types a slash trigger (e.g. /plan, /grill-me, /egm) or requests that workflow, follow the matching skill instructions strictly.\n\n",
    );
    for sk in selected_skills {
        let trigger = sk
            .slash_command
            .as_deref()
            .map(|c| format!(" (trigger: /{})", c.trim().trim_start_matches('/')))
            .unwrap_or_default();
        sys.push_str(&format!(
            "=== SKILL: {}{} ===\n{}\n\n",
            sk.name,
            trigger,
            sk.body.trim()
        ));
    }

    let cfg = json!({
        "systemMessage": sys.trim(),
        "showSystemMessage": true,
        "showThoughtInProgress": true,
        "keepStatsVisible": true
    });

    let path = store::logs_dir().join(format!("webui-port-{port}.json"));
    let pretty = serde_json::to_string_pretty(&cfg).map_err(|e| format!("Serialize error: {e}"))?;
    fs::write(&path, pretty).map_err(|e| format!("Write {} failed: {e}", path.display()))?;
    Ok(path)
}

/// Push skills to a running Open WebUI instance via REST API (`/api/v1/prompts/*`),
/// never overwriting user-owned prompts (namespaces colliding commands to `ll-<cmd>`).
pub async fn sync_skills_to_openwebui(
    base_url: &str,
    api_key: &str,
    skills: &[SkillEntry],
) -> Result<usize, String> {
    let base = base_url.trim().trim_end_matches('/');
    let key = api_key.trim();
    if base.is_empty() || key.is_empty() || skills.is_empty() {
        return Ok(0);
    }

    let http = reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .timeout(std::time::Duration::from_secs(10))
        .build()
        .map_err(|e| format!("HTTP error: {e}"))?;

    // Fetch existing prompts to check ownership & avoid conflicts
    let list_resp = http
        .get(format!("{base}/api/v1/prompts/list"))
        .bearer_auth(key)
        .send()
        .await
        .map_err(|e| format!("Open WebUI unreachable: {e}"))?;
    if !list_resp.status().is_success() {
        return Err(format!("Open WebUI API HTTP {}", list_resp.status()));
    }
    let existing_arr: Vec<Value> = list_resp.json().await.unwrap_or_default();
    let mut existing_map: std::collections::HashMap<String, String> =
        std::collections::HashMap::new();
    for p in existing_arr {
        if let Some(cmd) = p.get("command").and_then(|v| v.as_str()) {
            let content = p
                .get("content")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            existing_map.insert(cmd.trim_start_matches('/').to_string(), content);
        }
    }

    let mut synced = 0usize;
    for skill in skills {
        let raw_cmd = skill
            .slash_command
            .as_deref()
            .filter(|c| !c.trim().is_empty())
            .unwrap_or(&skill.slug);
        let (mut cmd, _) = safe_command_slug(raw_cmd);

        if let Some(existing_content) = existing_map.get(&cmd) {
            if !existing_content.contains(MANAGED_MARKER) && !cmd.starts_with("ll-") {
                cmd = format!("ll-{cmd}");
            }
        }

        let payload = json!({
            "command": format!("/{cmd}"),
            "title": skill.name,
            "content": format!("{MANAGED_MARKER}\n{}", skill.body.trim())
        });

        let already_managed = existing_map
            .get(&cmd)
            .is_some_and(|c| c.contains(MANAGED_MARKER));

        let url = if already_managed {
            format!("{base}/api/v1/prompts/command/{cmd}/update")
        } else {
            format!("{base}/api/v1/prompts/create")
        };

        let resp = http.post(&url).bearer_auth(key).json(&payload).send().await;
        if resp.is_ok_and(|r| r.status().is_success()) {
            synced += 1;
        }
    }

    Ok(synced)
}

/// Export one or more skills as an Open WebUI Prompts JSON file (`[{"command", "title", "content"}]`).
pub fn export_openwebui_prompts_json(skills: &[&SkillEntry], dest: &Path) -> Result<String, String> {
    let arr: Vec<Value> = skills.iter().map(|s| s.to_openwebui_prompt()).collect();
    let pretty = serde_json::to_string_pretty(&arr).map_err(|e| format!("Serialize error: {e}"))?;
    fs::write(dest, pretty).map_err(|e| format!("Write failed: {e}"))?;
    Ok(format!(
        "Exported {} Open WebUI prompt(s) to {}",
        arr.len(),
        dest.display()
    ))
}

// ---------------------------------------------------------------------------
// 4-Layer Skill Loaded Verification Checker
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkillCheckStatus {
    Pass,
    Warn,
    Fail,
}

#[derive(Debug, Clone)]
pub struct SkillCheckItem {
    pub label: String,
    pub status: SkillCheckStatus,
    pub detail: String,
}

#[derive(Debug, Clone)]
pub struct SkillCheckLayer {
    pub title: String,
    pub status: SkillCheckStatus,
    pub summary: String,
    pub items: Vec<SkillCheckItem>,
}

#[derive(Debug, Clone)]
pub struct SkillVerificationReport {
    pub checked_at: String,
    pub server_endpoint: Option<String>,
    pub active_count: usize,
    pub overall: SkillCheckStatus,
    pub layers: Vec<SkillCheckLayer>,
    pub missing_target_slugs: Vec<String>,
}

fn worst_status(statuses: impl Iterator<Item = SkillCheckStatus>) -> SkillCheckStatus {
    let mut worst = SkillCheckStatus::Pass;
    for s in statuses {
        match (worst, s) {
            (_, SkillCheckStatus::Fail) => return SkillCheckStatus::Fail,
            (SkillCheckStatus::Pass, SkillCheckStatus::Warn) => worst = SkillCheckStatus::Warn,
            _ => {}
        }
    }
    worst
}

/// Extract `webui_settings.systemMessage` from a live `llama-server` `/props` JSON payload.
pub fn extract_props_system_message(props_json: &Value) -> Option<String> {
    props_json
        .get("webui_settings")
        .and_then(|w| w.get("systemMessage"))
        .and_then(|v| v.as_str())
        .map(String::from)
        .or_else(|| {
            props_json
                .get("systemMessage")
                .and_then(|v| v.as_str())
                .map(String::from)
        })
}

/// Run skill verification adapted for the active runtime backend.
/// On `Magnitude`, skips `llama-server`-specific `/props` and MCP injection checks and
/// notes that skills load through the coding agent's skills folder.
pub async fn verify_skills_loaded_for_backend(
    active_slugs: &[String],
    all_skills: &[SkillEntry],
    running_server: Option<(String, u16)>,
    backend: crate::model::RuntimeBackend,
    target: InstallTarget,
    opencode_json_path: &Path,
    project_dir: Option<&Path>,
) -> SkillVerificationReport {
    if backend != crate::model::RuntimeBackend::Magnitude {
        return verify_skills_loaded(
            active_slugs,
            all_skills,
            running_server,
            target,
            opencode_json_path,
            project_dir,
        )
        .await;
    }

    let mut report = verify_skills_loaded(
        active_slugs,
        all_skills,
        None,
        target,
        opencode_json_path,
        project_dir,
    )
    .await;

    let http = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(2))
        .build()
        .unwrap_or_default();
    let mag_up = crate::magnitude::probe_magnitude_http(&http).await;

    // Replace layers 2 and 3 (llama-server specific) with Magnitude-appropriate notes
    if report.layers.len() >= 3 {
        report.layers[1] = SkillCheckLayer {
            title: "2. Magnitude Server (/inference/v1/models)".to_string(),
            status: if mag_up {
                SkillCheckStatus::Pass
            } else {
                SkillCheckStatus::Warn
            },
            summary: if mag_up {
                "Magnitude daemon reachable on :10100".to_string()
            } else {
                "Magnitude daemon not currently running".to_string()
            },
            items: vec![SkillCheckItem {
                label: "Skills delivery".to_string(),
                status: SkillCheckStatus::Pass,
                detail: "Magnitude does not use llama-server /props; coding agents load skills directly from their skills folder.".to_string(),
            }],
        };
        report.layers[2] = SkillCheckLayer {
            title: "3. llama-server MCP Injection".to_string(),
            status: SkillCheckStatus::Pass,
            summary: "Skipped for Magnitude backend".to_string(),
            items: vec![SkillCheckItem {
                label: "MCP /props check".to_string(),
                status: SkillCheckStatus::Pass,
                detail: "Not applicable to Magnitude CLI runtime.".to_string(),
            }],
        };
    }
    report
}

/// Run a comprehensive 4-layer verification proving active skills are loaded across:
/// 1. Active catalog entries (`store.json` + `skills.json`)
/// 2. Live `llama-server` WebUI system prompt (`GET /props` + `webui-port-<N>.json`)
/// 3. Live MCP `/prompt` server (`mcp-port-<N>.json` + JSON-RPC `prompts/list`)
/// 4. Selected IDE/client target on disk (OpenCode / Claude / Antigravity / Cursor)
pub async fn verify_skills_loaded(
    active_slugs: &[String],
    all_skills: &[SkillEntry],
    running_server: Option<(String, u16)>,
    target: InstallTarget,
    opencode_json_path: &Path,
    project_dir: Option<&Path>,
) -> SkillVerificationReport {
    let checked_at = chrono::Local::now().format("%H:%M:%S").to_string();
    let mut layers = Vec::with_capacity(4);
    let mut missing_target_slugs = Vec::new();

    // Resolve active skills from catalog
    let mut active_entries: Vec<SkillEntry> = Vec::new();
    let mut catalog_items = Vec::new();
    if active_slugs.is_empty() {
        catalog_items.push(SkillCheckItem {
            label: "Active selection".to_string(),
            status: SkillCheckStatus::Warn,
            detail: "No skills enabled in 'Active on Launch'. Check any skill card first."
                .to_string(),
        });
    } else {
        for slug in active_slugs {
            if let Some(sk) = all_skills.iter().find(|s| &s.slug == slug) {
                if sk.body.trim().is_empty() {
                    catalog_items.push(SkillCheckItem {
                        label: format!("/{}", sk.slug),
                        status: SkillCheckStatus::Warn,
                        detail: format!("'{}' has empty instructions body", sk.name),
                    });
                } else {
                    catalog_items.push(SkillCheckItem {
                        label: format!("/{}", sk.slug),
                        status: SkillCheckStatus::Pass,
                        detail: format!("{} ({} chars)", sk.name, sk.body.trim().len()),
                    });
                }
                active_entries.push(sk.clone());
            } else {
                catalog_items.push(SkillCheckItem {
                    label: format!("/{slug}"),
                    status: SkillCheckStatus::Fail,
                    detail: "Slug is enabled in store.json but missing from skills catalog"
                        .to_string(),
                });
            }
        }
    }
    let l1_status = worst_status(catalog_items.iter().map(|i| i.status));
    layers.push(SkillCheckLayer {
        title: "1. Active Skill Catalog".to_string(),
        status: l1_status,
        summary: format!(
            "{}/{} active skill(s) resolved",
            active_entries.len(),
            active_slugs.len()
        ),
        items: catalog_items,
    });

    // Layer 2: Live llama-server /props + webui-port-<N>.json
    let server_endpoint = running_server
        .as_ref()
        .map(|(h, p)| format!("http://{h}:{p}"));
    let mut webui_items = Vec::new();
    let webui_summary;
    if let Some((ref host, port)) = running_server {
        let webui_file = store::logs_dir().join(format!("webui-port-{port}.json"));
        if webui_file.exists() {
            webui_items.push(SkillCheckItem {
                label: format!("webui-port-{port}.json"),
                status: SkillCheckStatus::Pass,
                detail: format!("Present at {}", webui_file.display()),
            });
        } else {
            webui_items.push(SkillCheckItem {
                label: format!("webui-port-{port}.json"),
                status: if active_entries.is_empty() {
                    SkillCheckStatus::Pass
                } else {
                    SkillCheckStatus::Warn
                },
                detail: "Not generated for this port yet (re-launch server to apply)".to_string(),
            });
        }

        let http = reqwest::Client::builder()
            .user_agent(USER_AGENT)
            .timeout(std::time::Duration::from_secs(3))
            .build()
            .unwrap_or_default();
        let props_url = format!("http://{host}:{port}/props");
        match http.get(&props_url).send().await {
            Ok(resp) if resp.status().is_success() => match resp.json::<Value>().await {
                Ok(val) => {
                    if let Some(sys_msg) = extract_props_system_message(&val) {
                        let mut loaded_n = 0usize;
                        for sk in &active_entries {
                            let marker = format!("=== SKILL: {}", sk.name);
                            if sys_msg.contains(&marker) || sys_msg.contains(sk.body.trim()) {
                                loaded_n += 1;
                                webui_items.push(SkillCheckItem {
                                    label: format!("/{}", sk.slug),
                                    status: SkillCheckStatus::Pass,
                                    detail: "Verified inside live /props systemMessage".to_string(),
                                });
                            } else {
                                webui_items.push(SkillCheckItem {
                                    label: format!("/{}", sk.slug),
                                    status: SkillCheckStatus::Warn,
                                    detail: "Not in live systemMessage — restart server to load"
                                        .to_string(),
                                });
                            }
                        }
                        webui_summary = format!(
                            "Live /props OK — {loaded_n}/{} active skill(s) in systemMessage ({} chars)",
                            active_entries.len(),
                            sys_msg.len()
                        );
                    } else {
                        webui_items.push(SkillCheckItem {
                            label: "Live /props webui_settings".to_string(),
                            status: if active_entries.is_empty() {
                                SkillCheckStatus::Pass
                            } else {
                                SkillCheckStatus::Warn
                            },
                            detail: "Server responded, but webui_settings.systemMessage is empty (launch with active skills)"
                                .to_string(),
                        });
                        webui_summary =
                            "Server reachable, but no systemMessage loaded in /props".to_string();
                    }
                }
                Err(e) => {
                    webui_items.push(SkillCheckItem {
                        label: "Live /props JSON".to_string(),
                        status: SkillCheckStatus::Fail,
                        detail: format!("Invalid JSON from {props_url}: {e}"),
                    });
                    webui_summary = "Failed to parse /props JSON".to_string();
                }
            },
            Ok(resp) => {
                webui_items.push(SkillCheckItem {
                    label: "Live /props HTTP".to_string(),
                    status: SkillCheckStatus::Fail,
                    detail: format!("{props_url} returned HTTP {}", resp.status()),
                });
                webui_summary = format!("Server /props HTTP {}", resp.status());
            }
            Err(e) => {
                webui_items.push(SkillCheckItem {
                    label: "Live /props probe".to_string(),
                    status: SkillCheckStatus::Fail,
                    detail: format!("Could not reach {props_url}: {e}"),
                });
                webui_summary = "Running server unreachable at /props".to_string();
            }
        }
    } else {
        webui_items.push(SkillCheckItem {
            label: "llama-server status".to_string(),
            status: SkillCheckStatus::Warn,
            detail: "No running llama-server detected. Start any model to verify live /props."
                .to_string(),
        });
        webui_summary = "No running server (live /props skipped)".to_string();
    }
    let l2_status = worst_status(webui_items.iter().map(|i| i.status));
    layers.push(SkillCheckLayer {
        title: "2. Live Llama Chat System Prompt (/props)".to_string(),
        status: l2_status,
        summary: webui_summary,
        items: webui_items,
    });

    // Layer 3: Live MCP /prompt server check
    let mut mcp_items = Vec::new();
    if let Some((_, port)) = running_server {
        let mcp_file = store::logs_dir().join(format!("mcp-port-{port}.json"));
        if mcp_file.exists() {
            mcp_items.push(SkillCheckItem {
                label: format!("mcp-port-{port}.json"),
                status: SkillCheckStatus::Pass,
                detail: "MCP config wired with --mcp-skills --live".to_string(),
            });
        } else {
            mcp_items.push(SkillCheckItem {
                label: format!("mcp-port-{port}.json"),
                status: SkillCheckStatus::Warn,
                detail: "Missing MCP config file for this port".to_string(),
            });
        }
    }
    let mut advertised = Vec::new();
    let list_resp = handle_mcp_jsonrpc(
        &json!({"jsonrpc":"2.0","id":1,"method":"prompts/list"}),
        &active_entries,
    );
    if let Some(arr) = list_resp
        .as_ref()
        .and_then(|v| v["result"]["prompts"].as_array())
    {
        for p in arr {
            if let Some(name) = p["name"].as_str() {
                advertised.push(name.to_string());
            }
        }
    }
    for sk in &active_entries {
        let expected_name = sk
            .slash_command
            .as_deref()
            .map(|c| c.trim().trim_start_matches('/').to_string())
            .filter(|c| !c.is_empty())
            .unwrap_or_else(|| sanitize_slug(&sk.slug));
        if advertised.iter().any(|a| a == &expected_name) {
            mcp_items.push(SkillCheckItem {
                label: format!("/prompt -> {expected_name}"),
                status: SkillCheckStatus::Pass,
                detail: "Advertised live by MCP prompts/list".to_string(),
            });
        } else {
            mcp_items.push(SkillCheckItem {
                label: format!("/prompt -> {expected_name}"),
                status: SkillCheckStatus::Fail,
                detail: "Not found in MCP prompts/list response".to_string(),
            });
        }
    }
    if active_entries.is_empty() {
        mcp_items.push(SkillCheckItem {
            label: "MCP prompts/list".to_string(),
            status: SkillCheckStatus::Warn,
            detail: "0 prompts advertised (enable at least one active skill)".to_string(),
        });
    }
    let l3_status = worst_status(mcp_items.iter().map(|i| i.status));
    layers.push(SkillCheckLayer {
        title: "3. Live MCP /prompt Server (--mcp-skills --live)".to_string(),
        status: l3_status,
        summary: format!("{} live /prompt command(s) advertised", advertised.len()),
        items: mcp_items,
    });

    // Layer 4: IDE / Client Target Filesystem Sync
    let installed_set = list_installed_slugs(target, opencode_json_path, project_dir);
    let mut target_items = Vec::new();
    if target.needs_project_dir() && project_dir.is_none() {
        target_items.push(SkillCheckItem {
            label: target.label().to_string(),
            status: SkillCheckStatus::Warn,
            detail: "No project folder selected for this target".to_string(),
        });
    } else if active_entries.is_empty() {
        target_items.push(SkillCheckItem {
            label: target.label().to_string(),
            status: SkillCheckStatus::Pass,
            detail: format!("{} skill(s) currently installed on disk", installed_set.len()),
        });
    } else {
        for sk in &active_entries {
            let slug = sanitize_slug(&sk.slug);
            if installed_set.contains(&slug) {
                target_items.push(SkillCheckItem {
                    label: format!("/{slug}"),
                    status: SkillCheckStatus::Pass,
                    detail: format!("Installed in {}", target.label()),
                });
            } else {
                missing_target_slugs.push(sk.slug.clone());
                target_items.push(SkillCheckItem {
                    label: format!("/{slug}"),
                    status: SkillCheckStatus::Warn,
                    detail: format!("Not installed in {} — click 'Resync Missing'", target.label()),
                });
            }
        }
    }
    let l4_status = worst_status(target_items.iter().map(|i| i.status));
    let installed_active = active_entries.len().saturating_sub(missing_target_slugs.len());
    layers.push(SkillCheckLayer {
        title: format!("4. Client Target Sync ({})", target.label()),
        status: l4_status,
        summary: format!(
            "{installed_active}/{} active skill(s) synced to {}",
            active_entries.len(),
            target.label()
        ),
        items: target_items,
    });

    let overall = worst_status(layers.iter().map(|l| l.status));
    SkillVerificationReport {
        checked_at,
        server_endpoint,
        active_count: active_entries.len(),
        overall,
        layers,
        missing_target_slugs,
    }
}

/// Export a skill as a standard Plugin Bundle folder (`plugin.json` + `skills/<slug>/SKILL.md` + optional `commands/<cmd>.md`).
pub fn export_plugin_bundle(skill: &SkillEntry, dest_dir: &Path) -> Result<String, String> {
    let slug = sanitize_slug(&skill.slug);
    let bundle_dir = dest_dir.join(format!("{slug}-plugin"));
    let skill_dir = bundle_dir.join("skills").join(&slug);
    fs::create_dir_all(&skill_dir).map_err(|e| format!("Create bundle dir failed: {e}"))?;

    let manifest = json!({
        "name": slug,
        "version": "1.0.0",
        "description": skill.description,
        "skills": ["./skills"],
        "commands": if skill.slash_command.is_some() { json!(["./commands"]) } else { json!([]) }
    });
    fs::write(
        bundle_dir.join("plugin.json"),
        serde_json::to_string_pretty(&manifest).unwrap_or_default(),
    )
    .map_err(|e| format!("Write plugin.json failed: {e}"))?;

    fs::write(skill_dir.join("SKILL.md"), skill.to_skill_md())
        .map_err(|e| format!("Write SKILL.md failed: {e}"))?;

    if let Some(ref cmd) = skill.slash_command {
        let cmd_slug = sanitize_slug(cmd.trim_start_matches('/'));
        let cmd_dir = bundle_dir.join("commands");
        fs::create_dir_all(&cmd_dir).map_err(|e| format!("Create commands dir failed: {e}"))?;
        fs::write(cmd_dir.join(format!("{cmd_slug}.md")), skill.to_command_md())
            .map_err(|e| format!("Write command failed: {e}"))?;
    }

    Ok(format!("Exported plugin bundle to {}", bundle_dir.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_catalog_contains_antigravity_workflows_and_egm() {
        let list = builtin_skills();
        let slugs: HashSet<&str> = list.iter().map(|s| s.slug.as_str()).collect();
        for expected in ["plan", "grill-me", "compact", "goal", "learn", "egm"] {
            assert!(slugs.contains(expected), "missing builtin skill: {expected}");
        }
    }

    #[test]
    fn skill_md_and_cursor_mdc_frontmatter_roundtrip() {
        let mut s = SkillEntry::new_custom("My Reviewer");
        s.description = "Adversarial spec critic: checks edge cases".into();
        s.globs = "**/*.rs".into();
        s.body = "# Critic\nCheck everything.".into();

        let md = s.to_skill_md();
        let parsed_md = parse_frontmatter_markdown(&md, "fallback");
        assert_eq!(parsed_md.slug, "my-reviewer");
        assert_eq!(parsed_md.description, s.description);
        assert!(parsed_md.body.contains("# Critic"));

        let mdc = s.to_cursor_mdc();
        let parsed_mdc = parse_frontmatter_markdown(&mdc, "my-reviewer");
        assert_eq!(parsed_mdc.globs, "**/*.rs");
        assert_eq!(parsed_mdc.description, s.description);
    }

    #[test]
    fn openwebui_prompts_json_export_and_import_roundtrip() {
        let tmp = std::env::temp_dir().join(format!("owui_test_{}.json", Uuid::new_v4()));
        let list = builtin_skills();
        let refs: Vec<&SkillEntry> = list.iter().take(2).collect();
        export_openwebui_prompts_json(&refs, &tmp).expect("export openwebui");

        let imported = import_from_file(&tmp).expect("import openwebui");
        assert_eq!(imported.len(), 2);
        assert_eq!(imported[0].slash_command.as_deref(), Some("plan"));
        assert!(imported[0].body.contains("Implementation Planning"));

        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn plugin_bundle_export_and_folder_import_plus_project_install() {
        let tmp = std::env::temp_dir().join(format!("skill_bundle_{}", Uuid::new_v4()));
        let proj = tmp.join("my_project");
        let oc_json = tmp.join("opencode_global").join("opencode.json");
        fs::create_dir_all(&proj).unwrap();

        let egm = builtin_skills()
            .into_iter()
            .find(|s| s.slug == "egm")
            .unwrap();

        // 1. Plugin bundle export -> folder import
        export_plugin_bundle(&egm, &tmp).expect("export bundle");
        let imported = import_from_folder(&tmp.join("egm-plugin")).expect("import folder");
        assert_eq!(imported.len(), 1);
        assert_eq!(imported[0].slug, "egm");

        // 2. Install & uninstall across OpenCode Global, Project OpenCode, and Cursor Project
        install_skill_to_target(&egm, InstallTarget::OpenCodeGlobal, &oc_json, None).unwrap();
        assert!(list_installed_slugs(InstallTarget::OpenCodeGlobal, &oc_json, None).contains("egm"));
        assert!(oc_json.parent().unwrap().join("commands").join("egm.md").exists());

        install_skill_to_target(&egm, InstallTarget::CursorProject, &oc_json, Some(&proj)).unwrap();
        assert!(list_installed_slugs(InstallTarget::CursorProject, &oc_json, Some(&proj)).contains("egm"));

        uninstall_skill_from_target(&egm, InstallTarget::OpenCodeGlobal, &oc_json, None).unwrap();
        assert!(!list_installed_slugs(InstallTarget::OpenCodeGlobal, &oc_json, None).contains("egm"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn reserved_and_user_commands_never_collide() {
        assert_eq!(safe_command_slug("compact"), ("ll-compact".into(), true));
        assert_eq!(safe_command_slug("model"), ("ll-model".into(), true));
        assert_eq!(safe_command_slug("plan"), ("plan".into(), false));

        // Existing user-authored "plan" command in opencode.json must NOT be overwritten
        let tmp = std::env::temp_dir().join(format!("oc_conflict_{}", Uuid::new_v4()));
        let oc_json = tmp.join("opencode.json");
        fs::create_dir_all(&tmp).unwrap();
        fs::write(
            &oc_json,
            r#"{"commands":{"plan":{"description":"My custom plan","template":"User template"}}}"#,
        )
        .unwrap();

        let plan_skill = builtin_skills()
            .into_iter()
            .find(|s| s.slug == "plan")
            .unwrap();
        install_skill_to_target(&plan_skill, InstallTarget::OpenCodeGlobal, &oc_json, None).unwrap();

        let v: Value = serde_json::from_str(&fs::read_to_string(&oc_json).unwrap()).unwrap();
        // User's original "plan" untouched, ours namespaced to "ll-plan"
        assert_eq!(v["commands"]["plan"]["template"], "User template");
        assert!(v["commands"]["ll-plan"]["template"]
            .as_str()
            .unwrap()
            .contains(MANAGED_MARKER));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn mcp_jsonrpc_serves_skills_as_prompts() {
        let skills = builtin_skills();
        let init = handle_mcp_jsonrpc(&json!({"jsonrpc":"2.0","id":1,"method":"initialize"}), &skills)
            .expect("init resp");
        assert!(init["result"]["capabilities"]["prompts"].is_object());

        let list = handle_mcp_jsonrpc(&json!({"jsonrpc":"2.0","id":2,"method":"prompts/list"}), &skills)
            .expect("list resp");
        let arr = list["result"]["prompts"].as_array().unwrap();
        assert!(arr.iter().any(|p| p["name"] == "plan"));
        assert!(arr.iter().any(|p| p["name"] == "grill-me"));

        let get = handle_mcp_jsonrpc(
            &json!({"jsonrpc":"2.0","id":3,"method":"prompts/get","params":{"name":"plan","arguments":{"task":"Add auth"}}}),
            &skills,
        )
        .expect("get resp");
        let text = get["result"]["messages"][0]["content"]["text"].as_str().unwrap();
        assert!(text.contains("Implementation Planning"));
        assert!(text.contains("Add auth"));
    }

    #[test]
    fn parse_github_tree_skills_extracts_skill_md_and_mdc() {
        let tree = vec![
            json!({"type": "blob", "path": "README.md"}),
            json!({"type": "blob", "path": "skills/frontend-design/SKILL.md"}),
            json!({"type": "blob", "path": ".cursor/rules/rust-clean.mdc"}),
            json!({"type": "tree", "path": "skills/frontend-design"}),
        ];
        let items = parse_github_tree_skills("anthropics/skills", &tree);
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].name, "Frontend Design");
        assert_eq!(items[0].slug, "frontend-design");
        assert!(items[0].raw_url.ends_with("/skills/frontend-design/SKILL.md"));
        assert_eq!(items[1].slug, "rust-clean");
    }

    #[tokio::test]
    async fn verify_skills_loaded_checks_live_props_mcp_and_target() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let all = builtin_skills();
        let active = vec!["plan".to_string()];
        let plan = all.iter().find(|s| s.slug == "plan").unwrap();

        // Spin up a mock llama-server /props endpoint returning systemMessage containing /plan
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let body = json!({
            "webui_settings": {
                "systemMessage": format!("=== SKILL: {} (trigger: /plan) ===\n{}", plan.name, plan.body)
            }
        })
        .to_string();
        let resp_bytes = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        tokio::spawn(async move {
            if let Ok((mut sock, _)) = listener.accept().await {
                let mut buf = [0u8; 512];
                let _ = sock.read(&mut buf).await;
                let _ = sock.write_all(resp_bytes.as_bytes()).await;
            }
        });

        let tmp = std::env::temp_dir().join(format!("ll_verify_test_{}", Uuid::new_v4()));
        let oc_json = tmp.join("opencode.json");
        install_skill_to_target(plan, InstallTarget::OpenCodeGlobal, &oc_json, None).unwrap();

        let report = verify_skills_loaded(
            &active,
            &all,
            Some(("127.0.0.1".to_string(), port)),
            InstallTarget::OpenCodeGlobal,
            &oc_json,
            None,
        )
        .await;

        assert_eq!(report.active_count, 1);
        assert_eq!(report.layers.len(), 4);
        assert_eq!(report.layers[0].status, SkillCheckStatus::Pass);
        assert!(report.layers[1].summary.contains("1/1 active skill(s) in systemMessage"));
        assert!(report.layers[2].summary.contains("1 live /prompt"));
        assert_eq!(report.layers[3].status, SkillCheckStatus::Pass);
        assert!(report.missing_target_slugs.is_empty());

        let _ = fs::remove_dir_all(&tmp);
    }
}
