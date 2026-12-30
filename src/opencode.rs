use crate::model::{LaunchProfile, ModelEntry, ReasoningFormat};
use crate::server::local_connect_host;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::fs;
use std::path::Path;

pub fn effective_alias(model: &ModelEntry, profile: &LaunchProfile) -> String {
    if profile.params.alias.trim().is_empty() {
        model.name.clone()
    } else {
        profile.params.alias.trim().to_string()
    }
}

pub fn provider_key_for_port(port: u16) -> String {
    if port == 8080 {
        "llamacpp".to_string()
    } else {
        format!("llamacpp-{port}")
    }
}

fn is_llamacpp_provider_key(key: &str) -> bool {
    key == "llamacpp" || key.starts_with("llamacpp-")
}

/// Return all model aliases currently registered under `providers.llamacpp*` in `opencode.json`.
pub fn list_registered_models(opencode_path: &Path) -> HashSet<String> {
    let Ok(raw) = fs::read_to_string(opencode_path) else {
        return HashSet::new();
    };
    let Ok(root) = serde_json::from_str::<Value>(&raw) else {
        return HashSet::new();
    };
    let mut set = HashSet::new();
    if let Some(providers) = root.get("providers").and_then(|p| p.as_object()) {
        for (pkey, pval) in providers {
            if !is_llamacpp_provider_key(pkey) {
                continue;
            }
            if let Some(models) = pval.get("models").and_then(|m| m.as_object()) {
                for alias in models.keys() {
                    set.insert(alias.clone());
                }
            }
        }
    }
    set
}

/// Non-destructively register (or update) a launch profile in OpenCode's `opencode.json`.
/// Uses `providers.llamacpp` for port 8080 and `providers.llamacpp-{port}` for other ports so
/// parallel servers never overwrite each other's `baseURL`.
pub fn register_profile_to_opencode(
    opencode_path: &Path,
    model: &ModelEntry,
    profile: &LaunchProfile,
) -> Result<String, String> {
    let mut root: Value = if opencode_path.exists() {
        let raw = fs::read_to_string(opencode_path)
            .map_err(|e| format!("Failed to read {}: {e}", opencode_path.display()))?;
        serde_json::from_str(&raw)
            .map_err(|e| format!("Invalid JSON in {}: {e}", opencode_path.display()))?
    } else {
        json!({
            "$schema": "https://opencode.ai/config.json"
        })
    };

    let obj = root
        .as_object_mut()
        .ok_or_else(|| "opencode.json root must be a JSON object".to_string())?;

    if !obj.contains_key("$schema") {
        obj.insert(
            "$schema".to_string(),
            Value::String("https://opencode.ai/config.json".to_string()),
        );
    }

    let providers = obj
        .entry("providers".to_string())
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .ok_or_else(|| "'providers' in opencode.json is not an object".to_string())?;

    let pkey = provider_key_for_port(profile.params.port);
    let pname = if profile.params.port == 8080 {
        "llama.cpp (Local)".to_string()
    } else {
        format!("llama.cpp (Local :{})", profile.params.port)
    };
    let connect_host = local_connect_host(&profile.params.host);

    let block = providers
        .entry(pkey.clone())
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .ok_or_else(|| format!("'providers.{pkey}' is not an object"))?;

    block.insert("name".to_string(), json!(pname));
    block.insert(
        "package".to_string(),
        json!("@opencode/ai/providers/openai-compatible"),
    );
    block.insert(
        "settings".to_string(),
        json!({
            "baseURL": format!("http://{connect_host}:{}/v1", profile.params.port)
        }),
    );

    let models = block
        .entry("models".to_string())
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .ok_or_else(|| format!("'providers.{pkey}.models' is not an object"))?;

    let alias = effective_alias(model, profile);
    let reasoning_enabled = profile.params.reasoning_format != ReasoningFormat::None;
    let output_limit = profile.params.opencode_output_limit.max(1024);

    models.insert(
        alias.clone(),
        json!({
            "name": format!("{} ({})", model.name, profile.name),
            "limit": {
                "context": profile.params.context_size,
                "output": output_limit
            },
            "tool_call": profile.params.jinja,
            "reasoning": reasoning_enabled
        }),
    );

    write_opencode_json(opencode_path, &root)?;

    Ok(format!(
        "Registered {pkey}/{alias} (ctx={}, out={output_limit}, port={}) in OpenCode",
        profile.params.context_size, profile.params.port
    ))
}

/// Register a profile in OpenCode matching either the unified Router (`:8000/v1`)
/// or Direct Magnitude (`:10100/inference/v1`) with the exact discovered model ID.
pub fn register_profile_to_opencode_with_options(
    opencode_path: &Path,
    model: &ModelEntry,
    profile: &LaunchProfile,
    backend: crate::model::RuntimeBackend,
    router_port: Option<u16>,
    magnitude_model_id: Option<&str>,
) -> Result<String, String> {
    if router_port.is_none() && backend != crate::model::RuntimeBackend::Magnitude {
        return register_profile_to_opencode(opencode_path, model, profile);
    }

    let mut root: Value = if opencode_path.exists() {
        let raw = fs::read_to_string(opencode_path)
            .map_err(|e| format!("Failed to read {}: {e}", opencode_path.display()))?;
        serde_json::from_str(&raw)
            .map_err(|e| format!("Invalid JSON in {}: {e}", opencode_path.display()))?
    } else {
        json!({ "$schema": "https://opencode.ai/config.json" })
    };

    let obj = root
        .as_object_mut()
        .ok_or_else(|| "opencode.json root must be a JSON object".to_string())?;
    let providers = obj
        .entry("providers".to_string())
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .ok_or_else(|| "'providers' in opencode.json is not an object".to_string())?;

    let (pkey, pname, base_url, model_key) = if let Some(rp) = router_port {
        (
            format!("llamacpp-router-{rp}"),
            format!("llama-launcher Router (:{rp})"),
            format!("http://127.0.0.1:{rp}/v1"),
            effective_alias(model, profile),
        )
    } else {
        let mid = magnitude_model_id
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .or_else(|| {
                let s = profile.params.magnitude.model_id_override.trim();
                (!s.is_empty()).then(|| s.to_string())
            })
            .unwrap_or_else(|| model.name.clone());
        (
            "magnitude-local".to_string(),
            "Magnitude CLI (Local :10100)".to_string(),
            format!("http://127.0.0.1:{}/inference/v1", crate::magnitude::MAGNITUDE_PORT),
            mid,
        )
    };

    let block = providers
        .entry(pkey.clone())
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .ok_or_else(|| format!("'providers.{pkey}' is not an object"))?;

    block.insert("name".to_string(), json!(pname));
    block.insert(
        "package".to_string(),
        json!("@opencode/ai/providers/openai-compatible"),
    );
    block.insert("settings".to_string(), json!({ "baseURL": base_url }));

    let models = block
        .entry("models".to_string())
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .ok_or_else(|| format!("'providers.{pkey}.models' is not an object"))?;

    let output_limit = profile.params.opencode_output_limit.max(1024);
    models.insert(
        model_key.clone(),
        json!({
            "name": format!("{} ({})", model.name, profile.name),
            "limit": {
                "context": profile.params.context_size,
                "output": output_limit
            },
            "tool_call": true,
            "reasoning": profile.params.reasoning_format != ReasoningFormat::None
        }),
    );

    write_opencode_json(opencode_path, &root)?;
    Ok(format!("Registered {pkey}/{model_key} ({base_url}) in OpenCode"))
}

/// Non-destructively unregister a model alias from any `providers.llamacpp*` block in `opencode.json`.
/// Removes a provider block only if no models remain under it; preserves all other providers & MCP servers.
pub fn unregister_model_from_opencode(opencode_path: &Path, alias: &str) -> Result<String, String> {
    if !opencode_path.exists() {
        return Err(format!("opencode.json not found at {}", opencode_path.display()));
    }
    let raw = fs::read_to_string(opencode_path)
        .map_err(|e| format!("Failed to read {}: {e}", opencode_path.display()))?;
    let mut root: Value = serde_json::from_str(&raw)
        .map_err(|e| format!("Invalid JSON in {}: {e}", opencode_path.display()))?;

    let Some(providers) = root.get_mut("providers").and_then(|p| p.as_object_mut()) else {
        return Err(format!("Model '{alias}' is not registered in OpenCode"));
    };

    let mut removed_from: Vec<String> = Vec::new();
    let mut empty_blocks: Vec<String> = Vec::new();

    for (pkey, pval) in providers.iter_mut() {
        if !is_llamacpp_provider_key(pkey) {
            continue;
        }
        if let Some(models) = pval
            .as_object_mut()
            .and_then(|o| o.get_mut("models"))
            .and_then(|m| m.as_object_mut())
        {
            if models.remove(alias).is_some() {
                removed_from.push(pkey.clone());
                if models.is_empty() {
                    empty_blocks.push(pkey.clone());
                }
            }
        }
    }

    if removed_from.is_empty() {
        return Err(format!(
            "Model '{alias}' was not found under providers.llamacpp*"
        ));
    }

    for k in empty_blocks {
        providers.remove(&k);
    }

    write_opencode_json(opencode_path, &root)?;
    Ok(format!(
        "Unregistered {}/{alias} from OpenCode",
        removed_from.join(", ")
    ))
}

fn write_opencode_json(path: &Path, root: &Value) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("Failed to create dir: {e}"))?;
    }
    let formatted =
        serde_json::to_string_pretty(root).map_err(|e| format!("Serialize error: {e}"))?;
    fs::write(path, formatted).map_err(|e| format!("Failed to write {}: {e}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ServerParams;
    use std::path::PathBuf;

    #[test]
    fn register_and_unregister_multi_port_preserves_existing_mcp_and_lmstudio() {
        let tmp = std::env::temp_dir().join(format!("oc_sync_{}.json", uuid::Uuid::new_v4()));
        fs::write(
            &tmp,
            r#"{
              "providers": {
                "lmstudio": { "settings": { "baseURL": "http://127.0.0.1:1234/v1" } }
              },
              "mcp": { "servers": { "browse": { "type": "local" } } }
            }"#,
        )
        .unwrap();

        let model = ModelEntry::new("Qwen4-Distill-9B", PathBuf::from("qwen.gguf"), 5000);
        let mut p1 = ServerParams::default();
        p1.alias = "qwen4-distill-qwen3.5-9b".into();
        p1.host = "0.0.0.0".into();
        p1.port = 8080;
        p1.context_size = 65536;
        p1.opencode_output_limit = 24576;
        let prof1 = LaunchProfile::new("64K Fast", p1);

        let mut p2 = ServerParams::default();
        p2.alias = "second-model".into();
        p2.port = 8081;
        let prof2 = LaunchProfile::new("Second", p2);

        register_profile_to_opencode(&tmp, &model, &prof1).unwrap();
        register_profile_to_opencode(&tmp, &model, &prof2).unwrap();

        let v1: Value = serde_json::from_str(&fs::read_to_string(&tmp).unwrap()).unwrap();
        assert_eq!(
            v1["providers"]["llamacpp"]["settings"]["baseURL"],
            "http://127.0.0.1:8080/v1"
        );
        assert_eq!(
            v1["providers"]["llamacpp"]["models"]["qwen4-distill-qwen3.5-9b"]["limit"]["output"],
            24576
        );
        assert_eq!(
            v1["providers"]["llamacpp-8081"]["settings"]["baseURL"],
            "http://127.0.0.1:8081/v1"
        );

        let reg = list_registered_models(&tmp);
        assert!(reg.contains("qwen4-distill-qwen3.5-9b"));
        assert!(reg.contains("second-model"));

        unregister_model_from_opencode(&tmp, "qwen4-distill-qwen3.5-9b").unwrap();
        let v2: Value = serde_json::from_str(&fs::read_to_string(&tmp).unwrap()).unwrap();
        assert!(v2["providers"].get("llamacpp").is_none());
        assert!(v2["providers"].get("llamacpp-8081").is_some());

        unregister_model_from_opencode(&tmp, "second-model").unwrap();
        let v3: Value = serde_json::from_str(&fs::read_to_string(&tmp).unwrap()).unwrap();
        assert!(v3["providers"].get("llamacpp-8081").is_none());
        assert_eq!(
            v3["providers"]["lmstudio"]["settings"]["baseURL"],
            "http://127.0.0.1:1234/v1"
        );
        assert_eq!(v3["mcp"]["servers"]["browse"]["type"], "local");

        let _ = fs::remove_file(&tmp);
    }
}
