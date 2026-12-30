use crate::model::{LaunchProfile, ModelEntry};
use crate::server::local_connect_host;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClientTarget {
    ClaudeCode,
    CursorClineRoo,
    ContinueDev,
    Aider,
    Curl,
}

impl ClientTarget {
    pub fn label(self) -> &'static str {
        match self {
            Self::ClaudeCode => "Claude Code",
            Self::CursorClineRoo => "Cursor / Cline / Roo",
            Self::ContinueDev => "Continue.dev",
            Self::Aider => "Aider",
            Self::Curl => "cURL Test",
        }
    }

    pub const ALL: [Self; 5] = [
        Self::ClaudeCode,
        Self::CursorClineRoo,
        Self::ContinueDev,
        Self::Aider,
        Self::Curl,
    ];
}

pub struct ClientSnippet {
    pub title: String,
    pub hint: String,
    pub code: String,
}

/// Build ready-to-copy client integration snippets for either a direct `llama-server` profile
/// or the embedded Auto-Model Router endpoint.
pub fn generate_client_snippet(
    target: ClientTarget,
    model: &ModelEntry,
    profile: &LaunchProfile,
    override_host: Option<&str>,
    override_port: Option<u16>,
    override_api_key: Option<&str>,
) -> ClientSnippet {
    let alias = if profile.params.alias.trim().is_empty() {
        model.name.clone()
    } else {
        profile.params.alias.trim().to_string()
    };
    let host = override_host
        .map(|h| h.to_string())
        .unwrap_or_else(|| local_connect_host(&profile.params.host).to_string());
    let port = override_port.unwrap_or(profile.params.port);
    let api_key = override_api_key
        .map(|k| k.trim().to_string())
        .filter(|k| !k.is_empty())
        .or_else(|| {
            let k = profile.params.api_key.trim();
            (!k.is_empty()).then(|| k.to_string())
        })
        .unwrap_or_else(|| "sk-local-llama".to_string());

    let base_root = format!("http://{host}:{port}");
    let base_v1 = format!("{base_root}/v1");
    let ctx = profile.params.context_size;

    match target {
        ClientTarget::ClaudeCode => {
            let code = if cfg!(windows) {
                format!(
                    "$env:ANTHROPIC_BASE_URL=\"{base_root}\"\n$env:ANTHROPIC_AUTH_TOKEN=\"{api_key}\"\n$env:ANTHROPIC_MODEL=\"{alias}\"\nclaude"
                )
            } else {
                format!(
                    "export ANTHROPIC_BASE_URL=\"{base_root}\"\nexport ANTHROPIC_AUTH_TOKEN=\"{api_key}\"\nexport ANTHROPIC_MODEL=\"{alias}\"\nclaude"
                )
            };
            ClientSnippet {
                title: "Claude Code (Anthropic Messages API)".to_string(),
                hint: "Uses llama-server's native /v1/messages Anthropic-compatible endpoint."
                    .to_string(),
                code,
            }
        }
        ClientTarget::CursorClineRoo => {
            let code = format!(
                "{{\n  \"provider\": \"openai-compatible\",\n  \"baseURL\": \"{base_v1}\",\n  \"apiKey\": \"{api_key}\",\n  \"model\": \"{alias}\",\n  \"contextLength\": {ctx}\n}}"
            );
            ClientSnippet {
                title: "Cursor / Cline / Roo Code".to_string(),
                hint: "Paste into OpenAI-Compatible provider settings in Cursor, Cline, or Roo Code."
                    .to_string(),
                code,
            }
        }
        ClientTarget::ContinueDev => {
            let code = format!(
                "models:\n  - name: {} ({})\n    provider: openai\n    model: {alias}\n    apiBase: {base_v1}\n    apiKey: {api_key}\n    contextLength: {ctx}",
                model.name, profile.name
            );
            ClientSnippet {
                title: "Continue.dev (~/.continue/config.yaml)".to_string(),
                hint: "Add under `models:` in your Continue configuration.".to_string(),
                code,
            }
        }
        ClientTarget::Aider => {
            let code = format!(
                "OPENAI_API_BASE=\"{base_v1}\" OPENAI_API_KEY=\"{api_key}\" aider --model \"openai/{alias}\""
            );
            ClientSnippet {
                title: "Aider CLI".to_string(),
                hint: "Launch Aider pointing directly at this local model.".to_string(),
                code,
            }
        }
        ClientTarget::Curl => {
            let code = format!(
                "curl -sS {base_v1}/chat/completions \\\n  -H \"Content-Type: application/json\" \\\n  -H \"Authorization: Bearer {api_key}\" \\\n  -d '{{\"model\":\"{alias}\",\"messages\":[{{\"role\":\"user\",\"content\":\"Hello!\"}}],\"max_tokens\":64}}'"
            );
            ClientSnippet {
                title: "cURL Smoke Test".to_string(),
                hint: "Quick OpenAI-compatible request from any terminal.".to_string(),
                code,
            }
        }
    }
}

/// Generate client integration snippets aware of Direct Magnitude (`:10100`) vs Router (`:8000`) vs Direct `llama-server`.
pub fn generate_client_snippet_for_backend(
    target: ClientTarget,
    model: &ModelEntry,
    profile: &LaunchProfile,
    backend: crate::model::RuntimeBackend,
    use_router: bool,
    override_host: Option<&str>,
    override_port: Option<u16>,
    override_api_key: Option<&str>,
    magnitude_model_id: Option<&str>,
) -> ClientSnippet {
    if use_router || backend != crate::model::RuntimeBackend::Magnitude {
        return generate_client_snippet(
            target,
            model,
            profile,
            override_host,
            override_port,
            override_api_key,
        );
    }

    let model_id = magnitude_model_id
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            let s = profile.params.magnitude.model_id_override.trim();
            (!s.is_empty()).then(|| s.to_string())
        })
        .unwrap_or_else(|| model.name.clone());
    let host = override_host.unwrap_or("127.0.0.1");
    let port = override_port.unwrap_or(crate::magnitude::MAGNITUDE_PORT);
    let base_v1 = format!("http://{host}:{port}/inference/v1");
    let base_anthropic = format!("http://{host}:{port}/inference/anthropic");
    let ctx = profile.params.context_size;

    match target {
        ClientTarget::ClaudeCode => {
            let code = if cfg!(windows) {
                format!(
                    "$env:ANTHROPIC_BASE_URL=\"{base_anthropic}\"\n$env:ANTHROPIC_AUTH_TOKEN=\"magnitude\"\n$env:ANTHROPIC_MODEL=\"{model_id}\"\nclaude"
                )
            } else {
                format!(
                    "export ANTHROPIC_BASE_URL=\"{base_anthropic}\"\nexport ANTHROPIC_AUTH_TOKEN=\"magnitude\"\nexport ANTHROPIC_MODEL=\"{model_id}\"\nclaude"
                )
            };
            ClientSnippet {
                title: "Claude Code (Direct Magnitude Anthropic API)".to_string(),
                hint: "Connects directly to Magnitude's /inference/anthropic endpoint on :10100."
                    .to_string(),
                code,
            }
        }
        ClientTarget::CursorClineRoo => ClientSnippet {
            title: "Cursor / Cline / Roo Code (Direct Magnitude)".to_string(),
            hint: "Paste into OpenAI-Compatible provider settings for direct Magnitude :10100 access."
                .to_string(),
            code: format!(
                "{{\n  \"provider\": \"openai-compatible\",\n  \"baseURL\": \"{base_v1}\",\n  \"apiKey\": \"magnitude\",\n  \"model\": \"{model_id}\",\n  \"contextLength\": {ctx}\n}}"
            ),
        },
        ClientTarget::ContinueDev => ClientSnippet {
            title: "Continue.dev (Direct Magnitude)".to_string(),
            hint: "Add under `models:` in your Continue configuration.".to_string(),
            code: format!(
                "models:\n  - name: {} ({}, Magnitude)\n    provider: openai\n    model: {model_id}\n    apiBase: {base_v1}\n    apiKey: magnitude\n    contextLength: {ctx}",
                model.name, profile.name
            ),
        },
        ClientTarget::Aider => ClientSnippet {
            title: "Aider CLI (Direct Magnitude)".to_string(),
            hint: "Launch Aider pointing directly at Magnitude :10100.".to_string(),
            code: format!(
                "OPENAI_API_BASE=\"{base_v1}\" OPENAI_API_KEY=\"magnitude\" aider --model \"openai/{model_id}\""
            ),
        },
        ClientTarget::Curl => ClientSnippet {
            title: "cURL Smoke Test (Direct Magnitude)".to_string(),
            hint: "Quick OpenAI-compatible request to Magnitude :10100.".to_string(),
            code: format!(
                "curl -sS {base_v1}/chat/completions \\\n  -H \"Content-Type: application/json\" \\\n  -d '{{\"model\":\"{model_id}\",\"messages\":[{{\"role\":\"user\",\"content\":\"Hello!\"}}],\"max_tokens\":64}}'"
            ),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ServerParams;
    use std::path::PathBuf;

    #[test]
    fn generates_snippets_for_all_clients_with_api_key() {
        let model = ModelEntry::new("Qwen3-Coder-14B", PathBuf::from("qwen.gguf"), 8_000_000_000);
        let mut params = ServerParams::default();
        params.alias = "qwen3-coder".into();
        params.port = 8080;
        params.api_key = "secret-key-123".into();
        let profile = LaunchProfile::new("64K", params);

        for target in ClientTarget::ALL {
            let snip = generate_client_snippet(target, &model, &profile, None, None, None);
            assert!(snip.code.contains("qwen3-coder"));
            assert!(snip.code.contains("secret-key-123"));
            assert!(snip.code.contains("8080"));
        }

        let routed = generate_client_snippet(
            ClientTarget::ClaudeCode,
            &model,
            &profile,
            Some("192.168.1.50"),
            Some(8000),
            Some("router-key"),
        );
        assert!(routed.code.contains("http://192.168.1.50:8000"));
        assert!(routed.code.contains("router-key"));
    }
}
