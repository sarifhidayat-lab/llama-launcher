use crate::cli::resolve_profile;
use crate::hardware::LlamaCapabilities;
use crate::model::{AppConfig, LaunchMode, RouterConfig, RuntimeBackend};
use crate::server::{self, InstanceManager};
use bytes::Bytes;
use futures_util::StreamExt;
use http_body_util::{BodyExt, Full, StreamBody};
use hyper::body::{Frame, Incoming};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, Mutex, RwLock};
use tokio_util::sync::CancellationToken;

const MAX_BODY_BYTES: usize = 64 * 1024 * 1024; // 64 MiB safety cap
const ROUTER_PORT_START: u16 = 18200;
const ROUTER_PORT_END: u16 = 18299;
const BACKEND_BOOT_TIMEOUT_SECS: u64 = 120;

type BoxBody = http_body_util::combinators::BoxBody<Bytes, std::io::Error>;

#[derive(Debug, Clone)]
pub enum RouterEvent {
    Started {
        addr: String,
    },
    Stopped,
    Swapping {
        alias: String,
    },
    ActiveModel {
        alias: String,
        port: u16,
        backend: RuntimeBackend,
    },
    IdleUnloaded {
        alias: String,
    },
    Error(String),
}

struct LoadedBackend {
    alias: String,
    port: u16,
    backend: RuntimeBackend,
    upstream_model_id: Option<String>,
    slot_save_enabled: bool,
    last_used: Instant,
}

/// Translate OpenAI / Anthropic request paths when forwarding to Magnitude (`:10100`).
pub fn rewrite_upstream_path(backend: RuntimeBackend, path: &str) -> String {
    if backend != RuntimeBackend::Magnitude {
        return path.to_string();
    }
    if path.starts_with("/v1/messages") {
        format!("/inference/anthropic{path}")
    } else if path.starts_with("/v1/") || path == "/v1" {
        format!("/inference{path}")
    } else {
        path.to_string()
    }
}

/// Rewrite the JSON `"model"` field to Magnitude's exact discovered model ID.
pub fn rewrite_model_in_json_body(body: Bytes, upstream_model_id: &str) -> Bytes {
    let Ok(mut val) = serde_json::from_slice::<Value>(&body) else {
        return body;
    };
    if let Some(obj) = val.as_object_mut() {
        obj.insert(
            "model".to_string(),
            Value::String(upstream_model_id.to_string()),
        );
        if let Ok(encoded) = serde_json::to_vec(&val) {
            return Bytes::from(encoded);
        }
    }
    body
}

async fn save_router_slot(http: &reqwest::Client, port: u16) {
    let url = format!("http://127.0.0.1:{port}/slots/0?action=save");
    let _ = tokio::time::timeout(
        Duration::from_secs(10),
        http.post(&url)
            .json(&json!({ "filename": "router_slot.bin" }))
            .send(),
    )
    .await;
}

async fn restore_router_slot(http: &reqwest::Client, port: u16) {
    let url = format!("http://127.0.0.1:{port}/slots/0?action=restore");
    let _ = tokio::time::timeout(
        Duration::from_secs(10),
        http.post(&url)
            .json(&json!({ "filename": "router_slot.bin" }))
            .send(),
    )
    .await;
}

struct RouterState {
    config: Arc<RwLock<AppConfig>>,
    router_cfg: RouterConfig,
    caps: Arc<RwLock<LlamaCapabilities>>,
    /// Single-flight mutex protecting backend launches, swaps, and LRU eviction.
    swap_lock: Mutex<()>,
    backends: Mutex<HashMap<String, LoadedBackend>>,
    mgr: Mutex<InstanceManager>,
    http: reqwest::Client,
    evt_tx: mpsc::UnboundedSender<RouterEvent>,
    repaint: Arc<dyn Fn() + Send + Sync>,
}

impl RouterState {
    fn emit(&self, ev: RouterEvent) {
        let _ = self.evt_tx.send(ev);
        (self.repaint)();
    }

    async fn find_free_internal_port(&self, backends: &HashMap<String, LoadedBackend>) -> Option<u16> {
        for p in ROUTER_PORT_START..=ROUTER_PORT_END {
            if backends.values().any(|b| b.port == p) {
                continue;
            }
            if TcpListener::bind(("127.0.0.1", p)).await.is_ok() {
                return Some(p);
            }
        }
        None
    }

    /// Ensure the requested model alias is loaded and healthy, returning (alias, port, backend, upstream_model_id).
    async fn ensure_model_loaded(
        &self,
        requested_model: &str,
    ) -> Result<(String, u16, RuntimeBackend, Option<String>), (StatusCode, String)> {
        // Fast path: already loaded and healthy (drop lock before awaiting HTTP health probe)
        {
            let key = requested_model.trim().to_ascii_lowercase();
            let candidate = self
                .backends
                .lock()
                .await
                .get(&key)
                .map(|b| (b.port, b.alias.clone(), b.backend, b.upstream_model_id.clone()));
            if let Some((port, alias, backend, up_id)) = candidate {
                let healthy = if backend == RuntimeBackend::Magnitude {
                    crate::magnitude::probe_magnitude_http(&self.http).await
                } else {
                    server::probe_health(&self.http, "127.0.0.1", port).await
                };
                let mut map = self.backends.lock().await;
                if healthy {
                    if let Some(b) = map.get_mut(&key) {
                        b.last_used = Instant::now();
                    }
                    return Ok((alias, port, backend, up_id));
                }
                map.remove(&key);
            }
        }

        // Single-flight swap lock prevents thundering-herd duplicate launches
        let _guard = self.swap_lock.lock().await;

        // Re-check after acquiring lock in case another concurrent request just finished booting it
        {
            let key = requested_model.trim().to_ascii_lowercase();
            let candidate = self
                .backends
                .lock()
                .await
                .get(&key)
                .map(|b| (b.port, b.alias.clone(), b.backend, b.upstream_model_id.clone()));
            if let Some((port, alias, backend, up_id)) = candidate {
                let healthy = if backend == RuntimeBackend::Magnitude {
                    crate::magnitude::probe_magnitude_http(&self.http).await
                } else {
                    server::probe_health(&self.http, "127.0.0.1", port).await
                };
                let mut map = self.backends.lock().await;
                if healthy {
                    if let Some(b) = map.get_mut(&key) {
                        b.last_used = Instant::now();
                    }
                    return Ok((alias, port, backend, up_id));
                }
                map.remove(&key);
            }
        }

        let cfg = self.config.read().await.clone();
        let (model, profile) = resolve_profile(&cfg, requested_model)
            .map(|(m, p)| (m.clone(), p.clone()))
            .map_err(|e| (StatusCode::NOT_FOUND, format!("Model '{requested_model}' not found: {e}")))?;

        let canonical_alias = if profile.params.alias.trim().is_empty() {
            model.name.clone()
        } else {
            profile.params.alias.trim().to_string()
        };
        let canonical_key = canonical_alias.to_ascii_lowercase();
        let req_key = requested_model.trim().to_ascii_lowercase();

        // Check if canonical alias is already loaded under a different query spelling
        {
            let candidate = self
                .backends
                .lock()
                .await
                .get(&canonical_key)
                .map(|b| (b.port, b.backend, b.upstream_model_id.clone()));
            if let Some((port, backend, up_id)) = candidate {
                let healthy = if backend == RuntimeBackend::Magnitude {
                    crate::magnitude::probe_magnitude_http(&self.http).await
                } else {
                    server::probe_health(&self.http, "127.0.0.1", port).await
                };
                let mut map = self.backends.lock().await;
                if healthy {
                    if let Some(b) = map.get_mut(&canonical_key) {
                        b.last_used = Instant::now();
                    }
                    return Ok((canonical_alias, port, backend, up_id));
                }
                map.remove(&canonical_key);
            }
        }

        // Resolve runtime backend (Auto | LlamaServer | Magnitude) using GGUF metadata + host spec
        let gguf_path_clone = model.gguf_path.clone();
        let gguf_meta = tokio::task::spawn_blocking(move || {
            crate::gguf::parse_gguf_metadata(&gguf_path_clone).ok()
        })
        .await
        .ok()
        .flatten();
        let gpus = crate::hardware::query_gpus().await;
        let ram = crate::hardware::query_system_ram_async().await;
        let host_spec = crate::hf::HostSpec {
            vram_mib: crate::hardware::aggregate_gpu_vram(&gpus)
                .map(|g| g.total_mib)
                .unwrap_or(0),
            ram_mib: ram.map(|r| r.total_mib).unwrap_or(0),
        };
        let mag_exe_opt = crate::magnitude::detect_magnitude_binary(cfg.magnitude_path.as_deref());
        let mag_caps = crate::magnitude::probe_magnitude(mag_exe_opt.as_deref()).await;
        let resolved = crate::magnitude::resolve_runtime_backend(
            profile.params.runtime,
            profile.params.server_mode,
            gguf_meta.as_ref(),
            &model.name,
            model.size_bytes,
            host_spec,
            &mag_caps,
        );
        let target_backend = resolved.backend;

        // VRAM Mutual Exclusion: evict all running backends of the OTHER runtime
        // (always stopping launcher-owned `magnitude serve` when switching to `llama-server`).
        loop {
            let victim = {
                let map = self.backends.lock().await;
                map.iter()
                    .find(|(_, b)| b.backend != target_backend)
                    .map(|(k, b)| (k.clone(), b.port, b.alias.clone(), b.slot_save_enabled))
            };
            let Some((vkey, vport, valias, vsave)) = victim else {
                break;
            };
            if vsave {
                save_router_slot(&self.http, vport).await;
            }
            {
                let mut mgr = self.mgr.lock().await;
                let _ = mgr.stop_async(vport).await;
            }
            self.backends.lock().await.remove(&vkey);
            self.emit(RouterEvent::IdleUnloaded { alias: valias });
            tokio::time::sleep(Duration::from_millis(500)).await;
        }

        // Evict least-recently-used backend(s) if at max_loaded_models capacity (or 1 for Magnitude)
        let max_loaded = if target_backend == RuntimeBackend::Magnitude {
            1
        } else {
            self.router_cfg.max_loaded_models.max(1)
        };
        loop {
            let victim = {
                let map = self.backends.lock().await;
                if map.len() < max_loaded {
                    None
                } else {
                    map.iter()
                        .min_by_key(|(_, b)| b.last_used)
                        .map(|(k, b)| (k.clone(), b.port, b.alias.clone(), b.slot_save_enabled))
                }
            };
            let Some((vkey, vport, valias, vsave)) = victim else {
                break;
            };
            if vsave {
                save_router_slot(&self.http, vport).await;
            }
            {
                let mut mgr = self.mgr.lock().await;
                let _ = mgr.stop_async(vport).await;
            }
            self.backends.lock().await.remove(&vkey);
            self.emit(RouterEvent::IdleUnloaded { alias: valias });
            tokio::time::sleep(Duration::from_millis(400)).await;
        }

        if target_backend == RuntimeBackend::Magnitude {
            let mag_exe = mag_exe_opt.ok_or_else(|| {
                (
                    StatusCode::SERVICE_UNAVAILABLE,
                    "Magnitude CLI binary not found".to_string(),
                )
            })?;
            self.emit(RouterEvent::Swapping {
                alias: canonical_alias.clone(),
            });
            let mag_id = {
                let mut mgr = self.mgr.lock().await;
                mgr.launch_magnitude(&mag_exe, &model, &profile, LaunchMode::Managed)
                    .await
                    .map_err(|e| (StatusCode::BAD_GATEWAY, format!("Failed to start Magnitude: {e}")))?
            };
            let port = crate::magnitude::MAGNITUDE_PORT;
            let entry = LoadedBackend {
                alias: canonical_alias.clone(),
                port,
                backend: RuntimeBackend::Magnitude,
                upstream_model_id: Some(mag_id.clone()),
                slot_save_enabled: false,
                last_used: Instant::now(),
            };
            {
                let mut map = self.backends.lock().await;
                map.insert(canonical_key, entry);
                let _ = req_key;
            }
            self.emit(RouterEvent::ActiveModel {
                alias: canonical_alias.clone(),
                port,
                backend: RuntimeBackend::Magnitude,
            });
            return Ok((canonical_alias, port, RuntimeBackend::Magnitude, Some(mag_id)));
        }

        let port = {
            let map = self.backends.lock().await;
            self.find_free_internal_port(&map)
                .await
                .ok_or_else(|| {
                    (
                        StatusCode::SERVICE_UNAVAILABLE,
                        "No free internal router port available".to_string(),
                    )
                })?
        };

        self.emit(RouterEvent::Swapping {
            alias: canonical_alias.clone(),
        });

        let mut launch_profile = profile.clone();
        launch_profile.params.host = "127.0.0.1".to_string();
        launch_profile.params.port = port;
        // Router itself enforces API key auth; keep backend loopback open for internal proxy forwarding
        launch_profile.params.api_key.clear();
        let slot_save_enabled = launch_profile.params.slot_save_enabled;

        let caps = self.caps.read().await.clone();
        {
            let mut mgr = self.mgr.lock().await;
            mgr.launch(
                &cfg.llama_server_path,
                &model,
                &launch_profile,
                LaunchMode::Managed,
                None,
                None,
                Some(&caps),
            )
            .await
            .map_err(|e| (StatusCode::BAD_GATEWAY, format!("Failed to start model: {e}")))?;
        }

        // Wait for /health == ok
        let deadline = Instant::now() + Duration::from_secs(BACKEND_BOOT_TIMEOUT_SECS);
        let mut ready = false;
        while Instant::now() < deadline {
            if server::probe_health(&self.http, "127.0.0.1", port).await {
                ready = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(350)).await;
        }

        if !ready {
            let mut mgr = self.mgr.lock().await;
            let _ = mgr.stop(port);
            return Err((
                StatusCode::GATEWAY_TIMEOUT,
                format!("Timed out waiting for '{canonical_alias}' to become healthy"),
            ));
        }

        if slot_save_enabled {
            restore_router_slot(&self.http, port).await;
        }

        let entry = LoadedBackend {
            alias: canonical_alias.clone(),
            port,
            backend: RuntimeBackend::LlamaServer,
            upstream_model_id: None,
            slot_save_enabled,
            last_used: Instant::now(),
        };
        {
            let mut map = self.backends.lock().await;
            map.insert(canonical_key, entry);
            let _ = req_key;
        }
        self.emit(RouterEvent::ActiveModel {
            alias: canonical_alias.clone(),
            port,
            backend: RuntimeBackend::LlamaServer,
        });
        Ok((canonical_alias, port, RuntimeBackend::LlamaServer, None))
    }
}

pub fn check_router_auth(headers: &hyper::HeaderMap, expected_key: &str) -> bool {
    let key = expected_key.trim();
    if key.is_empty() {
        return true;
    }
    if let Some(auth) = headers.get(hyper::header::AUTHORIZATION).and_then(|v| v.to_str().ok()) {
        if let Some(bearer) = auth.strip_prefix("Bearer ").or_else(|| auth.strip_prefix("bearer ")) {
            if bearer.trim() == key {
                return true;
            }
        }
    }
    if let Some(xkey) = headers.get("x-api-key").and_then(|v| v.to_str().ok()) {
        if xkey.trim() == key {
            return true;
        }
    }
    false
}

pub fn synthesize_models_json(cfg: &AppConfig) -> Value {
    let mut data = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for m in &cfg.models {
        for p in &m.profiles {
            let alias = if p.params.alias.trim().is_empty() {
                m.name.clone()
            } else {
                p.params.alias.trim().to_string()
            };
            if seen.insert(alias.clone()) {
                data.push(json!({
                    "id": alias,
                    "object": "model",
                    "owned_by": "llama-launcher",
                    "meta": {
                        "model_name": m.name,
                        "profile_name": p.name,
                        "context_size": p.params.context_size,
                    }
                }));
            }
        }
    }
    json!({
        "object": "list",
        "data": data
    })
}

pub fn extract_model_from_json_body(body: &[u8]) -> Option<String> {
    let val: Value = serde_json::from_slice(body).ok()?;
    val.get("model")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn json_response(status: StatusCode, val: Value) -> Response<BoxBody> {
    let body = Bytes::from(serde_json::to_vec(&val).unwrap_or_default());
    Response::builder()
        .status(status)
        .header(hyper::header::CONTENT_TYPE, "application/json")
        .body(
            Full::new(body)
                .map_err(|never| match never {})
                .boxed(),
        )
        .unwrap()
}

async fn forward_streaming(
    http: &reqwest::Client,
    method: Method,
    upstream_url: &str,
    req_headers: &hyper::HeaderMap,
    body_bytes: Bytes,
) -> Result<Response<BoxBody>, (StatusCode, String)> {
    let req_method = reqwest::Method::from_bytes(method.as_str().as_bytes())
        .unwrap_or(reqwest::Method::POST);
    let mut builder = http.request(req_method, upstream_url);
    if let Some(ct) = req_headers.get(hyper::header::CONTENT_TYPE) {
        if let Ok(s) = ct.to_str() {
            builder = builder.header("content-type", s);
        }
    }
    if !body_bytes.is_empty() {
        builder = builder.body(body_bytes);
    }

    let upstream_resp = builder
        .send()
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, format!("Upstream request failed: {e}")))?;

    let status = StatusCode::from_u16(upstream_resp.status().as_u16())
        .unwrap_or(StatusCode::BAD_GATEWAY);
    let mut resp_builder = Response::builder().status(status);
    if let Some(ct) = upstream_resp.headers().get(reqwest::header::CONTENT_TYPE) {
        resp_builder = resp_builder.header(hyper::header::CONTENT_TYPE, ct.as_bytes());
    }
    if let Some(cc) = upstream_resp.headers().get(reqwest::header::CACHE_CONTROL) {
        resp_builder = resp_builder.header(hyper::header::CACHE_CONTROL, cc.as_bytes());
    }

    let stream = upstream_resp.bytes_stream().map(|item| {
        item.map(Frame::data)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))
    });
    let body = BodyExt::boxed(StreamBody::new(stream));
    resp_builder
        .body(body)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("Response build error: {e}")))
}

async fn handle_request(
    req: Request<Incoming>,
    state: Arc<RouterState>,
) -> Result<Response<BoxBody>, Infallible> {
    let method = req.method().clone();
    let path = req.uri().path().to_string();
    let query = req.uri().query().map(|q| format!("?{q}")).unwrap_or_default();

    // Unauthenticated health probe
    if method == Method::GET && path == "/health" {
        let loaded: Vec<String> = state
            .backends
            .lock()
            .await
            .values()
            .map(|b| b.alias.clone())
            .collect();
        return Ok(json_response(
            StatusCode::OK,
            json!({
                "status": "ok",
                "router": true,
                "loaded_models": loaded,
            }),
        ));
    }

    if !check_router_auth(req.headers(), &state.router_cfg.api_key) {
        return Ok(json_response(
            StatusCode::UNAUTHORIZED,
            json!({ "error": { "message": "Invalid or missing API key", "type": "auth_error" } }),
        ));
    }

    if method == Method::GET && (path == "/v1/models" || path == "/models") {
        let cfg = state.config.read().await;
        return Ok(json_response(StatusCode::OK, synthesize_models_json(&cfg)));
    }

    let headers = req.headers().clone();
    // Enforce max body cap before buffering
    if let Some(cl) = headers
        .get(hyper::header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<usize>().ok())
    {
        if cl > MAX_BODY_BYTES {
            return Ok(json_response(
                StatusCode::PAYLOAD_TOO_LARGE,
                json!({ "error": { "message": "Request body exceeds 64 MiB router limit" } }),
            ));
        }
    }

    let collected = match req.into_body().collect().await {
        Ok(c) => c.to_bytes(),
        Err(e) => {
            return Ok(json_response(
                StatusCode::BAD_REQUEST,
                json!({ "error": { "message": format!("Failed reading request body: {e}") } }),
            ));
        }
    };
    if collected.len() > MAX_BODY_BYTES {
        return Ok(json_response(
            StatusCode::PAYLOAD_TOO_LARGE,
            json!({ "error": { "message": "Request body exceeds 64 MiB router limit" } }),
        ));
    }

    let requested_model = extract_model_from_json_body(&collected).or_else(|| {
        // Fallback to first loaded backend or first configured model if caller omitted "model"
        None
    });

    let (target_port, target_backend, upstream_model_id) = if let Some(model_name) = requested_model
    {
        match state.ensure_model_loaded(&model_name).await {
            Ok((_alias, port, backend, up_id)) => (port, backend, up_id),
            Err((code, msg)) => {
                return Ok(json_response(
                    code,
                    json!({ "error": { "message": msg } }),
                ));
            }
        }
    } else {
        // Use currently loaded backend if any
        let existing = state
            .backends
            .lock()
            .await
            .values()
            .next()
            .map(|b| (b.port, b.backend, b.upstream_model_id.clone()));
        match existing {
            Some(triple) => triple,
            None => {
                return Ok(json_response(
                    StatusCode::BAD_REQUEST,
                    json!({ "error": { "message": "Missing 'model' field and no model is currently loaded" } }),
                ));
            }
        }
    };

    let upstream_path = rewrite_upstream_path(target_backend, &path);
    let forward_body = if target_backend == RuntimeBackend::Magnitude {
        if let Some(ref up_id) = upstream_model_id {
            rewrite_model_in_json_body(collected, up_id)
        } else {
            collected
        }
    } else {
        collected
    };

    let upstream_url = format!("http://127.0.0.1:{target_port}{upstream_path}{query}");
    match forward_streaming(&state.http, method, &upstream_url, &headers, forward_body).await {
        Ok(resp) => Ok(resp),
        Err((code, msg)) => Ok(json_response(code, json!({ "error": { "message": msg } }))),
    }
}

/// Start the embedded Auto-Model Router HTTP/1.1 reverse proxy on `router_cfg.host:router_cfg.port`.
pub async fn run_router_server(
    config: Arc<RwLock<AppConfig>>,
    router_cfg: RouterConfig,
    caps: Arc<RwLock<LlamaCapabilities>>,
    cancel: CancellationToken,
    evt_tx: mpsc::UnboundedSender<RouterEvent>,
    repaint: Arc<dyn Fn() + Send + Sync>,
) {
    let bind_addr = format!("{}:{}", router_cfg.host.trim(), router_cfg.port);
    let listener = match TcpListener::bind(&bind_addr).await {
        Ok(l) => l,
        Err(e) => {
            let _ = evt_tx.send(RouterEvent::Error(format!(
                "Router failed to bind {bind_addr}: {e}"
            )));
            repaint();
            return;
        }
    };
    let actual_addr = listener
        .local_addr()
        .map(|a: SocketAddr| a.to_string())
        .unwrap_or(bind_addr);

    let (srv_tx, _srv_rx) = mpsc::channel(64);
    let (exit_tx, _exit_rx) = mpsc::unbounded_channel();
    let mgr = InstanceManager::new(srv_tx, exit_tx, || {});
    let http = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .build()
        .unwrap_or_default();

    let state = Arc::new(RouterState {
        config,
        router_cfg: router_cfg.clone(),
        caps,
        swap_lock: Mutex::new(()),
        backends: Mutex::new(HashMap::new()),
        mgr: Mutex::new(mgr),
        http,
        evt_tx: evt_tx.clone(),
        repaint: repaint.clone(),
    });

    state.emit(RouterEvent::Started {
        addr: actual_addr.clone(),
    });

    // Idle auto-unload background loop
    let idle_secs = router_cfg.idle_unload_secs;
    let idle_state = state.clone();
    let idle_cancel = cancel.clone();
    let idle_task = tokio::spawn(async move {
        if idle_secs == 0 {
            return;
        }
        let mut interval = tokio::time::interval(Duration::from_secs(15));
        loop {
            tokio::select! {
                _ = idle_cancel.cancelled() => break,
                _ = interval.tick() => {
                    let expired: Vec<(String, u16, String, bool)> = {
                        let map = idle_state.backends.lock().await;
                        map.iter()
                            .filter(|(_, b)| b.last_used.elapsed() >= Duration::from_secs(idle_secs))
                            .map(|(k, b)| (k.clone(), b.port, b.alias.clone(), b.slot_save_enabled))
                            .collect()
                    };
                    for (key, port, alias, save_slot) in expired {
                        let _guard = idle_state.swap_lock.lock().await;
                        let still_expired = idle_state
                            .backends
                            .lock()
                            .await
                            .get(&key)
                            .is_some_and(|b| b.last_used.elapsed() >= Duration::from_secs(idle_secs));
                        if still_expired {
                            if save_slot {
                                save_router_slot(&idle_state.http, port).await;
                            }
                            idle_state.mgr.lock().await.stop_async(port).await.ok();
                            idle_state.backends.lock().await.remove(&key);
                            idle_state.emit(RouterEvent::IdleUnloaded { alias });
                        }
                    }
                }
            }
        }
    });

    loop {
        tokio::select! {
            _ = cancel.cancelled() => break,
            accept_res = listener.accept() => {
                let Ok((stream, _peer)) = accept_res else { continue; };
                let io = TokioIo::new(stream);
                let st = state.clone();
                tokio::spawn(async move {
                    let svc = service_fn(move |req| handle_request(req, st.clone()));
                    let _ = http1::Builder::new().serve_connection(io, svc).await;
                });
            }
        }
    }

    idle_task.abort();
    state.mgr.lock().await.stop_all();
    state.emit(RouterEvent::Stopped);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{LaunchProfile, ModelEntry, ServerParams};
    use std::path::PathBuf;

    #[test]
    fn auth_check_accepts_bearer_and_x_api_key() {
        let mut h = hyper::HeaderMap::new();
        assert!(check_router_auth(&h, ""));
        assert!(!check_router_auth(&h, "secret"));

        h.insert(hyper::header::AUTHORIZATION, "Bearer secret".parse().unwrap());
        assert!(check_router_auth(&h, "secret"));
        assert!(!check_router_auth(&h, "other"));

        let mut h2 = hyper::HeaderMap::new();
        h2.insert("x-api-key", "secret".parse().unwrap());
        assert!(check_router_auth(&h2, "secret"));
    }

    #[test]
    fn synthesizes_openai_models_list_and_extracts_model_field() {
        let mut m = ModelEntry::new("Qwen3-Coder", PathBuf::from("q.gguf"), 100);
        let mut p = ServerParams::default();
        p.alias = "qwen3-coder".into();
        m.profiles = vec![LaunchProfile::new("64K", p)];

        let mut cfg = crate::store::seed_default_config();
        cfg.models = vec![m];
        let list = synthesize_models_json(&cfg);
        assert_eq!(list["object"], "list");
        assert_eq!(list["data"][0]["id"], "qwen3-coder");

        let body = br#"{"model": "qwen3-coder", "messages": []}"#;
        assert_eq!(
            extract_model_from_json_body(body).as_deref(),
            Some("qwen3-coder")
        );
    }

    #[tokio::test]
    async fn streaming_proxy_forwards_sse_from_mock_upstream() {
        // Spin up a tiny mock upstream server returning SSE chunks
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let io = TokioIo::new(stream);
            let svc = service_fn(|_req: Request<Incoming>| async {
                let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n";
                Ok::<_, Infallible>(
                    Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "text/event-stream")
                        .body(Full::new(Bytes::from(sse)))
                        .unwrap(),
                )
            });
            let _ = http1::Builder::new().serve_connection(io, svc).await;
        });

        let client = reqwest::Client::new();
        let mut headers = hyper::HeaderMap::new();
        headers.insert(hyper::header::CONTENT_TYPE, "application/json".parse().unwrap());
        let resp = forward_streaming(
            &client,
            Method::POST,
            &format!("http://{addr}/v1/chat/completions"),
            &headers,
            Bytes::from_static(br#"{"model":"test","stream":true}"#),
        )
        .await
        .expect("forward_streaming should succeed");
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let text = String::from_utf8_lossy(&bytes);
        assert!(text.contains("data: [DONE]"));
    }

    #[test]
    fn rewrites_paths_and_model_body_for_magnitude() {
        assert_eq!(
            rewrite_upstream_path(RuntimeBackend::LlamaServer, "/v1/chat/completions"),
            "/v1/chat/completions"
        );
        assert_eq!(
            rewrite_upstream_path(RuntimeBackend::Magnitude, "/v1/chat/completions"),
            "/inference/v1/chat/completions"
        );
        assert_eq!(
            rewrite_upstream_path(RuntimeBackend::Magnitude, "/v1/messages"),
            "/inference/anthropic/v1/messages"
        );
        assert_eq!(
            rewrite_upstream_path(RuntimeBackend::Magnitude, "/v1/models"),
            "/inference/v1/models"
        );

        let raw = Bytes::from_static(br#"{"model":"my-alias","stream":true,"messages":[]}"#);
        let rewritten = rewrite_model_in_json_body(raw, "qwen3-coder-30b-q4_k_m");
        let parsed: Value = serde_json::from_slice(&rewritten).unwrap();
        assert_eq!(parsed["model"], "qwen3-coder-30b-q4_k_m");
        assert_eq!(parsed["stream"], true);
    }
}
