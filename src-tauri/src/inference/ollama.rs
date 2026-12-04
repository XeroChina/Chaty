//! The local Ollama server as one more chat backend.
//!
//! Ollama runs its own llama.cpp under an HTTP API and keeps its models in its
//! own store, so a "load" here is a handshake — the server reads the weights in
//! on its first request — and [`GenParams`] maps onto the request's `options`
//! and no further. The point is the models already pulled into Ollama, not
//! speed: the same weights run at the same rate either way.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, Result};
use async_trait::async_trait;
use base64::Engine as _;
use serde_json::{json, Value};
use tauri::ipc::Channel;

use super::{ChatMessage, GenRequest, GenStats, InferenceBackend, ModelInfo, Role, StreamEvent};

/// Where the Ollama server answers: `OLLAMA_HOST` — the server's own variable —
/// or the default local one. Either may be a bare `host:port`.
pub fn host() -> String {
    let raw = std::env::var("OLLAMA_HOST").unwrap_or_default();
    let clean = raw.trim().trim_end_matches('/').to_string();
    if clean.is_empty() {
        "http://127.0.0.1:11434".to_string()
    } else if clean.contains("://") {
        clean
    } else {
        format!("http://{clean}")
    }
}

/// A chat model the server holds, as the picker shows it.
pub struct OllamaModel {
    pub name: String,
    pub size_mb: Option<u64>,
    pub params_b: Option<f64>,
    pub quant: Option<String>,
    pub vision: bool,
    pub thinking: bool,
    pub tools: bool,
}

/// The chat models on the server. An embedding model answers nothing when
/// spoken to and is never listed.
pub async fn list(host: &str) -> Result<Vec<OllamaModel>> {
    let client = reqwest::Client::builder().connect_timeout(Duration::from_millis(800)).build()?;
    let tags: Value = client
        .get(format!("{host}/api/tags"))
        .send()
        .await
        .map_err(net_err)?
        .error_for_status()
        .map_err(net_err)?
        .json()
        .await
        .map_err(net_err)?;
    let mut out = Vec::new();
    for m in tags["models"].as_array().into_iter().flatten() {
        let name = m["name"].as_str().unwrap_or_default().to_string();
        if name.is_empty() {
            continue;
        }
        let caps = capabilities(&client, host, &name).await.unwrap_or_default();
        if !caps.is_empty() && !caps.iter().any(|c| c == "completion" || c == "generate") {
            continue;
        }
        let details = &m["details"];
        out.push(OllamaModel {
            name,
            size_mb: m["size"].as_u64().map(|s| s / (1024 * 1024)),
            params_b: params_billions(details["parameter_size"].as_str()),
            quant: details["quantization_level"].as_str().map(|s| s.to_string()),
            vision: caps.iter().any(|c| c == "vision"),
            thinking: caps.iter().any(|c| c == "thinking"),
            tools: caps.iter().any(|c| c == "tools"),
        });
    }
    Ok(out)
}

/// What `/api/show` says the model can do. Newer servers only: an older one
/// answers without the key, read as "nothing known, assume chat".
async fn capabilities(client: &reqwest::Client, host: &str, name: &str) -> Result<Vec<String>> {
    let show: Value = client
        .post(format!("{host}/api/show"))
        .json(&json!({ "model": name }))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    Ok(show["capabilities"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|c| c.as_str().map(|s| s.to_string()))
        .collect())
}

/// "4.4B" / "2B" / "447M" → billions.
fn params_billions(raw: Option<&str>) -> Option<f64> {
    let s = raw?.trim();
    let (num, scale) = match s.chars().last()?.to_ascii_lowercase() {
        'b' => (&s[..s.len() - 1], 1.0),
        'm' => (&s[..s.len() - 1], 0.001),
        _ => (s, 1.0),
    };
    num.trim().parse::<f64>().ok().map(|v| v * scale)
}

fn net_err(e: reqwest::Error) -> anyhow::Error {
    anyhow::anyhow!(trf!("无法连接 Ollama 服务:{e}", "could not reach the Ollama server: {e}"))
}

/// The server's own error text ("model 'x' not found"), when it sends one.
fn server_error(status: u16, body: &str) -> String {
    let text = serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|v| v["error"].as_str().map(|s| s.to_string()))
        .unwrap_or_else(|| body.trim().to_string());
    if text.is_empty() {
        trf!("Ollama 返回错误 {status}", "the Ollama server answered {status}")
    } else {
        text
    }
}

/// A model served by the local Ollama server. The server owns its memory —
/// loading is a handshake, unloading is nothing — and every tuning knob beyond
/// the request `options` lives server-side.
pub struct OllamaBackend {
    host: String,
    model: String,
    client: reqwest::Client,
}

impl OllamaBackend {
    /// Verify `name` is on the server and describe it. Nothing is read into
    /// memory here; the server does that on the first request.
    pub async fn load(host: &str, name: &str) -> Result<(Self, ModelInfo)> {
        let found = list(host).await?.into_iter().find(|m| m.name == name);
        let Some(m) = found else {
            bail!(trf!("Ollama 上没有名为 {name} 的模型", "no model named {name} on the Ollama server"));
        };
        let info = ModelInfo {
            name: name.to_string(),
            path: format!("ollama:{name}"),
            backend: "ollama".into(),
            loaded: true,
            size_mb: m.size_mb,
            params_b: m.params_b,
            quant: m.quant,
            model_name: Some(name.to_string()),
            has_chat_template: true,
            supports_thinking: m.thinking,
            supports_tools: m.tools,
            multimodal: m.vision,
            vision_ready: m.vision,
            multi_image: true,
            kind: "chat".into(),
            ..Default::default()
        };
        let client = reqwest::Client::builder().connect_timeout(Duration::from_secs(3)).build()?;
        Ok((Self { host: host.to_string(), model: name.to_string(), client }, info))
    }

    /// The `/api/chat` request body. The chat template on the server renders
    /// the messages — `reasoning_content` is no field it reads, so a turn's
    /// thinking stays off the wire.
    fn body(&self, req: &GenRequest, stream: bool) -> Value {
        let p = &req.params;
        let mut options = json!({
            "temperature": p.temperature,
            "top_p": p.top_p,
            "num_predict": p.max_tokens,
            "repeat_penalty": p.repeat_penalty,
        });
        if p.top_k > 0 {
            options["top_k"] = json!(p.top_k);
        }
        if p.min_p > 0.0 {
            options["min_p"] = json!(p.min_p);
        }
        if !p.stop.is_empty() {
            options["stop"] = json!(p.stop);
        }
        if let Some(seed) = p.seed {
            options["seed"] = json!(seed);
        }
        let mut body = json!({ "model": self.model, "stream": stream, "options": options });
        // `think` is the server's own switch: false closes thinking down, an
        // effort string (GPT-OSS and kin) runs it lighter or harder.
        if let Some(effort) = p.effort.as_deref().filter(|e| !e.is_empty()) {
            body["think"] = json!(effort);
        } else if p.think == Some(false) {
            body["think"] = json!(false);
        }
        body["messages"] = Value::Array(req.messages.iter().map(wire_message).collect());
        body
    }
}

/// One message as the server's API reads it — with the pictures, for a vision
/// model, as the base64 it wants.
fn wire_message(m: &ChatMessage) -> Value {
    let mut out = json!({
        "role": match m.role {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        },
        "content": m.content,
    });
    let images: Vec<String> = m
        .images
        .iter()
        .filter_map(|p| std::fs::read(p).ok())
        .map(|bytes| base64::engine::general_purpose::STANDARD.encode(bytes))
        .collect();
    if !images.is_empty() {
        out["images"] = json!(images);
    }
    out
}

#[async_trait]
impl InferenceBackend for OllamaBackend {
    fn name(&self) -> &str {
        "ollama"
    }

    async fn generate(&self, req: GenRequest, sink: Channel<StreamEvent>, cancel: Arc<AtomicBool>) -> Result<()> {
        // Errors go back as the return value — the command layer puts them on
        // the stream, exactly once, same as the sidecar engines.
        let resp = self
            .client
            .post(format!("{}/api/chat", self.host))
            .json(&self.body(&req, true))
            .send()
            .await
            .map_err(net_err)?;
        if !resp.status().is_success() {
            let status = resp.status().as_u16();
            bail!(server_error(status, &resp.text().await.unwrap_or_default()));
        }
        let mut resp = resp;
        let _ = sink.send(StreamEvent::Started);

        let mut stats = GenStats {
            prompt_tokens: 0,
            completion_tokens: 0,
            tokens_per_second: 0.0,
            stop_reason: "eos".into(),
            reused: 0,
        };
        // A thinking model answers in a field of its own; the reply's text
        // keeps it in the ` 0.
        let mut in_think = false;
        let mut pending: Vec<u8> = Vec::new();
        loop {
            if cancel.load(Ordering::SeqCst) {
                // Dropping the response closes the connection, which is how
                // the server is told to stop generating.
                stats.stop_reason = "cancelled".into();
                break;
            }
            let chunk = match resp.chunk().await {
                Ok(Some(c)) => c,
                Ok(None) => break,
                Err(e) => return Err(net_err(e)),
            };
            pending.extend_from_slice(&chunk);
            while let Some(nl) = pending.iter().position(|b| *b == b'\n') {
                let line: Vec<u8> = pending.drain(..=nl).collect();
                let line = String::from_utf8_lossy(&line);
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                let Ok(ev) = serde_json::from_str::<Value>(line) else {
                    continue;
                };
                if let Some(thinking) = ev["message"]["thinking"].as_str().filter(|s| !s.is_empty()) {
                    if !in_think {
                        let _ = sink.send(StreamEvent::Token { text: "\n".into() });
                        in_think = true;
                    }
                    let _ = sink.send(StreamEvent::Token { text: thinking.to_string() });
                }
                if let Some(text) = ev["message"]["content"].as_str().filter(|s| !s.is_empty()) {
                    if in_think {
                        let _ = sink.send(StreamEvent::Token { text: "\n\n".into() });
                        in_think = false;
                    }
                    let _ = sink.send(StreamEvent::Token { text: text.to_string() });
                }
                if ev["done"].as_bool().unwrap_or(false) {
                    stats.prompt_tokens = ev["prompt_eval_count"].as_u64().unwrap_or(0) as u32;
                    stats.completion_tokens = ev["eval_count"].as_u64().unwrap_or(0) as u32;
                    let secs = ev["eval_duration"].as_u64().unwrap_or(0) as f64 / 1e9;
                    if secs > 0.0 {
                        stats.tokens_per_second = stats.completion_tokens as f64 as f32 / secs as f32;
                    }
                    stats.stop_reason = match ev["done_reason"].as_str() {
                        Some("length") => "length".into(),
                        Some("unload") => "cancelled".into(),
                        _ => "eos".into(),
                    };
                }
            }
        }
        if in_think {
            let _ = sink.send(StreamEvent::Token { text: "\n\n".into() });
        }
        let _ = sink.send(StreamEvent::Done { stats });
        Ok(())
    }

    async fn generate_collect(&self, req: GenRequest, cancel: Arc<AtomicBool>) -> Result<String> {
        if cancel.load(Ordering::SeqCst) {
            bail!(trf!("已取消", "cancelled"));
        }
        let resp = self
            .client
            .post(format!("{}/api/chat", self.host))
            .json(&self.body(&req, false))
            .send()
            .await
            .map_err(net_err)?;
        if !resp.status().is_success() {
            let status = resp.status().as_u16();
            bail!(server_error(status, &resp.text().await.unwrap_or_default()));
        }
        let ev: Value = resp.json().await.map_err(net_err)?;
        Ok(ev["message"]["content"].as_str().unwrap_or_default().to_string())
    }
}

// ---- the store on disk: reusing what Ollama already downloaded ------------

/// A chat model in Ollama's store, read from its manifest.
#[derive(Clone, Debug)]
pub struct StoredModel {
    /// As Ollama prints it: "maternion/minicpm5:2b".
    pub name: String,
    pub model_blob: PathBuf,
    /// The vision projector, when the model has one.
    pub projector_blob: Option<PathBuf>,
    pub size_bytes: u64,
    pub vision: bool,
}

/// Ollama's model directory: its own `OLLAMA_MODELS`, else `~/.ollama`.
pub fn store_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var("OLLAMA_MODELS")
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
    {
        let p = PathBuf::from(dir);
        if p.is_dir() {
            return Some(p);
        }
    }
    let home = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")).ok()?;
    let p = PathBuf::from(home).join(".ollama");
    p.is_dir().then_some(p)
}

/// The blob a manifest's digest names: `sha256:abc` → `blobs/sha256-abc`.
fn blob_path(root: &Path, digest: &str) -> PathBuf {
    root.join("models").join("blobs").join(digest.replacen(':', "-", 1))
}

/// Every chat model in the store. Both manifest layouts (`manifests/` and
/// `manifests-v2/`) are read and deduplicated by name.
pub fn scan_store() -> Vec<StoredModel> {
    let Some(root) = store_dir() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let models = root.join("models");
    for layout in ["manifests", "manifests-v2"] {
        collect_manifests(&models.join(layout), &root, &mut out, &mut seen);
    }
    out
}

fn collect_manifests(dir: &Path, root: &Path, out: &mut Vec<StoredModel>, seen: &mut HashSet<String>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_manifests(&path, root, out, seen);
        } else if let Some(m) = parse_manifest(&path, root) {
            if seen.insert(m.name.clone()) {
                out.push(m);
            }
        }
    }
}

/// One manifest: the weights blob, the projector blob if any. A model with no
/// chat-template layer is not automatically an embedding model — newer
/// Ollama builds embed the chat template in the GGUF's own metadata instead
/// of shipping a separate `image.template` layer. A model is a chat model
/// when either source provides a template; embedding models have neither.
/// Models whose name says "embedding" are skipped regardless — they answer
/// nothing when spoken to.
fn parse_manifest(path: &Path, root: &Path) -> Option<StoredModel> {
    let name = manifest_name(path)?;
    // "qwen3-embedding:4b" and friends are embedding models: the GGUF may
    // carry a `tokenizer.chat_template` key, but the model is not for chat.
    if name.to_lowercase().contains("embedding") {
        return None;
    }
    let v: Value = serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()?;
    let mut model_blob = None;
    let mut projector_blob = None;
    let mut has_template = false;
    let mut size = 0u64;
    for layer in v["layers"].as_array()? {
        let digest = layer["digest"].as_str().unwrap_or_default();
        if digest.is_empty() {
            continue;
        }
        let blob = blob_path(root, digest);
        match layer["mediaType"].as_str().unwrap_or_default() {
            "application/vnd.ollama.image.model" => {
                size = layer["size"].as_u64().unwrap_or(0);
                model_blob = Some(blob);
            }
            "application/vnd.ollama.image.projector" => projector_blob = Some(blob),
            "application/vnd.ollama.image.template" => has_template = true,
            _ => {}
        }
    }
    let model_blob = model_blob?;
    if !has_template && !gguf_has_chat_template(&model_blob) {
        return None;
    }
    Some(StoredModel {
        name,
        vision: projector_blob.is_some(),
        model_blob,
        projector_blob,
        size_bytes: size,
    })
}

/// Does this GGUF carry a chat template in its metadata? The header is
/// `GGUF` + version + tensor count + KV count, then each KV pair is a
/// length-prefixed key, a value type and the value; scan the keys for
/// `template`, `chat_template` or `tokenizer.chat_template`. Values are
/// skipped by type, so the scan needs only the metadata section at the
/// file's start, not the weights.
fn gguf_has_chat_template(path: &Path) -> bool {
    let Ok(mut f) = std::fs::File::open(path) else { return false };
    let mut r = std::io::BufReader::new(f);
    gguf_metadata_has_chat_template(&mut r)
}

fn gguf_metadata_has_chat_template<R: std::io::Read>(r: &mut R) -> bool {
    use std::io::Read;
    let mut magic = [0u8; 4];
    if r.read_exact(&mut magic).is_err() || &magic != b"GGUF" {
        return false;
    }
    let mut ver = [0u8; 4];
    if r.read_exact(&mut ver).is_err() {
        return false; // version is u32
    }
    let mut buf = [0u8; 8];
    // tensor count, KV count
    if r.read_exact(&mut buf).is_err() || r.read_exact(&mut buf).is_err() {
        return false;
    }
    let kv_count = u64::from_le_bytes(buf) as usize;
    for _ in 0..kv_count {
        if r.read_exact(&mut buf).is_err() {
            return false;
        }
        let klen = u64::from_le_bytes(buf) as usize;
        // The lengths come from the file, so a corrupt blob cannot ask for
        // a giant allocation here.
        if klen == 0 || klen > 1024 {
            return false;
        }
        let mut key = vec![0u8; klen];
        if r.read_exact(&mut key).is_err() {
            return false;
        }
        if key == b"template" || key == b"chat_template" || key == b"tokenizer.chat_template" {
            return true;
        }
        let mut vt_buf = [0u8; 4];
        if r.read_exact(&mut vt_buf).is_err() {
            return false;
        }
        let vt = u32::from_le_bytes(vt_buf);
        if skip_gguf_value(r, vt).is_err() {
            return false;
        }
    }
    false
}

/// Skip one GGUF metadata value of the given type (8 = string, 9 = array,
/// the rest fixed-width scalars). Arrays nest, so the skip is recursive.
fn skip_gguf_value<R: std::io::Read>(r: &mut R, vt: u32) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind, Read};
    match vt {
        0 | 1 | 7 => { let mut b = [0u8; 1]; r.read_exact(&mut b) }        // UINT8, INT8, BOOL
        2 | 3 => { let mut b = [0u8; 2]; r.read_exact(&mut b) }            // UINT16, INT16
        4 | 5 | 6 => { let mut b = [0u8; 4]; r.read_exact(&mut b) }        // UINT32, INT32, FLOAT32
        10 | 11 | 12 => { let mut b = [0u8; 8]; r.read_exact(&mut b) }     // UINT64, INT64, FLOAT64
        8 => {                                                            // STRING
            let mut buf = [0u8; 8];
            r.read_exact(&mut buf)?;
            let n = u64::from_le_bytes(buf) as usize;
            if n > 64 * 1024 * 1024 {
                return Err(Error::new(ErrorKind::InvalidData, "string too long"));
            }
            let mut b = vec![0u8; n];
            r.read_exact(&mut b)
        }
        9 => {                                                            // ARRAY
            let mut et = [0u8; 4];
            r.read_exact(&mut et)?;
            let et = u32::from_le_bytes(et);
            let mut buf = [0u8; 8];
            r.read_exact(&mut buf)?;
            let count = u64::from_le_bytes(buf) as usize;
            for _ in 0..count {
                skip_gguf_value(r, et)?;
            }
            Ok(())
        }
        _ => Err(Error::new(ErrorKind::InvalidData, "unknown GGUF value type")),
    }
}

/// `…/manifests/<registry>/<namespace>/<name>/<tag>` → `<namespace>/<name>:<tag>`,
/// the default `library` namespace dropped, as Ollama prints it.
fn manifest_name(path: &Path) -> Option<String> {
    let tag = path.file_name()?.to_str()?;
    let name = path.parent()?.file_name()?.to_str()?;
    let ns = path.parent()?.parent()?.file_name()?.to_str()?;
    let base = if ns.eq_ignore_ascii_case("library") {
        name.to_string()
    } else {
        format!("{ns}/{name}")
    };
    Some(format!("{base}:{tag}"))
}

/// A model tag as a folder name: Windows has no `:` or `/`.
pub fn folder_name(name: &str) -> String {
    name.chars()
        .map(|c| if matches!(c, ':' | '/' | '\\' | '<' | '>' | '"' | '|' | '?' | '*') { '-' } else { c })
        .collect()
}

/// How one model ended up after an import attempt.
#[derive(Debug)]
pub enum ImportOutcome {
    /// Hard-linked into the models folder — no extra disk space used.
    Hardlinked(PathBuf),
    /// An earlier import already put it there (path is where it lives).
    AlreadyImported(PathBuf),
    /// A hard link could not be created (source and destination are on
    /// different volumes, or the filesystem doesn't support it). The caller
    /// decides whether to copy or use the Ollama API instead.
    NeedsChoice(StoredModel),
}

/// Link one stored model into `dest` as `<folder>/<folder>.gguf` (plus
/// `mmproj.gguf` when there is a projector) — the layout the built-in
/// llama.cpp engine and the picker both read. Only hard links are tried:
/// they are instant and use no extra disk space when the source and
/// destination are on the same volume. When they are not, the caller gets
/// [`ImportOutcome::NeedsChoice`] and decides whether to copy or skip.
pub fn import_one(m: &StoredModel, dest: &Path) -> Result<ImportOutcome> {
    let folder = folder_name(&m.name);
    let dir = dest.join(&folder);
    let main = dir.join(format!("{folder}.gguf"));
    if main.exists() {
        return Ok(ImportOutcome::AlreadyImported(main));
    }
    std::fs::create_dir_all(&dir).map_err(|e| {
        anyhow::anyhow!(trf!(
            "无法创建模型文件夹 {}:{e}",
            "could not create the model folder {}: {e}",
            dir.display()
        ))
    })?;
    if std::fs::hard_link(&m.model_blob, &main).is_err() {
        // Hard link failed — likely cross-volume. The caller prompts the
        // user for a copy or Ollama-API decision.
        return Ok(ImportOutcome::NeedsChoice(m.clone()));
    }
    if let Some(projector) = &m.projector_blob {
        let target = dir.join("mmproj.gguf");
        if !target.exists() {
            if std::fs::hard_link(projector, &target).is_err() {
                // The projector is a small file; a copy is acceptable here
                // without asking, since the main weights are already linked.
                std::fs::copy(projector, &target).map_err(|e| {
                    anyhow::anyhow!(trf!(
                        "无法写入 {}:{e}",
                        "could not write {}: {e}",
                        target.display()
                    ))
                })?;
            }
        }
    }
    Ok(ImportOutcome::Hardlinked(main))
}

/// Copy one stored model into `dest` — the fallback when a hard link is not
/// possible and the user has chosen to copy. Mirrors [`import_one`] but
/// uses `std::fs::copy` instead of `std::fs::hard_link`.
pub fn import_one_copy(m: &StoredModel, dest: &Path) -> Result<Option<PathBuf>> {
    let folder = folder_name(&m.name);
    let dir = dest.join(&folder);
    let main = dir.join(format!("{folder}.gguf"));
    if main.exists() {
        return Ok(None);
    }
    std::fs::create_dir_all(&dir).map_err(|e| {
        anyhow::anyhow!(trf!(
            "无法创建模型文件夹 {}:{e}",
            "could not create the model folder {}: {e}",
            dir.display()
        ))
    })?;
    std::fs::copy(&m.model_blob, &main).map_err(|e| {
        anyhow::anyhow!(trf!(
            "无法写入 {}:{e}",
            "could not write {}: {e}",
            main.display()
        ))
    })?;
    if let Some(projector) = &m.projector_blob {
        let target = dir.join("mmproj.gguf");
        if !target.exists() {
            std::fs::copy(projector, &target).map_err(|e| {
                anyhow::anyhow!(trf!(
                    "无法写入 {}:{e}",
                    "could not write {}: {e}",
                    target.display()
                ))
            })?;
        }
    }
    Ok(Some(main))
}

#[cfg(test)]
mod tests {
    use super::{folder_name, host, manifest_name, params_billions, wire_message};
    use crate::inference::{ChatMessage, Role};
    use std::io::Cursor;

    #[test]
    fn parameter_sizes_read_as_billions() {
        assert_eq!(params_billions(Some("4.4B")), Some(4.4));
        assert_eq!(params_billions(Some("9B")), Some(9.0));
        assert_eq!(params_billions(Some("447M")), Some(0.447));
        assert_eq!(params_billions(Some("")), None);
        assert_eq!(params_billions(None), None);
    }

    #[test]
    fn the_default_host_is_the_local_server() {
        // The env var is process-global; only the default is checked here.
        if std::env::var("OLLAMA_HOST").unwrap_or_default().trim().is_empty() {
            assert_eq!(host(), "http://127.0.0.1:11434");
        }
    }

    #[test]
    fn a_message_carries_its_pictures_and_no_reasoning_field() {
        let m = ChatMessage {
            role: Role::User,
            content: "what is this".into(),
            reasoning_content: Some("kept off the wire".into()),
            images: vec!["/nonexistent/picture.png".into()],
        };
        let wire = wire_message(&m);
        assert_eq!(wire["role"], "user");
        assert_eq!(wire["content"], "what is this");
        assert!(wire.get("reasoning_content").is_none());
        assert!(wire.get("images").is_none()); // unreadable file: dropped, not sent
    }

    #[test]
    fn a_tag_becomes_a_folder_name() {
        assert_eq!(folder_name("maternion/minicpm5:2b"), "maternion-minicpm5-2b");
        assert_eq!(folder_name("bonsai-2:9b"), "bonsai-2-9b");
    }

    #[test]
    fn a_manifest_path_names_the_tag_ollama_prints() {
        use std::path::Path;
        let p = Path::new("C:/x/.ollama/models/manifests/registry.ollama.ai/library/bonsai-2/9b");
        assert_eq!(manifest_name(p).as_deref(), Some("bonsai-2:9b"));
        let p = Path::new("C:/x/manifests/registry.ollama.ai/maternion/minicpm5/2b");
        assert_eq!(manifest_name(p).as_deref(), Some("maternion/minicpm5:2b"));
    }

    #[test]
    fn a_gguf_with_an_embedded_template_is_a_chat_model() {
        // GGUF header: magic, version, tensor count, KV count — then one KV
        // pair whose key is `template` and whose value is a string. The scan
        // must find it and report the model as a chat model.
        let mut v = Vec::new();
        v.extend_from_slice(b"GGUF");
        v.extend_from_slice(&3u32.to_le_bytes());
        v.extend_from_slice(&0u64.to_le_bytes()); // tensor count
        v.extend_from_slice(&1u64.to_le_bytes()); // one KV pair
        v.extend_from_slice(&8u64.to_le_bytes()); // key length: "template"
        v.extend_from_slice(b"template");
        v.extend_from_slice(&8u32.to_le_bytes()); // value type: string
        v.extend_from_slice(&13u64.to_le_bytes()); // string length
        v.extend_from_slice(b"<|im_start|>role");
        assert!(super::gguf_metadata_has_chat_template(&mut Cursor::new(v)));
    }

    #[test]
    fn a_gguf_with_a_tokenizer_chat_template_is_a_chat_model() {
        // Newer Ollama GGUFs carry the template under `tokenizer.chat_template`
        // rather than a bare `template` or `chat_template` key.
        let key = b"tokenizer.chat_template";
        let mut v = Vec::new();
        v.extend_from_slice(b"GGUF");
        v.extend_from_slice(&3u32.to_le_bytes());
        v.extend_from_slice(&0u64.to_le_bytes());
        v.extend_from_slice(&1u64.to_le_bytes());
        v.extend_from_slice(&(key.len() as u64).to_le_bytes());
        v.extend_from_slice(key);
        v.extend_from_slice(&8u32.to_le_bytes());
        v.extend_from_slice(&13u64.to_le_bytes());
        v.extend_from_slice(b"<|im_start|>role");
        assert!(super::gguf_metadata_has_chat_template(&mut Cursor::new(v)));
    }

    #[test]
    fn a_gguf_with_kv_pairs_before_the_template_is_still_a_chat_model() {
        // Real GGUFs have dozens of KV pairs before `tokenizer.chat_template`
        // appears. The scan must skip each value correctly — reading the value
        // type as 4 bytes (u32), not 8 — or every subsequent key is misaligned
        // and the template is never found.
        let mut v = Vec::new();
        v.extend_from_slice(b"GGUF");
        v.extend_from_slice(&3u32.to_le_bytes());
        v.extend_from_slice(&0u64.to_le_bytes());
        v.extend_from_slice(&3u64.to_le_bytes()); // three KV pairs

        // KV 0: general.architecture = "qwen" (string)
        let k0 = b"general.architecture";
        v.extend_from_slice(&(k0.len() as u64).to_le_bytes());
        v.extend_from_slice(k0);
        v.extend_from_slice(&8u32.to_le_bytes()); // value type: string
        v.extend_from_slice(&4u64.to_le_bytes());
        v.extend_from_slice(b"qwen");

        // KV 1: general.type = "model" (string)
        let k1 = b"general.type";
        v.extend_from_slice(&(k1.len() as u64).to_le_bytes());
        v.extend_from_slice(k1);
        v.extend_from_slice(&8u32.to_le_bytes());
        v.extend_from_slice(&5u64.to_le_bytes());
        v.extend_from_slice(b"model");

        // KV 2: tokenizer.chat_template = "<|im_start|>role"
        let k2 = b"tokenizer.chat_template";
        v.extend_from_slice(&(k2.len() as u64).to_le_bytes());
        v.extend_from_slice(k2);
        v.extend_from_slice(&8u32.to_le_bytes());
        v.extend_from_slice(&13u64.to_le_bytes());
        v.extend_from_slice(b"<|im_start|>role");

        assert!(super::gguf_metadata_has_chat_template(&mut Cursor::new(v)));
    }

    #[test]
    fn a_gguf_without_any_template_key_is_not_a_chat_model() {
        // Same header shape, but the only key is general.architecture — an
        // embedding model's GGUF carries no template at all.
        let mut v = Vec::new();
        v.extend_from_slice(b"GGUF");
        v.extend_from_slice(&3u32.to_le_bytes());
        v.extend_from_slice(&0u64.to_le_bytes());
        v.extend_from_slice(&1u64.to_le_bytes());
        v.extend_from_slice(&23u64.to_le_bytes()); // "general.architecture"
        v.extend_from_slice(b"general.architecture");
        v.extend_from_slice(&8u32.to_le_bytes()); // string
        v.extend_from_slice(&4u64.to_le_bytes());
        v.extend_from_slice(b"qwen");
        assert!(!super::gguf_metadata_has_chat_template(&mut Cursor::new(v)));
    }

    #[test]
    fn a_gguf_that_is_not_gguf_at_all_is_not_a_chat_model() {
        let v: Vec<u8> = b"this is not a gguf file at all".to_vec();
        assert!(!super::gguf_metadata_has_chat_template(&mut Cursor::new(v)));
    }
}
