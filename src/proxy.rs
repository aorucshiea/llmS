use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::TcpStream;

pub struct Upstream {
    pub status: u16,
    pub content_type: String,
    pub body: Box<dyn Read + Send>,
}

pub fn post_json(port: u16, path: &str, body: &[u8]) -> io::Result<Upstream> {
    let mut s = TcpStream::connect(("127.0.0.1", port))?;
    let head = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    s.write_all(head.as_bytes())?;
    s.write_all(body)?;
    s.flush()?;
    read_response(s)
}

/// 模型请求的一次工具调用（OpenAI tools 格式）
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct ToolCall {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub name: String,
    /// 模型给的原始 JSON 字符串（流式拼接后才是完整参数）
    #[serde(default)]
    pub arguments: String,
}

/// 流式对话事件
pub enum Ev {
    Delta(String),
    Reasoning(String),
    Done {
        tokens: usize,
        seconds: f64,
        /// 从发请求到第一个内容到达的耗时（prefill + 排队），用于把"生成速度"和"等待"分开
        first_token_secs: f64,
        prompt_tokens: usize,
        /// 本轮模型请求的工具（为空 = 普通回答）
        tool_calls: Vec<ToolCall>,
    },
    Err(String),
}

/// SSE 流式对话：边读边通过 tx 推送增量。
pub fn chat_stream(
    port: u16,
    body: Vec<u8>,
    tx: std::sync::mpsc::Sender<Ev>,
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
) {
    use std::sync::atomic::Ordering;
    let start = std::time::Instant::now();

    let up = match post_json(port, "/v1/chat/completions", &body) {
        Ok(u) => u,
        Err(e) => {
            let _ = tx.send(Ev::Err(format!("连接后端失败: {e}")));
            return;
        }
    };

    if up.status != 200 {
        let mut s = String::new();
        let mut r = up.body;
        let _ = r.read_to_string(&mut s);
        let _ = tx.send(Ev::Err(s.chars().take(400).collect()));
        return;
    }

    let mut reader = io::BufReader::new(up.body);
    let mut line = String::new();
    let mut tokens = 0usize;
    let mut prompt_tokens = 0usize;
    let mut text_bytes = 0usize;   // 正文+思考的 UTF-8 字节，用于 usage 缺失时估算
    let mut got_usage = false;
    let mut first_token: Option<std::time::Instant> = None;
    // 流式 tool_calls 按 index 累积（id/name 可能只在首帧出现，arguments 分多帧拼接）
    let mut calls: std::collections::BTreeMap<usize, ToolCall> = std::collections::BTreeMap::new();

    loop {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(_) => break,
        }
        let l = line.trim();
        let Some(payload) = l.strip_prefix("data:") else {
            continue;
        };
        let payload = payload.trim();
        if payload == "[DONE]" {
            break;
        }
        let Ok(v) = serde_json::from_str::<serde_json::Value>(payload) else {
            continue;
        };
        if let Some(err) = v.get("error") {
            let _ = tx.send(Ev::Err(err.to_string()));
            break;
        }
        if let Some(ch) = v.get("choices").and_then(|c| c.get(0)) {
            if let Some(c) = ch["delta"]["content"].as_str() {
                if !c.is_empty() {
                    if first_token.is_none() { first_token = Some(std::time::Instant::now()); }
                    text_bytes += c.len();
                    let _ = tx.send(Ev::Delta(c.to_string()));
                }
            }
            if let Some(r) = ch["delta"]["reasoning_content"].as_str() {
                if !r.is_empty() {
                    if first_token.is_none() { first_token = Some(std::time::Instant::now()); }
                    text_bytes += r.len();
                    let _ = tx.send(Ev::Reasoning(r.to_string()));
                }
            }
            if let Some(arr) = ch["delta"]["tool_calls"].as_array() {
                apply_tool_delta(&mut calls, arr);
                if first_token.is_none() {
                    first_token = Some(std::time::Instant::now());
                }
            }
        }
        // stream_options.include_usage 打开的流会在末尾发一帧 usage（choices 为空）。
        // 这是唯一可信的 token 数；没有它时只能用字节数估算，绝不能拿 chunk 数冒充。
        if let Some(ct) = v.get("usage").and_then(|u| u["completion_tokens"].as_u64()) {
            tokens = ct as usize;
            got_usage = true;
        }
        if let Some(pt) = v.get("usage").and_then(|u| u["prompt_tokens"].as_u64()) {
            prompt_tokens = pt as usize;
        }
    }
    if !got_usage {
        // 中文/代码混合，经验值约 2.2~3 字节一个 token；这里取 2.5 偏保守
        tokens = (text_bytes as f64 / 2.5).round() as usize;
    }

    let total = start.elapsed().as_secs_f64();
    let first = first_token
        .map(|t| t.duration_since(start).as_secs_f64())
        .unwrap_or(total);
    let _ = tx.send(Ev::Done {
        tokens,
        seconds: total,
        first_token_secs: first,
        prompt_tokens,
        tool_calls: calls.into_values().collect(),
    });
}

/// 把一帧 delta.tool_calls 合并进累积表：id/name 通常只出现一次，arguments 分帧拼接。
fn apply_tool_delta(
    calls: &mut std::collections::BTreeMap<usize, ToolCall>,
    arr: &[serde_json::Value],
) {
    for (pos, t) in arr.iter().enumerate() {
        let idx = t["index"].as_u64().unwrap_or(pos as u64) as usize;
        let e = calls.entry(idx).or_default();
        if let Some(id) = t["id"].as_str() {
            if !id.is_empty() {
                e.id = id.to_string();
            }
        }
        if let Some(n) = t["function"]["name"].as_str() {
            if !n.is_empty() {
                e.name = n.to_string();
            }
        }
        if let Some(a) = t["function"]["arguments"].as_str() {
            e.arguments.push_str(a);
        }
    }
}

fn read_response(s: TcpStream) -> io::Result<Upstream> {    let mut br = BufReader::new(s);

    let mut status_line = String::new();
    br.read_line(&mut status_line)?;
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|v| v.parse::<u16>().ok())
        .unwrap_or(502);

    let mut content_type = "application/json".to_string();
    let mut chunked = false;
    let mut content_length: Option<usize> = None;

    loop {
        let mut line = String::new();
        let n = br.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim_end();
        if trimmed.is_empty() {
            break;
        }
        let lower = trimmed.to_lowercase();
        if let Some(rest) = lower.strip_prefix("content-type:") {
            let start = trimmed.len() - rest.len();
            content_type = trimmed[start..].trim().to_string();
        }
        if lower.starts_with("transfer-encoding:") && lower.contains("chunked") {
            chunked = true;
        }
        if let Some(rest) = lower.strip_prefix("content-length:") {
            content_length = rest.trim().parse::<usize>().ok();
        }
    }

    let body: Box<dyn Read + Send> = if chunked {
        Box::new(ChunkedReader {
            inner: br,
            remaining: 0,
            done: false,
        })
    } else if let Some(n) = content_length {
        Box::new(br.take(n as u64))
    } else {
        Box::new(br)
    };

    Ok(Upstream {
        status,
        content_type,
        body,
    })
}

/// 把上游的 chunked 编码还原成裸字节流。
struct ChunkedReader<R: BufRead> {
    inner: R,
    remaining: usize,
    done: bool,
}

impl<R: BufRead> Read for ChunkedReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.done || buf.is_empty() {
            return Ok(0);
        }
        if self.remaining == 0 {
            let mut line = String::new();
            let n = self.inner.read_line(&mut line)?;
            if n == 0 {
                self.done = true;
                return Ok(0);
            }
            let size_str = line.trim().split(';').next().unwrap_or("0").trim();
            let size = usize::from_str_radix(size_str, 16).unwrap_or(0);
            if size == 0 {
                loop {
                    let mut trailer = String::new();
                    let m = self.inner.read_line(&mut trailer)?;
                    if m == 0 || trailer.trim().is_empty() {
                        break;
                    }
                }
                self.done = true;
                return Ok(0);
            }
            self.remaining = size;
        }

        let want = buf.len().min(self.remaining);
        let n = self.inner.read(&mut buf[..want])?;
        if n == 0 {
            self.done = true;
            return Ok(0);
        }
        self.remaining -= n;
        if self.remaining == 0 {
            let mut crlf = [0u8; 2];
            let _ = self.inner.read_exact(&mut crlf);
        }
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_delta_accumulates_fragments() {
        let mut m = std::collections::BTreeMap::new();
        let f1: Vec<serde_json::Value> = serde_json::from_str(
            r#"[{"index":0,"id":"call_a","function":{"name":"read_file","arguments":"{\"pa"}}]"#,
        )
        .unwrap();
        let f2: Vec<serde_json::Value> = serde_json::from_str(
            r#"[{"index":0,"function":{"arguments":"th\":\"a.txt\"}"}}]"#,
        )
        .unwrap();
        apply_tool_delta(&mut m, &f1);
        apply_tool_delta(&mut m, &f2);
        let c = m.get(&0).unwrap();
        assert_eq!(c.id, "call_a");
        assert_eq!(c.name, "read_file");
        let args: serde_json::Value = serde_json::from_str(&c.arguments).unwrap();
        assert_eq!(args["path"], "a.txt");
    }

    #[test]
    fn tool_delta_handles_parallel_calls() {
        let mut m = std::collections::BTreeMap::new();
        let f: Vec<serde_json::Value> = serde_json::from_str(
            r#"[{"index":0,"id":"a","function":{"name":"list_dir","arguments":"{}"}},
                {"index":1,"id":"b","function":{"name":"read_file","arguments":"{\"path\":\"x\"}"}}]"#,
        )
        .unwrap();
        apply_tool_delta(&mut m, &f);
        assert_eq!(m.len(), 2);
        assert_eq!(m[&1].name, "read_file");
        assert_eq!(m[&1].id, "b");
    }
}
