//! llmS 共用的 HTTP 路由与转发层。
//!
//! 原 main.rs 中的纯 HTTP 部分（CORS、响应构造、SSE 透传、/v1/* 转发
//! 与后端拉起）剪切至此；网页首页 "/" 路由仍留在 main.rs 的薄包装
//! handle 里（serve 与 GUI 共用）。

use crate::config::Config;
use crate::proxy;
use crate::runner::Launcher;
use crate::scan;
use serde_json::json;
use std::io::Read;
use std::path::Path;
use std::sync::{Arc, Mutex};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

pub fn ctype(v: &str) -> Header {
    Header::from_bytes(&b"Content-Type"[..], v.as_bytes()).unwrap()
}

pub fn header(name: &str, value: &str) -> Header {
    Header::from_bytes(name.as_bytes(), value.as_bytes()).unwrap()
}

/// 允许本机浏览器里的第三方页面直接调用这个 OpenAI 兼容端点。
pub fn add_cors<R: Read + Send>(r: &mut Response<R>) {
    r.add_header(header("Access-Control-Allow-Origin", "*"));
    r.add_header(header("Access-Control-Allow-Methods", "GET, POST, OPTIONS"));
    r.add_header(header("Access-Control-Allow-Headers", "Content-Type, Authorization"));
}

pub fn json_resp(status: u16, body: String) -> Response<std::io::Cursor<Vec<u8>>> {
    let mut r = Response::from_string(body)
        .with_status_code(StatusCode(status))
        .with_header(ctype("application/json"));
    add_cors(&mut r);
    r
}

pub fn err_resp(status: u16, msg: String) -> Response<std::io::Cursor<Vec<u8>>> {
    json_resp(status, json!({"error": {"message": msg}}).to_string())
}

/// 把上游 SSE 逐块转给客户端。
///
/// tiny_http 的普通响应用 8KB BufWriter 拷贝 reader，短回复会攒到结束才发，
/// 流式就变成了"等半天再一次性出现"。这里自己写响应头，用 chunked 编码
/// 并在每个上游数据块之后 flush，保证 token 实时到达。
pub fn relay_sse(req: Request, mut up: proxy::Upstream) {
    let mut w = req.into_writer();
    let mut head = String::new();
    head.push_str("HTTP/1.1 200 OK\r\n");
    head.push_str(&format!("Content-Type: {}\r\n", up.content_type));
    head.push_str("Cache-Control: no-cache\r\n");
    head.push_str("X-Accel-Buffering: no\r\n");
    head.push_str("Access-Control-Allow-Origin: *\r\n");
    head.push_str("Transfer-Encoding: chunked\r\n");
    head.push_str("Connection: close\r\n\r\n");
    if w.write_all(head.as_bytes()).is_err() {
        return;
    }
    let mut buf = [0u8; 4096];
    loop {
        let n = match up.body.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(_) => break, // 后端断开或客户端已取消
        };
        if w.write_all(format!("{n:x}\r\n").as_bytes()).is_err()
            || w.write_all(&buf[..n]).is_err()
            || w.write_all(b"\r\n").is_err()
            || w.flush().is_err()
        {
            break;
        }
    }
    let _ = w.write_all(b"0\r\n\r\n");
    let _ = w.flush();
}

pub fn handle(mut req: Request, launcher: Arc<Mutex<Launcher>>) {
    let path = req.url().split('?').next().unwrap_or("/").to_string();
    if req.method() == &Method::Options {
        let mut r = Response::empty(StatusCode(204));
        add_cors(&mut r);
        let _ = req.respond(r);
        return;
    }
    let is_get = req.method() == &Method::Get;
    let is_post = req.method() == &Method::Post;
    match (is_get, is_post, path.as_str()) {
        (true, _, "/health") => {
            let mut r = Response::from_string("ok");
            add_cors(&mut r);
            let _ = req.respond(r);
        }
        (true, _, "/lines") => {
            let cfg = Config::load();
            let models = scan::scan(&cfg.model_dirs);
            let lines: Vec<_> = cfg
                .lines
                .iter()
                .map(|l| {
                    let bound = models
                        .iter()
                        .filter(|m| cfg.line_for(&m.id) == l.name)
                        .count();
                    json!({
                        "name": l.name,
                        "exe": l.exe,
                        "exists": Path::new(&l.exe).is_file(),
                        "note": l.note,
                        "bound": bound,
                        "default": l.name == cfg.default_line
                    })
                })
                .collect();
            let active = launcher.lock().unwrap().active();
            let body = json!({ "lines": lines, "active": active, "default": cfg.default_line });
            let _ = req.respond(json_resp(200, body.to_string()));
        }
        (true, _, "/v1/models") => {
            let cfg = Config::load();
            let models = scan::scan(&cfg.model_dirs);
            let data: Vec<_> = models
                .iter()
                .map(|m| {
                    json!({
                        "id": m.id,
                        "object": "model",
                        "owned_by": cfg.line_for(&m.id),
                        "size": m.size,
                        "path": m.path
                    })
                })
                .collect();
            let body = json!({ "object": "list", "data": data });
            let _ = req.respond(json_resp(200, body.to_string()));
        }
        (_, true, p) if p == "/v1/chat/completions" || p == "/v1/completions" => {
            let mut body = Vec::new();
            if req.as_reader().read_to_end(&mut body).is_err() {
                let _ = req.respond(err_resp(400, "读取请求体失败".into()));
                return;
            }

            let cfg = Config::load();
            let model_field = serde_json::from_slice::<serde_json::Value>(&body)
                .ok()
                .and_then(|v| v.get("model").and_then(|m| m.as_str()).map(String::from))
                .unwrap_or_default();

            let models = scan::scan(&cfg.model_dirs);
            let Some(model_path) = scan::resolve_path(&model_field, &models) else {
                let msg = json!({"error":{"message": format!("找不到模型: {model_field}")},
                                 "debug": {"body_len": body.len(),
                                           "method": format!("{:?}", req.method()),
                                           "head": String::from_utf8_lossy(&body[..body.len().min(160)]).to_string()}});
                let _ = req.respond(json_resp(404, msg.to_string()));
                return;
            };

            // 用解析出来的真实模型 id 决定线路，避免客户端传绝对路径时绑定失效。
            let model_id = models
                .iter()
                .find(|m| Path::new(&m.path) == model_path)
                .map(|m| m.id.clone())
                .unwrap_or_else(|| model_field.clone());
            let line_name = cfg.line_for(&model_id);
            let Some(line) = cfg.line(&line_name).cloned() else {
                let _ = req.respond(err_resp(500, format!("线路不存在: {line_name}")));
                return;
            };
            let ov = cfg.overrides_for(&model_id).cloned();

            let port = {
                let mut l = launcher.lock().unwrap();
                match l.ensure(&line, &model_path.to_string_lossy(), cfg.context, ov.as_ref()) {
                    Ok(p) => p,
                    Err(e) => {
                        let _ = req.respond(err_resp(500, e));
                        return;
                    }
                }
            };

            match proxy::post_json(port, &path, &body) {
                Ok(up) => {
                    if up.status == 200
                        && up.content_type.to_lowercase().contains("event-stream")
                    {
                        relay_sse(req, up);
                    } else {
                        let mut resp = Response::new(
                            StatusCode(up.status),
                            vec![ctype(&up.content_type)],
                            up.body,
                            None,
                            None,
                        );
                        add_cors(&mut resp);
                        let _ = req.respond(resp);
                    }
                }
                Err(e) => {
                    let _ = req.respond(err_resp(502, format!("转发失败: {e}")));
                }
            }
        }
        _ => {
            let _ = req.respond(err_resp(404, "not found".into()));
        }
    }
}

/// 请求处理函数：serve/GUI 传包装过的 handle（带网页首页），
/// 纯转发场景可直接传 server::handle。
pub type Handler = fn(Request, Arc<Mutex<Launcher>>);

pub fn serve_loop(server: Server, launcher: Arc<Mutex<Launcher>>, handler: Handler) {
    for req in server.incoming_requests() {
        let l = launcher.clone();
        std::thread::spawn(move || handler(req, l));
    }
}

pub fn bind_server(port: u16) -> Result<Server, String> {
    let addr = format!("127.0.0.1:{port}");
    Server::http(&addr).map_err(|e| format!("监听 {addr} 失败: {e}（端口可能被其他程序占用）"))
}
