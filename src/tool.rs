//! 工具运行时（DSH 工具能力的 llmS 版）：
//! - 工具来源：已启用的插件（JSON-RPC `tools/list` / `tools/call`）+ `%USERPROFILE%\.llama\mcp.json` 里的 MCP stdio 服务；
//! - 进程懒启动、常驻复用，退出时统一结束；
//! - 「始终允许」记录在 `%USERPROFILE%\.llama\permissions.json`。

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

use crate::plugin::PluginEntry;

/// 暴露给模型的一个工具
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ToolDef {
    /// 模型看到的函数名（可能为避免重名加来源前缀）
    pub name: String,
    /// 插件 / MCP 端真正的工具名
    pub wire_name: String,
    #[serde(default)]
    pub description: String,
    /// JSON Schema（OpenAI tools 的 parameters）
    #[serde(default)]
    pub schema: Value,
    /// "plugin:<id>" 或 "mcp:<server>"
    pub source: String,
}

/// 一个常驻的工具子进程（换行分隔 JSON-RPC）
struct Proc {
    child: std::process::Child,
    stdin: std::process::ChildStdin,
    rx: Receiver<String>,
    next_id: u64,
}

impl Drop for Proc {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Proc {
    fn spawn(
        program: &str,
        args: &[String],
        dir: Option<&Path>,
        env: &HashMap<String, String>,
    ) -> Result<Proc, String> {
        let mut cmd = std::process::Command::new(program);
        cmd.args(args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null());
        if let Some(d) = dir {
            cmd.current_dir(d);
        }
        for (k, v) in env {
            cmd.env(k, v);
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("启动 {program} 失败：{e}"))?;
        let out = child.stdout.take().ok_or("拿不到子进程 stdout")?;
        let stdin = child.stdin.take().ok_or("拿不到子进程 stdin")?;
        let (tx, rx) = mpsc::channel::<String>();
        std::thread::spawn(move || {
            for line in BufReader::new(out).lines() {
                match line {
                    Ok(l) => {
                        if tx.send(l).is_err() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
        });
        Ok(Proc {
            child,
            stdin,
            rx,
            next_id: 1,
        })
    }

    fn notify(&mut self, method: &str) -> Result<(), String> {
        let line = json!({"jsonrpc": "2.0", "method": method}).to_string();
        writeln!(self.stdin, "{line}")
            .and_then(|_| self.stdin.flush())
            .map_err(|e| format!("写入 {method} 失败：{e}"))
    }

    fn request(&mut self, method: &str, params: Value, timeout: Duration) -> Result<Value, String> {
        let id = self.next_id;
        self.next_id += 1;
        let line = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        })
        .to_string();
        writeln!(self.stdin, "{line}")
            .and_then(|_| self.stdin.flush())
            .map_err(|e| format!("写入 {method} 失败：{e}"))?;
        let deadline = Instant::now() + timeout;
        loop {
            let now = Instant::now();
            if now >= deadline {
                return Err(format!("{method} 超时（{} 秒）", timeout.as_secs()));
            }
            match self.rx.recv_timeout(deadline - now) {
                Ok(line) => {
                    let Ok(v) = serde_json::from_str::<Value>(&line) else {
                        continue;
                    };
                    let same = v.get("id").and_then(|x| x.as_u64()) == Some(id);
                    if !same {
                        // 通知 / 其它响应，忽略
                        continue;
                    }
                    if let Some(e) = v.get("error") {
                        return Err(format!("{method} 返回错误：{e}"));
                    }
                    return Ok(v.get("result").cloned().unwrap_or(Value::Null));
                }
                Err(RecvTimeoutError::Timeout) => {
                    return Err(format!("{method} 超时（{} 秒）", timeout.as_secs()));
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(format!("{method} 失败：工具进程已退出"));
                }
            }
        }
    }
}

/// 工具进程集合：按来源（插件/MCP 服务）常驻
#[derive(Default)]
pub struct Host {
    procs: HashMap<String, Proc>,
    defs: Vec<ToolDef>,
}

fn init_timeout() -> Duration {
    Duration::from_secs(25)
}

fn call_timeout() -> Duration {
    Duration::from_secs(120)
}

/// 从 tools/list 结果提取工具定义；`source` 用来给重名工具加前缀。
fn collect_tools(v: &Value, source: &str, out: &mut Vec<ToolDef>) {
    let Some(arr) = v.get("tools").and_then(|t| t.as_array()) else {
        return;
    };
    let short = source.split_once(':').map(|(_, s)| s).unwrap_or(source);
    for t in arr {
        let Some(wire) = t.get("name").and_then(|n| n.as_str()) else {
            continue;
        };
        if wire.is_empty() {
            continue;
        }
        let schema = t
            .get("inputSchema")
            .or_else(|| t.get("input_schema"))
            .or_else(|| t.get("parameters"))
            .cloned()
            .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
        let mut name = wire.to_string();
        if out.iter().any(|d| d.name == name) {
            name = format!("{short}__{wire}");
            // 极端情况下再加序号，保证唯一
            let mut n = 2;
            while out.iter().any(|d| d.name == name) {
                name = format!("{short}__{wire}_{n}");
                n += 1;
            }
        }
        out.push(ToolDef {
            name,
            wire_name: wire.to_string(),
            description: t
                .get("description")
                .and_then(|d| d.as_str())
                .unwrap_or("")
                .to_string(),
            schema,
            source: source.to_string(),
        });
    }
}

#[derive(Clone, Debug, Deserialize, Default)]
struct McpServer {
    name: String,
    command: String,
    #[serde(default)]
    args: Vec<String>,
    #[serde(default)]
    env: HashMap<String, String>,
}

#[derive(Deserialize, Default)]
struct McpFile {
    #[serde(default)]
    servers: Vec<McpServer>,
}

pub fn mcp_path() -> std::path::PathBuf {
    crate::config::home().join("mcp.json")
}

impl Host {
    /// 启动所有已启用插件与 MCP 服务，拉取工具清单。
    /// 阻塞（每个进程最多 25 秒），调用方应放后台线程。
    pub fn load(plugins: &[PluginEntry]) -> Host {
        Host::load_inner(plugins, Some(&mcp_path()))
    }

    /// `mcp` 为 None 时不读 MCP 配置（测试用）。
    fn load_inner(plugins: &[PluginEntry], mcp: Option<&std::path::Path>) -> Host {
        let mut h = Host::default();
        let home = crate::config::home().display().to_string();

        for p in plugins.iter().filter(|p| p.enabled) {
            let dir = std::path::Path::new(&p.dir);
            let m = match crate::plugin::read_manifest(dir) {
                Ok(m) => m,
                Err(_) => continue,
            };
            let source = format!("plugin:{}", p.id);
            let mut proc = match Proc::spawn(&m.entry[0], &m.entry[1..], Some(dir), &HashMap::new())
            {
                Ok(x) => x,
                Err(_) => continue,
            };
            let init = json!({
                "protocol": 1,
                "home": home,
                "plugin": p.id,
                "config": p.config,
            });
            if proc.request("initialize", init, init_timeout()).is_err() {
                continue;
            }
            if let Ok(v) = proc.request("tools/list", json!({}), init_timeout()) {
                collect_tools(&v, &source, &mut h.defs);
                h.procs.insert(source, proc);
            }
        }

        if let Some(mcp_path) = mcp {
            let mcp_text = std::fs::read_to_string(mcp_path).unwrap_or_default();
            let mcp: McpFile = serde_json::from_str(&mcp_text).unwrap_or_default();
            for s in mcp.servers {
                if s.name.trim().is_empty() || s.command.trim().is_empty() {
                    continue;
                }
                let source = format!("mcp:{}", s.name);
                let mut proc = match Proc::spawn(&s.command, &s.args, None, &s.env) {
                    Ok(x) => x,
                    Err(_) => continue,
                };
                let init = json!({
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "llmS", "version": env!("CARGO_PKG_VERSION")},
                });
                if proc.request("initialize", init, init_timeout()).is_err() {
                    continue;
                }
                let _ = proc.notify("notifications/initialized");
                if let Ok(v) = proc.request("tools/list", json!({}), init_timeout()) {
                    collect_tools(&v, &source, &mut h.defs);
                    h.procs.insert(source, proc);
                }
            }
        }
        h
    }

    pub fn tools(&self) -> &[ToolDef] {
        &self.defs
    }

    pub fn call(&mut self, name: &str, arguments: &str) -> Result<String, String> {
        let def = self
            .defs
            .iter()
            .find(|d| d.name == name)
            .ok_or_else(|| format!("未知工具：{name}"))?
            .clone();
        let args: Value = if arguments.trim().is_empty() {
            json!({})
        } else {
            serde_json::from_str(arguments).map_err(|e| format!("参数不是合法 JSON：{e}"))?
        };
        let proc = self
            .procs
            .get_mut(&def.source)
            .ok_or_else(|| format!("工具进程不可用：{}", def.source))?;
        let v = proc.request(
            "tools/call",
            json!({"name": def.wire_name, "arguments": args}),
            call_timeout(),
        )?;
        Ok(result_text(&v))
    }
}

/// 把插件/MCP 的返回统一压成一段文本给模型。
fn result_text(v: &Value) -> String {
    if let Some(arr) = v.get("content").and_then(|c| c.as_array()) {
        let parts: Vec<String> = arr
            .iter()
            .filter_map(|p| {
                p.get("text")
                    .and_then(|t| t.as_str())
                    .map(|s| s.to_string())
            })
            .collect();
        if !parts.is_empty() {
            return parts.join("\n");
        }
    }
    if let Some(s) = v.get("output").and_then(|x| x.as_str()) {
        return s.to_string();
    }
    if let Some(s) = v.get("text").and_then(|x| x.as_str()) {
        return s.to_string();
    }
    if let Some(s) = v.as_str() {
        return s.to_string();
    }
    v.to_string()
}

/// 「始终允许」的工具名列表
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Permissions {
    #[serde(default)]
    pub always: Vec<String>,
}

pub fn permissions_path() -> std::path::PathBuf {
    crate::config::home().join("permissions.json")
}

impl Permissions {
    pub fn load() -> Permissions {
        std::fs::read_to_string(permissions_path())
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    pub fn save(&self) -> Result<(), String> {
        let p = permissions_path();
        if let Some(d) = p.parent() {
            std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
        }
        let s = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        std::fs::write(&p, s).map_err(|e| e.to_string())
    }

    pub fn is_allowed(&self, name: &str) -> bool {
        self.always.iter().any(|x| x == name)
    }

    pub fn allow(&mut self, name: &str) {
        if !self.is_allowed(name) {
            self.always.push(name.to_string());
        }
    }
}

/// 后台拉取工具清单，结果回 UI（Arc<Mutex> 便于工具执行线程共享）。
pub fn start_load(
    plugins: Vec<PluginEntry>,
) -> Receiver<std::sync::Arc<std::sync::Mutex<Host>>> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let h = Host::load(&plugins);
        let _ = tx.send(std::sync::Arc::new(std::sync::Mutex::new(h)));
    });
    rx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collects_tools_and_dedupes_names() {
        let v = json!({
            "tools": [
                {"name": "read_file", "description": "读文件",
                 "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}}},
                {"name": "read_file", "description": "另一个重名工具"}
            ]
        });
        let mut out = Vec::new();
        collect_tools(&v, "plugin:alpha", &mut out);
        collect_tools(&v, "plugin:beta", &mut out);
        assert_eq!(out.len(), 4);
        assert_eq!(out[0].name, "read_file");
        assert_eq!(out[1].name, "alpha__read_file");
        assert_eq!(out[2].name, "beta__read_file");
        assert_eq!(out[3].name, "beta__read_file_2");
        assert_eq!(out[0].schema["properties"]["path"]["type"], "string");
    }

    #[test]
    fn result_text_flattens_content() {
        let v = json!({"content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]});
        assert_eq!(result_text(&v), "a\nb");
        assert_eq!(result_text(&json!({"output": "x"})), "x");
        assert_eq!(result_text(&json!("raw")), "raw");
        assert_eq!(result_text(&json!({"k": 1})), "{\"k\":1}");
    }

    #[test]
    fn mcp_file_parses() {
        let f: McpFile = serde_json::from_str(
            r#"{"servers":[{"name":"fs","command":"npx","args":["-y","server-fs"],"env":{"A":"1"}}]}"#,
        )
        .unwrap();
        assert_eq!(f.servers.len(), 1);
        assert_eq!(f.servers[0].command, "npx");
        assert_eq!(f.servers[0].env["A"], "1");
        // 缺省字段容错
        let f2: McpFile = serde_json::from_str(r#"{}"#).unwrap();
        assert!(f2.servers.is_empty());
    }

    #[test]
    fn permissions_serialization() {
        let mut p = Permissions::default();
        assert!(!p.is_allowed("read_file"));
        p.allow("read_file");
        p.allow("read_file");
        assert_eq!(p.always.len(), 1);
        let back: Permissions = serde_json::from_str(&serde_json::to_string(&p).unwrap()).unwrap();
        assert!(back.is_allowed("read_file"));
    }

    fn tmpdir(tag: &str) -> std::path::PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let p = std::env::temp_dir().join(format!(
            "llms-tool-{}-{}-{}",
            tag,
            std::process::id(),
            nanos
        ));
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    /// 真起一个插件进程：tools/list + tools/call 完整往返。
    #[cfg(windows)]
    #[test]
    fn loads_plugin_tools_and_calls_them() {
        let d = tmpdir("host");
        let ps = r#"while ($true) {
  $line = [Console]::In.ReadLine()
  if ($null -eq $line) { break }
  $m = $line | ConvertFrom-Json
  if ($m.method -eq 'initialize') { Write-Output '{"jsonrpc":"2.0","id":1,"result":{"name":"fake","version":"1"}}' }
  elseif ($m.method -eq 'tools/list') { Write-Output '{"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"echo","inputSchema":{"type":"object","properties":{"text":{"type":"string"}}}}]}}' }
  elseif ($m.method -eq 'tools/call') {
    $r = @{ jsonrpc='2.0'; id=$m.id; result=@{ content=@(@{ type='text'; text=[string]$m.params.arguments.text }) } } | ConvertTo-Json -Depth 6 -Compress
    Write-Output $r
  }
  else { break }
}
"#;
        std::fs::write(d.join("main.ps1"), ps).unwrap();
        let manifest = json!({
            "id": "fake-tools",
            "name": "Fake Tools",
            "entry": ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "main.ps1"]
        });
        std::fs::write(d.join("plugin.json"), manifest.to_string()).unwrap();
        let plugins = vec![PluginEntry {
            id: "fake-tools".into(),
            dir: d.display().to_string(),
            enabled: true,
            config: Value::Null,
        }];
        let mut host = Host::load_inner(&plugins, None);
        assert_eq!(host.tools().len(), 1, "应加载到 echo 工具");
        assert_eq!(host.tools()[0].name, "echo");
        let out = host.call("echo", r#"{"text":"hi"}"#).unwrap();
        assert_eq!(out, "hi");
        let _ = std::fs::remove_dir_all(&d);
    }
}
