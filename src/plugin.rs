//! 插件核心（DSH「一切皆插件」的 llmS 版）：
//! - 插件 = 一个目录 + `plugin.json` 清单；
//! - 注册表存在 `%USERPROFILE%\.llama\plugins.json`（只记目录、启用状态、配置）；
//! - 插件进程用换行分隔的 JSON-RPC 通信，宿主先 initialize 再按能力调用。

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

/// 插件清单：`<插件目录>/plugin.json`
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PluginManifest {
    pub id: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub description: String,
    /// 启动命令，如 ["node", "main.js"]；第一项是可执行文件
    #[serde(default)]
    pub entry: Vec<String>,
    #[serde(default = "default_protocol")]
    pub protocol: String,
    /// tools / commands / context / mcp ...
    #[serde(default)]
    pub capabilities: Vec<String>,
    #[serde(default)]
    pub permissions: Vec<String>,
    #[serde(default)]
    pub config: Value,
}

fn default_protocol() -> String {
    "jsonrpc-stdio".into()
}

impl PluginManifest {
    pub fn display_name(&self) -> &str {
        if self.name.is_empty() {
            &self.id
        } else {
            &self.name
        }
    }

    /// 清单基本校验：id 只允许字母数字和 - _ .，entry 不能为空。
    pub fn validate(&self) -> Result<(), String> {
        let id = self.id.trim();
        if id.is_empty() {
            return Err("plugin.json 缺少 id".into());
        }
        if !id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        {
            return Err(format!("插件 id 只能用字母、数字、- _ .：{id}"));
        }
        if self.entry.is_empty() {
            return Err("plugin.json 缺少 entry（例如 [\"node\", \"main.js\"]）".into());
        }
        if self.protocol != "jsonrpc-stdio" {
            return Err(format!("暂不支持的 protocol：{}", self.protocol));
        }
        Ok(())
    }
}

/// 注册表里的一条：目录 + 启用状态 + 用户配置。
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PluginEntry {
    pub id: String,
    pub dir: String,
    #[serde(default = "yes")]
    pub enabled: bool,
    #[serde(default)]
    pub config: Value,
}

fn yes() -> bool {
    true
}

impl Default for PluginEntry {
    fn default() -> Self {
        PluginEntry {
            id: String::new(),
            dir: String::new(),
            enabled: true,
            config: Value::Null,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct Registry {
    #[serde(default)]
    pub plugins: Vec<PluginEntry>,
}

pub fn registry_path() -> PathBuf {
    crate::config::home().join("plugins.json")
}

pub fn plugins_dir() -> PathBuf {
    crate::config::home().join("plugins")
}

impl Registry {
    pub fn load() -> Registry {
        let p = registry_path();
        match std::fs::read_to_string(&p) {
            Ok(s) => serde_json::from_str(&s).unwrap_or_else(|e| {
                eprintln!("插件注册表解析失败（{}）：{e}", p.display());
                Registry::default()
            }),
            Err(_) => Registry::default(),
        }
    }

    pub fn save(&self) -> Result<(), String> {
        let p = registry_path();
        if let Some(dir) = p.parent() {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        let s = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        std::fs::write(&p, s).map_err(|e| e.to_string())
    }

    pub fn get(&self, id: &str) -> Option<&PluginEntry> {
        self.plugins.iter().find(|p| p.id == id)
    }

    pub fn set_enabled(&mut self, id: &str, on: bool) -> bool {
        match self.plugins.iter_mut().find(|p| p.id == id) {
            Some(p) => {
                p.enabled = on;
                true
            }
            None => false,
        }
    }

    pub fn remove(&mut self, id: &str) -> bool {
        let before = self.plugins.len();
        self.plugins.retain(|p| p.id != id);
        self.plugins.len() != before
    }

    /// 把目录里的插件装进注册表（只登记，不复制文件）。
    pub fn install(&mut self, dir: &Path) -> Result<PluginManifest, String> {
        let m = read_manifest(dir)?;
        if self.get(&m.id).is_some() {
            return Err(format!("插件 id 已在列表中：{}", m.id));
        }
        let d = dir.display().to_string();
        if self.plugins.iter().any(|p| p.dir == d) {
            return Err("该目录已在插件列表中".into());
        }
        self.plugins.push(PluginEntry {
            id: m.id.clone(),
            dir: d,
            enabled: true,
            config: m.config.clone(),
        });
        Ok(m)
    }
}

pub fn read_manifest(dir: &Path) -> Result<PluginManifest, String> {
    let p = dir.join("plugin.json");
    let s = std::fs::read_to_string(&p).map_err(|e| format!("读取 {} 失败：{e}", p.display()))?;
    let m: PluginManifest =
        serde_json::from_str(&s).map_err(|e| format!("plugin.json 解析失败：{e}"))?;
    m.validate()?;
    Ok(m)
}

/// 一次测试启动的结果。
#[derive(Clone, Debug)]
pub struct Probe {
    pub ok: bool,
    pub log: Vec<String>,
}

/// 组装一条 JSON-RPC 请求（单行）。
fn rpc_request(id: u64, method: &str, params: Value) -> String {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": method,
        "params": params,
    })
    .to_string()
}

fn clip(s: &str) -> String {
    let mut out: String = s.chars().take(400).collect();
    if s.chars().count() > 400 {
        out.push('…');
    }
    out
}

/// 等某条 id 的响应；期间把通知/其它行记进日志。
fn wait_id(
    rx: &Receiver<(u8, String)>,
    log: &mut Vec<String>,
    id: u64,
    timeout: Duration,
) -> Result<Value, String> {
    let deadline = Instant::now() + timeout;
    loop {
        let now = Instant::now();
        if now >= deadline {
            return Err(format!("等待 id={id} 响应超时（{} 秒）", timeout.as_secs()));
        }
        match rx.recv_timeout(deadline - now) {
            Ok((1, line)) => log.push(format!("! {}", clip(&line))),
            Ok((_, line)) => {
                let v: Value = match serde_json::from_str(&line) {
                    Ok(v) => v,
                    Err(_) => {
                        log.push(format!("> {}", clip(&line)));
                        continue;
                    }
                };
                let same_id = v.get("id").and_then(|x| x.as_u64()) == Some(id)
                    || v.get("id").and_then(|x| x.as_str()) == Some(id.to_string().as_str());
                if same_id {
                    if let Some(e) = v.get("error") {
                        return Err(format!("插件返回错误：{e}"));
                    }
                    return Ok(v.get("result").cloned().unwrap_or(Value::Null));
                }
                // 插件主动推送的通知（如 log）或别的响应
                if v.get("method").is_some() {
                    log.push(format!("· {}", clip(&line)));
                } else {
                    log.push(format!("> {}", clip(&line)));
                }
            }
            Err(RecvTimeoutError::Timeout) => {
                return Err(format!("等待 id={id} 响应超时（{} 秒）", timeout.as_secs()))
            }
            Err(RecvTimeoutError::Disconnected) => {
                return Err("插件进程已退出，没有返回响应".into())
            }
        }
    }
}

/// 同步测试启动：spawn → initialize → ping → 结束进程。
/// 阻塞，调用方应放到后台线程。
pub fn probe(dir: &Path, m: &PluginManifest) -> Probe {
    let mut log = Vec::new();
    if let Err(e) = m.validate() {
        return Probe {
            ok: false,
            log: vec![e],
        };
    }
    log.push(format!("目录：{}", dir.display()));
    log.push(format!("启动：{}", m.entry.join(" ")));

    let mut cmd = std::process::Command::new(&m.entry[0]);
    cmd.args(&m.entry[1..])
        .current_dir(dir)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // 不弹黑框
        cmd.creation_flags(0x0800_0000);
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            log.push(format!("启动失败：{e}"));
            return Probe { ok: false, log };
        }
    };

    let (tx, rx) = mpsc::channel::<(u8, String)>();
    if let Some(out) = child.stdout.take() {
        let tx = tx.clone();
        std::thread::spawn(move || {
            for line in BufReader::new(out).lines() {
                match line {
                    Ok(l) => {
                        if tx.send((0, l)).is_err() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
        });
    }
    if let Some(err) = child.stderr.take() {
        let tx = tx.clone();
        std::thread::spawn(move || {
            for line in BufReader::new(err).lines() {
                match line {
                    Ok(l) => {
                        if tx.send((1, l)).is_err() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
        });
    }
    drop(tx);

    let mut stdin = match child.stdin.take() {
        Some(s) => s,
        None => {
            let _ = child.kill();
            let _ = child.wait();
            return Probe {
                ok: false,
                log: vec!["拿不到插件 stdin".into()],
            };
        }
    };

    let timeout = Duration::from_secs(5);
    let init = rpc_request(
        1,
        "initialize",
        json!({
            "protocol": 1,
            "home": crate::config::home().display().to_string(),
            "plugin": m.id,
            "config": m.config,
        }),
    );
    let mut ok = false;
    let init_res = writeln!(stdin, "{init}").and_then(|_| stdin.flush());
    match init_res {
        Err(e) => log.push(format!("写入 initialize 失败：{e}")),
        Ok(()) => match wait_id(&rx, &mut log, 1, timeout) {
            Err(e) => log.push(format!("initialize 失败：{e}")),
            Ok(v) => {
                ok = true;
                let name = v.get("name").and_then(|x| x.as_str()).unwrap_or("");
                let ver = v.get("version").and_then(|x| x.as_str()).unwrap_or("");
                let mut who = vec![name.to_string(), ver.to_string()];
                who.retain(|s| !s.is_empty());
                if who.is_empty() {
                    log.push("initialize 成功".into());
                } else {
                    log.push(format!("initialize 成功：{}", who.join(" ")));
                }
                // ping
                let ping = rpc_request(2, "ping", json!({}));
                if writeln!(stdin, "{ping}").and_then(|_| stdin.flush()).is_ok() {
                    match wait_id(&rx, &mut log, 2, timeout) {
                        Ok(_) => log.push("ping 成功".into()),
                        Err(e) => {
                            ok = false;
                            log.push(format!("ping 失败：{e}"));
                        }
                    }
                }
            }
        },
    }

    let _ = writeln!(stdin, "{}", rpc_request(99, "shutdown", json!({})));
    let _ = stdin.flush();
    let _ = child.kill();
    let _ = child.wait();
    log.push(if ok {
        "测试完成，插件进程已结束".into()
    } else {
        "测试未通过，插件进程已结束".into()
    });
    Probe { ok, log }
}

/// 后台跑测试启动，结果通过通道回 UI。
pub fn start_probe(dir: String, m: PluginManifest) -> Receiver<Probe> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let r = probe(Path::new(&dir), &m);
        let _ = tx.send(r);
    });
    rx
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmpdir(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let p = std::env::temp_dir().join(format!(
            "llms-plugin-{}-{}-{}",
            tag,
            std::process::id(),
            nanos
        ));
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    const SAMPLE: &str = r#"{
        "id": "hello-tools",
        "name": "Hello Tools",
        "version": "1.0.0",
        "description": "示例插件",
        "entry": ["node", "main.js"],
        "protocol": "jsonrpc-stdio",
        "capabilities": ["tools", "commands"],
        "permissions": ["fs.read"],
        "config": {"lang": "zh"}
    }"#;

    #[test]
    fn manifest_parses_full() {
        let m: PluginManifest = serde_json::from_str(SAMPLE).unwrap();
        m.validate().unwrap();
        assert_eq!(m.id, "hello-tools");
        assert_eq!(m.entry, vec!["node", "main.js"]);
        assert!(m.capabilities.contains(&"tools".to_string()));
        assert_eq!(m.config["lang"], "zh");
    }

    #[test]
    fn manifest_defaults_protocol() {
        let m: PluginManifest =
            serde_json::from_str(r#"{"id":"a","entry":["x.exe"]}"#).unwrap();
        m.validate().unwrap();
        assert_eq!(m.protocol, "jsonrpc-stdio");
        assert_eq!(m.display_name(), "a");
    }

    #[test]
    fn manifest_rejects_bad_values() {
        let bad_id: PluginManifest =
            serde_json::from_str(r#"{"id":"bad id!","entry":["x"]}"#).unwrap();
        assert!(bad_id.validate().is_err());
        let no_entry: PluginManifest = serde_json::from_str(r#"{"id":"ok"}"#).unwrap();
        assert!(no_entry.validate().is_err());
    }

    #[test]
    fn read_manifest_from_dir() {
        let d = tmpdir("manifest");
        std::fs::write(d.join("plugin.json"), SAMPLE).unwrap();
        let m = read_manifest(&d).unwrap();
        assert_eq!(m.version, "1.0.0");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn registry_install_enable_remove() {
        let d = tmpdir("registry");
        std::fs::write(d.join("plugin.json"), SAMPLE).unwrap();
        let mut reg = Registry::default();
        let m = reg.install(&d).unwrap();
        assert_eq!(m.id, "hello-tools");
        assert_eq!(reg.plugins.len(), 1);
        assert!(reg.plugins[0].enabled);
        // 重复安装（同 id / 同目录）都拒绝
        assert!(reg.install(&d).is_err());
        assert!(reg.set_enabled("hello-tools", false));
        assert!(!reg.get("hello-tools").unwrap().enabled);
        assert!(!reg.set_enabled("nope", true));
        assert!(reg.remove("hello-tools"));
        assert!(reg.plugins.is_empty());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn registry_json_roundtrip() {
        let reg = Registry {
            plugins: vec![PluginEntry {
                id: "p".into(),
                dir: "C:\\x".into(),
                enabled: false,
                config: json!({"k": 1}),
            }],
        };
        let s = serde_json::to_string(&reg).unwrap();
        let back: Registry = serde_json::from_str(&s).unwrap();
        assert_eq!(back.plugins.len(), 1);
        assert!(!back.plugins[0].enabled);
        assert_eq!(back.plugins[0].config["k"], 1);
        // 缺省 enabled 应为 true
        let dflt: Registry =
            serde_json::from_str(r#"{"plugins":[{"id":"a","dir":"d"}]}"#).unwrap();
        assert!(dflt.plugins[0].enabled);
    }

    #[test]
    fn rpc_request_is_single_line_json() {
        let s = rpc_request(3, "ping", json!({"a": 1}));
        assert!(!s.contains('\n'));
        let v: Value = serde_json::from_str(&s).unwrap();
        assert_eq!(v["id"], 3);
        assert_eq!(v["method"], "ping");
        assert_eq!(v["params"]["a"], 1);
    }

    /// 真起一个子进程，验证 initialize + ping 的完整往返（Windows 自带 PowerShell）。
    #[cfg(windows)]
    #[test]
    fn probe_roundtrip_with_child_process() {
        let d = tmpdir("probe");
        let ps = r#"while ($true) {
  $line = [Console]::In.ReadLine()
  if ($null -eq $line) { break }
  $m = $line | ConvertFrom-Json
  if ($m.method -eq 'initialize') { Write-Output '{"jsonrpc":"2.0","id":1,"result":{"name":"fake","version":"0.1"}}' }
  elseif ($m.method -eq 'ping') { Write-Output '{"jsonrpc":"2.0","id":2,"result":{"ok":true}}' }
  else { break }
}
"#;
        std::fs::write(d.join("main.ps1"), ps).unwrap();
        let m = PluginManifest {
            id: "fake".into(),
            name: "Fake".into(),
            version: "0.1".into(),
            description: String::new(),
            entry: vec![
                "powershell".into(),
                "-NoProfile".into(),
                "-ExecutionPolicy".into(),
                "Bypass".into(),
                "-File".into(),
                "main.ps1".into(),
            ],
            protocol: "jsonrpc-stdio".into(),
            capabilities: Vec::new(),
            permissions: Vec::new(),
            config: Value::Null,
        };
        let r = probe(&d, &m);
        assert!(r.ok, "日志：{:?}", r.log);
        assert!(r.log.iter().any(|l| l.contains("initialize 成功")));
        assert!(r.log.iter().any(|l| l.contains("ping 成功")));
        let _ = std::fs::remove_dir_all(&d);
    }
}
