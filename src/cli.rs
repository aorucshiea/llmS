//! llmS 的命令行子命令（原独立 CLI src/bin/llms.rs 迁入主程序）。
//!
//! 这里只承载新增的 CLI 能力：models / chat(repl) / sessions / session /
//! lines / line(add,rm) / version。list / add / remove / bind / unbind /
//! scan / serve / stop / init / gui 等原生命令仍由 main.rs 直接实现，
//! dispatch 未命中时回落到原有 match。

use crate::config::{self, Config};
use crate::proxy;
use crate::runner;
use crate::scan;
use serde_json::json;
use std::io::{BufRead, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// 尝试按 llmS 子命令分发；返回 false 表示未命中，交回 main.rs 的原 match。
pub fn dispatch(args: &[String], cfg: &Config) -> bool {
    let result = match args.first().map(|s| s.as_str()) {
        Some("models") => {
            cmd_models(cfg);
            Ok(())
        }
        Some("chat") => cmd_chat(cfg, &args[1..]),
        Some("sessions") => {
            cmd_sessions();
            Ok(())
        }
        Some("session") => cmd_session(&args[1..]),
        Some("lines") => {
            cmd_lines(cfg);
            Ok(())
        }
        Some("line") => cmd_line(&args[1..]),
        Some("version") | Some("--version") | Some("-V") => {
            println!("llmS 0.1.0");
            Ok(())
        }
        _ => return false,
    };
    if let Err(e) = result {
        eprintln!("错误: {e}");
        std::process::exit(1);
    }
    true
}

fn human(n: u64) -> String {
    let gb = n as f64 / 1024.0 / 1024.0 / 1024.0;
    if gb >= 1.0 {
        format!("{gb:.2} GB")
    } else {
        format!("{:.0} MB", n as f64 / 1024.0 / 1024.0)
    }
}

// ---------- 模型 ----------

fn summarize_override(o: &config::ModelOverride) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(v) = o.context {
        parts.push(format!("c={v}"));
    }
    if let Some(v) = o.gpu_layers {
        parts.push(format!("ngl={v}"));
    }
    if let Some(v) = o.threads {
        parts.push(format!("t={v}"));
    }
    if let Some(v) = o.batch {
        parts.push(format!("b={v}"));
    }
    if let Some(v) = o.ubatch {
        parts.push(format!("ub={v}"));
    }
    if o.mmap == Some(false) {
        parts.push("no-mmap".into());
    }
    format!("覆盖: {}", parts.join(" "))
}

fn cmd_models(cfg: &Config) {
    let models = scan::scan(&cfg.model_dirs);
    println!("模型（{} 个，默认线路 {}）", models.len(), cfg.default_line);
    if models.is_empty() {
        println!(
            "  （没有扫描到 gguf；请检查 {} 的 model_dirs）",
            config::config_path().display()
        );
    }
    for m in &models {
        let line = cfg.line_for(&m.id);
        let ovs = match cfg.overrides_for(&m.id) {
            Some(o) if !o.is_empty() => summarize_override(o),
            _ => String::new(),
        };
        println!("  {:<46} {:>9}  -> {:<12}{}", m.id, human(m.size), line, ovs);
    }
}

// ---------- 线路 ----------

fn cmd_lines(cfg: &Config) {
    println!("线路（默认: {}）", cfg.default_line);
    if cfg.lines.is_empty() {
        println!("  （空，用 `llmS line add <名字> <exe路径>` 添加）");
    }
    let pids = read_pid_entries();
    for l in &cfg.lines {
        let exists = Path::new(&l.exe).is_file();
        let mark = if l.name == cfg.default_line { "*" } else { " " };
        println!(
            "  {mark} {:<14} {}  {}",
            l.name,
            if exists { "就绪" } else { "缺失" },
            if l.subcommand.is_empty() {
                "直接".to_string()
            } else {
                format!("子命令 {}", l.subcommand)
            }
        );
        println!("      {}", l.exe);
        if !l.note.is_empty() {
            println!("      备注: {}", l.note);
        }
        let runs: Vec<&(u32, String, String)> =
            pids.iter().filter(|(_, n, _)| n == &l.name).collect();
        if runs.is_empty() {
            println!("      后端未运行");
        }
        for (pid, _, model) in runs {
            let state = if pid_alive(*pid) { "运行中" } else { "已退出" };
            println!("      后端 pid {pid} {state}  模型 {model}");
        }
    }

    // pid 文件里有、但配置里已不存在的线路
    let known: Vec<&str> = cfg.lines.iter().map(|l| l.name.as_str()).collect();
    let orphans: Vec<&(u32, String, String)> = pids
        .iter()
        .filter(|(_, n, _)| !known.contains(&n.as_str()))
        .collect();
    if !orphans.is_empty() {
        println!();
        println!("pid 文件中还有未登记线路的后端:");
        for (pid, name, model) in orphans {
            let state = if pid_alive(*pid) { "运行中" } else { "已退出" };
            println!("  {name}  pid {pid} {state}  模型 {model}");
        }
    }
}

/// 读 backends.pid（格式: pid\t线路\t模型）。
fn read_pid_entries() -> Vec<(u32, String, String)> {
    let Ok(text) = std::fs::read_to_string(runner::pid_file()) else {
        return Vec::new();
    };
    text.lines()
        .filter_map(|l| {
            let mut it = l.split('\t');
            let pid = it.next()?.trim().parse::<u32>().ok()?;
            let line = it.next().unwrap_or("").to_string();
            let model = it.next().unwrap_or("").to_string();
            Some((pid, line, model))
        })
        .collect()
}

/// 用 tasklist 判断进程是否还活着（PID 可能被复用，仅供参考）。
fn pid_alive(pid: u32) -> bool {
    let mut cmd = std::process::Command::new("tasklist");
    cmd.args(["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let Ok(out) = cmd.output() else {
        return false;
    };
    String::from_utf8_lossy(&out.stdout).contains(&pid.to_string())
}

fn line_add(args: &[String]) {
    let mut cfg = Config::load();
    if args.len() < 2 {
        eprintln!("用法: llmS line add <名字> <llama.exe 路径> [--sub serve] [--arg 参数] [--note 说明]");
        return;
    }
    let name = args[0].clone();
    let exe = args[1].clone();
    if cfg.lines.iter().any(|l| l.name == name) {
        eprintln!("线路 {name} 已存在");
        return;
    }
    let mut line = config::Line {
        name: name.clone(),
        exe: exe.clone(),
        subcommand: String::new(),
        args: vec!["--jinja".into()],
        note: String::new(),
    };
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--sub" if i + 1 < args.len() => {
                line.subcommand = args[i + 1].clone();
                i += 2;
            }
            "--note" if i + 1 < args.len() => {
                line.note = args[i + 1].clone();
                i += 2;
            }
            "--arg" if i + 1 < args.len() => {
                line.args.push(args[i + 1].clone());
                i += 2;
            }
            other => {
                eprintln!("忽略未知参数: {other}");
                i += 1;
            }
        }
    }
    if !Path::new(&exe).is_file() {
        eprintln!("警告: 文件不存在，仍已登记 -> {exe}");
    }
    cfg.lines.push(line);
    if cfg.lines.len() == 1 {
        cfg.default_line = name.clone();
    }
    match cfg.save() {
        Ok(_) => println!("已登记线路 {name}"),
        Err(e) => eprintln!("保存失败: {e}"),
    }
}

fn line_rm(args: &[String]) {
    let mut cfg = Config::load();
    let Some(name) = args.first() else {
        eprintln!("用法: llmS line rm <名字>");
        return;
    };
    let before = cfg.lines.len();
    cfg.lines.retain(|l| &l.name != name);
    if cfg.lines.len() == before {
        eprintln!("没有这条线路: {name}");
        return;
    }
    cfg.bindings.retain(|_, v| v != name);
    if cfg.default_line == *name {
        cfg.default_line = cfg
            .lines
            .first()
            .map(|l| l.name.clone())
            .unwrap_or_default();
    }
    match cfg.save() {
        Ok(_) => println!("已删除线路 {name}（不影响磁盘上的文件）"),
        Err(e) => eprintln!("保存失败: {e}"),
    }
}

fn cmd_line(args: &[String]) -> Result<(), String> {
    match args.first().map(|s| s.as_str()) {
        Some("add") => {
            line_add(&args[1..]);
            Ok(())
        }
        Some("rm") => {
            line_rm(&args[1..]);
            Ok(())
        }
        _ => Err("用法: llmS line add <名字> <exe路径> [--sub serve] [--arg 参数]\n      llmS line rm <名字>".into()),
    }
}

// ---------- 对话 ----------

/// 确认本机路由服务在监听，否则给出明确提示。
fn ensure_service(port: u16) -> Result<(), String> {
    let addr = format!("127.0.0.1:{port}");
    let ok = addr
        .parse()
        .ok()
        .and_then(|a: std::net::SocketAddr| {
            TcpStream::connect_timeout(&a, Duration::from_millis(800)).ok()
        })
        .is_some();
    if ok {
        Ok(())
    } else {
        Err(format!(
            "llmS 服务未运行（{addr} 无响应），请先执行 llmS serve"
        ))
    }
}

/// 发一轮非流式对话，返回（回复、completion tokens、耗时秒）。
fn chat_once(
    port: u16,
    model: &str,
    msgs: &[serde_json::Value],
) -> Result<(String, usize, f64), String> {
    let body = json!({"model": model, "messages": msgs, "stream": false}).to_string();
    let start = Instant::now();
    let mut up = proxy::post_json(port, "/v1/chat/completions", body.as_bytes())
        .map_err(|e| format!("连接后端失败: {e}"))?;
    let mut raw = String::new();
    up.body
        .read_to_string(&mut raw)
        .map_err(|e| format!("读取回复失败: {e}"))?;
    let secs = start.elapsed().as_secs_f64();

    let v: serde_json::Value = match serde_json::from_str(&raw) {
        Ok(v) => v,
        Err(_) => {
            let head: String = raw.chars().take(300).collect();
            return Err(format!("后端返回 HTTP {}：{head}", up.status));
        }
    };
    if up.status != 200 {
        let msg = v
            .pointer("/error/message")
            .and_then(|m| m.as_str())
            .map(String::from)
            .unwrap_or_else(|| raw.chars().take(400).collect());
        return Err(format!("HTTP {}: {msg}", up.status));
    }
    let content = v
        .pointer("/choices/0/message/content")
        .and_then(|c| c.as_str())
        .unwrap_or_default()
        .to_string();
    if content.is_empty() {
        let head: String = raw.chars().take(300).collect();
        return Err(format!("后端没有返回内容: {head}"));
    }
    let tokens = v
        .pointer("/usage/completion_tokens")
        .and_then(|t| t.as_u64())
        .unwrap_or(0) as usize;
    Ok((content, tokens, secs))
}

fn cmd_chat(cfg: &Config, args: &[String]) -> Result<(), String> {
    let repl = args.first().map(|s| s.as_str()) == Some("repl");
    let rest = if repl { &args[1..] } else { args };

    let mut model = String::new();
    let mut system = String::new();
    let mut port: Option<u16> = None;
    let mut parts: Vec<&str> = Vec::new();
    let mut i = 0;
    while i < rest.len() {
        let a = rest[i].as_str();
        match a {
            "--model" if i + 1 < rest.len() => {
                model = rest[i + 1].clone();
                i += 2;
            }
            "--system" if i + 1 < rest.len() => {
                system = rest[i + 1].clone();
                i += 2;
            }
            "--port" if i + 1 < rest.len() => {
                port = Some(
                    rest[i + 1]
                        .parse::<u16>()
                        .map_err(|_| format!("无效端口: {}", rest[i + 1]))?,
                );
                i += 2;
            }
            "--model" | "--system" | "--port" => return Err(format!("参数 {a} 缺少值")),
            _ => {
                parts.push(a);
                i += 1;
            }
        }
    }

    let port = port.unwrap_or(cfg.port);
    ensure_service(port)?;

    let models = scan::scan(&cfg.model_dirs);
    if model.is_empty() {
        model = models
            .first()
            .map(|m| m.id.clone())
            .ok_or_else(|| "没有可用模型：请用 --model <id> 指定，或先在配置里设置 model_dirs".to_string())?;
    }

    if repl {
        chat_repl(port, &model, &system)
    } else {
        if parts.is_empty() {
            return Err("用法: llmS chat <消息...> [--model <id>] [--system <文本>] [--port <n>]\n      或: llmS chat repl [--model <id>] [--system <文本>] [--port <n>]".into());
        }
        let msg = parts.join(" ");
        let mut msgs: Vec<serde_json::Value> = Vec::new();
        if !system.is_empty() {
            msgs.push(json!({"role": "system", "content": system}));
        }
        msgs.push(json!({"role": "user", "content": msg}));
        let (content, tokens, secs) = chat_once(port, &model, &msgs)?;
        println!("{content}");
        eprintln!("（{tokens} tok · {secs:.1}s）");
        Ok(())
    }
}

fn chat_repl(port: u16, model: &str, system: &str) -> Result<(), String> {
    println!("llmS 交互模式 —— 模型: {model}");
    println!("输入消息直接发送；/model <id> 换模型，/reset 清空历史，/exit 退出。");
    let mut history: Vec<serde_json::Value> = Vec::new();
    if !system.is_empty() {
        history.push(json!({"role": "system", "content": system}));
    }
    let mut model = model.to_string();
    let stdin = std::io::stdin();
    loop {
        print!("你> ");
        let _ = std::io::stdout().flush();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
            println!();
            break; // EOF（Ctrl+Z 或管道结束）
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if line == "/exit" || line == "/quit" {
            break;
        }
        if line == "/reset" {
            history.clear();
            if !system.is_empty() {
                history.push(json!({"role": "system", "content": system}));
            }
            println!("已清空会话历史");
            continue;
        }
        if let Some(m) = line.strip_prefix("/model") {
            let m = m.trim();
            if m.is_empty() {
                println!("当前模型: {model}");
            } else {
                model = m.to_string();
                println!("已切换模型: {model}");
            }
            continue;
        }
        if line.starts_with('/') {
            println!("未知命令 {line}（可用: /exit /reset /model <id>）");
            continue;
        }

        let mut msgs = history.clone();
        msgs.push(json!({"role": "user", "content": line}));
        match chat_once(port, &model, &msgs) {
            Ok((content, tokens, secs)) => {
                println!("{content}");
                eprintln!("（{tokens} tok · {secs:.1}s）");
                history.push(json!({"role": "user", "content": line}));
                history.push(json!({"role": "assistant", "content": content}));
            }
            Err(e) => eprintln!("错误: {e}"),
        }
    }
    println!("再见");
    Ok(())
}

// ---------- 会话 ----------

#[derive(Debug, Clone, serde::Deserialize)]
// finished_at/started_at 只为保证反序列化完整，不参与展示。
#[allow(dead_code)]
struct ChatMsg {
    #[serde(default)]
    from_user: bool,
    #[serde(default)]
    text: String,
    #[serde(default)]
    reasoning: String,
    #[serde(default)]
    tokens: usize,
    #[serde(default)]
    secs: f64,
    #[serde(default)]
    images: Vec<String>,
    #[serde(default)]
    finished_at: u64,
    #[serde(default)]
    started_at: u64,
}

#[derive(Debug, Clone, serde::Deserialize)]
struct ChatFile {
    #[serde(default)]
    id: String,
    #[serde(default)]
    title: String,
    #[serde(default)]
    model: String,
    #[serde(default)]
    updated: u64,
    #[serde(default)]
    msgs: Vec<ChatMsg>,
}

fn chats_dir() -> PathBuf {
    config::home().join("chats")
}

/// 读取全部会话文件，按更新时间倒序。
fn load_chats() -> Vec<(PathBuf, ChatFile)> {
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir(chats_dir()) {
        for e in rd.flatten() {
            let p = e.path();
            let is_json = p
                .extension()
                .and_then(|x| x.to_str())
                .map(|x| x.eq_ignore_ascii_case("json"))
                .unwrap_or(false);
            if !is_json {
                continue;
            }
            if let Ok(s) = std::fs::read_to_string(&p) {
                if let Ok(c) = serde_json::from_str::<ChatFile>(&s) {
                    out.push((p, c));
                }
            }
        }
    }
    out.sort_by(|a, b| b.1.updated.cmp(&a.1.updated));
    out
}

fn find_chat(prefix: &str) -> Result<(PathBuf, ChatFile), String> {
    let pl = prefix.to_lowercase();
    load_chats()
        .into_iter()
        .find(|(_, c)| c.id.to_lowercase().starts_with(&pl))
        .ok_or_else(|| format!("没有找到 id 以 {prefix} 开头的会话"))
}

fn trunc(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        let t: String = s.chars().take(n).collect();
        format!("{t}…")
    }
}

fn rel_time(secs: u64) -> String {
    if secs == 0 {
        return "时间未知".into();
    }
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let d = now.saturating_sub(secs);
    match d {
        0..=59 => "刚刚".into(),
        60..=3599 => format!("{} 分钟前", d / 60),
        3600..=86399 => format!("{} 小时前", d / 3600),
        86400..=2_591_999 => format!("{} 天前", d / 86400),
        _ => format!("{} 个月前", d / 2_592_000),
    }
}

fn cmd_sessions() {
    let chats = load_chats();
    println!("会话（{} 个）—— {}", chats.len(), chats_dir().display());
    if chats.is_empty() {
        println!("  （暂无会话。会话由 llmS 图形界面创建，保存在上面的目录）");
        return;
    }
    for (_, c) in &chats {
        let id8: String = c.id.chars().take(8).collect();
        println!(
            "  {:<30} [{}] {:>3} 条消息  {}  （{}）",
            trunc(&c.title, 28),
            id8,
            c.msgs.len(),
            rel_time(c.updated),
            c.model
        );
    }
}

fn show_session(prefix: &str) -> Result<(), String> {
    let (_, c) = find_chat(prefix)?;
    let id8: String = c.id.chars().take(8).collect();
    println!("标题: {}", c.title);
    println!("模型: {}", c.model);
    println!("会话: {id8}…  更新于 {}", rel_time(c.updated));
    println!("共 {} 条消息", c.msgs.len());
    println!("{}", "-".repeat(48));
    for m in &c.msgs {
        if m.from_user {
            println!("【用户】");
            println!("{}", m.text);
        } else {
            println!("【助手】");
            if !m.reasoning.is_empty() {
                println!("  ··· 思考 ···");
                for l in m.reasoning.lines() {
                    println!("    {}", l.trim_end_matches('\r'));
                }
            }
            if !m.images.is_empty() {
                println!("  （附 {} 张图片）", m.images.len());
            }
            println!("{}", m.text);
            if m.tokens > 0 {
                println!("  （{} tok · {:.1}s）", m.tokens, m.secs);
            }
        }
        println!();
    }
    Ok(())
}

fn rm_session(prefix: &str) -> Result<(), String> {
    let (p, c) = find_chat(prefix)?;
    std::fs::remove_file(&p).map_err(|e| format!("删除失败: {e}"))?;
    println!("已删除会话「{}」（{}）", c.title, p.display());
    Ok(())
}

fn cmd_session(args: &[String]) -> Result<(), String> {
    match args.first().map(|s| s.as_str()) {
        Some("show") => {
            let prefix = args.get(1).ok_or("用法: llmS session show <id前缀>")?;
            show_session(prefix)
        }
        Some("rm") => {
            let prefix = args.get(1).ok_or("用法: llmS session rm <id前缀>")?;
            rm_session(prefix)
        }
        _ => Err("用法: llmS session show <id前缀> | llmS session rm <id前缀>".into()),
    }
}
