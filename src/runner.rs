use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use crate::config::{Line, ModelOverride};

pub struct Running {
    pub child: Child,
    pub port: u16,
    pub model: String,
    /// 影响启动参数的签名。参数改了就要重启，不能拿旧进程凑合。
    sig: String,
}

/// 单个后端 exe 的 CLI 能力（首次使用时探测一次，之后缓存）。
/// llama.cpp 主线的参数语法随版本演化（serve 子命令、--no-mmap → --load-mode），
/// 参数生成必须按每条线实际用的 exe 来，而不是按写死的规则。
#[derive(Debug, Clone)]
pub struct LineCaps {
    /// true: 用 --load-mode none；false: 用 --no-mmap
    pub load_mode_v2: bool,
    /// exe 是否认识 serve 子命令（Llama App 包装版有，裸 llama-server 没有）
    pub supports_serve: bool,
    /// 从 --help 解析出的参数规格表
    pub specs: Vec<crate::cli_spec::ParamSpec>,
}

impl LineCaps {
    fn fallback(exe: &str) -> Self {
        let is_server = exe.to_lowercase().contains("llama-server");
        LineCaps {
            load_mode_v2: is_server,
            supports_serve: !is_server,
            specs: Vec::new(),
        }
    }
}

/// 运行 `<exe> --help` 探测参数词表；serve 单独用 `serve --help` 试探。
fn probe_caps(exe: &str) -> LineCaps {
    let is_server = exe.to_lowercase().contains("llama-server");
    let out = Command::new(exe).arg("--help").output();
    let help = match out {
        Ok(o) => format!(
            "{}{}",
            String::from_utf8_lossy(&o.stdout),
            String::from_utf8_lossy(&o.stderr)
        ),
        Err(_) => return LineCaps::fallback(exe),
    };
    let load_mode_v2 = help.contains("--load-mode");
    let supports_serve = if is_server {
        // 裸 llama-server 文件名已经说明不需要子命令，省掉一次进程启动
        false
    } else if help.contains("serve") {
        true
    } else {
        // help 里看不出来时，用 serve --help 试探：包装版退出 0，裸 server 报 invalid argument
        match Command::new(exe).args(["serve", "--help"]).output() {
            Ok(o) => {
                o.status.success()
                    && !String::from_utf8_lossy(&o.stderr).contains("invalid argument")
            }
            Err(_) => false,
        }
    };
    LineCaps {
        load_mode_v2,
        supports_serve,
        specs: crate::cli_spec::parse_help(&help),
    }
}

/// 单独探测某个 exe 的参数表（供界面在后台线程调用，不阻塞 UI）。
pub fn probe_specs(exe: &str) -> Vec<crate::cli_spec::ParamSpec> {
    probe_caps(exe).specs
}

/// 每条线路最多一个常驻后端进程。
#[derive(Default)]
pub struct Launcher {
    running: HashMap<String, Running>,
    caps: HashMap<String, LineCaps>,
}

impl Launcher {
    /// 取得该线路 exe 从 --help 解析出的参数规格表（首次会探测并缓存）。
    pub fn specs_for(&mut self, exe: &str) -> Vec<crate::cli_spec::ParamSpec> {
        self.caps_for(exe).specs
    }

    fn caps_for(&mut self, exe: &str) -> LineCaps {
        if let Some(c) = self.caps.get(exe) {
            return c.clone();
        }
        let c = probe_caps(exe);
        self.caps.insert(exe.to_string(), c.clone());
        c
    }
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .map(|a| a.port())
        .unwrap_or(0)
}

pub fn pid_file() -> std::path::PathBuf {
    let h = std::env::var("USERPROFILE").unwrap_or_else(|_| ".".into());
    std::path::PathBuf::from(h).join(".llama").join("backends.pid")
}

fn record_pid(pid: u32, line: &str, model: &str) {
    let p = pid_file();
    if let Some(d) = p.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&p) {
        let _ = f.write_all(format!("{pid}\t{line}\t{model}\n").as_bytes());
    }
}

/// 清掉上一次会话遗留的后端进程（关窗口或崩溃留下的孤儿）。
pub fn kill_stale() -> usize {
    let p = pid_file();
    let Ok(text) = std::fs::read_to_string(&p) else {
        return 0;
    };
    let mut killed = 0;
    for l in text.lines() {
        let Some(pid) = l.split('\t').next().and_then(|s| s.trim().parse::<u32>().ok()) else {
            continue;
        };
        // PID 会被系统复用，杀之前确认它确实是一个 llama 后端，别误伤别的进程。
        if !looks_like_llama(pid) {
            continue;
        }
        let mut cmd = Command::new("taskkill");
        cmd.args(["/PID", &pid.to_string(), "/F"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        if cmd.status().map(|s| s.success()).unwrap_or(false) {
            killed += 1;
        }
    }
    let _ = std::fs::remove_file(&p);
    killed
}

fn looks_like_llama(pid: u32) -> bool {
    let mut cmd = Command::new("tasklist");
    cmd.args(["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let Ok(out) = cmd.output() else {
        return false;
    };
    let text = String::from_utf8_lossy(&out.stdout).to_lowercase();
    let name = text.split(',').next().unwrap_or("").trim().trim_matches('"');
    name.starts_with("llama") && !name.starts_with("llamaline")
}

fn healthy(port: u16) -> bool {
    let Ok(mut s) = TcpStream::connect_timeout(
        &format!("127.0.0.1:{port}").parse().unwrap(),
        Duration::from_millis(400),
    ) else {
        return false;
    };
    let _ = s.set_read_timeout(Some(Duration::from_millis(400)));
    let req = "GET /health HTTP/1.0\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    if s.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut buf = [0u8; 64];
    match s.read(&mut buf) {
        Ok(n) if n > 0 => {
            let head = String::from_utf8_lossy(&buf[..n]).to_string();
            head.starts_with("HTTP/1.1 200") || head.starts_with("HTTP/1.0 200")
        }
        _ => false,
    }
}

fn backend_log_path(line: &str) -> std::path::PathBuf {
    let safe: String = line
        .chars()
        .map(|c| if c.is_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect();
    let safe = if safe.is_empty() { "line".to_string() } else { safe };
    crate::config::home().join("logs").join(format!("{safe}.log"))
}

/// 后端日志位置（给界面「打开日志」用）。
pub fn log_file(line: &str) -> std::path::PathBuf {
    backend_log_path(line)
}

/// 读取某条线路日志的尾部。
pub fn log_tail(line: &str, max: usize) -> String {
    tail_of(&backend_log_path(line), max)
}

fn has_flag(args: &[String], names: &[&str]) -> bool {
    args.iter().any(|a| {
        let a = a.trim();
        names
            .iter()
            .any(|n| a == *n || (n.starts_with("--") && a.starts_with(&format!("{n}="))))
    })
}

/// 把长短选项归一到同一组：同一语义的参数任何写法都视为同一个。
fn param_aliases(flag: &str) -> &'static [&'static str] {
    let f = flag.trim_start_matches('-');
    match f {
        "c" | "ctx-size" | "ctx_len" | "ctx-len" => &["c", "ctx-size", "ctx_len", "ctx-len"],
        "ngl" | "n-gpu-layers" | "gpu-layers" => &["ngl", "n-gpu-layers", "gpu-layers"],
        "t" | "threads" => &["t", "threads"],
        "b" | "batch-size" => &["b", "batch-size"],
        "ub" | "ubatch-size" => &["ub", "ubatch-size"],
        "ctk" | "cache-type-k" => &["ctk", "cache-type-k"],
        "ctv" | "cache-type-v" => &["ctv", "cache-type-v"],
        "lm" | "load-mode" => &["lm", "load-mode"],
        "fa" | "flash-attn" => &["fa", "flash-attn"],
        "mmap" | "no-mmap" => &["mmap", "no-mmap"],
        _ => &[],
    }
}

/// 两个参数名是否指同一个参数
fn same_param(a: &str, b: &str) -> bool {
    let ra = param_aliases(a);
    let rb = param_aliases(b);
    let a2 = a.trim_start_matches('-');
    let b2 = b.trim_start_matches('-');
    if a2 == b2 { return true; }
    if !ra.is_empty() && ra.contains(&b2) { return true; }
    if !rb.is_empty() && rb.contains(&a2) { return true; }
    false
}

/// 把模型的加载参数转成 llama.cpp 命令行。
///
/// 线路的固定参数优先：如果用户在 lines.json 里已经手写了 -ngl 之类，
/// 这里不再重复追加，避免同一个参数出现两次。
fn override_args(ov: &ModelOverride, line_args: &[String], caps: &LineCaps) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(ctx) = ov.context {
        if ctx > 0 && !has_flag(line_args, &["-c", "--ctx-size", "--ctx_len"]) {
            out.push("-c".into());
            out.push(ctx.to_string());
        }
    }
    if let Some(n) = ov.gpu_layers {
        if !has_flag(line_args, &["-ngl", "--n-gpu-layers", "--gpu-layers"]) {
            out.push("-ngl".into());
            out.push(n.to_string());
        }
    }
    if let Some(t) = ov.threads {
        if t > 0 && !has_flag(line_args, &["-t", "--threads"]) {
            out.push("-t".into());
            out.push(t.to_string());
        }
    }
    if let Some(b) = ov.batch {
        if b > 0 && !has_flag(line_args, &["-b", "--batch-size"]) {
            out.push("-b".into());
            out.push(b.to_string());
        }
    }
    if let Some(ub) = ov.ubatch {
        if ub > 0 && !has_flag(line_args, &["-ub", "--ubatch-size"]) {
            out.push("-ub".into());
            out.push(ub.to_string());
        }
    }
    if ov.kv_q8 == Some(true) && !has_flag(line_args, &["-ctk", "--cache-type-k"]) {
        // KV 量化：显存不足时把 KV 挤回显存，速度可提升数倍（质量损失极小）
        out.push("-ctk".into());
        out.push("q8_0".into());
        out.push("-ctv".into());
        out.push("q8_0".into());
    }
    if ov.mmap == Some(false) {
        // 按这条线 exe 的真实词表生成：b12611+ 用 --load-mode，旧版用 --no-mmap
        if caps.load_mode_v2 {
            if !has_flag(line_args, &["--load-mode", "-lm"]) {
                out.push("--load-mode".into());
                out.push("none".into());
            }
        } else if !has_flag(line_args, &["--no-mmap", "--mmap"]) {
            out.push("--no-mmap".into());
        }
    }
    // 通用参数表：只输出 help 探测到的、且没被上面具名字段/线路参数占用的项
    let claimed: Vec<String> = out
        .iter()
        .filter(|s| s.starts_with('-'))
        .cloned()
        .collect();
    let line_flags: Vec<String> = line_args
        .iter()
        .filter(|s| s.starts_with('-'))
        .cloned()
        .collect();
    let extra_args = crate::cli_spec::spec_args(&caps.specs, &ov.extra);
    let mut i = 0usize;
    while i < extra_args.len() {
        let a = &extra_args[i];
        let takes_value = caps.specs.iter().find(|s| s.flag == *a).map(|s| s.takes_value).unwrap_or(false);
        let hit = claimed.iter().any(|c| same_param(a, c))
            || line_flags.iter().any(|f| same_param(a, f));
        if hit {
            // 跳过这个参数，若它带值则连同值一起跳过
            i += if takes_value { 2 } else { 1 };
            continue;
        }
        out.push(a.clone());
        if takes_value && i + 1 < extra_args.len() {
            i += 1;
            out.push(extra_args[i].clone());
        }
        i += 1;
    }
    out
}

fn tail_of(path: &std::path::Path, max: usize) -> String {
    // 后端日志可能混着系统工具输出的本地编码，按 UTF-8 宽松解码，别整段丢掉
    let Ok(bytes) = std::fs::read(path) else {
        return "（没有产生日志）".to_string();
    };
    let text = String::from_utf8_lossy(&bytes);
    let t = text.trim_end();
    if t.is_empty() {
        return "（日志为空）".to_string();
    }
    let n = t.chars().count();
    if n <= max {
        t.to_string()
    } else {
        t.chars().skip(n - max).collect()
    }
}

/// 在同目录里找视觉投影文件（mmproj*.gguf）。
///
/// 一个目录里可能有多个投影文件（lm-studio 的共享目录尤其常见），
/// 随便取第一个会把不匹配的投影塞给模型，轻则白占显存，重则直接加载失败。
/// 所以先按模型名的词元匹配，只有在目录里唯一时才兜底。
pub fn find_mmproj(model_path: &str) -> Option<std::path::PathBuf> {
    let dir = std::path::Path::new(model_path).parent()?;
    let mut cands: Vec<(String, std::path::PathBuf)> = Vec::new();
    let mut siblings = 0usize;
    for e in std::fs::read_dir(dir).ok()?.flatten() {
        let p = e.path();
        if !p.is_file() {
            continue;
        }
        let n = e.file_name().to_string_lossy().to_lowercase();
        if n.ends_with(".gguf") && !n.starts_with("mmproj") {
            siblings += 1;
        }
        if n.starts_with("mmproj") && n.ends_with(".gguf") {
            cands.push((n, p));
        }
    }
    if cands.is_empty() {
        return None;
    }

    let stem = std::path::Path::new(model_path)
        .file_stem()
        .map(|s| s.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    let tokens: Vec<&str> = stem
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.len() >= 2 && !t.chars().all(|c| c.is_ascii_digit()))
        .collect();

    let mut best: Option<(usize, std::path::PathBuf)> = None;
    for (name, path) in &cands {
        let score = tokens.iter().filter(|t| name.contains(*t)).count();
        if score > 0 && best.as_ref().map(|(s, _)| score > *s).unwrap_or(true) {
            best = Some((score, path.clone()));
        }
    }
    if let Some((_, p)) = best {
        return Some(p);
    }
    // 目录里只有一个投影、且只有这一个模型时才敢兜底。
    // 共享目录里放着一堆模型时，把唯一的 mmproj 塞给所有模型会直接加载失败。
    if cands.len() == 1 && siblings <= 1 {
        return Some(cands.remove(0).1);
    }
    None
}

impl Launcher {
    /// 确保某条线路有一个能服务该模型的后端，返回端口。
    pub fn ensure(
        &mut self,
        line: &Line,
        model_path: &str,
        context: u32,
        ov: Option<&ModelOverride>,
    ) -> Result<u16, String> {
        // CLI 能力按这条线实际用的 exe 探测（serve 子命令、mmap 参数语法随版本不同）
        let caps = self.caps_for(&line.exe);
        let subcommand = if caps.supports_serve {
            let s = line.subcommand.trim();
            if s.is_empty() { "serve".to_string() } else { s.to_string() }
        } else {
            String::new()
        };
        let ov_args = ov
            .map(|o| override_args(o, &line.args, &caps))
            .unwrap_or_default();
        // 二进制、子命令、固定参数、模型参数，任何一项变了都必须重启后端。
        let sig = format!(
            "{}\u{1e}{}\u{1e}{}\u{1e}{}",
            line.exe,
            subcommand,
            line.args.join("\u{1f}"),
            ov_args.join("\u{1f}")
        );
        if let Some(r) = self.running.get_mut(&line.name) {
            let alive = r.child.try_wait().map(|s| s.is_none()).unwrap_or(false);
            if alive && r.model == model_path && r.sig == sig {
                // 后端忙着推理时 /health 偶尔会慢半拍，多给几次机会，
                // 别因为一次超时就杀掉一个已经加载好的大模型。
                for _ in 0..3 {
                    if healthy(r.port) {
                        return Ok(r.port);
                    }
                    std::thread::sleep(Duration::from_millis(300));
                }
            }
            // 模型换了、参数改了或进程死/卡死：先清掉
            let _ = r.child.kill();
            let _ = r.child.wait();
            self.running.remove(&line.name);
        }

        if !std::path::Path::new(&line.exe).is_file() {
            return Err(format!("线路 {} 的可执行文件不存在: {}", line.name, line.exe));
        }
        if !std::path::Path::new(model_path).is_file() {
            return Err(format!("模型文件不存在: {model_path}"));
        }

        let port = free_port();
        let mut cmd = Command::new(&line.exe);
        if !subcommand.is_empty() {
            cmd.arg(&subcommand);
        }
        cmd.arg("-m")
            .arg(model_path)
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(port.to_string());
        // 全局上下文只在模型没有单独覆盖时生效
        let ov_ctx = ov.and_then(|o| o.context).unwrap_or(0);
        if ov_ctx == 0
            && context > 0
            && !has_flag(&line.args, &["-c", "--ctx-size", "--ctx_len"])
        {
            cmd.arg("-c").arg(context.to_string());
        }
        if let Some(mp) = find_mmproj(model_path) {
            cmd.arg("--mmproj").arg(mp);
        }
        for a in &ov_args {
            cmd.arg(a);
        }
        for a in &line.args {
            cmd.arg(a);
        }

        // 后端的输出不能丢：启动失败时唯一能查原因的线索就在这里。
        let log_path = backend_log_path(&line.name);
        if let Some(d) = log_path.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        let log = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)
            .ok();
        let log2 = log.as_ref().and_then(|f| f.try_clone().ok());
        let none = || Stdio::null();
        cmd.stdin(none())
            .stdout(log.map(Stdio::from).unwrap_or_else(none))
            .stderr(log2.map(Stdio::from).unwrap_or_else(none));

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let mut child = cmd.spawn().map_err(|e| format!("启动失败: {e}"))?;
        record_pid(child.id(), &line.name, model_path);

        let started = Instant::now();
        let deadline = started + Duration::from_secs(300);
        loop {
            if healthy(port) {
                self.running.insert(
                    line.name.clone(),
                    Running {
                        child,
                        port,
                        model: model_path.to_string(),
                        sig,
                    },
                );
                return Ok(port);
            }
            // 进程自己退了就别再空等五分钟——直接把它的日志尾巴报上去。
            if let Ok(Some(st)) = child.try_wait() {
                return Err(format!(
                    "线路 {} 的后端启动即退出（{}），日志 {}\n{}",
                    line.name,
                    st
                        .code()
                        .map(|c| format!("退出码 {c}"))
                        .unwrap_or_else(|| "被信号终止".into()),
                    log_path.display(),
                    tail_of(&log_path, 800)
                ));
            }
            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!(
                    "线路 {} 的后端在 {} 秒内没有就绪（端口 {}），日志 {}\n{}",
                    line.name,
                    started.elapsed().as_secs(),
                    port,
                    log_path.display(),
                    tail_of(&log_path, 800)
                ));
            }
            std::thread::sleep(Duration::from_millis(250));
        }
    }

    pub fn active(&self) -> Vec<(String, u16, String)> {
        let mut v: Vec<_> = self
            .running
            .iter()
            .map(|(k, v)| (k.clone(), v.port, v.model.clone()))
            .collect();
        v.sort_by(|a, b| a.0.cmp(&b.0));
        v
    }

    /// 手动停掉一条线路的后端（服务页的「停止」）。
    pub fn stop(&mut self, name: &str) -> bool {
        let Some(mut r) = self.running.remove(name) else {
            return false;
        };
        let _ = r.child.kill();
        let _ = r.child.wait();
        true
    }

    /// 停掉全部后端，返回停掉的个数。
    pub fn stop_all(&mut self) -> usize {
        let names: Vec<String> = self.running.keys().cloned().collect();
        let mut n = 0;
        for name in names {
            if self.stop(&name) {
                n += 1;
            }
        }
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!("llamaline-test-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn mmproj_prefers_model_name_match() {
        let d = temp_dir("mmproj");
        for n in [
            "mmproj-LFM3-VL-2B-F16.gguf",
            "mmproj-LFM3-Omni-2B-F16.gguf",
            "mmproj-BF16.gguf",
        ] {
            std::fs::write(d.join(n), b"x").unwrap();
        }
        let model = d.join("LFM3-VL-2B-Q8_0.gguf");
        std::fs::write(&model, b"x").unwrap();
        let got = find_mmproj(model.to_str().unwrap()).unwrap();
        assert_eq!(
            got.file_name().unwrap().to_string_lossy(),
            "mmproj-LFM3-VL-2B-F16.gguf"
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn mmproj_only_falls_back_when_unique() {
        let d = temp_dir("mmproj-single");
        let model = d.join("PlainModel-Q4_K_M.gguf");
        std::fs::write(&model, b"x").unwrap();
        assert!(find_mmproj(model.to_str().unwrap()).is_none());
        std::fs::write(d.join("mmproj-F16.gguf"), b"x").unwrap();
        assert!(find_mmproj(model.to_str().unwrap()).is_some());
        // 没有名字线索又不唯一：宁可不用，也不猜
        std::fs::write(d.join("mmproj-BF16.gguf"), b"x").unwrap();
        assert!(find_mmproj(model.to_str().unwrap()).is_none());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn mmproj_does_not_leak_in_shared_dir() {
        let d = temp_dir("mmproj-shared");
        for n in ["A-VL-Q8.gguf", "B-Text-Q4.gguf", "mmproj-A-VL-F16.gguf"] {
            std::fs::write(d.join(n), b"x").unwrap();
        }
        let a = d.join("A-VL-Q8.gguf");
        let b = d.join("B-Text-Q4.gguf");
        assert!(find_mmproj(a.to_str().unwrap()).is_some());
        // 同一个目录里还有别的模型时，不能把 A 的投影塞给 B
        assert!(find_mmproj(b.to_str().unwrap()).is_none());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn overrides_become_llama_args() {
        let ov = ModelOverride {
            context: Some(16384),
            gpu_layers: Some(99),
            threads: Some(8),
            batch: Some(512),
            ubatch: Some(128),
            mmap: Some(false),
            kv_q8: None,
            ..Default::default()
        };
        let args = override_args(&ov, &[], &LineCaps { load_mode_v2: false, supports_serve: false, specs: Vec::new() });
        assert_eq!(
            args,
            vec![
                "-c", "16384", "-ngl", "99", "-t", "8", "-b", "512", "-ub", "128", "--no-mmap"
            ]
        );
    }

    #[test]
    fn kv_q8_becomes_cache_type_args() {
        let ov = ModelOverride {
            kv_q8: Some(true),
            ..Default::default()
        };
        let args = override_args(&ov, &[], &LineCaps::fallback("x"));
        assert_eq!(args, vec!["-ctk", "q8_0", "-ctv", "q8_0"]);
    }

    #[test]
    fn overrides_use_load_mode_on_v2() {
        let ov = ModelOverride {
            mmap: Some(false),
            ..Default::default()
        };
        let args = override_args(&ov, &[], &LineCaps { load_mode_v2: true, supports_serve: false, specs: Vec::new() });
        assert_eq!(args, vec!["--load-mode", "none"]);
    }

    #[test]
    fn line_args_win_over_overrides() {
        let ov = ModelOverride {
            gpu_layers: Some(99),
            context: Some(4096),
            ..Default::default()
        };
        let line_args = vec!["-ngl".to_string(), "10".to_string()];
        let args = override_args(&ov, &line_args, &LineCaps { load_mode_v2: false, supports_serve: false, specs: Vec::new() });
        // -ngl 被线路参数占用，不再重复；上下文仍然生效
        assert_eq!(args, vec!["-c", "4096"]);
    }

    #[test]
    fn alias_dedupes_short_and_long() {
        assert!(same_param("-c", "ctx-size"));
        assert!(same_param("--ngl", "n-gpu-layers"));
        assert!(!same_param("--threads", "batch-size"));
    }
}
