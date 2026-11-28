#![cfg_attr(windows, windows_subsystem = "windows")]

mod cli;
mod cli_spec;
mod config;
mod download;
mod gui;
mod plugin;
mod proxy;
mod runner;
mod scan;
mod schedule;
mod server;
mod theme;
mod tool;
mod ui;
mod update;
mod workspace;

use config::Config;
use runner::Launcher;
use std::path::Path;
use std::process::Command;
use std::sync::{Arc, Mutex};
use tiny_http::{Method, Request, Response};

fn human(n: u64) -> String {
    let gb = n as f64 / 1024.0 / 1024.0 / 1024.0;
    if gb >= 1.0 {
        format!("{gb:.2} GB")
    } else {
        format!("{:.0} MB", n as f64 / 1024.0 / 1024.0)
    }
}

fn cmd_list(cfg: &Config) {
    let models = scan::scan(&cfg.model_dirs);
    let mut counts: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for m in &models {
        *counts.entry(cfg.line_for(&m.id)).or_insert(0) += 1;
    }

    println!("线路（默认: {}）", cfg.default_line);
    if cfg.lines.is_empty() {
        println!("  （空，用 `llmS add <名字> <exe路径>` 添加）");
    }
    for l in &cfg.lines {
        let exists = Path::new(&l.exe).is_file();
        let size = std::fs::metadata(&l.exe).map(|m| m.len()).unwrap_or(0);
        let mark = if l.name == cfg.default_line { "*" } else { " " };
        println!(
            "  {mark} {:<14} {}  {}  {} 个模型{}",
            l.name,
            if exists { human(size) } else { "缺失".to_string() },
            if l.subcommand.is_empty() {
                "直接".to_string()
            } else {
                format!("子命令 {}", l.subcommand)
            },
            counts.get(&l.name).copied().unwrap_or(0),
            if exists { "" } else { "  <-- 文件不存在" }
        );
        println!("      {}", l.exe);
    }

    println!();
    println!("模型（{} 个）", models.len());
    for m in &models {
        println!(
            "  {:<46} {:>9}  -> {}",
            m.id,
            human(m.size),
            cfg.line_for(&m.id)
        );
    }
}

fn cmd_add(args: &[String]) {
    let mut cfg = Config::load();
    if args.len() < 2 {
        eprintln!("用法: llmS add <名字> <llama.exe 路径> [--sub serve] [--arg --jinja] [--note 说明]");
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

fn cmd_remove(args: &[String]) {
    let mut cfg = Config::load();
    let Some(name) = args.first() else {
        eprintln!("用法: llmS remove <名字>");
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
        cfg.default_line = cfg.lines.first().map(|l| l.name.clone()).unwrap_or_default();
    }
    match cfg.save() {
        Ok(_) => println!("已删除线路 {name}（不影响磁盘上的文件）"),
        Err(e) => eprintln!("保存失败: {e}"),
    }
}

fn cmd_bind(args: &[String]) {
    let mut cfg = Config::load();
    if args.len() < 2 {
        eprintln!("用法: llmS bind <模型id> <线路名>");
        return;
    }
    let model = args[0].to_lowercase();
    let line = args[1].clone();
    if cfg.line(&line).is_none() {
        eprintln!("没有这条线路: {line}");
        return;
    }
    cfg.bindings.insert(model.clone(), line.clone());
    match cfg.save() {
        Ok(_) => println!("{model} -> {line}"),
        Err(e) => eprintln!("保存失败: {e}"),
    }
}

fn cmd_unbind(args: &[String]) {
    let mut cfg = Config::load();
    let Some(model) = args.first() else {
        eprintln!("用法: llmS unbind <模型id>");
        return;
    };
    cfg.bindings.remove(&model.to_lowercase());
    match cfg.save() {
        Ok(_) => println!("已解除绑定 {model}"),
        Err(e) => eprintln!("保存失败: {e}"),
    }
}

fn cmd_scan(cfg: &Config) {
    let models = scan::scan(&cfg.model_dirs);
    println!("扫描目录:");
    for d in &cfg.model_dirs {
        println!("  {d} {}", if Path::new(d).is_dir() { "" } else { "(不存在)" });
    }
    println!("\n发现 {} 个模型", models.len());
    for m in &models {
        println!("  {:<46} {:>9}", m.id, human(m.size));
    }
}

/// 网页首页 "/" 由本包装路由；其余请求全部交给共用的转发层（server.rs）。
fn handle(req: Request, launcher: Arc<Mutex<Launcher>>) {
    let path = req.url().split('?').next().unwrap_or("/").to_string();
    if req.method() == &Method::Get && path == "/" {
        let mut r = Response::from_string(ui::PAGE)
            .with_header(server::ctype("text/html; charset=utf-8"));
        server::add_cors(&mut r);
        let _ = req.respond(r);
        return;
    }
    server::handle(req, launcher);
}

/// 找另一个正在跑的 llmS GUI 实例（有主窗口的本 exe 进程），返回其 PID。
#[cfg(windows)]
fn find_running_gui() -> Option<u32> {
    use std::os::windows::process::CommandExt;
    let me = std::process::id();
    let exe = std::env::current_exe().ok()?;
    // 匹配任意 llmS 变体（llmS.exe / llamaline.exe 是同一个程序的两个副本），
    // 否则装了两份 exe 时，双击另一个名字照样撞端口。
    let out = Command::new("tasklist")
        .args(["/FO", "CSV", "/NH"])
        .creation_flags(0x0800_0000)
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    for l in text.lines() {
        let cols: Vec<&str> = l.split("\",\"").collect();
        if cols.len() < 2 {
            continue;
        }
        let name = cols[0].trim_start_matches('"');
        let pid: u32 = match cols[1].trim().trim_end_matches('"').parse() {
            Ok(v) => v,
            Err(_) => continue,
        };
        let is_our_family = name.eq_ignore_ascii_case("llmS.exe")
            || name.eq_ignore_ascii_case("llamaline.exe");
        let is_self_exe = name.eq_ignore_ascii_case(
            &exe.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default(),
        );
        if pid != me && (is_our_family || is_self_exe) {
            return Some(pid);
        }
    }
    None
}

/// 把已有实例的窗口还原并带到前台（找不到窗口就静默放弃）。
#[cfg(windows)]
fn bring_to_front(pid: u32) {
    use std::os::windows::process::CommandExt;
    let _ = Command::new("powershell")
        .args([
            "-NoProfile",
            "-WindowStyle",
            "Hidden",
            "-Command",
            &format!(
                "Add-Type -Namespace W -Name N -MemberDefinition '[DllImport(\"user32.dll\")] public static extern bool ShowWindowAsync(IntPtr h,int c); [DllImport(\"user32.dll\")] public static extern bool SetForegroundWindow(IntPtr h);'; $p=Get-Process -Id {pid} -ErrorAction Stop; if($p.MainWindowHandle -ne 0){{ [W.N]::ShowWindowAsync($p.MainWindowHandle,9)|Out-Null; [W.N]::SetForegroundWindow($p.MainWindowHandle)|Out-Null }}"
            ),
        ])
        .creation_flags(0x0800_0000)
        .spawn();
}

fn run_gui(cfg: &Config) -> Result<(), String> {
    // 先看是否已有实例在跑（GUI 双击很容易连开两个）：在就直接把旧窗口带到前台，
    // 而不是弹「端口被占用」的错误框。
    if let Some(p) = find_running_gui() {
        if p != std::process::id() {
            #[cfg(windows)]
            bring_to_front(p);
            return Ok(());
        }
    }
    let stale = runner::kill_stale();
    if stale > 0 {
        eprintln!("已清理上次遗留的 {stale} 个后端进程");
    }
    let port = cfg.port;
    let server = match server::bind_server(port) {
        Ok(s) => s,
        Err(e) => {
            // GUI 子系统没有控制台，用系统弹窗把原因说清楚
            rfd::MessageDialog::new()
                .set_level(rfd::MessageLevel::Error)
                .set_title("llmS 无法启动")
                .set_description(format!(
                    "{e}\n\n请关闭占用 {port} 端口的程序，或修改 {} 里的 port。",
                    config::config_path().display()
                ))
                .show();
            return Err(e);
        }
    };
    let launcher = Arc::new(Mutex::new(Launcher::default()));
    let l2 = launcher.clone();
    std::thread::spawn(move || server::serve_loop(server, l2, handle));
    let r = gui::run(port, launcher.clone());
    // 关窗口后收尾：杀掉本次启动、还留在后台的后端
    runner::kill_stale();
    // 同时清掉本进程内存里登记的后端，避免把还在跑的进程留在那
    launcher.lock().unwrap().stop_all();
    r
}

fn cmd_serve(cfg: &Config, args: &[String]) -> Result<(), String> {
    let mut port = cfg.port;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--port" if i + 1 < args.len() => {
                port = args[i + 1]
                    .parse::<u16>()
                    .map_err(|_| format!("无效端口: {}", args[i + 1]))?;
                i += 2;
            }
            other => return Err(format!("未知参数: {other}（用法: llmS serve [--port <n>]）")),
        }
    }

    let stale = runner::kill_stale();
    if stale > 0 {
        println!("已清理上次遗留的 {stale} 个后端进程");
    }
    let server = server::bind_server(port)?;
    let addr = format!("127.0.0.1:{port}");
    println!("llmS 已启动");
    println!("  端点  http://{addr}/v1");
    println!("  界面  http://{addr}/");
    println!("  默认线路  {}", cfg.default_line);
    println!("  Ctrl+C 退出（子进程会自动结束）");

    let launcher = Arc::new(Mutex::new(Launcher::default()));
    server::serve_loop(server, launcher, handle);
    Ok(())
}

#[cfg(windows)]
extern "system" {
    fn SetConsoleOutputCP(code_page: u32) -> i32;
    fn SetConsoleCP(code_page: u32) -> i32;
    fn AttachConsole(dw_process_id: u32) -> i32;
    fn AllocConsole() -> i32;
    fn SetProcessDpiAwarenessContext(value: isize) -> i32;
    fn SetProcessDPIAware() -> i32;
}

fn main() {
    // GNU 构建没有自带 manifest，Windows 会把窗口按位图拉伸（看起来又糊又大）。
    // 在创建窗口前声明 Per-Monitor V2 DPI 感知，让 egui 拿到真实缩放。
    #[cfg(windows)]
    unsafe {
        if SetProcessDpiAwarenessContext(-4) == 0 {
            let _ = SetProcessDPIAware();
        }
    }

    let args: Vec<String> = std::env::args().skip(1).collect();

    // 这个 exe 是 GUI 子系统（双击不弹黑框）。从命令行带参数启动时要主动
    // 接到父控制台上，否则没有任何输出，Ctrl+C 也收不到。
    #[cfg(windows)]
    if !args.is_empty() {
        unsafe {
            if AttachConsole(0xFFFF_FFFF) == 0 {
                let _ = AllocConsole();
            }
        }
    }

    // 控制台默认是 GBK(936)，程序输出 UTF-8，不改这个CP就是乱码。
    #[cfg(windows)]
    unsafe {
        SetConsoleOutputCP(65001);
        SetConsoleCP(65001);
    }

    let cfg = Config::load();

    // llmS 新增的 CLI 子命令（models/chat/sessions/session/lines/line/version）。
    // 未命中再走下面的原有 match，保证原命令行为不变。
    if cli::dispatch(&args, &cfg) {
        return;
    }

    let result = match args.first().map(|s| s.as_str()) {
        Some("list") => {
            cmd_list(&cfg);
            Ok(())
        }
        Some("gui") => run_gui(&cfg),
        Some("add") => {
            cmd_add(&args[1..]);
            Ok(())
        }
        Some("remove") => {
            cmd_remove(&args[1..]);
            Ok(())
        }
        Some("bind") => {
            cmd_bind(&args[1..]);
            Ok(())
        }
        Some("unbind") => {
            cmd_unbind(&args[1..]);
            Ok(())
        }
        Some("scan") => {
            cmd_scan(&cfg);
            Ok(())
        }
        Some("serve") => cmd_serve(&cfg, &args[1..]),
        Some("stop") => {
            let n = runner::kill_stale();
            println!("已结束 {n} 个后端进程");
            Ok(())
        }
        Some("probe") => {
            // 从每个模型 GGUF 内嵌模板探测思考控制类型
            let models = scan::scan(&cfg.model_dirs);
            for m in &models {
                let kind = match m.think {
                    scan::ThinkKind::Effort => "reasoning_effort",
                    scan::ThinkKind::Toggle => "enable_thinking",
                    scan::ThinkKind::None => "（模板无思考开关）",
                };
                println!("{:<42} {}", m.id, kind);
            }
            Ok(())
        }
        None => run_gui(&cfg),
        Some("init") => match cfg.save() {
            Ok(_) => {
                println!("已写入 {}", config::config_path().display());
                Ok(())
            }
            Err(e) => Err(e),
        },
        Some("help") | Some("-h") | Some("--help") => {
            println!(
                "llmS —— 多线路 llama.cpp 管理器（无参数时启动图形界面）\n\n\
                 用法:\n  \
                 llmS gui                          启动图形界面\n  \
                 llmS list                         列出线路与模型绑定\n  \
                 llmS models                       列出模型（大小、绑定线路、参数覆盖）\n  \
                 llmS lines                        列出线路与后端运行状态\n  \
                 llmS add <名字> <exe> [--sub serve] [--arg 参数] [--note 备注]\n  \
                 llmS line add <名字> <exe> [...]  同 add\n  \
                 llmS remove <名字>（或 line rm）   删除线路登记\n  \
                 llmS bind <模型id> <线路名>        指定模型走哪条线\n  \
                 llmS unbind <模型id>              解除模型绑定\n  \
                 llmS scan                         扫描模型目录\n  \
                 llmS probe                        探测各模型的思考控制类型\n  \
                 llmS serve [--port <n>]           启动路由服务与网页界面\n  \
                 llmS stop                         结束遗留的后端进程\n  \
                 llmS chat <消息...>               单轮对话（--model <id> --system <文本> --port <n>）\n  \
                 llmS chat repl [--model <id>]     交互式多轮对话（/exit /reset /model <id>）\n  \
                 llmS sessions                     列出历史会话\n  \
                 llmS session show <id前缀>        查看会话全文\n  \
                 llmS session rm <id前缀>          删除会话\n  \
                 llmS init                         写出默认配置\n  \
                 llmS version                      版本信息\n\n\
                 配置: {}",
                config::config_path().display()
            );
            Ok(())
        }
        Some(other) => {
            eprintln!("未知命令: {other}   （llmS help）");
            std::process::exit(2);
        }
    };

    if let Err(e) = result {
        // GUI 子系统没有控制台，错误写到文件而不是 stdout
        let p = config::home().join("last-error.txt");
        let _ = std::fs::write(&p, format!("{e}"));
        std::process::exit(1);
    }
}
