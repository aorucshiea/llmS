use eframe::egui;
use egui::{
    Align, Align2, Color32, CornerRadius, FontFamily, FontId, Id, Layout, Margin, Pos2, Rect,
    RichText, Sense, Stroke, StrokeKind, Vec2,
};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::config::{Config, Line, ModelOverride};
use crate::plugin::{PluginEntry, Registry};
use crate::proxy::Ev;
use crate::runner::{self, Launcher};
use crate::scan::{self, Model};
use crate::theme::{self, Icon, Pal};

const CHAT_W: f32 = 768.0;
const SIDEBAR_W: f32 = 288.0;

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct Msg {
    from_user: bool,
    text: String,
    #[serde(default)]
    reasoning: String,
    #[serde(default)]
    tokens: usize,
    #[serde(default)]
    secs: f64,
    /// 等待首个 token 的耗时（prefill），生成时长 = secs - first_secs
    #[serde(default)]
    first_secs: f64,
    /// 本轮请求的输入 token（来自 usage；0 = 未知）
    #[serde(default)]
    prompt_tokens: usize,
    #[serde(default)]
    images: Vec<String>,
    #[serde(default)]
    finished_at: u64,
    /// 本条消息开始生成的时间戳（流式计时用）
    #[serde(default)]
    started_at: u64,
    /// 收到首个 token（正文或思考）的时刻。在此之前模型还在 prefill，
    /// 不能显示「思考中」——只有真的开始吐推理 token 才算思考。
    #[serde(default)]
    think_started_at: u64,
    /// assistant 消息上的工具调用（模型请求执行）
    #[serde(default)]
    tool_calls: Vec<crate::proxy::ToolCall>,
    /// 非空 = 这条是工具结果，对应 assistant 的 tool_call_id
    #[serde(default)]
    tool_call_id: String,
    #[serde(default)]
    tool_name: String,
    #[serde(skip)]
    streaming: bool,
}

impl Msg {
    /// 纯生成时长（去掉等待首个 token 的 prefill 时间）
    fn gen_secs(&self) -> f64 {
        (self.secs - self.first_secs).max(0.01)
    }
}

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn base64(data: &[u8]) -> String {
    let mut s = String::with_capacity((data.len() + 2) / 3 * 4);
    for c in data.chunks(3) {
        let b1 = *c.get(1).unwrap_or(&0) as u32;
        let b2 = *c.get(2).unwrap_or(&0) as u32;
        let n = ((c[0] as u32) << 16) | (b1 << 8) | b2;
        s.push(B64[((n >> 18) & 63) as usize] as char);
        s.push(B64[((n >> 12) & 63) as usize] as char);
        s.push(if c.len() > 1 { B64[((n >> 6) & 63) as usize] as char } else { '=' });
        s.push(if c.len() > 2 { B64[(n & 63) as usize] as char } else { '=' });
    }
    s
}

fn mime_of(path: &str) -> &'static str {
    let p = path.to_lowercase();
    if p.ends_with(".png") {
        "image/png"
    } else if p.ends_with(".webp") {
        "image/webp"
    } else if p.ends_with(".bmp") {
        "image/bmp"
    } else {
        "image/jpeg"
    }
}

fn is_image(path: &str) -> bool {
    let p = path.to_lowercase();
    p.ends_with(".png") || p.ends_with(".jpg") || p.ends_with(".jpeg") || p.ends_with(".webp") || p.ends_with(".bmp")
}

fn image_part(path: &str) -> Option<serde_json::Value> {
    let bytes = std::fs::read(path).ok()?;
    Some(serde_json::json!({
        "type": "image_url",
        "image_url": { "url": format!("data:{};base64,{}", mime_of(path), base64(&bytes)) }
    }))
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct Conv {
    id: String,
    title: String,
    model: String,
    #[serde(default)]
    workspace_id: String,
    #[serde(default)]
    updated: u64,
    msgs: Vec<Msg>,
}

impl Conv {
    fn new() -> Self {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default();
        Conv {
            id: format!("{}-{:09}", now.as_millis(), now.subsec_nanos()),
            title: "新对话".into(),
            model: String::new(),
            workspace_id: String::new(),
            updated: 0,
            msgs: Vec::new(),
        }
    }
}

fn chats_dir() -> PathBuf {
    let h = std::env::var("USERPROFILE").unwrap_or_else(|_| ".".into());
    PathBuf::from(h).join(".llama").join("chats")
}

fn load_convs() -> Vec<Conv> {
    let dir = chats_dir();
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().map(|x| x == "json").unwrap_or(false) {
                if let Ok(s) = std::fs::read_to_string(&p) {
                    if let Ok(c) = serde_json::from_str::<Conv>(&s) {
                        out.push(c);
                    }
                }
            }
        }
    }
    out.sort_by(|a, b| b.updated.cmp(&a.updated));
    out
}

fn save_conv(c: &Conv) {
    let dir = chats_dir();
    let _ = std::fs::create_dir_all(&dir);
    if let Ok(s) = serde_json::to_string_pretty(c) {
        let _ = std::fs::write(dir.join(format!("{}.json", c.id)), s);
    }
}

fn delete_conv(id: &str) {
    let _ = std::fs::remove_file(chats_dir().join(format!("{id}.json")));
}

struct Params {
    system: String,

    // 采样
    temperature: f32,
    top_k: i32,
    top_p: f32,
    min_p: f32,
    typical_p: f32,
    top_n_sigma: f32,
    xtc_probability: f32,
    xtc_threshold: f32,

    // 惩罚与重复
    repeat_last_n: i32,
    repeat_penalty: f32,
    presence_penalty: f32,
    frequency_penalty: f32,

    // DRY 防重复
    dry_multiplier: f32,
    dry_base: f32,
    dry_allowed_length: i32,
    dry_penalty_last_n: i32,

    // 动态温度 / Mirostat / adaptive-p
    dynatemp_range: f32,
    dynatemp_exp: f32,
    mirostat: i32,
    mirostat_lr: f32,
    mirostat_ent: f32,
    adaptive_target: f32,
    adaptive_decay: f32,

    // 采样器链与随机性
    seed: i64,
    samplers: String,
    ignore_eos: bool,
    max_tokens: i32,

    // 推理与上下文
    reasoning: bool,
    /// 推理强度：0=minimal 1=low 2=medium 3=high 4=xhigh 5=默认（不发送）
    effort: u8,
    reasoning_format_none: bool,
    send_reasoning_context: bool,

    // 自定义请求体（grammar / json_schema 等）
    custom_json: String,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            system: String::new(),
            temperature: 0.80,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            typical_p: 1.0,
            top_n_sigma: -1.0,
            xtc_probability: 0.0,
            xtc_threshold: 0.1,
            repeat_last_n: 64,
            repeat_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            dry_multiplier: 0.0,
            dry_base: 1.75,
            dry_allowed_length: 2,
            dry_penalty_last_n: 64,
            dynatemp_range: 0.0,
            dynatemp_exp: 1.0,
            mirostat: 0,
            mirostat_lr: 0.1,
            mirostat_ent: 5.0,
            adaptive_target: -1.0,
            adaptive_decay: 0.9,
            seed: -1,
            samplers: "penalties;dry;top_n_sigma;top_k;typ_p;top_p;min_p;xtc;temperature".into(),
            ignore_eos: false,
            max_tokens: 2048,
            reasoning: true,
            effort: 5,
            reasoning_format_none: false,
            send_reasoning_context: false,
            custom_json: String::new(),
        }
    }
}

/// 把采样/惩罚参数转成 llama-server OAI 请求体字段（键名与 llama.cpp 一致）
fn sampling_json(p: &Params) -> serde_json::Map<String, serde_json::Value> {
    use serde_json::json;
    // f32 直接升 f64 会带出 0.800000011920929 这类尾数，按 6 位小数收敛，请求体更干净
    let f = |v: f32| json!(((v as f64) * 1e6).round() / 1e6);
    let mut m = serde_json::Map::new();
    // 采样
    m.insert("temperature".into(), f(p.temperature));
    m.insert("top_k".into(), json!(p.top_k));
    m.insert("top_p".into(), f(p.top_p));
    m.insert("min_p".into(), f(p.min_p));
    m.insert("typical_p".into(), f(p.typical_p));
    m.insert("top_n_sigma".into(), f(p.top_n_sigma));
    m.insert("xtc_probability".into(), f(p.xtc_probability));
    m.insert("xtc_threshold".into(), f(p.xtc_threshold));
    // 惩罚与重复
    m.insert("repeat_last_n".into(), json!(p.repeat_last_n));
    m.insert("repeat_penalty".into(), f(p.repeat_penalty));
    m.insert("presence_penalty".into(), f(p.presence_penalty));
    m.insert("frequency_penalty".into(), f(p.frequency_penalty));
    // DRY
    m.insert("dry_multiplier".into(), f(p.dry_multiplier));
    m.insert("dry_base".into(), f(p.dry_base));
    m.insert("dry_allowed_length".into(), json!(p.dry_allowed_length));
    m.insert("dry_penalty_last_n".into(), json!(p.dry_penalty_last_n));
    // 动态温度 / Mirostat / adaptive-p（注意 mirostat_ent→mirostat_tau，mirostat_lr→mirostat_eta）
    m.insert("dynatemp_range".into(), f(p.dynatemp_range));
    m.insert("dynatemp_exponent".into(), f(p.dynatemp_exp));
    m.insert("mirostat".into(), json!(p.mirostat));
    m.insert("mirostat_tau".into(), f(p.mirostat_ent));
    m.insert("mirostat_eta".into(), f(p.mirostat_lr));
    m.insert("adaptive_target".into(), f(p.adaptive_target));
    m.insert("adaptive_decay".into(), f(p.adaptive_decay));
    // 采样器链与随机性
    m.insert("seed".into(), json!(p.seed));
    m.insert(
        "samplers".into(),
        serde_json::Value::Array(
            p.samplers
                .split(';')
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .map(|s| serde_json::Value::String(s.to_string()))
                .collect(),
        ),
    );
    m.insert("ignore_eos".into(), json!(p.ignore_eos));
    m
}

/// 把自定义 JSON 对象的键逐个覆盖进请求体；解析失败或不是对象时静默忽略。
fn merge_custom_json(body: &mut serde_json::Value, text: &str) {
    let text = text.trim();
    if text.is_empty() {
        return;
    }
    let Ok(serde_json::Value::Object(m)) = serde_json::from_str::<serde_json::Value>(text) else {
        return;
    };
    for (k, v) in m {
        body[k] = v;
    }
}

struct Pending {
    rx: Receiver<Ev>,
    cancel: Arc<AtomicBool>,
    conv_id: String,
    model: String,
}

/// 等待用户批准的一批工具调用
#[derive(Clone)]
struct ToolApproval {
    conv_id: String,
    model_id: String,
    calls: Vec<crate::proxy::ToolCall>,
}

/// 一次对话里最多连续执行的工具轮数，防止模型来回死循环
const MAX_TOOL_ROUNDS: usize = 8;

const HF_OFFICIAL: &str = "https://huggingface.co";
const HF_MIRROR: &str = "https://hf-mirror.com";

/// Hugging Face 模型下载弹窗状态
struct ModelDownload {
    mirror: bool,
    query: String,
    /// relevance / downloads / recent
    sort: String,
    hits: Vec<crate::download::Hit>,
    search_rx: Option<Receiver<Result<Vec<crate::download::Hit>, String>>>,
    repo: String,
    files: Vec<crate::download::FileEntry>,
    files_rx: Option<Receiver<(String, Result<Vec<crate::download::FileEntry>, String>)>>,
    dl: Option<ActiveDownload>,
    save_dir: PathBuf,
    msg: Option<String>,
}

struct ActiveDownload {
    dest: PathBuf,
    part: PathBuf,
    child: std::process::Child,
    total: u64,
    started: std::time::Instant,
}

/// 待发送队列的一条消息（生成期间用户继续输入时排队）
struct QueuedMsg {
    text: String,
    images: Vec<String>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SettingsTab {
    General,
    Display,
    Runtime,
    Models,
    Sampling,
    Transfer,
    About,
}

/// 主区域页面。
#[derive(Clone, Copy, PartialEq, Eq)]
enum Page {
    Chat,
    Library,
    Server,
    Plugins,
    Automations,
    Workspaces,
}

/// 自动化任务编辑器
#[derive(Clone)]
struct SchedEditor {
    original: Option<String>,
    name: String,
    prompt: String,
    model: String,
    kind: String,
    minutes: u32,
    hour: u32,
    minute: u32,
    weekday: u32,
    cron: String,
    at: String,
}

impl SchedEditor {
    fn blank() -> Self {
        SchedEditor {
            original: None,
            name: String::new(),
            prompt: String::new(),
            model: String::new(),
            kind: "daily".into(),
            minutes: 30,
            hour: 9,
            minute: 0,
            weekday: 0,
            cron: "0 9 * * *".into(),
            at: String::new(),
        }
    }

    fn from_schedule(s: &crate::schedule::Schedule) -> Self {
        SchedEditor {
            original: Some(s.id.clone()),
            name: s.name.clone(),
            prompt: s.prompt.clone(),
            model: s.model.clone(),
            kind: s.timing.kind.clone(),
            minutes: s.timing.minutes,
            hour: s.timing.hour,
            minute: s.timing.minute,
            weekday: s.timing.weekday,
            cron: s.timing.cron.clone(),
            at: s.timing.at.clone(),
        }
    }
}

/// 聊天主区视图：对话 / 轨迹（DSH 式双视图）
#[derive(Clone, Copy, PartialEq, Eq)]
enum ChatView {
    Dialog,
    Trace,
}

/// 线路编辑器（新增/编辑共用）。
struct LineEditor {
    original: Option<String>,
    name: String,
    exe: String,
    subcommand: String,
    args: String,
    note: String,
}

/// 单个模型的加载参数草稿。
struct ParamsEditor {
    model: String,
    ov: ModelOverride,
    line: String,
    show_all_params: bool,
}

/// 「加载模型」确认弹窗的状态（LM Studio 式：先确认参数再加载）
struct LoadDialog {
    model_idx: usize,
    line: String,
    context: u32,
    gpu_layers: i32,
    threads: u32,
    kv_q8: bool,
    mmap_off: bool,
    /// 该模型已保存的其余启动参数（--help 探测表里的项，如 n-cpu-moe）。
    /// 弹窗必须原样带上，确认时写回，否则会把用户之前配的参数吃掉。
    extra: std::collections::BTreeMap<String, String>,
    /// 展开完整参数表（常用白名单之外的全部 llama.cpp 参数）
    show_all: bool,
    /// 记住该模型的这些参数（写入 model_overrides）
    remember: bool,
}

/// 侧栏里的一个会话条目（预先抽出来，避免渲染时借用冲突）。
struct SSession {
    idx: usize,
    title: String,
    updated: u64,
    tokens: usize,
    streaming: bool,
}

/// 侧栏里的模型分组。
struct SGroup {
    id: String,
    model_idx: Option<usize>,
    line: String,
    config: String,
    loaded: bool,
    loading: bool,
    port: Option<u16>,
    can_load: bool,
    sessions: Vec<SSession>,
}

pub struct App {
    cfg: Config,
    models: Vec<Model>,
    /// 后台扫描接收端
    scan_rx: Option<Receiver<Vec<crate::scan::Model>>>,
    /// 首次扫描尚未完成（显示占位）
    scanning: bool,
    filter: String,
    session_filter: String,
    search_open: bool,
    selected: Option<usize>,
    convs: Vec<Conv>,
    active: usize,
    renaming: Option<(usize, String)>,
    rename_fresh: bool,
    input: String,
    attached: Vec<String>,
    pending: Option<Pending>,
    port: u16,
    topmost: bool,
    dark: bool,
    params: Params,
    auto_title: bool,
    settings_open: bool,
    settings_tab: SettingsTab,
    confirm_delete: Option<usize>,
    confirm_conv: Option<usize>,
    thumbs: HashMap<String, Option<egui::TextureHandle>>,
    preview: Option<String>,
    preview_tex: Option<(String, egui::TextureHandle)>,
    toast: Option<(String, f64)>,
    /// 最近一次完整错误文本（加载失败等），供错误详情面板查看
    error_log: Option<String>,
    /// 错误详情面板是否打开
    error_panel: bool,
    caption_ok: bool,
    focus_composer: bool,
    focus_search: bool,
    sidebar_open: bool,
    model_menu: Option<Pos2>,
    model_menu_opened: f64,
    think_menu: Option<Pos2>,
    think_menu_opened: f64,
    /// 当前线路 exe 从 --help 探测到的启动参数表（驱动加载参数页）
    param_specs: Vec<crate::cli_spec::ParamSpec>,
    /// exe 路径 -> 已探测到的参数表（后台探测，不阻塞 UI）
    specs_cache: std::collections::HashMap<String, Vec<crate::cli_spec::ParamSpec>>,
    /// 参数表探测结果接收端：(exe, specs)
    specs_rx: Option<Receiver<(String, Vec<crate::cli_spec::ParamSpec>)>>,
    /// 已经发起过探测的 exe，避免重复
    specs_probed: std::collections::HashSet<String>,
    model_filter: String,
    window_clamped: bool,
    narrow_mode: bool,
    sidebar_overlay_opened: f64,
    fit_zoom_done: bool,
    // 页面与本机运行时
    page: Page,
    launcher: Arc<Mutex<Launcher>>,
    lib_filter: String,
    versions: HashMap<String, String>,
    version_rx: Option<Receiver<(String, String)>>,
    line_editor: Option<LineEditor>,
    line_delete: Option<String>,
    params_editor: Option<ParamsEditor>,
    /// 「加载模型」确认弹窗（LM Studio 式）
    load_dialog: Option<LoadDialog>,
    server_log_line: String,
    log_cache: Option<(String, f64, String)>,
    /// 侧栏模型分组是否展开（缺省按会话/选中/已加载决定）
    model_fold: HashMap<String, bool>,
    /// 正在通过侧栏直接加载的模型 id
    loading_model: Option<String>,
    load_rx: Option<Receiver<(String, Result<u16, String>)>>,
    /// 当前进程里活着的后端：(线路, 端口, 模型路径)
    backends: Vec<(String, u16, String)>,
    /// 下一次渲染时把某个模型分组滚到可见位置
    scroll_to_group: Option<String>,
    /// 当前聊天视图（对话/轨迹）
    chat_view: ChatView,
    /// 鼠标悬停的消息（会话 id, 消息序号），用于显示操作栏
    hover_msg: Option<(String, usize)>,
    /// 底部统计详情面板是否打开
    stats_panel_open: bool,
    /// 待发送队列（生成期间排队的消息，无限条）
    queue: Vec<QueuedMsg>,
    /// 跳到第几条消息（会话 id, 消息序号），chat_body 同帧消费
    jump_msg: Option<(String, usize)>,
    /// 回到底部请求，chat_body 同帧消费
    jump_bottom: bool,
    /// 插件注册表（%USERPROFILE%\.llama\plugins.json）
    plugins: Vec<PluginEntry>,
    /// 正在测试启动的插件：(id, 后台结果)
    plugin_probe_rx: Option<(String, Receiver<crate::plugin::Probe>)>,
    /// 测试启动日志面板：(插件名, 日志行, 是否通过)
    plugin_log: Option<(String, Vec<String>, bool)>,
    /// 插件目录里的清单缓存（读失败存 None）
    plugin_meta: HashMap<String, Option<crate::plugin::PluginManifest>>,
    /// 当前可用工具（插件 + MCP）
    tool_defs: Vec<crate::tool::ToolDef>,
    /// 常驻工具进程集合（后台加载）
    tool_host: Option<Arc<Mutex<crate::tool::Host>>>,
    /// 工具清单加载接收端
    tool_load_rx: Option<Receiver<Arc<Mutex<crate::tool::Host>>>>,
    /// 「始终允许」的工具审批记录
    tool_perm: crate::tool::Permissions,
    /// 当前对话已连续执行的工具轮数
    tool_round: usize,
    /// 等待用户批准的工具调用
    tool_approval: Option<ToolApproval>,
    /// 后台执行中的工具：(会话 id, 模型 id, 结果)
    tool_run_rx: Option<(String, String, Receiver<Vec<Result<String, String>>>)>,
    /// 自动化任务
    schedules: Vec<crate::schedule::Schedule>,
    /// 任务编辑器（新建/编辑）
    sched_editor: Option<SchedEditor>,
    /// 展开运行历史的任务 id
    sched_history_open: Option<String>,
    /// 上次调度检查的 UI 时间
    last_sched_tick: f64,
    /// 工作区（项目目录 + 会话归属）
    workspaces: Vec<crate::workspace::Workspace>,
    /// 当前工作区 id，空 = 全部会话
    current_ws: String,
    /// 模型下载弹窗
    model_dl: Option<ModelDownload>,
    /// 检查更新
    update_rx: Option<Receiver<Result<crate::update::Release, String>>>,
    update_info: Option<crate::update::Release>,
    update_msg: Option<(bool, String)>,
    update_dl: Option<ActiveDownload>,
    update_ready: Option<PathBuf>,
    // 无界面截图模式（用于验证）
    shot_path: Option<String>,
    shot_frames: u32,
    shot_taken: bool,
}

impl App {
    fn cur(&self) -> &Conv {
        &self.convs[self.active.min(self.convs.len() - 1)]
    }
    fn cur_mut(&mut self) -> &mut Conv {
        let i = self.active.min(self.convs.len() - 1);
        &mut self.convs[i]
    }
}

// ---------------------------------------------------------------------------
// 基础部件
// ---------------------------------------------------------------------------

fn ghost_icon(ui: &mut egui::Ui, p: &Pal, icon: Icon, tip: &str) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(32.0), Sense::click());
    let h = ui.ctx().animate_bool_with_time(resp.id, resp.hovered(), 0.12);
    if h > 0.001 {
        ui.painter().rect_filled(rect, CornerRadius::same(8), theme::hover_fill(p.page, p, h));
    }
    theme::icon(
        ui.painter(),
        rect.shrink(8.0),
        icon,
        if resp.hovered() { p.text } else { p.muted },
    );
    resp.on_hover_text(tip)
}

fn ghost_row(ui: &mut egui::Ui, p: &Pal, icon: Icon, label: &str, active: bool) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 36.0), Sense::click());
    let h = ui.ctx().animate_bool_with_time(resp.id, resp.hovered() || active, 0.12);
    if active || h > 0.001 {
        ui.painter().rect_filled(
            rect,
            CornerRadius::same(8),
            if active { theme::row_fill(p) } else { theme::hover_fill(p.page, p, h) },
        );
    }
    theme::icon(
        ui.painter(),
        Rect::from_min_size(Pos2::new(rect.left() + 10.0, rect.center().y - 8.0), Vec2::splat(16.0)),
        icon,
        if active { p.text } else { p.muted },
    );
    ui.painter().text(
        Pos2::new(rect.left() + 34.0, rect.center().y),
        Align2::LEFT_CENTER,
        label,
        FontId::new(14.0, FontFamily::Proportional),
        if active { p.text } else { p.muted },
    );
    resp
}

fn status_pill(ui: &mut egui::Ui, p: &Pal, busy: bool, has_model: bool) -> egui::Response {
    let (lamp, label) = if busy {
        (p.info, "生成中")
    } else if has_model {
        (p.success, "就绪")
    } else {
        (p.warning, "选择模型")
    };
    let inner = egui::Frame::new()
        .fill(p.raised)
        .stroke(Stroke::new(1.0_f32, p.edge))
        .corner_radius(CornerRadius::same(14))
        .inner_margin(Margin::symmetric(11, 5))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let (r, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                ui.painter().circle_filled(r.center(), 3.5, lamp);
                ui.label(RichText::new(label).size(12.0).color(p.muted));
            });
        });
    inner.response.interact(Sense::click())
}

fn switch(ui: &mut egui::Ui, p: &Pal, on: &mut bool) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(34.0, 20.0), Sense::click());
    let t = ui.ctx().animate_bool_with_time(resp.id, *on, 0.12);
    let track = theme::mix(p.field, p.primary, t);
    ui.painter().rect_filled(rect, CornerRadius::same(10), track);
    if *on {
        ui.painter().rect_stroke(rect, CornerRadius::same(10), Stroke::new(1.0_f32, p.edge), StrokeKind::Inside);
    }
    let x = egui::lerp(rect.left() + 10.0..=rect.right() - 10.0, t);
    let thumb_off = theme::mix(p.field, p.text, 0.18);
    ui.painter().circle_filled(
        Pos2::new(x, rect.center().y),
        7.0,
        theme::mix(thumb_off, p.page, t),
    );
    if resp.clicked() {
        *on = !*on;
    }
    resp
}

fn field(ui: &mut egui::Ui, p: &Pal, text: &mut String, hint: &str, rows: usize) -> egui::Response {
    egui::Frame::new()
        .fill(p.field)
        .stroke(Stroke::new(1.0_f32, p.edge))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(10, 7))
        .show(ui, |ui| {
            ui.add(
                egui::TextEdit::multiline(text)
                    .frame(false)
                    .desired_rows(rows)
                    .desired_width(f32::INFINITY)
                    .hint_text(RichText::new(hint).size(13.0).color(p.dim)),
            )
        })
        .inner
}

fn section(ui: &mut egui::Ui, p: &Pal, title: &str) {
    ui.add_space(6.0);
    ui.label(RichText::new(title).font(theme::font_sb(18.0)).color(p.text));
    ui.add_space(2.0);
}

fn hint(ui: &mut egui::Ui, p: &Pal, text: &str) {
    ui.label(RichText::new(text).size(12.0).color(p.dim));
}

// ---------------------------------------------------------------------------
// Markdown
// ---------------------------------------------------------------------------

fn inline_job(text: &str, size: f32, p: &Pal) -> egui::text::LayoutJob {
    use egui::text::{LayoutJob, TextFormat};
    let base = TextFormat {
        font_id: FontId::new(size, FontFamily::Proportional),
        color: p.text,
        line_height: Some(size * 1.5),
        ..Default::default()
    };
    let bold = TextFormat {
        font_id: theme::font_sb(size),
        color: p.text,
        line_height: Some(size * 1.5),
        ..Default::default()
    };
    let code = TextFormat {
        font_id: FontId::new(size - 2.0, FontFamily::Monospace),
        color: p.text,
        background: p.code,
        line_height: Some(size * 1.45),
        ..Default::default()
    };
    let mut job = LayoutJob::default();
    job.wrap.break_anywhere = false;
    let mut buf = String::new();
    let mut is_bold = false;
    let mut is_code = false;
    let flush = |job: &mut LayoutJob, buf: &mut String, b: bool, c: bool| {
        if buf.is_empty() {
            return;
        }
        let fmt = if c {
            code.clone()
        } else if b {
            bold.clone()
        } else {
            base.clone()
        };
        job.append(buf, 0.0, fmt);
        buf.clear();
    };
    let mut it = text.char_indices().peekable();
    while let Some((i, ch)) = it.next() {
        if ch == '*' && text[i..].starts_with("**") {
            flush(&mut job, &mut buf, is_bold, is_code);
            is_bold = !is_bold;
            it.next();
        } else if ch == '`' {
            flush(&mut job, &mut buf, is_bold, is_code);
            is_code = !is_code;
        } else {
            buf.push(ch);
        }
    }
    flush(&mut job, &mut buf, is_bold, is_code);
    job
}

fn code_block(ui: &mut egui::Ui, p: &Pal, lang: &str, body: &str, copy_out: &mut Option<String>) {
    egui::Frame::new()
        .fill(p.code)
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(12, 8))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(RichText::new(if lang.is_empty() { "code" } else { lang }).size(12.0).color(p.dim));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui
                        .add(
                            egui::Button::new(RichText::new("复制").size(12.0).color(p.dim))
                                .fill(Color32::TRANSPARENT)
                                .stroke(Stroke::NONE),
                        )
                        .clicked()
                    {
                        *copy_out = Some(body.to_string());
                    }
                });
            });
            ui.add_space(2.0);
            ui.add(
                egui::Label::new(
                    RichText::new(body)
                        .size(14.0)
                        .family(FontFamily::Monospace)
                        .color(p.soft),
                )
                .wrap(),
            );
        });
    ui.add_space(10.0);
}

fn render_md(ui: &mut egui::Ui, text: &str, p: &Pal, copy_out: &mut Option<String>) {
    let mut in_code = false;
    let mut lang = String::new();
    let mut code = String::new();
    let mut para = String::new();
    let flush = |ui: &mut egui::Ui, para: &mut String| {
        let t = para.trim_end();
        if t.is_empty() {
            para.clear();
            return;
        }
        let mut job = inline_job(t, 16.0, p);
        job.wrap.max_width = ui.available_width();
        ui.add(egui::Label::new(job));
        para.clear();
        ui.add_space(10.0);
    };
    for raw in text.split_inclusive('\n') {
        let line = raw.trim_end_matches('\n');
        let t = line.trim_start();
        if t.starts_with("```") {
            if in_code {
                code_block(ui, p, &lang, code.trim_end(), copy_out);
                code.clear();
                lang.clear();
                in_code = false;
            } else {
                flush(ui, &mut para);
                lang = t.trim_start_matches('`').trim().to_string();
                in_code = true;
            }
            continue;
        }
        if in_code {
            code.push_str(line);
            code.push('\n');
            continue;
        }
        if t.is_empty() {
            flush(ui, &mut para);
            continue;
        }
        if let Some(rest) = t.strip_prefix("### ") {
            flush(ui, &mut para);
            ui.label(RichText::new(rest).font(theme::font_sb(17.0)).color(p.text));
            ui.add_space(4.0);
        } else if let Some(rest) = t.strip_prefix("## ") {
            flush(ui, &mut para);
            ui.label(RichText::new(rest).font(theme::font_sb(19.0)).color(p.text));
            ui.add_space(5.0);
        } else if let Some(rest) = t.strip_prefix("# ") {
            flush(ui, &mut para);
            ui.label(RichText::new(rest).font(theme::font_sb(21.0)).color(p.text));
            ui.add_space(6.0);
        } else if let Some(rest) = t.strip_prefix("> ") {
            flush(ui, &mut para);
            ui.horizontal_top(|ui| {
                let (r, _) = ui.allocate_exact_size(Vec2::new(2.0, 20.0), Sense::hover());
                ui.painter().rect_filled(r, CornerRadius::same(1), p.line);
                ui.add_space(8.0);
                let mut job = inline_job(rest, 15.0, p);
                job.wrap.max_width = ui.available_width();
                ui.add(egui::Label::new(job));
            });
            ui.add_space(6.0);
        } else if let Some(rest) = t.strip_prefix("- ").or_else(|| t.strip_prefix("* ")) {
            flush(ui, &mut para);
            ui.horizontal_top(|ui| {
                let (r, _) = ui.allocate_exact_size(Vec2::new(18.0, 24.0), Sense::hover());
                ui.painter().circle_filled(r.center(), 2.5, p.muted);
                let mut job = inline_job(rest, 16.0, p);
                job.wrap.max_width = ui.available_width();
                ui.add(egui::Label::new(job));
            });
            ui.add_space(3.0);
        } else if let Some(idx) = t.find(". ").filter(|i| t[..*i].chars().all(|c| c.is_ascii_digit()) && *i > 0) {
            flush(ui, &mut para);
            ui.horizontal_top(|ui| {
                ui.add_space(2.0);
                ui.label(RichText::new(&t[..idx + 1]).size(14.0).color(p.muted));
                let mut job = inline_job(&t[idx + 2..], 16.0, p);
                job.wrap.max_width = ui.available_width();
                ui.add(egui::Label::new(job));
            });
            ui.add_space(3.0);
        } else {
            if !para.is_empty() {
                para.push('\n');
            }
            para.push_str(line);
        }
    }
    if in_code && !code.trim().is_empty() {
        code_block(ui, p, &lang, code.trim_end(), copy_out);
    }
    flush(ui, &mut para);
}

// ---------------------------------------------------------------------------
// App 逻辑
// ---------------------------------------------------------------------------

impl App {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        port: u16,
        launcher: Arc<Mutex<Launcher>>,
    ) -> Self {
        theme::install_fonts(&cc.egui_ctx);
        let dark = std::env::var("LLAMALINE_LIGHT").is_err();
        let p = theme::apply_style(&cc.egui_ctx, dark);
        // 截图模式：测试机分辨率小，缩一点让侧栏和整页布局都进画面
        if std::env::var("LLAMALINE_SHOT").is_ok() {
            cc.egui_ctx.set_zoom_factor(0.78);
        }
        let caption_ok = theme::native_caption(dark, &p);
        let mut convs = load_convs();
        if convs.is_empty() {
            convs.push(Conv::new());
        }
        // 截图/演示模式：可以直接落到指定页面
        let mut page = Page::Chat;
        let mut settings_open = false;
        let mut settings_tab = SettingsTab::General;
        let mut stats_open = false;
        let mut jump_probe: Option<usize> = None;
        if let Ok(v) = std::env::var("LLAMALINE_SHOT_PAGE") {
            match v.as_str() {
                "library" => page = Page::Library,
                "server" => page = Page::Server,
                "plugins" => page = Page::Plugins,
                "sched" | "schededit" => page = Page::Automations,
                "ws" => page = Page::Workspaces,
                "dl" => page = Page::Library,
                "params" => page = Page::Library,
                "stats" => stats_open = true,
                // 截图验证：模拟点击第 3 轮（消息序号 4）跳转
                "jump" => jump_probe = Some(4),
                "settings" => settings_open = true,
                "sampling" => {
                    settings_open = true;
                    settings_tab = SettingsTab::Sampling;
                }
                "runtime" => {
                    settings_open = true;
                    settings_tab = SettingsTab::Runtime;
                }
                "models" => {
                    settings_open = true;
                    settings_tab = SettingsTab::Models;
                }
                _ => {}
            }
        }
        let tool_perm = crate::tool::Permissions::load();
        let tool_load_rx = {
            let reg = Registry::load();
            if !reg.plugins.is_empty() || crate::tool::mcp_path().exists() {
                Some(crate::tool::start_load(reg.plugins))
            } else {
                None
            }
        };
        let mut app = App {
            cfg: Config::default(),
            models: Vec::new(),
            scan_rx: None,
            scanning: true,
            filter: String::new(),
            session_filter: String::new(),
            search_open: false,
            selected: None,
            convs,
            active: 0,
            renaming: None,
            rename_fresh: false,
            input: String::new(),
            attached: Vec::new(),
            pending: None,
            port,
            topmost: std::env::var("LLAMALINE_TOPMOST").is_ok(),
            dark,
            params: Params::default(),
            auto_title: true,
            settings_open,
            settings_tab,
            confirm_delete: None,
            confirm_conv: None,
            thumbs: HashMap::new(),
            preview: None,
            preview_tex: None,
            toast: None,
            error_log: None,
            error_panel: false,
            caption_ok,
            focus_composer: false,
            focus_search: false,
            sidebar_open: true,
            model_menu: None,
            model_menu_opened: 0.0,
            think_menu: None,
            think_menu_opened: 0.0,
            param_specs: Vec::new(),
            specs_cache: HashMap::new(),
            specs_rx: None,
            specs_probed: std::collections::HashSet::new(),
            model_filter: String::new(),
            window_clamped: false,
            narrow_mode: false,
            sidebar_overlay_opened: 0.0,
            fit_zoom_done: false,
            page,
            launcher,
            lib_filter: String::new(),
            versions: HashMap::new(),
            version_rx: None,
            line_editor: None,
            line_delete: None,
            params_editor: None,
            load_dialog: None,
            server_log_line: String::new(),
            log_cache: None,
            model_fold: HashMap::new(),
            loading_model: None,
            load_rx: None,
            backends: Vec::new(),
            scroll_to_group: None,
            chat_view: ChatView::Dialog,
            hover_msg: None,
            stats_panel_open: stats_open,
            queue: Vec::new(),
            jump_msg: None,
            jump_bottom: false,
            plugins: Registry::load().plugins,
            plugin_probe_rx: None,
            plugin_log: None,
            plugin_meta: HashMap::new(),
            tool_defs: Vec::new(),
            tool_host: None,
            tool_load_rx,
            tool_perm,
            tool_round: 0,
            tool_approval: None,
            tool_run_rx: None,
            schedules: crate::schedule::load(),
            sched_editor: None,
            sched_history_open: None,
            last_sched_tick: 0.0,
            workspaces: crate::workspace::load(),
            current_ws: String::new(),
            model_dl: None,
            update_rx: None,
            update_info: None,
            update_msg: None,
            update_dl: None,
            update_ready: None,
            shot_path: std::env::var("LLAMALINE_SHOT").ok(),
            shot_frames: 0,
            shot_taken: false,
        };
        // 截图验证：插件页放两条示例数据，保证空跑也有画面
        if std::env::var("LLAMALINE_SHOT_PAGE").ok().as_deref() == Some("plugins") {
            let base = crate::config::home().join("plugins");
            app.plugins = vec![
                PluginEntry {
                    id: "workspace-tools".into(),
                    dir: base.join("workspace-tools").display().to_string(),
                    enabled: true,
                    config: serde_json::json!({ "root": "D:\\code" }),
                },
                PluginEntry {
                    id: "dsh-mcp-bridge".into(),
                    dir: base.join("dsh-mcp-bridge").display().to_string(),
                    enabled: false,
                    config: serde_json::Value::Null,
                },
            ];
            app.plugin_log = Some((
                "workspace-tools".into(),
                vec![
                    "目录：…\\.llama\\plugins\\workspace-tools".into(),
                    "启动：node main.js".into(),
                    "initialize 成功：workspace-tools 1.2.0".into(),
                    "ping 成功".into(),
                    "测试完成，插件进程已结束".into(),
                ],
                true,
            ));
            for (id, name, ver, desc, caps) in [
                (
                    "workspace-tools",
                    "Workspace Tools",
                    "1.2.0",
                    "把工作区目录、文件读写与命令执行暴露成工具。",
                    vec!["tools", "commands"],
                ),
                (
                    "dsh-mcp-bridge",
                    "DSH MCP Bridge",
                    "0.4.1",
                    "桥接 DSH 的 MCP 服务，复用已有的 server 配置。",
                    vec!["mcp"],
                ),
            ] {
                app.plugin_meta.insert(
                    id.to_string(),
                    Some(crate::plugin::PluginManifest {
                        id: id.into(),
                        name: name.into(),
                        version: ver.into(),
                        description: desc.into(),
                        entry: vec!["node".into(), "main.js".into()],
                        protocol: "jsonrpc-stdio".into(),
                        capabilities: caps.iter().map(|s| s.to_string()).collect(),
                        permissions: vec!["fs.read".into()],
                        config: serde_json::Value::Null,
                    }),
                );
            }
        }
        // 截图验证：工具调用渲染与审批弹窗
        if let Ok(v) = std::env::var("LLAMALINE_SHOT_PAGE") {
            if v == "tools" || v == "approval" {
                let now = theme::now_ms();
                let c = app.cur_mut();
                c.title = "工具调用示例".into();
                c.model = "qwen3-8b".into();
                c.msgs.clear();
                c.msgs.push(Msg {
                    from_user: true,
                    text: "看看工作区里有哪些 Rust 文件？".into(),
                    reasoning: String::new(),
                    tokens: 0,
                    secs: 0.0,
                    first_secs: 0.0,
                    prompt_tokens: 0,
                    images: Vec::new(),
                    finished_at: 0,
                    started_at: 0,
                    think_started_at: 0,
                    tool_calls: Vec::new(),
                    tool_call_id: String::new(),
                    tool_name: String::new(),
                    streaming: false,
                });
                c.msgs.push(Msg {
                    from_user: false,
                    text: String::new(),
                    reasoning: String::new(),
                    tokens: 24,
                    secs: 1.1,
                    first_secs: 0.5,
                    prompt_tokens: 420,
                    images: Vec::new(),
                    finished_at: now,
                    started_at: now,
                    think_started_at: now,
                    tool_calls: vec![crate::proxy::ToolCall {
                        id: "call_1".into(),
                        name: "workspace-tools__list_dir".into(),
                        arguments: "{\"path\":\".\"}".into(),
                    }],
                    tool_call_id: String::new(),
                    tool_name: String::new(),
                    streaming: false,
                });
                c.msgs.push(Msg {
                    from_user: false,
                    text: "src/gui.rs\nsrc/tool.rs\nsrc/plugin.rs\nsrc/proxy.rs\nCargo.toml".into(),
                    reasoning: String::new(),
                    tokens: 0,
                    secs: 0.0,
                    first_secs: 0.0,
                    prompt_tokens: 0,
                    images: Vec::new(),
                    finished_at: now,
                    started_at: now,
                    think_started_at: 0,
                    tool_calls: Vec::new(),
                    tool_call_id: "call_1".into(),
                    tool_name: "workspace-tools__list_dir".into(),
                    streaming: false,
                });
                c.msgs.push(Msg {
                    from_user: false,
                    text: "工作区里有 4 个 Rust 源文件和一个 Cargo.toml；核心逻辑在 gui.rs、tool.rs 和 plugin.rs。".into(),
                    reasoning: String::new(),
                    tokens: 36,
                    secs: 0.9,
                    first_secs: 0.3,
                    prompt_tokens: 510,
                    images: Vec::new(),
                    finished_at: now,
                    started_at: now,
                    think_started_at: now,
                    tool_calls: Vec::new(),
                    tool_call_id: String::new(),
                    tool_name: String::new(),
                    streaming: false,
                });
                let conv_id = c.id.clone();
                if v == "approval" {
                    app.tool_approval = Some(ToolApproval {
                        conv_id,
                        model_id: "qwen3-8b".into(),
                        calls: vec![
                            crate::proxy::ToolCall {
                                id: "call_2".into(),
                                name: "workspace-tools__read_file".into(),
                                arguments: "{\"path\":\"C:\\\\src\\\\llamaline\\\\Cargo.toml\"}".into(),
                            },
                            crate::proxy::ToolCall {
                                id: "call_3".into(),
                                name: "workspace-tools__run".into(),
                                arguments: "{\"cmd\":\"cargo test\"}".into(),
                            },
                        ],
                    });
                }
            }
        }
        // 截图验证：自动化任务页
        if let Ok(v) = std::env::var("LLAMALINE_SHOT_PAGE") {
            if v == "sched" || v == "schededit" {
                let ms = theme::now_ms();
                app.schedules = vec![
                    crate::schedule::Schedule {
                        id: "s1".into(),
                        name: "每日晨报".into(),
                        prompt: "总结我今天的日程，并给出三条优先事项。".into(),
                        model: String::new(),
                        enabled: true,
                        timing: crate::schedule::Timing {
                            kind: "daily".into(),
                            hour: 9,
                            minute: 0,
                            ..Default::default()
                        },
                        last_run: ms - 3_600_000,
                        last_key: String::new(),
                        history: vec![crate::schedule::RunRec {
                            at: ms - 3_600_000,
                            ok: true,
                            note: "按计划触发".into(),
                        }],
                    },
                    crate::schedule::Schedule {
                        id: "s2".into(),
                        name: "日志巡检".into(),
                        prompt: "检查 ~/.llama 下最近的错误日志，归纳可能的原因。".into(),
                        model: "qwen3-8b".into(),
                        enabled: true,
                        timing: crate::schedule::Timing {
                            kind: "cron".into(),
                            cron: "*/30 9-18 * * 1-5".into(),
                            ..Default::default()
                        },
                        last_run: 0,
                        last_key: String::new(),
                        history: Vec::new(),
                    },
                    crate::schedule::Schedule {
                        id: "s3".into(),
                        name: "每周整理".into(),
                        prompt: "把本周的会话按主题整理成一份周报。".into(),
                        model: String::new(),
                        enabled: false,
                        timing: crate::schedule::Timing {
                            kind: "weekly".into(),
                            weekday: 4,
                            hour: 18,
                            minute: 30,
                            ..Default::default()
                        },
                        last_run: 0,
                        last_key: String::new(),
                        history: Vec::new(),
                    },
                ];
                if v == "schededit" {
                    app.sched_editor = Some(SchedEditor::from_schedule(&app.schedules[1]));
                }
            }
        }
        // 截图验证：模型下载弹窗
        if std::env::var("LLAMALINE_SHOT_PAGE").ok().as_deref() == Some("dl") {
            app.open_model_download();
            if let Some(d) = app.model_dl.as_mut() {
                d.query = "qwen2.5 7b".into();
                d.hits = vec![
                    crate::download::Hit {
                        id: "bartowski/Qwen2.5-7B-Instruct-GGUF".into(),
                        downloads: 128_430,
                        updated: "2026-11-20".into(),
                    },
                    crate::download::Hit {
                        id: "unsloth/Qwen2.5-7B-Instruct-GGUF".into(),
                        downloads: 82_119,
                        updated: "2026-11-18".into(),
                    },
                    crate::download::Hit {
                        id: "TheBloke/Qwen2.5-7B-Instruct-GGUF".into(),
                        downloads: 51_002,
                        updated: "2026-10-02".into(),
                    },
                ];
                d.msg = Some("找到 3 个 GGUF 仓库".into());
            }
        }
        // 截图验证：工作区页
        if std::env::var("LLAMALINE_SHOT_PAGE").ok().as_deref() == Some("ws") {
            app.workspaces = vec![
                crate::workspace::Workspace {
                    id: "w1".into(),
                    name: "llamaline".into(),
                    path: "C:\\src\\llamaline".into(),
                },
                crate::workspace::Workspace {
                    id: "w2".into(),
                    name: "docs".into(),
                    path: "C:\\Users\\zcxzx\\Documents".into(),
                },
            ];
            app.current_ws = "w1".into();
        }
        // 截图验证：模拟点击第 3 轮（消息序号 4）跳转
        if let Some(i) = jump_probe {
            let cid = app.convs[app.active].id.clone();
            app.jump_msg = Some((cid, i));
        }
        app.reload();
        if app.server_log_line.is_empty() {
            app.server_log_line = app
                .cfg
                .lines
                .first()
                .map(|l| l.name.clone())
                .unwrap_or_else(|| "main".into());
        }
        if std::env::var("LLAMALINE_DEMO").is_ok()
            && !matches!(
                std::env::var("LLAMALINE_SHOT_PAGE").ok().as_deref(),
                Some("tools") | Some("approval")
            )
        {
            if let Some(mi) = app
                .models
                .iter()
                .position(|m| m.id.to_lowercase().contains("qwen3-8b"))
            {
                app.selected = Some(mi);
            }
            let model_id = app
                .selected
                .and_then(|i| app.models.get(i))
                .map(|m| m.id.clone())
                .unwrap_or_default();
            let c = app.cur_mut();
            c.title = "显卡占用排查".into();
            c.model = model_id;
            c.msgs.push(Msg {
                from_user: true,
                text: "帮我看看现在显卡上谁占得最多？".into(),
                reasoning: String::new(),
                tokens: 0,
                secs: 0.0,
                first_secs: 0.0,
                prompt_tokens: 0,
                images: Vec::new(),
                finished_at: 0,
                started_at: 0,
                think_started_at: 0,
                tool_calls: Vec::new(),
                tool_call_id: String::new(),
                tool_name: String::new(),
                streaming: false,
            });
            c.msgs.push(Msg {
                from_user: false,
                text: "当前显存 1101 MiB / 16380 MiB。占得最多的是 sunshine 串流服务（约 700 MB），其次是桌面合成器 dwm（约 583 MB）。\n\n查看命令：\n\n```bash\nnvidia-smi --query-compute-apps=pid,used_memory --format=csv\n```\n\n如果只是空转占用，建议把它改成手动启动。".into(),
                reasoning: "先读 nvidia-smi，按进程排序，再确认哪些可以关闭。".into(),
                tokens: 78,
                secs: 2.4,
                first_secs: 0.0,
                prompt_tokens: 320,
                images: Vec::new(),
                finished_at: theme::now_ms(),
                started_at: theme::now_ms() - 2400,
                think_started_at: theme::now_ms() - 2400,
                tool_calls: Vec::new(),
                tool_call_id: String::new(),
                tool_name: String::new(),
                streaming: false,
            });
            // 追加几轮长内容，让 demo 截图能看到右缘轮次导航轨与回到底部按钮
            for k in 0..6 {
                c.msgs.push(Msg {
                    from_user: true,
                    text: format!("第 {} 个问题：本地推理时显存分配的常见坑有哪些？", k + 2),
                    reasoning: String::new(),
                    tokens: 0,
                    secs: 0.0,
                    first_secs: 0.0,
                    prompt_tokens: 0,
                    images: Vec::new(),
                    finished_at: 0,
                    started_at: 0,
                    think_started_at: 0,
                    tool_calls: Vec::new(),
                    tool_call_id: String::new(),
                    tool_name: String::new(),
                    streaming: false,
                });
                c.msgs.push(Msg {
                    from_user: false,
                    text: "常见的坑有这几个：\n\n1. **上下文长度直接吃显存**——KV cache 随上下文线性增长，8k 到 32k 可能差出一个数量级，先按需设置 `-c`。\n2. **量化模型也有底部**——IQ4_XS 之类低比特模型对显存带宽敏感，层数卸载太多反而变慢，可以用 `-ngl` 逐级试。\n3. **Windows 下显存碎片**——浏览器、串流服务常驻会留下一堆小空洞，建议给推理留 1～2 GB 余量。\n4. **mmproj 别乱配**——共享目录里的视觉投影跟模型不匹配时，轻则白占显存，重则直接加载失败。\n\n可以用任务管理器或 `nvidia-smi` 在加载前后各看一眼，确认实际增量符合预期。".into(),
                    reasoning: "从上下文、量化、系统占用、多模态四个角度分别展开。".into(),
                    tokens: 210 + k * 7,
                    secs: 4.8 + k as f64 * 0.3,
                    first_secs: 0.0,
                    prompt_tokens: 1280 + k * 40,
                    images: Vec::new(),
                    finished_at: theme::now_ms(),
                    started_at: 0,
                    think_started_at: 0,
                    tool_calls: Vec::new(),
                    tool_call_id: String::new(),
                    tool_name: String::new(),
                    streaming: false,
                });
            }
        }
        if app.settings_open && app.settings_tab == SettingsTab::Runtime {
            app.start_version_probe();
        }
        if let Ok(v) = std::env::var("LLAMALINE_SHOT_PAGE") {
            match v.as_str() {
                "params" => {
                    let id = app
                        .models
                        .iter()
                        .find(|m| m.id.contains("LFM3-VL"))
                        .or_else(|| app.models.first())
                        .map(|m| m.id.clone());
                    if let Some(id) = id {
                        app.open_params_editor(&id);
                    }
                }
                "lineeditor" => app.add_line(),
                // 截图验证：加载模型确认弹窗
                "loaddlg" => {
                    if app.models.is_empty() {
                        // 扫描还没回来时先放一个占位模型，保证弹窗能出图
                        app.models.push(crate::scan::Model {
                            id: "TestModel-Q4_K_M".into(),
                            path: String::new(),
                            size: 4_600_000_000,
                            think: crate::scan::ThinkKind::Effort,
                            layers: 32,
                            n_heads: 8,
                            kv_heads: 8,
                            head_dim: 128,
                            hidden: 4096,
                            ctx_train: 131072,
                            vision: false,
                        });
                    }
                    let line = if app.cfg.lines.is_empty() {
                        app.cfg.lines.push(crate::config::Line {
                            name: "main".into(),
                            exe: String::new(),
                            subcommand: String::new(),
                            args: Vec::new(),
                            note: String::new(),
                        });
                        "main".to_string()
                    } else {
                        app.cfg.line_for(&app.models[0].id)
                    };
                    let _ = line;
                    // 预置一个「其余启动参数」，验证弹窗展示与写回
                    app.cfg.set_overrides(
                        &app.models[0].id,
                        crate::config::ModelOverride {
                            context: Some(8192),
                            gpu_layers: Some(24),
                            threads: Some(7),
                            batch: None,
                            ubatch: None,
                            mmap: Some(false),
                            kv_q8: Some(true),
                            extra: [
                                ("n-cpu-moe".to_string(), "22".to_string()),
                                ("moe-cache-mib".to_string(), "1024".to_string()),
                            ]
                            .into_iter()
                            .collect(),
                        },
                    );
                    app.open_load_dialog(0);
                }
                // 截图验证：轨迹视图
                "trace" => app.chat_view = ChatView::Trace,
                // 截图验证：待发送队列（模拟已排队 3 条）
                "queue" => {
                    app.queue.push(QueuedMsg {
                        text: "帮我对比 Q4_K_M 和 IQ4_XS 的显存占用".into(),
                        images: Vec::new(),
                    });
                    app.queue.push(QueuedMsg {
                        text: "再看看 CPU 委托多少层最划算".into(),
                        images: Vec::new(),
                    });
                    app.queue.push(QueuedMsg {
                        text: "第三条排队消息示例，验证无限队列".into(),
                        images: Vec::new(),
                    });
                }
                // 截图验证：错误详情面板
                "errpanel" => {
                    app.error_log = Some(
                        "加载失败：线路 main 的后端启动即退出（退出码 1），日志 C:\\\\Users\\\\zcxzx\\\\.llama\\\\logs\\\\main.log\nllama_model_load: error loading model: unknown model architecture 'inkling2_loop'\n提示：当前 llama.cpp 构建可能缺少该模型架构支持，请升级线路的 llama.cpp 版本后重试。"
                            .replace("\\\\", "\\"),
                    );
                    app.error_panel = true;
                }
                _ => {}
            }
        }
        // 后台探测所有线路 exe 的参数表（不阻塞启动）
        app.spawn_specs_probe();
        app
    }

    fn reload(&mut self) {
        self.cfg = Config::load();
        // 扫描挪到后台线程：模型库/刷新不再阻塞 UI（大目录或慢盘上
        // 逐个读 GGUF 元数据可能要几秒，同步做窗口直接未响应）。
        let dirs = self.cfg.model_dirs.clone();
        let (tx, rx) = channel();
        self.scan_rx = Some(rx);
        self.scanning = true;
        std::thread::spawn(move || {
            let models = crate::scan::scan(&dirs);
            let _ = tx.send(models);
        });
        let live: Vec<String> = self.cfg.lines.iter().map(|l| l.exe.clone()).collect();
        self.specs_cache.retain(|e, _| live.contains(e));
        // reload 后重新探测：线路 exe 可能被换掉
        self.specs_probed.clear();
        self.spawn_specs_probe();
    }

    /// 后台探测未探测过的线路 exe 参数表（同一时间只跑一条，避免并发拉起多个 --help）
    fn spawn_specs_probe(&mut self) {
        if self.specs_rx.is_some() {
            return;
        }
        let targets: Vec<String> = self
            .cfg
            .lines
            .iter()
            .map(|l| l.exe.clone())
            .filter(|e| !e.is_empty() && !self.specs_probed.contains(e))
            .collect();
        if targets.is_empty() {
            return;
        }
        for e in &targets {
            self.specs_probed.insert(e.clone());
        }
        let (tx, rx) = channel();
        self.specs_rx = Some(rx);
        std::thread::spawn(move || {
            for exe in targets {
                let specs = crate::runner::probe_specs(&exe);
                if tx.send((exe, specs)).is_err() {
                    break;
                }
            }
        });
    }

    /// 消费后台探测结果；同时把默认线路的表同步到 param_specs
    fn poll_specs(&mut self) {
        let Some(rx) = self.specs_rx.take() else { return };
        let mut done = false;
        loop {
            match rx.try_recv() {
                Ok((exe, specs)) => {
                    self.specs_cache.insert(exe, specs);
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    done = true;
                    break;
                }
            }
        }
        if !done {
            self.specs_rx = Some(rx);
        } else {
            // 全部探测完成：刷新默认线路的 param_specs
            let def_exe = self
                .cfg
                .line(&self.cfg.default_line)
                .or_else(|| self.cfg.lines.first())
                .map(|l| l.exe.clone());
            if let Some(e) = def_exe {
                if let Some(s) = self.specs_cache.get(&e) {
                    self.param_specs = s.clone();
                }
            }
        }
    }

    /// 取某条线路 exe 的参数表；没有则触发后台探测并返回 None
    fn specs_for_line(&mut self, line: &str) -> Option<Vec<crate::cli_spec::ParamSpec>> {
        let exe = self.cfg.line(line).map(|l| l.exe.clone())?;
        if let Some(s) = self.specs_cache.get(&exe) {
            return Some(s.clone());
        }
        self.spawn_specs_probe();
        None
    }

    /// 消费后台扫描结果，替换模型列表；保留选中项。
    fn poll_scan(&mut self) {
        let Some(rx) = self.scan_rx.take() else { return };
        match rx.try_recv() {
            Ok(models) => {
                let cur = self.selected.and_then(|i| self.models.get(i)).map(|m| m.id.clone());
                self.models = models;
                self.selected = cur
                    .and_then(|id| self.models.iter().position(|m| m.id == id))
                    .or_else(|| if self.models.is_empty() { None } else { Some(0) });
                self.scanning = false;
                // 首次扫描完成后，让选中模型与当前会话的模型一致
                if let Some(mid) = self.convs.get(self.active).map(|c| c.model.clone()) {
                    if !mid.is_empty() {
                        if let Some(mi) = self.models.iter().position(|m| m.id.eq_ignore_ascii_case(&mid)) {
                            self.selected = Some(mi);
                        }
                    }
                }
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => self.scan_rx = Some(rx),
            Err(std::sync::mpsc::TryRecvError::Disconnected) => self.scanning = false,
        }
    }

    fn tokens_est(&self, c: &Conv) -> usize {
        let mut n = 0usize;
        for m in &c.msgs {
            n += if m.tokens > 0 {
                m.tokens
            } else {
                (m.text.chars().count() + m.reasoning.chars().count()) / 2 + 4
            };
        }
        n
    }

    /// 是否有 mmproj 视觉投影（扫描时已写进 Model.vision，不再现场磁盘 IO）
    fn vision_of(&self, path: &str) -> bool {
        self.models.iter().any(|m| m.path == path && m.vision)
    }

    fn new_conv(&mut self) {
        save_conv(&self.convs[self.active]);
        let model = self
            .selected
            .and_then(|i| self.models.get(i))
            .map(|m| m.id.clone())
            .unwrap_or_default();
        let mut c = Conv::new();
        c.model = model;
        c.workspace_id = self.current_ws.clone();
        c.updated = theme::now_ms();
        self.convs.insert(0, c);
        self.active = 0;
        self.attached.clear();
        self.focus_composer = true;
        self.page = Page::Chat;
        if self.narrow_mode {
            self.sidebar_open = false;
        }
    }

    fn switch(&mut self, i: usize) {
        if i >= self.convs.len() {
            return;
        }
        if i == self.active {
            self.page = Page::Chat;
            if self.narrow_mode {
                self.sidebar_open = false;
            }
            return;
        }
        save_conv(&self.convs[self.active]);
        self.active = i;
        self.attached.clear();
        self.page = Page::Chat;
        if self.narrow_mode {
            self.sidebar_open = false;
        }
        let model = self.convs[i].model.clone();
        if !model.is_empty() {
            if let Some(mi) = self.models.iter().position(|m| m.id == model) {
                self.selected = Some(mi);
            }
        }
    }

    fn ctx_tokens(&self) -> usize {
        self.cur()
            .msgs
            .iter()
            .map(|m| (m.text.chars().count() + m.reasoning.chars().count()) / 2)
            .sum()
    }

    /// DSH 式右缘导航：轮次 mark 轨 + 「回到底部」圆钮。
    /// mark 按内容位置线性映射到轨道区间；点击跳到对应轮次。
    fn chat_nav_ui(
        &mut self,
        ui: &mut egui::Ui,
        p: &Pal,
        marks: &[(usize, f32)],
        content_h: f32,
        view_h: f32,
        offset_y: f32,
    ) {
        if marks.is_empty() {
            return;
        }
        let inner = ui.max_rect();
        let track_top = inner.top() + 22.0;
        let track_bot = inner.bottom() - 22.0;
        let track_span = (track_bot - track_top).max(40.0);
        let x = inner.right() - 9.0;
        let map_y = |y: f32| track_top + (y / content_h.max(1.0)).clamp(0.0, 1.0) * track_span;
        let painter = ui.painter();
        let conv_id = self.cur().id.clone();
        let mut jump: Option<usize> = None;
        for (n, (mi, y)) in marks.iter().enumerate() {
            let my = map_y(*y);
            let visible = *y >= offset_y - 60.0 && *y <= offset_y + view_h + 60.0;
            let hr = Rect::from_center_size(Pos2::new(x, my), Vec2::new(26.0, 16.0));
            let resp =
                ui.interact(hr, ui.id().with(("turnmark", conv_id.as_str(), n)), Sense::click());
            if resp.hovered() {
                painter.rect_filled(
                    Rect::from_center_size(Pos2::new(x, my), Vec2::new(26.0, 5.0)),
                    CornerRadius::same(2),
                    theme::alpha(p.text, 0.6),
                );
            } else {
                painter.rect_filled(
                    Rect::from_center_size(
                        Pos2::new(x, my),
                        Vec2::new(if visible { 22.0 } else { 14.0 }, 3.0),
                    ),
                    CornerRadius::same(2),
                    theme::alpha(if visible { p.soft } else { p.dim }, if visible { 1.0 } else { 0.4 }),
                );
            }
            if resp.on_hover_text(format!("第 {} 轮", n + 1)).clicked() {
                jump = Some(*mi);
            }
        }
        if let Some(mi) = jump {
            self.jump_msg = Some((conv_id.clone(), mi));
        }
        // 回到底部：34px 圆钮，内容距底还有一段才出现
        let at_bottom = offset_y >= content_h - view_h - 40.0;
        if !at_bottom {
            let br = Rect::from_center_size(Pos2::new(x, track_bot - 46.0), Vec2::splat(34.0));
            let resp =
                ui.interact(br, ui.id().with(("jumpbottom", conv_id.as_str())), Sense::click());
            let h = ui
                .ctx()
                .animate_bool_with_time(resp.id, resp.hovered(), 0.12);
            painter.circle_filled(
                br.center(),
                17.0,
                if resp.hovered() {
                    theme::hover_fill(p.raised, p, h)
                } else {
                    p.raised
                },
            );
            painter.circle_stroke(br.center(), 17.0, Stroke::new(1.0, p.edge));
            theme::icon(painter, br.shrink(9.0), Icon::ArrowDown, p.dim);
            if resp.on_hover_text("回到底部").clicked() {
                self.jump_bottom = true;
            }
        }
    }

    /// DSH 式底部状态 dock：轮次·速度·上下文，可点开详情。
    fn stats_dock(&mut self, ui: &mut egui::Ui, p: &Pal) {
        let conv = self.cur().clone();
        if conv.msgs.is_empty() {
            return;
        }
        let turns = conv.msgs.iter().filter(|m| m.from_user).count().max(1);
        let ctx = self.cfg.context as usize;
        let used = self.ctx_tokens();
        let model = self.current_model().map(|m| m.id.clone()).unwrap_or_default();
        let line = self.current_model().map(|m| self.cfg.line_for(&m.id)).unwrap_or_default();
        // 最近一次回复的速度
        let last_asst = conv.msgs.iter().rev().find(|m| !m.from_user && m.tokens > 0);
        let (tps, total_tok) = match last_asst {
            Some(m) => {
                let t = if m.gen_secs() > 0.01 { m.tokens as f64 / m.gen_secs() } else { 0.0 };
                (t, m.tokens)
            }
            None => (0.0, 0),
        };
        let busy = conv.msgs.iter().any(|m| m.streaming);
        let pct = ((used as f32 / ctx.max(1) as f32) * 100.0).clamp(0.0, 100.0);
        // 累计输出估算与最近一轮输入 token（闭包外预算，避免借用冲突）
        let total_est = self.tokens_est(&conv);
        let last_prompt = conv
            .msgs
            .iter()
            .rev()
            .find(|m| !m.from_user && m.prompt_tokens > 0)
            .map(|m| m.prompt_tokens)
            .unwrap_or(0);

        let mut panel = false;
        ui.horizontal(|ui| {
            let w = ui.available_width().min(CHAT_W);
            let pad = ((ui.available_width() - w) * 0.5).max(0.0);
            ui.add_space(pad);
            // pill 通用绘制
            let mut pill = |ui: &mut egui::Ui, text: String, tip: &str| -> bool {
                let g = ui
                    .painter()
                    .layout_no_wrap(text, FontId::proportional(12.0), p.dim);
                let wr = g.size().x + 16.0;
                let (r, resp) = ui.allocate_exact_size(Vec2::new(wr, 20.0), Sense::click());
                let h = ui.ctx().animate_bool_with_time(resp.id, resp.hovered(), 0.1);
                if h > 0.001 {
                    ui.painter().rect_filled(
                        r,
                        CornerRadius::same(10),
                        theme::hover_fill(p.page, p, h),
                    );
                }
                ui.painter().galley(
                    Pos2::new(r.left() + 8.0, r.center().y - g.size().y * 0.5),
                    g,
                    p.dim,
                );
                resp.on_hover_text(tip).clicked()
            };
            // 简洁模式：速度 / 上下文 / 轮次（所有 pill 文本在闭包外预先 format）
            let pill1_text = if busy {
                "生成中…".to_string()
            } else if tps > 0.0 {
                format!("{turns} 轮 {} 步 · {} tok/s", conv.msgs.len(), format!("{tps:.1}"))
            } else {
                String::new()
            };
            let pill2_text = format!(
                "{} tok · 输入 {}",
                fmt_tokens(total_est),
                if last_prompt > 0 {
                    fmt_tokens(last_prompt)
                } else {
                    "—".to_string()
                }
            );
            let pill3_text = format!("{pct:.0}%");
            if busy {
                if pill(ui, pill1_text, "模型正在生成") {
                    panel = true;
                }
            } else if tps > 0.0 {
                if pill(ui, pill1_text, "输出速度，点击看详情") {
                    panel = true;
                }
            }
            if pill(ui, pill2_text, "累计 token（估算）· 最近一轮输入") {
                panel = true;
            }
            if pill(ui, pill3_text, "上下文占用，点击看详情") {
                panel = true;
            }
            if !line.is_empty() && pill(ui, format!("线路 {line}"), "当前线路，点击看详情") {
                panel = true;
            }
        });

        // 详情面板（DSH StatsPanel 式：dl 网格、右对齐数值）
        if panel {
            self.stats_panel_open = true;
        }
        if self.stats_panel_open {
            let vr = ui.ctx().screen_rect();
            egui::Area::new(egui::Id::new("stats-panel"))
                .order(egui::Order::Foreground)
                .anchor(Align2::CENTER_BOTTOM, Vec2::new(0.0, -(self.composer_height() + 62.0)))
                .show(ui.ctx(), |ui| {
                    // 点外面关闭
                    let outside = ui
                        .interact(vr, egui::Id::new("stats-close"), Sense::click())
                        .clicked();
                    if outside {
                        self.stats_panel_open = false;
                    }
                    egui::Frame::new()
                        .fill(p.raised)
                        .stroke(Stroke::new(1.0_f32, p.edge))
                        .corner_radius(CornerRadius::same(16))
                        .inner_margin(Margin::same(16))
                        .shadow(egui::epaint::Shadow::NONE)
                        .show(ui, |ui| {
                            ui.set_min_width(300.0);
                            ui.label(
                                RichText::new("会话统计")
                                    .font(theme::font_sb(14.0))
                                    .color(p.text),
                            );
                            ui.add_space(8.0);
                            let mut row = |k: &str, v: String| {
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new(k).size(12.5).color(p.muted));
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        ui.label(
                                            RichText::new(v).size(12.5).color(p.text),
                                        );
                                    });
                                });
                            };
                            row("模型", model.clone());
                            row("线路", if line.is_empty() { "默认".into() } else { line.clone() });
                            row("消息数", format!("{} 条（{} 轮）", conv.msgs.len(), turns));
                            row("上下文", format!("{} / {} tok（{pct:.0}%）", fmt_tokens(used), fmt_tokens(ctx)));
                            row(
                                "本轮输入",
                                if last_prompt > 0 {
                                    format!("{} tok", fmt_tokens(last_prompt))
                                } else {
                                    "—".to_string()
                                },
                            );
                            if let Some(m) = last_asst {
                                row("上次输出", format!("{} tok / 生成 {:.1}s", fmt_tokens(m.tokens), m.gen_secs()));
                                if m.first_secs > 0.01 {
                                    row("首字等待", format!("{:.1}s", m.first_secs));
                                }
                                if tps > 0.0 {
                                    row("输出速度", format!("{tps:.1} tok/s"));
                                }
                            }
                            ui.add_space(6.0);
                            // 上下文分段条（DSH ContextMeter 三色条简化为两段）
                            let bar = Rect::from_min_max(
                                Pos2::new(ui.cursor().left(), ui.cursor().bottom() + 4.0),
                                Pos2::new(ui.cursor().right(), ui.cursor().bottom() + 10.0),
                            );
                            ui.painter().rect_filled(
                                bar,
                                CornerRadius::same(3),
                                theme::alpha(p.edge, 1.0),
                            );
                            ui.add_space(8.0);
                            // DSH ContextMeter 三色分段条：系统提示（灰）/ 对话（蓝）/ 输出余量（透明）
                            let sys_tok = (self.params.system.trim().chars().count() + 3) / 2;
                            let dialog_tok = used.saturating_sub(sys_tok);
                            let sys_w = bar.width() * (sys_tok as f32 / ctx.max(1) as f32).clamp(0.0, 1.0);
                            let dlg_w = bar.width()
                                * (dialog_tok as f32 / ctx.max(1) as f32).clamp(0.0, 1.0);
                            ui.painter().rect_filled(
                                Rect::from_min_max(bar.min, Pos2::new(bar.min.x + sys_w, bar.max.y)),
                                CornerRadius::same(3),
                                p.dim,
                            );
                            ui.painter().rect_filled(
                                Rect::from_min_max(
                                    Pos2::new(bar.min.x + sys_w, bar.min.y),
                                    Pos2::new((bar.min.x + sys_w + dlg_w).min(bar.max.x), bar.max.y),
                                ),
                                CornerRadius::same(3),
                                p.info,
                            );
                            ui.add_space(4.0);
                            ui.horizontal(|ui| {
                                let dot = |ui: &mut egui::Ui, c: Color32, label: &str, v: usize| {
                                    let (r, _) = ui.allocate_exact_size(Vec2::splat(7.0), Sense::hover());
                                    ui.painter().circle_filled(r.center(), 2.5, c);
                                    ui.label(
                                        RichText::new(format!("{label} {}", fmt_tokens(v)))
                                            .size(10.5)
                                            .color(p.muted),
                                    );
                                };
                                dot(ui, p.dim, "系统", sys_tok);
                                dot(ui, p.info, "对话", dialog_tok);
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.label(
                                        RichText::new(format!("余量 {}", fmt_tokens(ctx.saturating_sub(used))))
                                            .size(10.5)
                                            .color(p.muted),
                                    );
                                });
                            });
                        });
                });
        }
    }

    fn persist_at(&mut self, i: usize) {
        if i >= self.convs.len() {
            return;
        }
        self.convs[i].updated = theme::now_ms();
        if self.auto_title && self.convs[i].title == "新对话" {
            if let Some(m) = self.convs[i].msgs.iter().find(|m| m.from_user) {
                let t: String = m.text.chars().take(18).collect();
                self.convs[i].title = if m.text.chars().count() > 18 { format!("{t}…") } else { t };
            }
        }
        save_conv(&self.convs[i]);
    }

    fn send(&mut self) {
        if self.pending.is_some() || self.tool_run_rx.is_some() || self.tool_approval.is_some() {
            // DSH 式待发送队列：生成/工具执行期间输入的消息排队，本轮结束后自动逐条发送
            let text = self.input.trim().to_string();
            let imgs = std::mem::take(&mut self.attached);
            if text.is_empty() && imgs.is_empty() {
                return;
            }
            self.input.clear();
            self.queue.push(QueuedMsg { text, images: imgs });
            return;
        }
        let Some(idx) = self.selected else { return };
        let Some(model) = self.models.get(idx).cloned() else { return };
        let text = self.input.trim().to_string();
        let imgs = std::mem::take(&mut self.attached);
        if text.is_empty() && imgs.is_empty() {
            return;
        }
        self.input.clear();
        self.tool_round = 0;
        self.cur_mut().model = model.id.clone();
        self.cur_mut().updated = theme::now_ms();
        self.cur_mut().msgs.push(Msg {
            from_user: true,
            text,
            reasoning: String::new(),
            tokens: 0,
            secs: 0.0,
            first_secs: 0.0,
            prompt_tokens: 0,
            images: imgs,
            finished_at: 0,
            started_at: 0,
            think_started_at: 0,
            tool_calls: Vec::new(),
            tool_call_id: String::new(),
            tool_name: String::new(),
            streaming: false,
        });
        self.spawn_request(model.id);
    }

    fn regenerate(&mut self) {
        if self.pending.is_some() || self.tool_run_rx.is_some() || self.tool_approval.is_some() {
            return;
        }
        let Some(idx) = self.selected else { return };
        let Some(model) = self.models.get(idx).cloned() else { return };
        while matches!(self.cur().msgs.last(), Some(m) if !m.from_user) {
            self.cur_mut().msgs.pop();
        }
        self.spawn_request(model.id);
    }

    fn spawn_request(&mut self, model_id: String) {
        let conv_id = self.cur().id.clone();
        let mut history: Vec<serde_json::Value> = Vec::new();
        if !self.params.system.trim().is_empty() {
            history.push(serde_json::json!({"role":"system","content":self.params.system}));
        }
        let send_reason = self.params.send_reasoning_context;
        for m in self.cur().msgs.iter().filter(|m| !m.streaming) {
            if !m.from_user && !m.tool_call_id.is_empty() {
                // 工具结果：OpenAI 格式的 role:tool，必须紧跟在 assistant tool_calls 后
                history.push(serde_json::json!({
                    "role": "tool",
                    "tool_call_id": m.tool_call_id,
                    "content": m.text
                }));
                continue;
            }
            if m.from_user && !m.images.is_empty() {
                let mut parts: Vec<serde_json::Value> =
                    vec![serde_json::json!({"type": "text", "text": m.text})];
                for p in &m.images {
                    if let Some(part) = image_part(p) {
                        parts.push(part);
                    }
                }
                history.push(serde_json::json!({"role": "user", "content": parts}));
            } else if !m.from_user && !m.tool_calls.is_empty() {
                let calls: Vec<serde_json::Value> = m
                    .tool_calls
                    .iter()
                    .map(|c| {
                        serde_json::json!({
                            "id": c.id,
                            "type": "function",
                            "function": {"name": c.name, "arguments": c.arguments}
                        })
                    })
                    .collect();
                let mut msg = serde_json::json!({
                    "role": "assistant",
                    "content": m.text
                });
                msg["tool_calls"] = serde_json::Value::Array(calls);
                if send_reason && !m.reasoning.is_empty() {
                    msg["reasoning_content"] = serde_json::json!(m.reasoning);
                }
                history.push(msg);
            } else if !m.from_user && send_reason && !m.reasoning.is_empty() {
                history.push(serde_json::json!({
                    "role": "assistant",
                    "content": m.text,
                    "reasoning_content": m.reasoning
                }));
            } else {
                history.push(serde_json::json!({
                    "role": if m.from_user {"user"} else {"assistant"},
                    "content": m.text
                }));
            }
        }
        let mut body = serde_json::json!({
            "model": model_id.clone(),
            "messages": history,
            "stream": true,
            // 关键：让 llama.cpp 在流末尾发送 usage，才能拿到真实 completion_tokens。
            // 否则 UI 只能把 SSE chunk 数当 token 数，速度会被系统性低估。
            "stream_options": { "include_usage": true },
            "max_tokens": if self.params.max_tokens > 0 { self.params.max_tokens } else { -1 },
        });
        for (k, v) in sampling_json(&self.params) {
            body[k] = v;
        }
        if self.params.reasoning_format_none {
            body["reasoning_format"] = serde_json::json!("none");
        }
        merge_custom_json(&mut body, &self.params.custom_json);
        // 有插件/MCP 工具时才附上 tools；没有工具时请求体与原来完全一致
        if !self.tool_defs.is_empty() {
            let tools: Vec<serde_json::Value> = self
                .tool_defs
                .iter()
                .map(|d| {
                    serde_json::json!({
                        "type": "function",
                        "function": {
                            "name": d.name,
                            "description": d.description,
                            "parameters": d.schema
                        }
                    })
                })
                .collect();
            body["tools"] = serde_json::Value::Array(tools);
            body["tool_choice"] = serde_json::json!("auto");
        }
        // 思考控制按模型 GGUF 内嵌模板自动判定（扫描时探测，无模型名硬编码）
        let think = self
            .models
            .iter()
            .find(|m| m.id.eq_ignore_ascii_case(&model_id))
            .map(|m| m.think)
            .unwrap_or(scan::ThinkKind::None);
        if !self.params.reasoning {
            match think {
                scan::ThinkKind::Effort => {
                    body["reasoning_effort"] = serde_json::json!("none");
                }
                scan::ThinkKind::Toggle => {
                    body["chat_template_kwargs"] =
                        serde_json::json!({"enable_thinking": false});
                }
                scan::ThinkKind::None => {}
            }
        } else if think == scan::ThinkKind::Effort && self.params.effort < 5 {
            let levels = ["minimal", "low", "medium", "high", "xhigh"];
            let idx = (self.params.effort as usize).min(4);
            body["reasoning_effort"] = serde_json::json!(levels[idx]);
        }
        self.cur_mut().msgs.push(Msg {
            from_user: false,
            text: String::new(),
            reasoning: String::new(),
            tokens: 0,
            secs: 0.0,
            first_secs: 0.0,
            prompt_tokens: 0,
            images: Vec::new(),
            finished_at: 0,
            started_at: theme::now_ms(),
            think_started_at: 0,
            tool_calls: Vec::new(),
            tool_call_id: String::new(),
            tool_name: String::new(),
            streaming: true,
        });
        self.cur_mut().updated = theme::now_ms();
        let cancel = Arc::new(AtomicBool::new(false));
        let c2 = cancel.clone();
        let (tx, rx) = channel();
        let port = self.port;
        let payload = body.to_string().into_bytes();
        std::thread::spawn(move || crate::proxy::chat_stream(port, payload, tx, c2));
        self.pending = Some(Pending {
            rx,
            cancel,
            conv_id,
            model: model_id,
        });
    }

    fn streaming_msg_mut(&mut self, conv_id: &str) -> Option<&mut Msg> {
        let i = self.convs.iter().position(|c| c.id == conv_id)?;
        self.convs[i].msgs.last_mut()
    }

    fn poll(&mut self, ctx: &egui::Context) {
        let Some(conv_id) = self.pending.as_ref().map(|p| p.conv_id.clone()) else { return };
        let model_id = self
            .pending
            .as_ref()
            .map(|p| p.model.clone())
            .unwrap_or_default();
        let mut finished = false;
        let mut pending_calls: Option<Vec<crate::proxy::ToolCall>> = None;
        loop {
            let got = self.pending.as_ref().unwrap().rx.try_recv();
            match got {
                Ok(Ev::Delta(s)) => {
                    if let Some(m) = self.streaming_msg_mut(&conv_id) {
                        if m.think_started_at == 0 {
                            m.think_started_at = theme::now_ms();
                        }
                        m.text.push_str(&s);
                    }
                }
                Ok(Ev::Reasoning(s)) => {
                    if let Some(m) = self.streaming_msg_mut(&conv_id) {
                        if m.think_started_at == 0 {
                            m.think_started_at = theme::now_ms();
                        }
                        m.reasoning.push_str(&s);
                    }
                }
                Ok(Ev::Done {
                    tokens,
                    seconds,
                    first_token_secs,
                    prompt_tokens,
                    tool_calls,
                }) => {
                    if let Some(m) = self.streaming_msg_mut(&conv_id) {
                        m.tokens = tokens;
                        m.prompt_tokens = prompt_tokens;
                        m.secs = seconds;
                        m.first_secs = first_token_secs;
                        m.streaming = false;
                        m.finished_at = theme::now_ms();
                        m.tool_calls = tool_calls.clone();
                    }
                    if !tool_calls.is_empty() {
                        pending_calls = Some(tool_calls);
                    }
                    if let Some(c) = self.convs.iter_mut().find(|c| c.id == conv_id) {
                        c.updated = theme::now_ms();
                    }
                    finished = true;
                }
                Ok(Ev::Err(e)) => {
                    if let Some(m) = self.streaming_msg_mut(&conv_id) {
                        m.text = format!("[错误] {e}");
                        m.streaming = false;
                        m.finished_at = theme::now_ms();
                    }
                    if let Some(c) = self.convs.iter_mut().find(|c| c.id == conv_id) {
                        c.updated = theme::now_ms();
                    }
                    finished = true;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    // 通道断开但没收到 Done/Err：后端进程可能挂了。
                    // 必须把消息标记为结束，否则会永久停在「等待模型响应」。
                    if let Some(m) = self.streaming_msg_mut(&conv_id) {
                        if m.text.is_empty() && m.reasoning.is_empty() {
                            m.text = "[错误] 后端连接中断（没有收到任何内容）".into();
                        }
                        m.streaming = false;
                        m.finished_at = theme::now_ms();
                    }
                    if let Some(c) = self.convs.iter_mut().find(|c| c.id == conv_id) {
                        c.updated = theme::now_ms();
                    }
                    finished = true;
                    break;
                }
            }
        }
        if finished {
            self.pending = None;
            if let Some(i) = self.convs.iter().position(|c| c.id == conv_id) {
                self.persist_at(i);
            }
            // 模型请求了工具：先审批/执行，本轮不自动发送排队消息
            if let Some(calls) = pending_calls {
                self.handle_tool_calls(calls, model_id, conv_id);
                return;
            }
            // 本轮结束：自动发送队列中的下一条
            if !self.queue.is_empty() {
                let q = self.queue.remove(0);
                self.input = q.text;
                self.attached = q.images;
                self.send();
            }
        } else {
            ctx.request_repaint_after(Duration::from_millis(60));
        }
    }

    /// 模型请求工具：已授权的直接执行，否则弹审批窗。
    fn handle_tool_calls(
        &mut self,
        calls: Vec<crate::proxy::ToolCall>,
        model_id: String,
        conv_id: String,
    ) {
        let need_ask = calls.iter().any(|c| !self.tool_perm.is_allowed(&c.name));
        if need_ask {
            self.tool_approval = Some(ToolApproval {
                conv_id,
                model_id,
                calls,
            });
        } else {
            self.begin_tool_run(calls, model_id, conv_id);
        }
    }

    /// 给会话追加工具结果消息（用于拒绝执行 / 超限）。
    fn push_tool_results(&mut self, conv_id: &str, calls: &[crate::proxy::ToolCall], text: &str) {
        let Some(ci) = self.convs.iter().position(|c| c.id == conv_id) else {
            return;
        };
        for c in calls {
            self.convs[ci].msgs.push(Msg {
                from_user: false,
                text: text.to_string(),
                reasoning: String::new(),
                tokens: 0,
                secs: 0.0,
                first_secs: 0.0,
                prompt_tokens: 0,
                images: Vec::new(),
                finished_at: theme::now_ms(),
                started_at: 0,
                think_started_at: 0,
                tool_calls: Vec::new(),
                tool_call_id: c.id.clone(),
                tool_name: c.name.clone(),
                streaming: false,
            });
        }
        self.convs[ci].updated = theme::now_ms();
        self.persist_at(ci);
    }

    /// 后台执行工具，结果回填后再让模型继续。
    fn begin_tool_run(
        &mut self,
        calls: Vec<crate::proxy::ToolCall>,
        model_id: String,
        conv_id: String,
    ) {
        let Some(ci) = self.convs.iter().position(|c| c.id == conv_id) else {
            return;
        };
        let now = theme::now_ms();
        for c in &calls {
            self.convs[ci].msgs.push(Msg {
                from_user: false,
                text: "（正在执行…）".into(),
                reasoning: String::new(),
                tokens: 0,
                secs: 0.0,
                first_secs: 0.0,
                prompt_tokens: 0,
                images: Vec::new(),
                finished_at: 0,
                started_at: now,
                think_started_at: 0,
                tool_calls: Vec::new(),
                tool_call_id: c.id.clone(),
                tool_name: c.name.clone(),
                streaming: true,
            });
        }
        self.convs[ci].updated = now;
        self.tool_round += 1;

        let host = self.tool_host.clone();
        let (tx, rx) = channel();
        let tasks = calls.clone();
        std::thread::spawn(move || {
            let results: Vec<Result<String, String>> = match host {
                Some(h) => match h.lock() {
                    Ok(mut g) => tasks
                        .iter()
                        .map(|c| g.call(&c.name, &c.arguments))
                        .collect(),
                    Err(_) => tasks
                        .iter()
                        .map(|_| Err("工具进程锁失效".to_string()))
                        .collect(),
                },
                None => tasks
                    .iter()
                    .map(|_| Err("工具运行器还没就绪（没有已加载的插件/MCP）".to_string()))
                    .collect(),
            };
            let _ = tx.send(results);
        });
        self.tool_run_rx = Some((conv_id, model_id, rx));
    }

    fn poll_tool_run(&mut self, ctx: &egui::Context) {
        let done = match &self.tool_run_rx {
            None => None,
            Some((conv_id, model_id, rx)) => match rx.try_recv() {
                Ok(r) => Some((conv_id.clone(), model_id.clone(), r)),
                Err(std::sync::mpsc::TryRecvError::Empty) => None,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => Some((
                    conv_id.clone(),
                    model_id.clone(),
                    vec![Err("工具线程异常退出".to_string())],
                )),
            },
        };
        let Some((conv_id, model_id, results)) = done else {
            if self.tool_run_rx.is_some() {
                ctx.request_repaint_after(Duration::from_millis(120));
            }
            return;
        };
        self.tool_run_rx = None;
        if let Some(ci) = self.convs.iter().position(|c| c.id == conv_id) {
            let mut k = 0;
            for m in self.convs[ci]
                .msgs
                .iter_mut()
                .filter(|m| m.streaming && !m.tool_call_id.is_empty())
            {
                if let Some(r) = results.get(k) {
                    m.text = match r {
                        Ok(s) if s.trim().is_empty() => "（工具没有返回内容）".to_string(),
                        Ok(s) => s.clone(),
                        Err(e) => format!("[工具错误] {e}"),
                    };
                }
                m.streaming = false;
                m.finished_at = theme::now_ms();
                k += 1;
            }
            self.convs[ci].updated = theme::now_ms();
            self.persist_at(ci);
        }
        if self.tool_round < MAX_TOOL_ROUNDS {
            // 把工具结果交回模型继续（spawn_request 会带上 role:tool 历史）
            self.spawn_request(model_id);
        } else {
            self.toast = Some((
                "工具调用达到上限，已停止自动继续".into(),
                ctx.input(|i| i.time) + 4.0,
            ));
        }
    }

    fn poll_tools(&mut self) {
        let got = match &self.tool_load_rx {
            None => return,
            Some(rx) => match rx.try_recv() {
                Ok(h) => Some(h),
                Err(std::sync::mpsc::TryRecvError::Empty) => return,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => None,
            },
        };
        self.tool_load_rx = None;
        if let Some(h) = got {
            let defs = h.lock().map(|g| g.tools().to_vec()).unwrap_or_default();
            self.tool_defs = defs;
            self.tool_host = Some(h);
        }
    }

    /// 插件/MCP 配置变了：丢掉旧进程，重新拉取工具清单。
    fn reload_tools(&mut self) {
        self.tool_host = None;
        self.tool_defs.clear();
        let reg = Registry::load();
        if !reg.plugins.is_empty() || crate::tool::mcp_path().exists() {
            self.tool_load_rx = Some(crate::tool::start_load(reg.plugins));
        } else {
            self.tool_load_rx = None;
        }
    }

    fn tool_approval_ui(&mut self, ctx: &egui::Context, p: &Pal) {
        let Some(ap) = self.tool_approval.clone() else {
            return;
        };
        let mut act: Option<u8> = None; // 0=本次允许 1=始终允许 2=拒绝
        egui::Window::new("工具调用审批")
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                ui.set_max_width(520.0);
                ui.label(
                    RichText::new("模型请求执行以下工具，确认后才会真正运行。")
                        .size(12.0)
                        .color(p.dim),
                );
                ui.add_space(8.0);
                for c in &ap.calls {
                    egui::Frame::new()
                        .fill(p.code)
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::symmetric(10, 8))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.label(
                                RichText::new(&c.name)
                                    .font(theme::font_sb(13.0))
                                    .color(p.text),
                            );
                            ui.label(
                                RichText::new(theme::truncate(&c.arguments, 400))
                                    .size(10.5)
                                    .family(FontFamily::Monospace)
                                    .color(p.soft),
                            );
                        });
                    ui.add_space(4.0);
                }
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if pill_button(ui, p, "本次允许").clicked() {
                        act = Some(0);
                    }
                    if pill_button(ui, p, "始终允许这些工具").clicked() {
                        act = Some(1);
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if pill_button(ui, p, "拒绝").clicked() {
                            act = Some(2);
                        }
                    });
                });
            });
        match act {
            Some(0) => {
                self.tool_approval = None;
                self.begin_tool_run(ap.calls, ap.model_id, ap.conv_id);
            }
            Some(1) => {
                for c in &ap.calls {
                    self.tool_perm.allow(&c.name);
                }
                let _ = self.tool_perm.save();
                self.tool_approval = None;
                self.begin_tool_run(ap.calls, ap.model_id, ap.conv_id);
            }
            Some(2) => {
                self.tool_approval = None;
                self.push_tool_results(&ap.conv_id, &ap.calls, "用户拒绝执行该工具");
            }
            _ => {}
        }
    }

    fn set_toast(&mut self, ctx: &egui::Context, text: impl Into<String>) {
        self.toast = Some((text.into(), ctx.input(|i| i.time) + 1.6));
    }

    /// 记录完整错误并弹出可查看的详情面板（不截断、不自动消失）
    fn set_error(&mut self, ctx: &egui::Context, text: impl Into<String>) {
        let t = text.into();
        self.toast = Some((theme::truncate(&t, 90), ctx.input(|i| i.time) + 8.0));
        self.error_log = Some(t);
        self.error_panel = true;
    }

    fn thumb(&mut self, ctx: &egui::Context, path: &str) -> Option<egui::TextureHandle> {
        if let Some(t) = self.thumbs.get(path) {
            return t.clone();
        }
        let loaded = image::open(path).ok().map(|img| {
            let small = img.thumbnail(192, 192).to_rgba8();
            let (w, h) = (small.width() as usize, small.height() as usize);
            let color = egui::ColorImage::from_rgba_unmultiplied([w, h], small.as_raw());
            ctx.load_texture(format!("thumb:{path}"), color, egui::TextureOptions::LINEAR)
        });
        self.thumbs.insert(path.to_string(), loaded.clone());
        loaded
    }

    fn preview_texture(&mut self, ctx: &egui::Context, path: &str) -> Option<egui::TextureHandle> {
        if let Some((p, t)) = &self.preview_tex {
            if p == path {
                return Some(t.clone());
            }
        }
        let img = image::open(path).ok()?.thumbnail(1800, 1800).to_rgba8();
        let (w, h) = (img.width() as usize, img.height() as usize);
        let color = egui::ColorImage::from_rgba_unmultiplied([w, h], img.as_raw());
        let tex = ctx.load_texture(format!("preview:{path}"), color, egui::TextureOptions::LINEAR);
        self.preview_tex = Some((path.to_string(), tex.clone()));
        Some(tex)
    }

    fn set_dark(&mut self, ctx: &egui::Context, dark: bool) {
        self.dark = dark;
        let p = theme::apply_style(ctx, dark);
        self.caption_ok = theme::native_caption(dark, &p);
        ctx.request_repaint();
    }

    fn export_md(&mut self, ctx: &egui::Context) {
        let c = self.cur().clone();
        let dir = PathBuf::from(std::env::var("USERPROFILE").unwrap_or_default())
            .join(".llama")
            .join("exports");
        let _ = std::fs::create_dir_all(&dir);
        let mut s = format!("# {}\n\n模型：{}\n\n", c.title, c.model);
        for m in &c.msgs {
            if m.from_user {
                s.push_str(&format!("## 你\n\n{}\n\n", m.text));
            } else {
                if !m.reasoning.trim().is_empty() {
                    s.push_str(&format!("> 思考：{}\n\n", m.reasoning.trim()));
                }
                s.push_str(&format!("## 模型\n\n{}\n\n", m.text));
            }
        }
        let path = dir.join(format!("{}.md", c.id));
        if std::fs::write(&path, s).is_ok() {
            reveal(&path.to_string_lossy());
            self.set_toast(ctx, "已导出 Markdown");
        } else {
            self.set_toast(ctx, "导出失败");
        }
    }

    fn current_model(&self) -> Option<&Model> {
        self.selected.and_then(|i| self.models.get(i))
    }

    // -----------------------------------------------------------------------
    // 线路 / 运行时管理
    // -----------------------------------------------------------------------

    fn start_version_probe(&mut self) {
        if self.version_rx.is_some() {
            return;
        }
        let targets: Vec<(String, String)> = self
            .cfg
            .lines
            .iter()
            .map(|l| (l.name.clone(), l.exe.clone()))
            .collect();
        if targets.is_empty() {
            return;
        }
        let (tx, rx) = channel();
        self.version_rx = Some(rx);
        std::thread::spawn(move || {
            for (name, exe) in targets {
                let v = probe_version(&exe);
                if tx.send((name, v)).is_err() {
                    break;
                }
            }
        });
    }

    fn poll_versions(&mut self) {
        let Some(rx) = self.version_rx.take() else { return };
        let mut done = false;
        loop {
            match rx.try_recv() {
                Ok((name, v)) => {
                    self.versions.insert(name, v);
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    done = true;
                    break;
                }
            }
        }
        if !done {
            self.version_rx = Some(rx);
        }
    }

    fn sync_backends(&mut self) {
        if let Ok(l) = self.launcher.try_lock() {
            self.backends = l.active();
        }
    }

    fn poll_load(&mut self, ctx: &egui::Context) {
        let Some(rx) = self.load_rx.take() else { return };
        let mut done = false;
        loop {
            match rx.try_recv() {
                Ok((id, res)) => {
                    self.loading_model = None;
                    match res {
                        Ok(port) => {
                            self.open_model_group(&id);
                            self.scroll_to_group = Some(id.clone());
                            self.set_toast(ctx, format!("已加载 {id} · :{port}"));
                        }
                        Err(e) => {
                            // 完整错误进详情面板，toast 只作提示
                            self.set_error(ctx, format!("加载失败：{e}"))
                        }
                    }
                    done = true;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.loading_model = None;
                    done = true;
                    break;
                }
            }
        }
        if !done {
            self.load_rx = Some(rx);
        }
    }

    fn backend_port(&self, line: &str, id: &str) -> Option<u16> {
        self.backends
            .iter()
            .find(|(ln, _, path)| ln == line && same_model(path, id))
            .map(|(_, port, _)| *port)
    }

    /// 一次只展开一个模型分组，窄侧栏里层级更清楚。
    fn open_model_group(&mut self, id: &str) {
        for v in self.model_fold.values_mut() {
            *v = false;
        }
        self.model_fold.insert(id.to_string(), true);
    }

    /// 侧栏的「加载」按钮：后台线程拉起后端，不阻塞界面。
    fn load_model(&mut self, i: usize, ctx: &egui::Context) {
        if self.loading_model.is_some() {
            self.set_toast(ctx, "正在加载另一个模型，稍等一下");
            return;
        }
        let Some(m) = self.models.get(i) else { return };
        let id = m.id.clone();
        let path = m.path.clone();
        let line_name = self.cfg.line_for(&id);
        let Some(line) = self.cfg.line(&line_name).cloned() else {
            self.set_toast(ctx, format!("线路不存在：{line_name}"));
            return;
        };
        if !std::path::Path::new(&line.exe).is_file() {
            self.set_toast(ctx, format!("线路 {line_name} 的 exe 不存在"));
            return;
        }
        if !std::path::Path::new(&path).is_file() {
            self.set_toast(ctx, "模型文件不存在");
            return;
        }
        let cfg_ctx = self.cfg.context;
        let ov = self.cfg.overrides_for(&id).cloned();
        let launcher = self.launcher.clone();
        let (tx, rx) = channel();
        self.selected = Some(i);
        self.loading_model = Some(id.clone());
        self.load_rx = Some(rx);
        self.open_model_group(&id);
        self.scroll_to_group = Some(id.clone());
        self.set_toast(ctx, format!("正在加载 {id}…"));
        let model_id = id.clone();
        std::thread::spawn(move || {
            let res = {
                let mut l = launcher.lock().unwrap();
                l.ensure(&line, &path, cfg_ctx, ov.as_ref())
            };
            let _ = tx.send((model_id, res));
        });
    }

    /// 打开「加载模型」确认弹窗：预填该模型已保存的参数（没有就用合理默认）
    fn open_load_dialog(&mut self, i: usize) {
        let Some(m) = self.models.get(i) else { return };
        let line = self.cfg.line_for(&m.id);
        if line.is_empty() {
            return;
        }
        let ov = self.cfg.overrides_for(&m.id).cloned().unwrap_or_default();
        let ctx_len = ov.context.unwrap_or(self.cfg.context).max(512);
        self.load_dialog = Some(LoadDialog {
            model_idx: i,
            line,
            context: ctx_len,
            gpu_layers: ov.gpu_layers.unwrap_or(99),
            threads: ov.threads.unwrap_or(0),
            kv_q8: ov.kv_q8 == Some(true),
            mmap_off: ov.mmap == Some(false),
            extra: ov.extra.clone(),
            show_all: false,
            remember: true,
        });
    }

    /// 该模型 GGUF 声明的训练上下文；元数据缺失时退回 131072。
    fn model_ctx_max(&self, model_idx: usize) -> u32 {
        self.models
            .get(model_idx)
            .map(|m| m.ctx_train)
            .filter(|v| *v >= 512)
            .unwrap_or(131_072)
            .max(512)
    }

    /// 显存估算（纯算术，不作保证）：权重 + KV cache + 计算缓冲。
    /// 权重按文件大小近似（大部分量化模型的文件就是权重本体）；
    /// KV = 2(K/V) × 层数 × kv_heads × head_dim × 上下文 × 2 字节（f16），
    /// kv_q8 时按 1 字节；缓冲约取 0.4 GB。
    fn vram_estimate(&self, m: &crate::scan::Model, ctx_len: u32, ngl: i32, kv_q8: bool) -> (f64, f64) {
        let weights = m.size as f64 / 1024.0 / 1024.0 / 1024.0;
        let kv_bytes_per_token = if m.layers > 0 && m.kv_heads > 0 && m.head_dim > 0 {
            2.0 * m.layers as f64 * m.kv_heads as f64 * m.head_dim as f64 * if kv_q8 { 1.0 } else { 2.0 }
        } else {
            // 元数据缺失：按 7B 模型典型值粗估（32 层 × 8 kv × 128 dim × 2）
            2.0 * 32.0 * 8.0 * 128.0 * if kv_q8 { 1.0 } else { 2.0 }
        };
        let kv = kv_bytes_per_token * ctx_len as f64 / 1024.0 / 1024.0 / 1024.0;
        let buf = 0.4_f64;
        let gpu_frac = (ngl as f64 / (m.layers.max(1) as f64)).clamp(0.0, 1.0);
        let gpu = weights * gpu_frac + kv + buf;
        let total = weights + kv + buf;
        (gpu, total)
    }

    fn set_default_line(&mut self, ctx: &egui::Context, name: &str) {
        self.cfg.default_line = name.to_string();
        match self.cfg.save() {
            Ok(_) => self.set_toast(ctx, format!("默认线路：{name}")),
            Err(e) => self.set_toast(ctx, format!("保存失败：{e}")),
        }
    }

    fn stop_line_backend(&mut self, name: &str, ctx: &egui::Context, say: bool) {
        let stopped = {
            match self.launcher.try_lock() {
                Ok(mut l) => Some(l.stop(name)),
                Err(_) => None,
            }
        };
        let Some(stopped) = stopped else {
            if say {
                self.set_toast(ctx, "后端正在启动或加载，稍后再停止");
            }
            return;
        };
        if say {
            self.set_toast(
                ctx,
                if stopped {
                    format!("已停止线路 {name} 的后端")
                } else {
                    format!("线路 {name} 当前没有运行中的后端")
                },
            );
        }
    }

    fn swap_line_exe(&mut self, ctx: &egui::Context, name: &str) {
        let Some(file) = rfd::FileDialog::new()
            .set_title("选择 llama.cpp 的可执行文件")
            .add_filter("可执行文件", &["exe"])
            .pick_file()
        else {
            return;
        };
        let exe = file.to_string_lossy().to_string();
        if let Some(l) = self.cfg.lines.iter_mut().find(|l| l.name == name) {
            l.exe = exe.clone();
        } else {
            return;
        }
        if let Err(e) = self.cfg.save() {
            self.set_toast(ctx, format!("保存失败：{e}"));
            return;
        }
        // 换二进制必须重启，否则还在跑旧版本
        self.stop_line_backend(name, ctx, false);
        self.versions.remove(name);
        self.start_version_probe();
        self.set_toast(ctx, "已更换可执行文件，下条消息会用新版本");
    }

    fn edit_line(&mut self, name: &str) {
        let Some(l) = self.cfg.line(name) else { return };
        self.line_editor = Some(LineEditor {
            original: Some(l.name.clone()),
            name: l.name.clone(),
            exe: l.exe.clone(),
            subcommand: l.subcommand.clone(),
            args: l.args.join(" "),
            note: l.note.clone(),
        });
    }

    fn add_line(&mut self) {
        self.line_editor = Some(LineEditor {
            original: None,
            name: String::new(),
            exe: String::new(),
            subcommand: String::new(),
            args: "--jinja".into(),
            note: String::new(),
        });
    }

    fn save_line_editor(&mut self, ctx: &egui::Context) {
        let Some(ed) = self.line_editor.take() else { return };
        let name = ed.name.trim().to_string();
        let exe = ed.exe.trim().to_string();
        if name.is_empty() || exe.is_empty() {
            self.set_toast(ctx, "线路名和 exe 路径都不能为空");
            self.line_editor = Some(ed);
            return;
        }
        let conflict = self.cfg.lines.iter().any(|l| {
            l.name == name && ed.original.as_deref() != Some(l.name.as_str())
        });
        if conflict {
            self.set_toast(ctx, format!("线路 {name} 已存在"));
            self.line_editor = Some(ed);
            return;
        }
        let args: Vec<String> = ed
            .args
            .split_whitespace()
            .map(|s| s.trim_matches('"').to_string())
            .filter(|s| !s.is_empty())
            .collect();
        let line = Line {
            name: name.clone(),
            exe,
            subcommand: ed.subcommand.trim().to_string(),
            args,
            note: ed.note.trim().to_string(),
        };
        if let Some(orig) = &ed.original {
            if let Some(l) = self.cfg.lines.iter_mut().find(|l| &l.name == orig) {
                *l = line;
            }
            if orig != &name {
                for v in self.cfg.bindings.values_mut() {
                    if v == orig {
                        *v = name.clone();
                    }
                }
                if self.cfg.default_line == *orig {
                    self.cfg.default_line = name.clone();
                }
            }
        } else {
            self.cfg.lines.push(line);
            if self.cfg.lines.len() == 1 {
                self.cfg.default_line = name.clone();
            }
        }
        match self.cfg.save() {
            Ok(_) => self.set_toast(ctx, format!("已保存线路 {name}")),
            Err(e) => self.set_toast(ctx, format!("保存失败：{e}")),
        }
        self.versions.remove(&name);
        self.start_version_probe();
    }

    fn delete_line(&mut self, ctx: &egui::Context, name: &str) {
        let before = self.cfg.lines.len();
        self.cfg.lines.retain(|l| l.name != name);
        if self.cfg.lines.len() == before {
            return;
        }
        self.cfg.bindings.retain(|_, v| v != name);
        if self.cfg.default_line == name {
            self.cfg.default_line = self
                .cfg
                .lines
                .first()
                .map(|l| l.name.clone())
                .unwrap_or_default();
        }
        if let Err(e) = self.cfg.save() {
            self.set_toast(ctx, format!("保存失败：{e}"));
        } else {
            self.set_toast(ctx, format!("已删除线路 {name}"));
        }
        self.stop_line_backend(name, ctx, false);
        self.versions.remove(name);
    }

    fn open_params_editor(&mut self, model: &str) {
        let ov = self
            .cfg
            .overrides_for(model)
            .cloned()
            .unwrap_or_default();
        let line = self.cfg.line_for(model);
        self.params_editor = Some(ParamsEditor {
            model: model.to_string(),
            ov,
            line,
            show_all_params: false,
        });
    }

    fn branch_at(&mut self, i: usize) {
        if i >= self.cur().msgs.len() {
            return;
        }
        save_conv(&self.convs[self.active]);
        let src = self.convs[self.active].clone();
        let mut c = Conv::new();
        c.title = format!("{} · 分支", theme::truncate(&src.title, 16));
        c.model = src.model.clone();
        c.msgs = src.msgs[..=i]
            .iter()
            .filter(|m| !m.streaming)
            .cloned()
            .collect();
        c.updated = theme::now_ms();
        save_conv(&c);
        self.convs.insert(0, c);
        self.active = 0;
        self.attached.clear();
        self.page = Page::Chat;
    }

    fn use_model_in_chat(&mut self, i: usize) {
        let model = self.models.get(i).map(|m| m.id.clone()).unwrap_or_default();
        self.selected = Some(i);
        if self.cur().msgs.is_empty() {
            // 当前已经是空会话，直接换模型，别再多建一个空会话
            self.cur_mut().model = model;
            self.page = Page::Chat;
            if self.narrow_mode {
                self.sidebar_open = false;
            }
        } else {
            self.new_conv();
            self.cur_mut().model = model;
        }
        self.focus_composer = true;
    }

}

// ---------------------------------------------------------------------------
// 顶部栏 / 侧栏
// ---------------------------------------------------------------------------

impl App {
    fn top_bar(&mut self, ui: &mut egui::Ui, p: &Pal) {
        ui.horizontal_centered(|ui| {
            let (rect, resp) = ui.allocate_exact_size(Vec2::splat(32.0), Sense::click());
            if resp.hovered() {
                ui.painter().rect_filled(rect, CornerRadius::same(8), p.hover);
            }
            theme::mark(ui.painter(), rect.shrink(5.0), p.text);
            if resp.clicked() {
                self.sidebar_open = !self.sidebar_open;
                if self.sidebar_open {
                    self.sidebar_overlay_opened = ui.ctx().input(|i| i.time);
                }
            }
            resp.on_hover_text(if self.sidebar_open { "收起侧栏" } else { "展开侧栏" });
            // 窄屏侧栏默认收起，顶部直接给页面入口，免得导航藏起来找不到
            if self.narrow_mode {
                ui.add_space(2.0);
                for (pg, label) in [
                    (Page::Chat, "聊天"),
                    (Page::Library, "模型库"),
                    (Page::Server, "服务"),
                    (Page::Plugins, "插件"),
                    (Page::Automations, "自动化"),
                    (Page::Workspaces, "工作区"),
                ] {
                    if pill_toggle(ui, p, label, self.page == pg).clicked() {
                        self.page = pg;
                        if pg == Page::Library {
                            self.reload();
                        }
                        if pg == Page::Server {
                            self.log_cache = None;
                        }
                        if pg == Page::Plugins {
                            self.refresh_plugins();
                        }
                        if pg == Page::Automations {
                            self.schedules = crate::schedule::load();
                        }
                        if pg == Page::Workspaces {
                            self.workspaces = crate::workspace::load();
                        }
                    }
                }
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let resp = status_pill(ui, p, self.pending.is_some(), self.selected.is_some());
                if resp.clicked() {
                    self.model_menu = Some(Pos2::new(resp.rect.left(), resp.rect.bottom() + 6.0));
                    self.model_menu_opened = ui.ctx().input(|i| i.time);
                }
            });
        });
    }

    fn sidebar(&mut self, ui: &mut egui::Ui, p: &Pal) {
        ui.add_space(8.0);
        // 顶部圆形 logo
        ui.horizontal(|ui| {
            let (rect, resp) = ui.allocate_exact_size(Vec2::splat(36.0), Sense::click());
            let h = ui.ctx().animate_bool_with_time(resp.id, resp.hovered(), 0.12);
            ui.painter().rect_filled(
                rect,
                CornerRadius::same(18),
                theme::hover_fill(p.field, p, h),
            );
            ui.painter().rect_stroke(rect, CornerRadius::same(18), Stroke::new(1.0_f32, p.edge), StrokeKind::Inside);
            theme::mark(ui.painter(), rect.shrink(9.0), p.text);
            if resp.clicked() {
                self.sidebar_open = false;
            }
            resp.on_hover_text("收起侧栏");
        });
        ui.add_space(10.0);

        // 主导航：聊天 / 模型库 / 服务 / 插件
        if ghost_row(ui, p, Icon::Message, "聊天", self.page == Page::Chat).clicked() {
            self.page = Page::Chat;
            if self.narrow_mode {
                self.sidebar_open = false;
            }
        }
        if ghost_row(ui, p, Icon::Layers, "模型库", self.page == Page::Library).clicked() {
            self.page = Page::Library;
            self.reload();
            if self.narrow_mode {
                self.sidebar_open = false;
            }
        }
        if ghost_row(ui, p, Icon::Cpu, "服务", self.page == Page::Server).clicked() {
            self.page = Page::Server;
            self.log_cache = None;
            if self.narrow_mode {
                self.sidebar_open = false;
            }
        }
        if ghost_row(ui, p, Icon::Spark, "插件", self.page == Page::Plugins).clicked() {
            self.page = Page::Plugins;
            self.refresh_plugins();
            if self.narrow_mode {
                self.sidebar_open = false;
            }
        }
        if ghost_row(ui, p, Icon::List, "自动化", self.page == Page::Automations).clicked() {
            self.page = Page::Automations;
            self.schedules = crate::schedule::load();
            if self.narrow_mode {
                self.sidebar_open = false;
            }
        }
        if ghost_row(ui, p, Icon::Folder, "工作区", self.page == Page::Workspaces).clicked() {
            self.page = Page::Workspaces;
            self.workspaces = crate::workspace::load();
            if self.narrow_mode {
                self.sidebar_open = false;
            }
        }
        ui.add_space(8.0);
        ui.separator();
        ui.add_space(8.0);

        // 当前工作区：只影响会话过滤，点击进入工作区页
        let ws_name = if self.current_ws.is_empty() {
            "全部".to_string()
        } else {
            self.workspaces
                .iter()
                .find(|w| w.id == self.current_ws)
                .map(|w| w.title().to_string())
                .unwrap_or_else(|| "全部".into())
        };
        let ws_resp = ui.add(
            egui::Label::new(
                RichText::new(format!("工作区 · {ws_name}"))
                    .size(11.5)
                    .color(p.muted),
            )
            .sense(Sense::click()),
        );
        if ws_resp.clicked() {
            self.page = Page::Workspaces;
            self.workspaces = crate::workspace::load();
        }
        ws_resp.on_hover_text("管理项目工作区与会话归属");

        // 模型区块：模型即分组，组内挂这个模型的会话
        ui.horizontal(|ui| {
            ui.label(RichText::new("模型").size(12.0).color(p.dim));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let (nr, nresp) = ui.allocate_exact_size(Vec2::splat(22.0), Sense::click());
                if nresp.hovered() {
                    ui.painter()
                        .rect_filled(nr, CornerRadius::same(6), p.hover);
                }
                theme::icon(
                    ui.painter(),
                    nr.shrink(4.0),
                    Icon::Plus,
                    if nresp.hovered() { p.text } else { p.dim },
                );
                if nresp
                    .on_hover_text("用当前模型新建会话")
                    .clicked()
                {
                    if self.selected.is_some() {
                        if let Some(mi) = self.selected {
                            self.use_model_in_chat(mi);
                        }
                    } else {
                        self.page = Page::Library;
                        self.reload();
                        if self.narrow_mode {
                            self.sidebar_open = false;
                        }
                    }
                }
                let (sr, sresp) = ui.allocate_exact_size(Vec2::splat(22.0), Sense::click());
                if sresp.hovered() {
                    ui.painter()
                        .rect_filled(sr, CornerRadius::same(6), p.hover);
                }
                theme::icon(
                    ui.painter(),
                    sr.shrink(4.0),
                    Icon::Search,
                    if self.search_open || sresp.hovered() {
                        p.text
                    } else {
                        p.dim
                    },
                );
                if sresp.on_hover_text("搜索模型或会话").clicked() {
                    self.search_open = !self.search_open;
                    self.focus_search = self.search_open;
                    if !self.search_open {
                        self.session_filter.clear();
                    }
                    // 搜索栏开关会改变列表高度，把当前模型滚回可见位置
                    if let Some(mi) = self.selected {
                        if let Some(m) = self.models.get(mi) {
                            self.scroll_to_group = Some(m.id.clone());
                        }
                    }
                }
            });
        });
        if self.search_open {
            ui.add_space(3.0);
            egui::Frame::new()
                .fill(p.field)
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(9, 5))
                .show(ui, |ui| {
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut self.session_filter)
                            .frame(false)
                            .font(FontId::proportional(12.5))
                            .desired_width(f32::INFINITY)
                            .hint_text(
                                RichText::new("搜索模型或会话").size(12.0).color(p.dim),
                            ),
                    );
                    if self.focus_search {
                        resp.request_focus();
                        self.focus_search = false;
                    }
                });
        }
        ui.add_space(4.0);

        let q = self.session_filter.to_lowercase();
        let sel = self.selected;

        // 先把模型和会话整理成纯数据，渲染时就不用一边借 self 一边改 self
        let mut groups: Vec<SGroup> = Vec::new();
        for (mi, m) in self.models.iter().enumerate() {
            let id = m.id.clone();
            let line = self.cfg.line_for(&id);
            let ov = self.cfg.overrides_for(&id);
            let ctx_len = ov
                .and_then(|o| o.context)
                .filter(|c| *c > 0)
                .unwrap_or(self.cfg.context);
            let mut bits = vec![quant_of(&id)];
            let par = params_of(&id);
            if !par.is_empty() {
                bits.push(par);
            }
            if !line.is_empty() {
                bits.push(line.clone());
            }
            if ctx_len > 0 {
                bits.push(fmt_ctx(ctx_len));
            }
            if let Some(o) = ov {
                if let Some(n) = o.gpu_layers {
                    bits.push(format!("ngl {n}"));
                }
            }
            let port = self.backend_port(&line, &id);
            let can_load = !line.is_empty()
                && self
                    .cfg
                    .line(&line)
                    .map(|l| std::path::Path::new(&l.exe).is_file())
                    .unwrap_or(false)
                && std::path::Path::new(&m.path).is_file();
            let loading = self.loading_model.as_deref() == Some(id.as_str());
            groups.push(SGroup {
                id: id.clone(),
                model_idx: Some(mi),
                line,
                config: bits.join(" · "),
                loaded: port.is_some(),
                loading,
                port,
                can_load,
                sessions: Vec::new(),
            });
        }

        for (ci, c) in self.convs.iter().enumerate() {
            // 空的新会话只有当前这一个才显示，避免每次点 + 都留下空白条目
            if c.msgs.is_empty() && (ci != self.active || c.model.is_empty()) {
                continue;
            }
            let key = c.model.to_lowercase();
            let match_q = q.is_empty()
                || key.contains(&q)
                || c.title.to_lowercase().contains(&q)
                || c.msgs
                    .iter()
                    .any(|m| m.text.to_lowercase().contains(&q));
            if !match_q {
                continue;
            }
            // 工作区过滤：只显示归属当前工作区的会话
            if !self.current_ws.is_empty() && c.workspace_id != self.current_ws {
                continue;
            }
            let ss = SSession {
                idx: ci,
                title: c.title.clone(),
                updated: c.updated,
                tokens: self.tokens_est(c),
                streaming: self
                    .pending
                    .as_ref()
                    .map(|pd| pd.conv_id == c.id)
                    .unwrap_or(false),
            };
            if let Some(g) = groups
                .iter_mut()
                .find(|g| g.id.eq_ignore_ascii_case(&key))
            {
                g.sessions.push(ss);
            } else {
                let line = self.cfg.line_for(&key);
                let config = if line.is_empty() {
                    "模型不在目录里".to_string()
                } else {
                    format!("{line} · 模型不在目录里")
                };
                groups.push(SGroup {
                    id: key,
                    model_idx: None,
                    line,
                    config,
                    loaded: false,
                    loading: false,
                    port: None,
                    can_load: false,
                    sessions: vec![ss],
                });
            }
        }

        if !q.is_empty() {
            groups.retain(|g| g.id.to_lowercase().contains(&q) || !g.sessions.is_empty());
        }

        let rank = |g: &SGroup| {
            if g.loaded {
                0
            } else if g.model_idx == sel {
                1
            } else if !g.sessions.is_empty() {
                2
            } else {
                3
            }
        };
        groups.sort_by(|a, b| {
            let (ra, rb) = (rank(a), rank(b));
            if ra != rb {
                return ra.cmp(&rb);
            }
            let la = a.sessions.iter().map(|s| s.updated).max().unwrap_or(0);
            let lb = b.sessions.iter().map(|s| s.updated).max().unwrap_or(0);
            if la != lb {
                return lb.cmp(&la);
            }
            a.id.cmp(&b.id)
        });
        for g in &mut groups {
            g.sessions.sort_by(|a, b| b.updated.cmp(&a.updated));
        }

        let mut select_model: Option<usize> = None;
        let mut toggle: Option<(String, bool)> = None;
        let mut load: Option<usize> = None;
        let mut stop: Option<String> = None;
        let mut new_chat: Option<usize> = None;
        let mut switch_to: Option<usize> = None;
        let mut start_rename: Option<usize> = None;
        let mut del: Option<usize> = None;
        let mut err: Option<String> = None;

        let list_h = (ui.available_height() - 52.0).max(80.0);
        egui::ScrollArea::vertical()
            .id_salt("model_sessions")
            .max_height(list_h)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                if groups.is_empty() {
                    ui.add_space(10.0);
                    ui.label(
                        RichText::new(if q.is_empty() {
                            "还没有模型，去「模型库」扫描"
                        } else {
                            "没有匹配的模型或会话"
                        })
                        .size(12.0)
                        .color(p.dim),
                    );
                }
                for g in &groups {
                    let display = if g.id.is_empty() {
                        "未指定模型".to_string()
                    } else if let Some(mi) = g.model_idx {
                        self.models
                            .get(mi)
                            .map(|m| m.id.clone())
                            .unwrap_or_else(|| g.id.clone())
                    } else {
                        g.id.clone()
                    };
                    let selected = g.model_idx == sel;
                    let open = if !q.is_empty() {
                        !g.sessions.is_empty() || g.id.to_lowercase().contains(&q)
                    } else {
                        *self.model_fold.get(&g.id).unwrap_or(
                            &(if sel.is_some() {
                                g.model_idx == sel
                            } else {
                                g.loaded
                            }),
                        )
                    };
                    let (rect, resp) =
                        ui.allocate_exact_size(Vec2::new(ui.available_width(), 48.0), Sense::click());
                    if self.scroll_to_group.as_deref() == Some(g.id.as_str()) {
                        ui.scroll_to_rect(rect, Some(egui::Align::Min));
                        self.scroll_to_group = None;
                    }
                    let h = ui
                        .ctx()
                        .animate_bool_with_time(resp.id, resp.hovered() || selected, 0.12);
                    if selected || h > 0.001 {
                        ui.painter().rect_filled(
                            rect,
                            CornerRadius::same(9),
                            if selected {
                                theme::row_fill(p)
                            } else {
                                theme::hover_fill(p.sidebar, p, h)
                            },
                        );
                    }

                    let chev = Rect::from_center_size(
                        Pos2::new(rect.left() + 13.0, rect.top() + 18.0),
                        Vec2::splat(20.0),
                    );
                    theme::icon(
                        ui.painter(),
                        chev.shrink(4.0),
                        if open {
                            Icon::ChevronDown
                        } else {
                            Icon::ChevronRight
                        },
                        p.dim,
                    );
                    let cresp = ui.interact(
                        chev,
                        ui.id().with(("fold", g.id.as_str())),
                        Sense::click(),
                    );

                    let name_chars = (((rect.width() - 96.0) / 7.0).max(8.0) as usize)
                        .clamp(8, 24);
                    ui.painter().text(
                        Pos2::new(rect.left() + 26.0, rect.top() + 6.0),
                        Align2::LEFT_TOP,
                        theme::truncate(&display, name_chars),
                        FontId::new(13.5, FontFamily::Proportional),
                        p.text,
                    );

                    let dot_c = Pos2::new(rect.left() + 27.0, rect.top() + 33.0);
                    if g.loading {
                        // DSH StateDot：加载中 = 1.5s 旋转弧线
                        let t = ui.input(|i| i.time) as f32;
                        let a0 = (t % 1.5) / 1.5 * std::f32::consts::TAU;
                        let mut pts = Vec::new();
                        for k in 0..=18 {
                            let a = a0 + std::f32::consts::TAU * 0.72 * k as f32 / 18.0;
                            pts.push(dot_c + Vec2::new(a.cos(), a.sin()) * 3.2);
                        }
                        ui.painter()
                            .add(egui::Shape::line(pts, Stroke::new(1.4, p.warning)));
                        ui.ctx().request_repaint_after(Duration::from_millis(50));
                    } else {
                        let dot = if g.loaded { p.success } else { p.dim };
                        ui.painter().circle_filled(dot_c, 2.5, dot);
                    }
                    let cfg = if let Some(port) = g.port {
                        format!("{} · :{port}", g.config)
                    } else {
                        g.config.clone()
                    };
                    let cfg_chars = (((rect.width() - 46.0) / 5.4).max(10.0) as usize)
                        .clamp(10, 60);
                    ui.painter().text(
                        Pos2::new(rect.left() + 34.0, rect.top() + 26.0),
                        Align2::LEFT_TOP,
                        theme::truncate(&cfg, cfg_chars),
                        FontId::new(10.5, FontFamily::Proportional),
                        p.dim,
                    );
                    let tip = Rect::from_min_size(
                        Pos2::new(rect.left() + 24.0, rect.top() + 22.0),
                        Vec2::new((rect.width() - 30.0).max(40.0), 20.0),
                    );
                    ui.interact(tip, ui.id().with(("cfgtip", g.id.as_str())), Sense::hover())
                        .on_hover_text(format!(
                            "{display}\n{}\n{}",
                            g.config,
                            if g.loaded {
                                format!("运行端口 :{}", g.port.unwrap_or(0))
                            } else if g.loading {
                                "正在加载…".to_string()
                            } else {
                                "未加载".to_string()
                            }
                        ));

                    let plus = Rect::from_center_size(
                        Pos2::new(rect.right() - 66.0, rect.top() + 18.0),
                        Vec2::splat(22.0),
                    );
                    let presp = ui.interact(
                        plus,
                        ui.id().with(("plus", g.id.as_str())),
                        Sense::click(),
                    );
                    if presp.hovered() {
                        ui.painter()
                            .rect_filled(plus, CornerRadius::same(6), p.hover);
                    }
                    theme::icon(
                        ui.painter(),
                        plus.shrink(5.0),
                        Icon::Plus,
                        if presp.hovered() { p.text } else { p.dim },
                    );

                    let br = Rect::from_min_size(
                        Pos2::new(rect.right() - 54.0, rect.top() + 7.0),
                        Vec2::new(46.0, 22.0),
                    );
                    let bresp = ui.interact(
                        br,
                        ui.id().with(("load", g.id.as_str())),
                        Sense::click(),
                    );
                    let (label, fg) = if g.loading {
                        ("加载中", p.warning)
                    } else if g.loaded {
                        ("停止", p.muted)
                    } else if g.model_idx.is_some() && g.can_load {
                        ("加载", p.text)
                    } else {
                        ("不可用", p.dim)
                    };
                    ui.painter().rect_filled(
                        br,
                        CornerRadius::same(7),
                        if g.loading {
                            theme::row_fill(p)
                        } else if bresp.hovered() {
                            p.hover
                        } else {
                            p.field
                        },
                    );
                    ui.painter().rect_stroke(
                        br,
                        CornerRadius::same(7),
                        Stroke::new(1.0_f32, p.edge),
                        StrokeKind::Inside,
                    );
                    ui.painter().text(
                        br.center(),
                        Align2::CENTER_CENTER,
                        label,
                        FontId::proportional(10.5),
                        fg,
                    );

                    let mut hit = false;
                    if bresp.clicked() {
                        hit = true;
                        if g.loading {
                            // 等它加载完
                        } else if g.loaded {
                            stop = Some(g.line.clone());
                        } else if let Some(mi) = g.model_idx {
                            if g.can_load {
                                load = Some(mi);
                            } else {
                                err = Some("模型文件或线路 exe 不存在".into());
                            }
                        }
                    }
                    if presp.clicked() {
                        hit = true;
                        if let Some(mi) = g.model_idx {
                            new_chat = Some(mi);
                        } else {
                            err = Some("这个模型已经不在模型目录里".into());
                        }
                    }
                    if cresp.clicked() {
                        hit = true;
                        toggle = Some((g.id.clone(), !open));
                    }
                    if resp.clicked() && !hit {
                        if let Some(mi) = g.model_idx {
                            select_model = Some(mi);
                            if !open {
                                toggle = Some((g.id.clone(), true));
                            }
                        }
                    }

                    if open {
                        if g.sessions.is_empty() {
                            let (er, _) = ui.allocate_exact_size(
                                Vec2::new(ui.available_width(), 24.0),
                                Sense::hover(),
                            );
                            ui.painter().text(
                                Pos2::new(er.left() + 28.0, er.top() + 4.0),
                                Align2::LEFT_TOP,
                                "还没有会话，点 + 开始",
                                FontId::new(11.0, FontFamily::Proportional),
                                p.dim,
                            );
                        } else {
                            ui.add_space(2.0);
                            let top_y = ui.cursor().top();
                            for s in &g.sessions {
                                let (srect, sresp) = ui.allocate_exact_size(
                                    Vec2::new((ui.available_width() - 6.0).max(60.0), 32.0),
                                    Sense::click(),
                                );
                                let active = s.idx == self.active;
                                let sh = ui
                                    .ctx()
                                    .animate_bool_with_time(sresp.id, sresp.hovered(), 0.1);
                                if active || sh > 0.001 {
                                    ui.painter().rect_filled(
                                        srect,
                                        CornerRadius::same(7),
                                        if active {
                                            theme::row_fill(p)
                                        } else {
                                            theme::hover_fill(p.sidebar, p, sh)
                                        },
                                    );
                                }
                                if self.renaming.as_ref().map(|(ri, _)| *ri == s.idx)
                                    == Some(true)
                                {
                                    let mut buf = self
                                        .renaming
                                        .take()
                                        .map(|(_, b)| b)
                                        .unwrap_or_else(|| s.title.clone());
                                    let r2 = Rect::from_min_size(
                                        Pos2::new(srect.left() + 20.0, srect.top() + 3.0),
                                        Vec2::new((srect.width() - 28.0).max(60.0), 26.0),
                                    );
                                    let resp = ui.put(
                                        r2,
                                        egui::TextEdit::singleline(&mut buf)
                                            .font(FontId::proportional(12.0)),
                                    );
                                    if self.rename_fresh {
                                        resp.request_focus();
                                        self.rename_fresh = false;
                                    }
                                    let enter =
                                        ui.input(|i| i.key_pressed(egui::Key::Enter));
                                    let esc =
                                        ui.input(|i| i.key_pressed(egui::Key::Escape));
                                    if enter && !buf.trim().is_empty() {
                                        self.convs[s.idx].title = buf.trim().to_string();
                                        save_conv(&self.convs[s.idx]);
                                        self.renaming = None;
                                    } else if esc {
                                        self.renaming = None;
                                    } else if resp.lost_focus() {
                                        if !buf.trim().is_empty() {
                                            self.convs[s.idx].title = buf.trim().to_string();
                                            save_conv(&self.convs[s.idx]);
                                        }
                                        self.renaming = None;
                                    } else {
                                        self.renaming = Some((s.idx, buf));
                                    }
                                    continue;
                                }

                                let title_chars =
                                    (((srect.width() - 96.0) / 6.2).max(6.0) as usize)
                                        .clamp(6, 26);
                                ui.painter().text(
                                    Pos2::new(srect.left() + 22.0, srect.center().y),
                                    Align2::LEFT_CENTER,
                                    theme::truncate(&s.title, title_chars),
                                    FontId::new(12.0, FontFamily::Proportional),
                                    if active { p.text } else { p.muted },
                                );
                                let mut s_hit = false;
                                if sresp.hovered() {
                                    let ed = Rect::from_center_size(
                                        Pos2::new(srect.right() - 14.0, srect.center().y),
                                        Vec2::splat(20.0),
                                    );
                                    let tr = Rect::from_center_size(
                                        Pos2::new(srect.right() - 34.0, srect.center().y),
                                        Vec2::splat(20.0),
                                    );
                                    let re = ui.interact(
                                        ed,
                                        ui.id().with(("se", s.idx)),
                                        Sense::click(),
                                    );
                                    let rt = ui.interact(
                                        tr,
                                        ui.id().with(("st", s.idx)),
                                        Sense::click(),
                                    );
                                    theme::icon(
                                        ui.painter(),
                                        ed.shrink(5.0),
                                        Icon::Edit,
                                        if re.hovered() { p.text } else { p.dim },
                                    );
                                    theme::icon(
                                        ui.painter(),
                                        tr.shrink(5.0),
                                        Icon::Trash,
                                        if rt.hovered() { p.danger } else { p.dim },
                                    );
                                    if re.clicked() {
                                        start_rename = Some(s.idx);
                                        s_hit = true;
                                    }
                                    if rt.clicked() {
                                        del = Some(s.idx);
                                        s_hit = true;
                                    }
                                } else if s.streaming {
                                    ui.painter().circle_filled(
                                        Pos2::new(srect.right() - 8.0, srect.center().y),
                                        3.0,
                                        p.info,
                                    );
                                    ui.painter().text(
                                        Pos2::new(srect.right() - 16.0, srect.center().y),
                                        Align2::RIGHT_CENTER,
                                        rel_time(s.updated),
                                        FontId::new(10.5, FontFamily::Proportional),
                                        p.dim,
                                    );
                                } else {
                                    ui.painter().text(
                                        Pos2::new(srect.right() - 8.0, srect.center().y),
                                        Align2::RIGHT_CENTER,
                                        rel_time(s.updated),
                                        FontId::new(10.5, FontFamily::Proportional),
                                        p.dim,
                                    );
                                }
                                let ttip = format!(
                                    "{}\n{}\n{} tok",
                                    s.title,
                                    rel_time(s.updated),
                                    fmt_tokens(s.tokens)
                                );
                                ui.interact(
                                    srect,
                                    ui.id().with(("stip", s.idx)),
                                    Sense::hover(),
                                )
                                .on_hover_text(ttip);
                                if sresp.clicked() && !s_hit {
                                    switch_to = Some(s.idx);
                                }
                                if sresp.double_clicked() {
                                    start_rename = Some(s.idx);
                                }
                            }
                            let bottom_y = ui.cursor().top();
                            ui.painter().line_segment(
                                [
                                    Pos2::new(rect.left() + 15.0, top_y),
                                    Pos2::new(rect.left() + 15.0, (bottom_y - 4.0).max(top_y)),
                                ],
                                Stroke::new(1.0_f32, theme::alpha(p.line, 0.5)),
                            );
                        }
                        ui.add_space(4.0);
                    }
                }
                // 给底部固定「设置」栏留出空间，最后一项能滚到它上方
                ui.add_space(56.0);
            });

        if let Some((id, open)) = toggle {
            if open {
                self.open_model_group(&id);
            } else {
                self.model_fold.insert(id, false);
            }
        }
        if let Some(mi) = select_model {
            self.selected = Some(mi);
        }
        if let Some(line) = stop {
            self.stop_line_backend(&line, ui.ctx(), true);
        }
        if let Some(mi) = load {
            self.open_load_dialog(mi);
        }
        if let Some(mi) = new_chat {
            self.use_model_in_chat(mi);
        }
        if let Some(i) = switch_to {
            self.switch(i);
        }
        if let Some(i) = start_rename {
            self.renaming = Some((i, self.convs[i].title.clone()));
            self.rename_fresh = true;
        }
        if let Some(i) = del {
            self.confirm_conv = Some(i);
        }
        if let Some(msg) = err {
            self.set_toast(ui.ctx(), msg);
        }

        // 底部固定操作区：绝对定位钉在侧栏底部，列表再长也盖不住它。
        // 列表内容末尾留出等高空白，最后一项可以滚动到它上方。
        let footer_h = 44.0;
        let footer = Rect::from_min_size(
            Pos2::new(ui.max_rect().left(), ui.max_rect().bottom() - footer_h),
            Vec2::new(ui.max_rect().width(), footer_h),
        );
        ui.painter().line_segment(
            [
                Pos2::new(footer.left() + 4.0, footer.top() - 0.5),
                Pos2::new(footer.right() - 4.0, footer.top() - 0.5),
            ],
            Stroke::new(0.5, theme::alpha(p.line, 0.6)),
        );
        ui.scope_builder(egui::UiBuilder::new().max_rect(footer), |ui| {
            egui::Frame::new()
                .fill(p.sidebar)
                .corner_radius(CornerRadius::same(12))
                .inner_margin(Margin::same(4))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    if ghost_row(ui, p, Icon::Settings, "设置", false).clicked() {
                        self.settings_open = true;
                        self.settings_tab = SettingsTab::General;
                        if self.narrow_mode {
                            self.sidebar_open = false;
                        }
                    }
                });
        });
    }
}

// ---------------------------------------------------------------------------
// 主区域
// ---------------------------------------------------------------------------

#[derive(Default)]
struct ChatActions {
    copy: Option<String>,
    regen: bool,
    edit: Option<usize>,
    delete: Option<usize>,
    branch: Option<usize>,
    /// 本帧用户消息（轮次）锚点，内容坐标，供右缘导航轨定位
    marks: Vec<(usize, f32)>,
}

impl App {
    fn main_ui(&mut self, ui: &mut egui::Ui, p: &Pal) {
        match self.page {
            Page::Chat => self.chat_page(ui, p),
            Page::Library => self.library_ui(ui, p),
            Page::Server => self.server_ui(ui, p),
            Page::Plugins => self.plugins_ui(ui, p),
            Page::Automations => self.automations_ui(ui, p),
            Page::Workspaces => self.workspaces_ui(ui, p),
        }
    }

    fn chat_page(&mut self, ui: &mut egui::Ui, p: &Pal) {
        let rect = ui.max_rect();
        // 轨迹视图：只读轮次时间线
        if self.chat_view == ChatView::Trace {
            let header = Rect::from_min_size(rect.min, Vec2::new(rect.width(), 76.0));
            ui.scope_builder(egui::UiBuilder::new().max_rect(header), |ui| {
                self.chat_header(ui, p);
            });
            let body = Rect::from_min_max(
                Pos2::new(rect.left(), rect.top() + 76.0),
                Pos2::new(rect.right(), rect.bottom()),
            );
            ui.scope_builder(egui::UiBuilder::new().max_rect(body), |ui| {
                self.trace_ui(ui, p);
            });
            return;
        }
        if self.cur().msgs.is_empty() {
            self.empty_ui(ui, p, rect);
            return;
        }
        let header = Rect::from_min_size(rect.min, Vec2::new(rect.width(), 76.0));
        let mut actions = ChatActions::default();
        ui.scope_builder(egui::UiBuilder::new().max_rect(header), |ui| {
            self.chat_header(ui, p);
        });
        let comp_h = self.composer_height();
        let dock_h = 22.0_f32;
        let comp_rect = Rect::from_min_size(
            Pos2::new(rect.left(), rect.bottom() - comp_h - 28.0),
            Vec2::new(rect.width(), comp_h),
        );
        let dock_rect = Rect::from_min_size(
            Pos2::new(rect.left(), comp_rect.top() - dock_h - 4.0),
            Vec2::new(rect.width(), dock_h),
        );
        let chat_rect = Rect::from_min_max(
            Pos2::new(rect.left(), rect.top() + 76.0),
            Pos2::new(rect.right(), dock_rect.top() - 6.0),
        );
        let mut result = None;
        ui.scope_builder(egui::UiBuilder::new().max_rect(chat_rect), |ui| {
            let (a, cs, ir, oy) = self.chat_body(ui, p);
            result = Some((a, cs, ir, oy));
        });
        let (actions, content_size, inner_rect, offset_y) = result.unwrap();
        // DSH 式右缘轮次导航轨 + 回到底部浮钮
        self.chat_nav_ui(
            ui,
            p,
            &actions.marks,
            content_size.y.max(inner_rect.height()),
            inner_rect.height(),
            offset_y,
        );
        // DSH 式状态 dock：composer 下方一行灰色统计 pills，点击弹详情
        ui.scope_builder(egui::UiBuilder::new().max_rect(dock_rect), |ui| {
            self.stats_dock(ui, p);
        });
        // 底部渐隐，让输入框像浮在内容上，而不是硬贴窗口底边
        let fade_top = dock_rect.top() - 8.0;
        let steps = 10;
        for i in 0..steps {
            let t0 = i as f32 / steps as f32;
            let t1 = (i + 1) as f32 / steps as f32;
            let a = (t0 * t0 * 255.0) as u8;
            let strip = Rect::from_min_max(
                Pos2::new(rect.left(), fade_top + (comp_rect.bottom() - fade_top) * t0),
                Pos2::new(rect.right(), fade_top + (comp_rect.bottom() - fade_top) * t1),
            );
            ui.painter().rect_filled(
                strip,
                CornerRadius::ZERO,
                Color32::from_rgba_unmultiplied(p.page.r(), p.page.g(), p.page.b(), a),
            );
        }
        ui.scope_builder(egui::UiBuilder::new().max_rect(comp_rect), |ui| {
            self.composer(ui, p, CHAT_W);
        });
        if let Some(t) = actions.copy {
            ui.ctx().copy_text(t);
            self.set_toast(ui.ctx(), "已复制");
        }
        if actions.regen {
            self.regenerate();
        }
        if let Some(i) = actions.edit {
            if self.pending.is_none() && i < self.cur().msgs.len() {
                let text = self.cur().msgs[i].text.clone();
                self.cur_mut().msgs.truncate(i);
                self.input = text;
                self.focus_composer = true;
            }
        }
        if let Some(i) = actions.branch {
            self.branch_at(i);
            self.set_toast(ui.ctx(), "已从这条消息创建分支");
        }
        if let Some(i) = actions.delete {
            if self.pending.is_none() && i < self.cur().msgs.len() {
                self.cur_mut().msgs.remove(i);
                let idx = self.active;
                self.persist_at(idx);
                self.set_toast(ui.ctx(), "已删除这条消息");
            }
        }
    }

    /// 轨迹视图：只读的轮次时间线，点卡片回到对话视图并定位到该轮
    fn trace_ui(&mut self, ui: &mut egui::Ui, p: &Pal) {
        if self.cur().msgs.is_empty() {
            ui.centered_and_justified(|ui| {
                ui.label(RichText::new("还没有消息").size(13.0).color(p.dim));
            });
            return;
        }
        let msgs = self.cur().msgs.clone();
        let conv_id = self.cur().id.clone();
        egui::ScrollArea::vertical()
            .id_salt("trace")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.add_space(14.0);
                let w = ui.available_width().min(768.0);
                let pad = ((ui.available_width() - w) * 0.5).max(0.0);
                ui.horizontal(|ui| {
                    ui.add_space(pad);
                    ui.vertical(|ui| {
                        ui.set_width(w);
                        // 组轮：from_user 开一轮，回答取紧随其后的第一条非用户消息
                        let mut n = 0usize;
                        let mut i = 0usize;
                        while i < msgs.len() {
                            if !msgs[i].from_user {
                                i += 1;
                                continue;
                            }
                            let user_idx = i;
                            let um = &msgs[i];
                            let ans = msgs[i + 1..].iter().find(|m| !m.from_user);
                            n += 1;
                            let resp = egui::Frame::new()
                                .fill(p.raised)
                                .stroke(Stroke::new(1.0_f32, p.edge))
                                .corner_radius(CornerRadius::same(10))
                                .inner_margin(Margin::same(12))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    // 行1：轮号 + 右侧时间
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new(format!("第 {} 轮", n))
                                                .size(12.5)
                                                .color(p.dim),
                                        );
                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            if let Some(am) = ans {
                                                if am.streaming {
                                                    ui.label(
                                                        RichText::new("生成中…")
                                                            .size(11.0)
                                                            .color(p.info),
                                                    );
                                                } else if am.finished_at > 0 {
                                                    ui.label(
                                                        RichText::new(fmt_msg_stamp(am.finished_at))
                                                            .size(10.5)
                                                            .color(p.dim),
                                                    );
                                                }
                                            }
                                        });
                                    });
                                    ui.add_space(4.0);
                                    // 行2：用户消息摘要
                                    ui.label(
                                        RichText::new(theme::truncate(
                                            &um.text.replace('\n', " "),
                                            40,
                                        ))
                                        .size(13.0)
                                        .strong()
                                        .color(p.text),
                                    );
                                    if let Some(am) = ans.filter(|m| !m.text.trim().is_empty()) {
                                        ui.add_space(3.0);
                                        let mut t =
                                            theme::truncate(&am.text.replace('\n', " "), 64);
                                        if am.streaming {
                                            t.push_str(" …");
                                        }
                                        ui.label(
                                            RichText::new(t).size(12.5).color(p.muted),
                                        );
                                    }
                                    if let Some(am) =
                                        ans.filter(|m| !m.reasoning.trim().is_empty())
                                    {
                                        ui.add_space(2.0);
                                        ui.label(
                                            RichText::new(format!(
                                                "思考 · {}",
                                                theme::truncate(
                                                    &am.reasoning.replace('\n', " "),
                                                    36
                                                )
                                            ))
                                            .size(11.5)
                                            .color(p.dim)
                                            .italics(),
                                        );
                                    }
                                    if let Some(am) = ans.filter(|m| m.tokens > 0 && !m.streaming) {
                                        ui.add_space(3.0);
                                        let tps = if am.gen_secs() > 0.01 {
                                            am.tokens as f64 / am.gen_secs()
                                        } else {
                                            0.0
                                        };
                                        let wait = if am.first_secs > 0.05 {
                                            format!(" · 等待 {:.1}s", am.first_secs)
                                        } else {
                                            String::new()
                                        };
                                        ui.label(
                                            RichText::new(format!(
                                                "{} tok · {:.1} tok/s · 生成 {:.1}s{}",
                                                fmt_tokens(am.tokens),
                                                tps,
                                                am.gen_secs(),
                                                wait
                                            ))
                                            .size(11.0)
                                            .color(p.dim),
                                        );
                                    }
                                })
                                .response
                                .interact(Sense::click());
                            // hover 时描边变亮
                            if resp.hovered() {
                                ui.painter().rect_stroke(
                                    resp.rect,
                                    CornerRadius::same(10),
                                    Stroke::new(1.0_f32, p.line),
                                    StrokeKind::Inside,
                                );
                            }
                            if resp.clicked() {
                                self.chat_view = ChatView::Dialog;
                                self.jump_msg = Some((conv_id.clone(), user_idx));
                            }
                            ui.add_space(8.0);
                            i += 1;
                        }
                    });
                });
            });
    }

    fn chat_header(&mut self, ui: &mut egui::Ui, p: &Pal) {
        ui.horizontal_centered(|ui| {
            ui.add_space(2.0);
            ui.vertical(|ui| {
                // 限制标题区宽度，避免长标题把右侧 tab / 图标挤出可视区
                ui.set_max_width((ui.available_width() - 264.0).max(120.0));
                ui.label(
                    RichText::new(theme::truncate(&self.cur().title, 54))
                        .font(theme::font_sb(18.0))
                        .color(p.text),
                );
                ui.add_space(3.0);
                let model = self.current_model().map(|m| m.id.clone()).unwrap_or_else(|| "未选择模型".into());
                let line = self.current_model().map(|m| self.cfg.line_for(&m.id)).unwrap_or_default();
                let used = self.ctx_tokens();
                let ctx = self.cfg.context as usize;
                let sub = if line.is_empty() {
                    format!("{model}  ·  {} / {} tok", fmt_tokens(used), fmt_tokens(ctx))
                } else {
                    format!(
                        "{model}  ·  {line}  ·  {} / {} tok",
                        fmt_tokens(used),
                        fmt_tokens(ctx)
                    )
                };
                ui.label(RichText::new(sub).size(12.0).color(p.dim));
            });
            // 右侧：图标 + 对话 / 轨迹切换，共用一个 right_to_left 布局，
            // 否则两个右对齐布局各占满剩余宽度会互相重叠
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ghost_icon(ui, p, Icon::Settings, "采样与惩罚").clicked() {
                    self.settings_open = true;
                    self.settings_tab = SettingsTab::Sampling;
                }
                if ghost_icon(ui, p, Icon::Download, "导出 Markdown").clicked() {
                    self.export_md(ui.ctx());
                }
                ui.add_space(18.0);
                // 窄窗口只保留图标，剩余宽度不够时不再画两个 tab
                if ui.available_width() > 112.0 {
                    let tab =
                        |ui: &mut egui::Ui, p: &Pal, label: &str, selected: bool| -> egui::Response {
                            let (rect, resp) =
                                ui.allocate_exact_size(Vec2::new(52.0, 24.0), Sense::click());
                            let h =
                                ui.ctx().animate_bool_with_time(resp.id, resp.hovered(), 0.12);
                            if selected {
                                ui.painter().rect_filled(
                                    rect,
                                    CornerRadius::same(7),
                                    theme::row_fill(p),
                                );
                            } else if h > 0.001 {
                                ui.painter().rect_filled(
                                    rect,
                                    CornerRadius::same(7),
                                    theme::hover_fill(p.page, p, h),
                                );
                            }
                            let color = if selected { p.text } else { p.muted };
                            ui.painter().text(
                                rect.center(),
                                Align2::CENTER_CENTER,
                                label,
                                FontId::proportional(12.0),
                                color,
                            );
                            resp
                        };
                    if tab(ui, p, "轨迹", self.chat_view == ChatView::Trace).clicked() {
                        self.chat_view = ChatView::Trace;
                    }
                    ui.add_space(8.0);
                    if tab(ui, p, "对话", self.chat_view == ChatView::Dialog).clicked() {
                        self.chat_view = ChatView::Dialog;
                    }
                }
            });
        });
    }

    fn chat_body(&mut self, ui: &mut egui::Ui, p: &Pal) -> (ChatActions, Vec2, Rect, f32) {
        let mut actions = ChatActions::default();
        let msgs = self.cur().msgs.clone();
        let conv_id = self.cur().id.clone();
        let jump_msg = self.jump_msg.take();
        let jump_bottom = std::mem::take(&mut self.jump_bottom);
        let out = egui::ScrollArea::vertical()
            .id_salt("chat")
            .auto_shrink([false, false])
            .stick_to_bottom(true)
            .show(ui, |ui| {
                ui.add_space(28.0);
                let base_y = ui.max_rect().top();
                let w = ui.available_width().min(CHAT_W);
                let pad = ((ui.available_width() - w) * 0.5).max(0.0);
                let mut rects: Vec<(usize, Rect)> = Vec::new();
                ui.horizontal(|ui| {
                    ui.add_space(pad);
                    ui.vertical(|ui| {
                        ui.set_width(w);
                        for (i, m) in msgs.iter().enumerate() {
                            self.message_ui(ui, p, i, m, msgs.len(), &mut actions, &mut rects);
                        }
                        ui.add_space(28.0);
                    });
                });
                // 轮次跳转 / 回到底部：闭包内调用 scroll_to_rect，本帧 ScrollArea 结束时生效
                if let Some((cid, ji)) = &jump_msg {
                    if *cid == conv_id {
                        if let Some((_, r)) = rects.iter().find(|(i, _)| i == ji) {
                            ui.scroll_to_rect(*r, Some(egui::Align::Center));
                        }
                    }
                }
                if jump_bottom {
                    let b = Rect::from_min_size(
                        Pos2::new(ui.max_rect().left(), ui.max_rect().bottom() - 1.0),
                        Vec2::new(ui.max_rect().width(), 1.0),
                    );
                    ui.scroll_to_rect(b, Some(egui::Align::BOTTOM));
                }
                // 屏幕坐标 -> 内容坐标（相对内容顶部），跨帧稳定
                let base = rects.first().map(|(_, r)| r.top()).unwrap_or(0.0);
                for (i, r) in rects {
                    actions.marks.push((i, r.top() - base));
                }
            });
        (actions, out.content_size, out.inner_rect, out.state.offset.y)
    }

    fn empty_ui(&mut self, ui: &mut egui::Ui, p: &Pal, rect: Rect) {
        ui.allocate_ui_with_layout(
            rect.size(),
            Layout::top_down(Align::Center),
            |ui| {
                ui.add_space((rect.height() * 0.26).clamp(30.0, 220.0));
                ui.label(
                    RichText::new("开始新的对话")
                        .font(theme::font_sb(30.0))
                        .color(p.text),
                );
                ui.add_space(6.0);
                ui.label(
                    RichText::new("本地模型 · 数据不出这台机器")
                        .size(14.0)
                        .color(p.muted),
                );
                ui.add_space(26.0);
                let w = rect.width().min(CHAT_W);
                ui.allocate_ui_with_layout(
                    Vec2::new(w, 0.0),
                    Layout::top_down(Align::Min),
                    |ui| self.composer(ui, p, w),
                );
                ui.add_space(10.0);
                ui.label(
                    RichText::new("Enter 发送 · Shift+Enter 换行 · 可拖入图片")
                        .size(12.0)
                        .color(p.dim),
                );
                if self.models.is_empty() {
                    ui.add_space(14.0);
                    ui.label(
                        RichText::new("没有发现模型，请检查 lines.json 的 model_dirs")
                            .size(13.0)
                            .color(p.warning),
                    );
                }
            },
        );
    }

    /// 消息操作小图标（Cherry Studio 式：紧凑、带悬浮提示）。
    fn msg_icon(ui: &mut egui::Ui, p: &Pal, icon: Icon, tip: &str, danger: bool) -> bool {
        let (r, resp) = ui.allocate_exact_size(Vec2::splat(26.0), Sense::click());
        let h = ui.ctx().animate_bool_with_time(resp.id, resp.hovered(), 0.1);
        if h > 0.001 {
            ui.painter()
                .rect_filled(r, CornerRadius::same(6), theme::hover_fill(p.page, p, h));
        }
        theme::icon(
            ui.painter(),
            r.shrink(6.0),
            icon,
            if resp.hovered() && danger {
                p.danger
            } else if resp.hovered() {
                p.text
            } else {
                p.dim
            },
        );
        resp.on_hover_text(tip).clicked()
    }

    /// 带左侧色条的提示/错误卡片（借鉴 Cherry Studio 的错误卡）。
    fn notice_card(
        &mut self,
        ui: &mut egui::Ui,
        p: &Pal,
        color: Color32,
        title: &str,
        body: &str,
        detail: Option<&str>,
        key: (&str, &str, usize),
    ) {
        let mut open = false;
        if detail.is_some() {
            let did = ui.make_persistent_id(("notice", key.0, key.1, key.2));
            open = ui.data(|d| d.get_temp::<bool>(did).unwrap_or(false));
            let mut toggled = false;
            let resp = egui::Frame::new()
                .fill(theme::mix(p.page, theme::alpha(color, 0.12), 0.5))
                .stroke(Stroke::new(1.0_f32, theme::alpha(color, 0.35)))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(Margin::symmetric(12, 10))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        let (r, _) = ui.allocate_exact_size(Vec2::splat(16.0), Sense::hover());
                        theme::icon(ui.painter(), r, Icon::Warning, color);
                        ui.label(
                            RichText::new(title)
                                .size(13.5)
                                .strong()
                                .color(color),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let label = if open { "收起详情" } else { "详情" };
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(label).size(11.5).color(p.dim),
                                    )
                                    .fill(Color32::TRANSPARENT)
                                    .stroke(Stroke::NONE),
                                )
                                .clicked()
                            {
                                toggled = true;
                            }
                        });
                    });
                    if open {
                        ui.add_space(6.0);
                        egui::ScrollArea::vertical()
                            .id_salt(ui.id().with("nscroll"))
                            .max_height(190.0)
                            .show(ui, |ui| {
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(detail.unwrap_or(""))
                                            .size(12.5)
                                            .color(p.muted),
                                    )
                                    .wrap(),
                                );
                            });
                    }
                });
            if toggled {
                open = !open;
                let did = ui.make_persistent_id(("notice", key.0, key.1, key.2));
                ui.data_mut(|d| d.insert_temp(did, open));
            }
            let cr = resp.response.rect;
            ui.painter().rect_filled(
                Rect::from_min_max(
                    Pos2::new(cr.left(), cr.top() + 6.0),
                    Pos2::new(cr.left() + 3.0, cr.bottom() - 6.0),
                ),
                CornerRadius::same(2),
                color,
            );
        } else {
            let resp = egui::Frame::new()
                .fill(theme::mix(p.page, theme::alpha(color, 0.12), 0.5))
                .stroke(Stroke::new(1.0_f32, theme::alpha(color, 0.35)))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(Margin::symmetric(12, 10))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal_top(|ui| {
                        let (r, _) = ui.allocate_exact_size(Vec2::splat(16.0), Sense::hover());
                        theme::icon(ui.painter(), r, Icon::Warning, color);
                        ui.vertical(|ui| {
                            ui.label(
                                RichText::new(title).size(13.5).strong().color(color),
                            );
                            if !body.is_empty() {
                                ui.label(RichText::new(body).size(12.5).color(p.muted));
                            }
                        });
                    });
                });
            let cr = resp.response.rect;
            ui.painter().rect_filled(
                Rect::from_min_max(
                    Pos2::new(cr.left(), cr.top() + 6.0),
                    Pos2::new(cr.left() + 3.0, cr.bottom() - 6.0),
                ),
                CornerRadius::same(2),
                color,
            );
        }
    }

    fn message_ui(
        &mut self,
        ui: &mut egui::Ui,
        p: &Pal,
        i: usize,
        m: &Msg,
        total: usize,
        actions: &mut ChatActions,
        rects: &mut Vec<(usize, Rect)>,
    ) {
        ui.add_space(14.0);
        let model_name = self.cur().model.clone();
        let conv_id = self.cur().id.clone();
        let avatar = 30.0_f32;

        // 工具结果：紧凑卡片，不按普通对话消息渲染
        if !m.tool_call_id.is_empty() {
            ui.horizontal(|ui| {
                ui.add_space(40.0);
                ui.vertical(|ui| {
                    let bad = m.text.starts_with("[工具错误]");
                    let head = if m.tool_name.is_empty() {
                        "工具结果".to_string()
                    } else {
                        format!("工具 · {}", m.tool_name)
                    };
                    ui.label(
                        RichText::new(head)
                            .size(11.5)
                            .color(if bad { p.danger } else { p.info }),
                    );
                    egui::Frame::new()
                        .fill(p.code)
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::symmetric(10, 8))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.add(
                                egui::Label::new(
                                    RichText::new(theme::truncate(&m.text, 800))
                                        .size(11.5)
                                        .family(FontFamily::Monospace)
                                        .color(if bad { p.danger } else { p.soft }),
                                )
                                .wrap(),
                            );
                        });
                });
            });
            return;
        }

        // 用户消息：头像靠右、气泡右对齐（Cherry Studio bubble 布局）
        if m.from_user {
            let avail = ui.available_width();
            let max_w = (avail * 0.72).min(560.0).max(180.0);
            // 先算气泡尺寸
            let mut imgs: Vec<(String, egui::TextureHandle, Vec2)> = Vec::new();
            for path in &m.images {
                if let Some(tex) = self.thumb(ui.ctx(), path) {
                    let sz = fit(tex.size_vec2(), Vec2::splat(220.0));
                    imgs.push((path.clone(), tex, sz));
                }
            }
            let galley = if m.text.is_empty() {
                None
            } else {
                Some(ui.painter().layout(
                    m.text.clone(),
                    FontId::new(15.0, FontFamily::Proportional),
                    p.text,
                    max_w - 32.0,
                ))
            };
            let text_h = galley.as_ref().map(|g| g.size().y).unwrap_or(0.0);
            let img_h: f32 = imgs.iter().map(|(_, _, s)| s.y + 8.0).sum();
            let inner_w = imgs
                .iter()
                .map(|(_, _, s)| s.x)
                .fold(galley.as_ref().map(|g| g.size().x).unwrap_or(0.0), f32::max);
            let bubble_w = (inner_w + 32.0).max(60.0);
            let bubble_h = img_h + text_h + 22.0;
            let hover_actions = self.hover_msg == Some((conv_id.clone(), i));

            // 头像 + 气泡同一行，头像在右
            let row_h = bubble_h.max(avatar);
            let (row, _) = ui.allocate_exact_size(Vec2::new(avail, row_h + 6.0), Sense::hover());
            // 右缘轮次导航轨：每个用户消息是一个轮次锚点
            rects.push((i, row));
            let av_c = Pos2::new(row.right() - avatar * 0.5, row.top() + avatar * 0.5);
            let painter = ui.painter();
            painter.circle_filled(av_c, avatar * 0.5, p.field);
            painter.circle_stroke(av_c, avatar * 0.5, Stroke::new(1.0_f32, p.edge));
            painter.text(
                av_c,
                Align2::CENTER_CENTER,
                "你",
                FontId::proportional(11.0),
                p.muted,
            );
            let brect = Rect::from_min_size(
                Pos2::new(row.right() - avatar - 10.0 - bubble_w, row.top() + 3.0),
                Vec2::new(bubble_w, bubble_h),
            );
            painter.rect_filled(brect, CornerRadius::same(10), p.bubble);
            painter.rect_stroke(
                brect,
                CornerRadius::same(10),
                Stroke::new(1.0_f32, p.edge),
                StrokeKind::Inside,
            );
            let mut y = brect.top() + 11.0;
            for (path, tex, sz) in &imgs {
                let ir = Rect::from_min_size(
                    Pos2::new(brect.left() + 16.0, y),
                    *sz,
                );
                let r = ui.put(
                    ir,
                    egui::Image::new((tex.id(), *sz))
                        .corner_radius(CornerRadius::same(8))
                        .sense(Sense::click()),
                );
                if r.clicked() {
                    self.preview = Some(path.clone());
                }
                y += sz.y + 8.0;
            }
            if let Some(g) = &galley {
                let painter = ui.painter().clone();
                painter.galley(Pos2::new(brect.left() + 16.0, y), g.clone(), p.text);
            }
            // hover 才出现的操作（气泡下方靠右）
            let hovered =
                ui.rect_contains_pointer(row) || hover_actions;
            if hovered {
                let ay = brect.bottom() + 6.0;
                let mut x = row.right() - avatar;
                for (icon, tip, danger, act) in [
                    (Icon::Copy, "复制", false, 0u8),
                    (Icon::Edit, "编辑后重发", false, 1),
                    (Icon::Trash, "删除", true, 2),
                ] {
                    let r = Rect::from_center_size(
                        Pos2::new(x - 13.0, ay + 13.0),
                        Vec2::splat(26.0),
                    );
                    x -= 28.0;
                    let resp = ui.interact(r, ui.id().with(("umsg", i, act)), Sense::click());
                    let h = ui.ctx().animate_bool_with_time(resp.id, resp.hovered(), 0.1);
                    if h > 0.001 {
                        ui.painter().rect_filled(
                            r,
                            CornerRadius::same(6),
                            theme::hover_fill(p.page, p, h),
                        );
                    }
                    theme::icon(
                        ui.painter(),
                        r.shrink(6.0),
                        icon,
                        if resp.hovered() && danger {
                            p.danger
                        } else if resp.hovered() {
                            p.text
                        } else {
                            p.dim
                        },
                    );
                    if resp.on_hover_text(tip).clicked() {
                        match act {
                            0 => actions.copy = Some(m.text.clone()),
                            1 => actions.edit = Some(i),
                            _ => actions.delete = Some(i),
                        }
                    }
                }
            }
            ui.add_space(8.0);
            return;
        }

        // ---- 助手消息：头像靠左 + 名字行 ----
        ui.horizontal(|ui| {
            let (ar, _) = ui.allocate_exact_size(Vec2::splat(avatar), Sense::hover());
            let painter = ui.painter();
            painter.circle_filled(ar.center(), avatar * 0.5, p.field);
            painter.circle_stroke(
                ar.center(),
                avatar * 0.5,
                Stroke::new(1.0_f32, p.edge),
            );
            theme::mark(painter, ar.shrink(7.0), p.text);
            ui.add_space(10.0);
            let name = if model_name.is_empty() {
                "助手".to_string()
            } else {
                theme::truncate(&model_name, 32)
            };
            ui.label(
                RichText::new(name)
                    .size(14.0)
                    .strong()
                    .color(p.text),
            );
            ui.add_space(8.0);
            ui.label(
                RichText::new(fmt_stamp(self.cur().updated))
                    .size(10.0)
                    .color(p.dim),
            )
            .on_hover_text("会话最后更新时间");
        });
        ui.add_space(6.0);

        // ---- DSH TurnProcessNodeView：轮次完成行（33px、底边分隔线、可折叠本轮）----
        let failed = m.text.starts_with("[错误]");
        let fold_id = ui.make_persistent_id(("turnfold", conv_id.as_str(), i));
        let mut body_open = ui.data(|d| d.get_temp::<bool>(fold_id)).unwrap_or(true);
        let show_turn_row = !m.streaming && !failed && m.tokens > 0;
        if show_turn_row {
            let secs = m.gen_secs();
            let dur = if secs >= 60.0 {
                format!("{}分{:.0}秒", (secs / 60.0) as u32, secs % 60.0)
            } else {
                format!("{:.0}秒", secs)
            };
            ui.horizontal(|ui| {
                ui.add_space(40.0);
                let row_w = ui.available_width();
                let (rr, resp) = ui.allocate_exact_size(Vec2::new(row_w, 26.0), Sense::click());
                let h = ui.ctx().animate_bool_with_time(resp.id, resp.hovered(), 0.1);
                if h > 0.001 {
                    ui.painter()
                        .rect_filled(rr, CornerRadius::same(6), theme::hover_fill(p.page, p, h));
                }
                let label_g = ui.painter().layout_no_wrap(
                    "已完成，生成用时 ".to_string(),
                    FontId::proportional(13.0),
                    if resp.hovered() { p.text } else { p.muted },
                );
                let num_g = ui.painter().layout_no_wrap(
                    dur,
                    FontId::monospace(12.0),
                    if resp.hovered() { p.text } else { p.muted },
                );
                let total_w = label_g.size().x + num_g.size().x + 22.0;
                let x0 = rr.left();
                let cy = rr.center().y;
                let label_w = label_g.size().x;
                ui.painter().galley(
                    Pos2::new(x0, cy - label_g.size().y * 0.5),
                    label_g,
                    if resp.hovered() { p.text } else { p.muted },
                );
                ui.painter().galley(
                    Pos2::new(x0 + label_w, cy - num_g.size().y * 0.5),
                    num_g,
                    if resp.hovered() { p.text } else { p.muted },
                );
                theme::icon(
                    ui.painter(),
                    Rect::from_center_size(
                        Pos2::new(x0 + total_w + 4.0, cy),
                        Vec2::splat(14.0),
                    ),
                    if body_open { Icon::ChevronDown } else { Icon::ChevronRight },
                    if resp.hovered() { p.text } else { p.dim },
                );
                // DSH：整行底部 0.5px 分隔线
                ui.painter().line_segment(
                    [
                        Pos2::new(rr.left(), rr.bottom()),
                        Pos2::new(rr.right(), rr.bottom()),
                    ],
                    Stroke::new(0.5, p.line_soft),
                );
                let tip = format!(
                    "端到端 {:.1}s · 首字等待 {:.1}s · 纯生成 {:.1}s\n{}",
                    m.secs,
                    m.first_secs,
                    m.gen_secs(),
                    if body_open { "点击折叠本轮" } else { "点击展开本轮" }
                );
                if resp.on_hover_text(tip).clicked() {
                    body_open = !body_open;
                    ui.data_mut(|d| d.insert_temp(fold_id, body_open));
                }
            });
            ui.add_space(4.0);
        }

        // ---- 内容与操作，都缩进到与名字对齐（40px = 头像30 + gap10）----
        let body_visible = body_open || !show_turn_row;
        ui.horizontal(|ui| {
            ui.add_space(40.0);
            ui.vertical(|ui| {
                if !body_visible {
                    return;
                }
                // 正在流式思考时下面已经实时显示尾部内容了，别再重复一个折叠摘要
                let live_think =
                    m.streaming && m.text.trim().is_empty() && !m.reasoning.trim().is_empty();
                if !m.reasoning.trim().is_empty() && !live_think {
                    self.reasoning_ui(ui, p, i, &m.reasoning, m.streaming);
                }
                if m.text.is_empty() && m.streaming {
                    if m.think_started_at == 0 {
                        // 首个 token 还没到：模型在 prefill / 排队，不能算「思考」。
                        // 显示已等待时长，GPU 忙通常就是在做上下文预填充。
                        let waited = if m.started_at > 0 {
                            (theme::now_ms().saturating_sub(m.started_at) / 1000) as i64
                        } else {
                            0
                        };
                        let wdur = if waited >= 60 {
                            format!("{}分{}秒", waited / 60, waited % 60)
                        } else {
                            format!("{}秒", waited)
                        };
                        ui.horizontal(|ui| {
                            let (r, _) = ui.allocate_exact_size(Vec2::splat(14.0), Sense::hover());
                            let t = ui.input(|i| i.time) as f32;
                            let a = (t.sin() * 0.5 + 0.5) * 0.5 + 0.4;
                            ui.painter().circle_filled(r.center(), 3.0, theme::alpha(p.info, a));
                            ui.label(
                                RichText::new(format!("正在处理上下文… 已等待 {}", wdur))
                                    .size(13.5)
                                    .color(p.muted),
                            );
                        });
                        ui.label(
                            RichText::new("GPU 忙属于正常（预填充）；首个 token 返回后开始计时，Esc 可停止。")
                                .size(11.0)
                                .color(p.dim),
                        );
                    } else {
                        // DSH「深度求索中」式计时行：菱形 + 实时用时 + 动态省略号
                        // 用时从真正收到首个推理 token 起算，不含 prefill
                        let elapsed = if m.think_started_at > 0 {
                            (theme::now_ms().saturating_sub(m.think_started_at) / 1000) as i64
                        } else {
                            0
                        };
                        let dur = if elapsed >= 60 {
                            format!("{}分{}秒", elapsed / 60, elapsed % 60)
                        } else {
                            format!("{}秒", elapsed)
                        };
                        let dots = ((ui.input(|i| i.time) * 1.4) as usize) % 3 + 1;
                        ui.horizontal(|ui| {
                            let (r, _) = ui.allocate_exact_size(Vec2::splat(14.0), Sense::hover());
                            // 菱形图标（旋转 45° 的空心方块）
                            let c = r.center();
                            let s = 5.0_f32;
                            let pts = [
                                Pos2::new(c.x, c.y - s),
                                Pos2::new(c.x + s, c.y),
                                Pos2::new(c.x, c.y + s),
                                Pos2::new(c.x - s, c.y),
                            ];
                            ui.painter().add(egui::Shape::line(
                                pts.to_vec(),
                                Stroke::new(1.3, p.info),
                            ));
                            ui.label(
                                RichText::new(format!("思考中，用时 {}", dur))
                                    .size(13.5)
                                    .color(p.muted),
                            );
                            ui.label(
                                RichText::new("·".repeat(dots))
                                    .size(13.5)
                                    .color(theme::alpha(p.muted, 0.7)),
                            );
                        });
                        if !m.reasoning.is_empty() {
                            let chars: Vec<char> = m.reasoning.trim().chars().collect();
                            let start = chars.len().saturating_sub(260);
                            let tail: String = chars[start..].iter().collect();
                            egui::Frame::new()
                                .fill(p.raised)
                                .corner_radius(CornerRadius::same(10))
                                .inner_margin(Margin::symmetric(12, 9))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(tail).size(13.5).color(p.dim),
                                        )
                                        .wrap(),
                                    );
                                });
                        }
                    }
                } else if m.text.starts_with("[错误]") {
                    let detail = m.text.trim_start_matches("[错误]").trim().to_string();
                    // DSH：本轮运行失败 + 红点 + 错误详情
                    self.notice_card(
                        ui,
                        p,
                        p.danger,
                        "本轮运行失败",
                        "",
                        Some(&detail),
                        ("err", conv_id.as_str(), i),
                    );
                } else if !m.tool_calls.is_empty() && m.text.trim().is_empty() {
                    // 只请求工具、没有正文
                    ui.horizontal(|ui| {
                        badge(ui, p, "工具调用", p.info);
                        let names = m
                            .tool_calls
                            .iter()
                            .map(|c| c.name.as_str())
                            .collect::<Vec<_>>()
                            .join(" · ");
                        ui.label(RichText::new(names).size(12.5).color(p.soft));
                    });
                } else if m.text.trim().is_empty() {
                    self.notice_card(
                        ui,
                        p,
                        p.warning,
                        "模型没有返回正文",
                        "可能只输出了思考过程，或达到 max_tokens 上限。可在采样设置里调大后重试。",
                        None,
                        ("empty", conv_id.as_str(), i),
                    );
                } else {
                    render_md(ui, &m.text, p, &mut actions.copy);
                }

                // ---- footer：操作栏右对齐 hover 显示，统计灰色右对齐常驻 ----
                let streaming = m.streaming;
                let show_bar = !streaming || !m.text.trim().is_empty();
                if show_bar {
                    ui.add_space(4.0);
                    let bar_id = ui.id().with(("mbar", conv_id.as_str(), i));
                    let last = i + 1 == total;
                    let hovered = ui.rect_contains_pointer(ui.max_rect())
                        || self.hover_msg == Some((conv_id.clone(), i));
                    // 操作按钮常驻（淡显），hover/最后一条时高亮。
                    // 之前只在 hover 时创建控件，鼠标移向按钮的途中行会消失，
                    // 导致「总是碰不到」；常驻后点击区域始终存在。
                    let opacity = if last || hovered { 1.0_f32 } else { 0.45 };
                    let mut draw = |ui: &mut egui::Ui, alpha: f32, p: &Pal| {
                        ui.horizontal(|ui| {
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                // 与右缘轮次导航轨留出距离，避免导航轨的点击热区压住最右侧按钮
                                ui.add_space(12.0);
                                // 统计（tabular 数字、灰色）
                                if streaming {
                                    ui.label(
                                        RichText::new("生成中…")
                                            .size(12.0)
                                            .color(p.info)
                                            .strong(),
                                    );
                                } else if failed {
                                    ui.label(RichText::new("失败").size(12.0).color(p.danger));
                                } else if m.tokens > 0 {
                                    let tps = if m.gen_secs() > 0.01 {
                                        m.tokens as f64 / m.gen_secs()
                                    } else {
                                        0.0
                                    };
                                    ui.label(
                                        RichText::new(format!(
                                            "{} tok · {:.1} tok/s",
                                            fmt_tokens(m.tokens),
                                            tps
                                        ))
                                        .size(12.0)
                                        .color(p.dim),
                                    );
                                }
                                // DSH：时间戳在操作行内（完成的消息才显示）
                                if !streaming {
                                    let ts = m.finished_at;
                                    if ts > 0 {
                                        ui.label(
                                            RichText::new(fmt_msg_stamp(ts))
                                                .size(11.0)
                                                .color(theme::alpha(p.dim, 0.8)),
                                        );
                                    }
                                }
                                if alpha > 0.05 {
                                    let dim = theme::alpha(p.dim, alpha);
                                    let mut x_icon = |ui: &mut egui::Ui,
                                                      icon: Icon,
                                                      tip: &str,
                                                      danger: bool,
                                                      act: u8| {
                                        // 30px 点击区比 26px 更好点中（图标本身仍 16px）
                                        let (r, resp) = ui
                                            .allocate_exact_size(Vec2::splat(30.0), Sense::click());
                                        let h = ui
                                            .ctx()
                                            .animate_bool_with_time(resp.id, resp.hovered(), 0.1);
                                        if h > 0.001 {
                                            ui.painter().rect_filled(
                                                r,
                                                CornerRadius::same(7),
                                                theme::hover_fill(p.page, p, h),
                                            );
                                        }
                                        theme::icon(
                                            ui.painter(),
                                            r.shrink(7.0),
                                            icon,
                                            if resp.hovered() && danger {
                                                p.danger
                                            } else if resp.hovered() {
                                                p.text
                                            } else {
                                                dim
                                            },
                                        );
                                        if resp.on_hover_text(tip).clicked() {
                                            match act {
                                                0 => actions.copy = Some(m.text.clone()),
                                                1 => actions.branch = Some(i),
                                                2 => actions.regen = true,
                                                _ => actions.delete = Some(i),
                                            }
                                        }
                                    };
                                    if !failed {
                                        x_icon(ui, Icon::Message, "从这里分支新会话", false, 1);
                                    }
                                    if last {
                                        x_icon(ui, Icon::Refresh, "重新生成", false, 2);
                                    }
                                    x_icon(ui, Icon::Trash, "删除", true, 3);
                                    x_icon(ui, Icon::Copy, "复制", false, 0);
                                }
                            });
                        });
                    };
                    draw(ui, opacity, p);
                }
            });
        });
        ui.add_space(6.0);
    }

    /// DSH 式思考折叠行：24px 单行 [图标 · 摘要]，流式时 shimmer 扫光。
    fn reasoning_ui(
        &mut self,
        ui: &mut egui::Ui,
        p: &Pal,
        i: usize,
        text: &str,
        streaming: bool,
    ) {
        let id = ui.make_persistent_id(("reason", &self.cur().id, i));
        let mut open = ui.data(|d| d.get_temp::<bool>(id).unwrap_or(false));
        // DSH 摘要规则：流式取最近完成段落的首行；完成取全文首行；去掉 markdown 加粗号
        let summary = {
            let trimmed = text.trim();
            let src = if streaming {
                // 最近一个空行之前的段落 = 最近完成的段落
                trimmed
                    .rsplit_once("\n\n")
                    .map(|(_, tail)| tail)
                    .unwrap_or(trimmed)
            } else {
                trimmed
            };
            let first_line = src.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
            let n: String = first_line.trim_start_matches('#').trim().trim_matches('*').to_string();
            theme::truncate(&n, 46)
        };
        // 单行宽随摘要自适应，右端留 chevron
        let galley = ui.painter().layout_no_wrap(
            format!("思考 · {summary}"),
            FontId::proportional(13.0),
            p.dim,
        );
        let w = (galley.size().x + 34.0 + 16.0).min(ui.available_width());
        let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 24.0), Sense::click());
        let h = ui.ctx().animate_bool_with_time(resp.id, resp.hovered(), 0.12);
        if h > 0.001 {
            ui.painter()
                .rect_filled(rect, CornerRadius::same(7), theme::hover_fill(p.page, p, h));
        }
        // DSH 思考行菱形图标
        {
            let c = Pos2::new(rect.left() + 11.0, rect.center().y);
            let s = 6.0_f32;
            let pts = vec![
                Pos2::new(c.x, c.y - s),
                Pos2::new(c.x + s, c.y),
                Pos2::new(c.x, c.y + s),
                Pos2::new(c.x - s, c.y),
            ];
            ui.painter()
                .add(egui::Shape::line(pts, Stroke::new(1.3, p.dim)));
        }
        ui.painter().galley(
            Pos2::new(rect.left() + 20.0, rect.center().y - galley.size().y * 0.5),
            galley,
            p.dim,
        );
        // 流式时文字上盖一条 105deg 扫光（DSH TextShimmer 的简化版）
        if streaming && !open {
            let t = (ui.input(|i| i.time) % 1.6) / 1.6;
            let x = rect.left() + (rect.width() + 60.0) * t as f32 - 30.0;
            let band = Rect::from_min_max(Pos2::new(x, rect.top()), Pos2::new(x + 30.0, rect.bottom()));
            let mixp = ((band.center().x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
            let col = theme::mix(p.dim, p.page, 0.55 * (1.0 - (mixp - 0.5).abs() * 2.0).max(0.0));
            ui.painter()
                .rect_filled(band.intersect(rect), CornerRadius::ZERO, theme::alpha(col, 0.35));
        }
        theme::icon(
            ui.painter(),
            Rect::from_center_size(
                Pos2::new(rect.right() - 9.0, rect.center().y),
                Vec2::splat(12.0),
            ),
            if open { Icon::ChevronDown } else { Icon::ChevronRight },
            p.dim,
        );
        if resp.clicked() {
            open = !open;
            ui.data_mut(|d| d.insert_temp(id, open));
        }
        if open {
            egui::Frame::new()
                .fill(p.raised)
                .corner_radius(CornerRadius::same(10))
                .inner_margin(Margin::symmetric(12, 10))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    let chars = text.chars().count();
                    let mut job = inline_job(text.trim(), 14.0, p);
                    job.wrap.max_width = ui.available_width();
                    if chars > 900 {
                        egui::ScrollArea::vertical().id_salt("rscroll").max_height(280.0).show(ui, |ui| {
                            ui.add(egui::Label::new(job));
                        });
                    } else {
                        ui.add(egui::Label::new(job));
                    }
                });
            ui.add_space(6.0);
        }
        ui.add_space(4.0);
    }
}

// ---------------------------------------------------------------------------
// 模型库 / 服务
// ---------------------------------------------------------------------------

fn card(ui: &mut egui::Ui, p: &Pal, add: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::new()
        .fill(p.raised)
        .stroke(Stroke::new(1.0_f32, p.edge))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::symmetric(16, 14))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add(ui);
        });
    ui.add_space(10.0);
}

fn badge(ui: &mut egui::Ui, _p: &Pal, label: &str, color: Color32) {
    egui::Frame::new()
        .fill(theme::alpha(color, 0.14))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.label(RichText::new(label).size(10.0).color(color));
        });
}

fn pill_mini(
    ui: &mut egui::Ui,
    p: &Pal,
    rect: Rect,
    label: &str,
    fg: Color32,
    fill: Color32,
    id: egui::Id,
) -> bool {
    let resp = ui.interact(rect, id, Sense::click());
    let h = ui
        .ctx()
        .animate_bool_with_time(resp.id, resp.hovered(), 0.1);
    ui.painter()
        .rect_filled(rect, CornerRadius::same(7), theme::mix(fill, p.text, 0.06 * h));
    ui.painter().rect_stroke(
        rect,
        CornerRadius::same(7),
        Stroke::new(1.0_f32, p.edge),
        StrokeKind::Inside,
    );
    ui.painter().text(
        rect.center(),
        Align2::CENTER_CENTER,
        label,
        FontId::proportional(12.0),
        fg,
    );
    resp.clicked()
}

fn mini_icon(ui: &mut egui::Ui, p: &Pal, rect: Rect, icon: Icon, id: egui::Id, danger: bool) -> bool {
    let resp = ui.interact(rect, id, Sense::click());
    let h = ui
        .ctx()
        .animate_bool_with_time(resp.id, resp.hovered(), 0.1);
    if h > 0.001 {
        ui.painter().rect_filled(
            rect,
            CornerRadius::same(7),
            theme::hover_fill(p.raised, p, h),
        );
    }
    theme::icon(
        ui.painter(),
        rect.shrink(6.0),
        icon,
        if resp.hovered() && danger {
            p.danger
        } else if resp.hovered() {
            p.text
        } else {
            p.dim
        },
    );
    resp.clicked()
}

impl App {
    fn library_ui(&mut self, ui: &mut egui::Ui, p: &Pal) {
        ui.add_space(18.0);
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.label(
                    RichText::new("模型库")
                        .font(theme::font_sb(26.0))
                        .color(p.text),
                );
                let total: u64 = self.models.iter().map(|m| m.size).sum();
                let sub = if self.scanning {
                    "正在扫描模型目录…".to_string()
                } else {
                    format!(
                        "{} 个模型 · {} · 用量化/参数徽章快速辨认",
                        self.models.len(),
                        human(total)
                    )
                };
                ui.label(RichText::new(sub).size(12.0).color(p.dim));
            });
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if pill_button(ui, p, "打开模型目录").clicked() {
                    if let Some(d) = self.cfg.model_dirs.first() {
                        let _ = std::fs::create_dir_all(d);
                        let _ = std::process::Command::new("explorer.exe").arg(d).spawn();
                    } else {
                        reveal(&crate::config::config_path().to_string_lossy());
                    }
                }
                if pill_button(ui, p, "刷新").clicked() {
                    self.reload();
                }
                if pill_button(ui, p, "下载模型…").clicked() {
                    self.open_model_download();
                }
            });
        });
        ui.add_space(14.0);

        // 搜索
        let search_w = ui.available_width().min(420.0);
        egui::Frame::new()
            .fill(p.field)
            .stroke(Stroke::new(1.0_f32, p.edge))
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::symmetric(10, 6))
            .show(ui, |ui| {
                ui.set_width(search_w);
                ui.horizontal(|ui| {
                    let (r, _) = ui.allocate_exact_size(Vec2::splat(14.0), Sense::hover());
                    theme::icon(ui.painter(), r, Icon::Search, p.dim);
                    ui.add(
                        egui::TextEdit::singleline(&mut self.lib_filter)
                            .frame(false)
                            .desired_width(f32::INFINITY)
                            .hint_text(RichText::new("按名称过滤模型").size(13.0).color(p.dim)),
                    );
                });
            });
        ui.add_space(18.0);

        let avail = ui.available_width();
        let act_w = 196.0;
        let size_w = 76.0;
        let name_w = (avail - act_w - size_w).max(150.0);

        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            ui.allocate_ui_with_layout(
                Vec2::new(name_w, 18.0),
                Layout::left_to_right(Align::Center),
                |ui| {
                    ui.set_min_width(name_w);
                    ui.label(RichText::new("模型").size(11.0).color(p.dim));
                },
            );
            ui.allocate_ui_with_layout(
                Vec2::new(size_w, 18.0),
                Layout::right_to_left(Align::Center),
                |ui| {
                    ui.set_min_width(size_w);
                    ui.label(RichText::new("大小").size(11.0).color(p.dim));
                },
            );
            ui.allocate_ui_with_layout(
                Vec2::new(act_w, 18.0),
                Layout::right_to_left(Align::Center),
                |ui| {
                    ui.set_min_width(act_w);
                    ui.label(RichText::new("操作").size(11.0).color(p.dim));
                },
            );
        });
        ui.add_space(4.0);

        if self.models.is_empty() {
            ui.add_space(30.0);
            ui.vertical_centered(|ui| {
                ui.label(
                    RichText::new("没有发现模型")
                        .font(theme::font_sb(18.0))
                        .color(p.text),
                );
                ui.add_space(6.0);
                let dirs = self.cfg.model_dirs.join("  ·  ");
                ui.label(
                    RichText::new(format!("把 .gguf 放进：{dirs}"))
                        .size(12.0)
                        .color(p.dim),
                );
                ui.add_space(14.0);
                if pill_button(ui, p, "重新扫描").clicked() {
                    self.reload();
                }
            });
            return;
        }

        let f = self.lib_filter.to_lowercase();
        let mut use_now: Option<usize> = None;
        let mut params_now: Option<String> = None;
        let mut reveal_now: Option<String> = None;
        let mut delete_now: Option<usize> = None;
        let mut select_now: Option<usize> = None;

        let row_h = 54.0;
        egui::ScrollArea::vertical()
            .id_salt("library")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                for i in 0..self.models.len() {
                    let (id, path, size, line) = {
                        let m = &self.models[i];
                        (
                            m.id.clone(),
                            m.path.clone(),
                            m.size,
                            self.cfg.line_for(&m.id),
                        )
                    };
                    if !f.is_empty() && !id.to_lowercase().contains(&f) {
                        continue;
                    }
                    let vision = self.vision_of(&path);
                    let active = self.selected == Some(i);
                    let (rect, resp) = ui.allocate_exact_size(
                        Vec2::new(ui.available_width(), row_h),
                        Sense::click(),
                    );
                    let h = ui.ctx().animate_bool_with_time(resp.id, resp.hovered(), 0.1);
                    if active || h > 0.001 {
                        ui.painter().rect_filled(
                            rect,
                            CornerRadius::same(10),
                            if active {
                                theme::row_fill(p)
                            } else {
                                theme::hover_fill(p.page, p, h)
                            },
                        );
                    }
                    ui.painter().rect_stroke(
                        rect,
                        CornerRadius::same(10),
                        Stroke::new(1.0_f32, p.edge),
                        StrokeKind::Inside,
                    );

                    let name_rect = Rect::from_min_size(
                        Pos2::new(rect.left() + 12.0, rect.top() + 8.0),
                        Vec2::new(name_w - 24.0, 22.0),
                    );
                    let shown = theme::truncate(
                        &id,
                        (((name_w - 70.0) / 7.6) as usize).clamp(8, 46),
                    );
                    let mut galley = ui.painter().layout_no_wrap(
                        shown,
                        FontId::new(14.0, FontFamily::Proportional),
                        p.text,
                    );
                    if vision {
                        let limit = name_w - 68.0;
                        if galley.size().x > limit && limit > 40.0 {
                            let cnt = id.chars().count().max(1);
                            let avg = galley.size().x / cnt as f32;
                            let fit = ((limit / avg).floor() as usize).max(4);
                            if fit < id.chars().count() {
                                galley = ui.painter().layout_no_wrap(
                                    theme::truncate(&id, fit),
                                    FontId::new(14.0, FontFamily::Proportional),
                                    p.text,
                                );
                            }
                        }
                    }
                    let name_px = galley.size().x;
                    ui.painter()
                        .galley(name_rect.min, galley, p.text);
                    if vision {
                        let br = Rect::from_min_size(
                            Pos2::new(name_rect.left() + name_px + 8.0, rect.top() + 9.0),
                            Vec2::new(46.0, 18.0),
                        );
                        ui.painter().rect_filled(
                            br,
                            CornerRadius::same(5),
                            theme::alpha(p.info, 0.14),
                        );
                        ui.painter().text(
                            br.center(),
                            Align2::CENTER_CENTER,
                            "多模态",
                            FontId::proportional(10.0),
                            p.info,
                        );
                    }

                    let mut meta = vec![quant_of(&id), line.clone()];
                    let par = params_of(&id);
                    if !par.is_empty() {
                        meta.insert(1, par);
                    }
                    if self.cfg.overrides_for(&id).is_some() {
                        meta.push("已设参数".into());
                    }
                    ui.painter().text(
                        Pos2::new(rect.left() + 12.0, rect.top() + 31.0),
                        Align2::LEFT_TOP,
                        meta.join("  ·  "),
                        FontId::new(11.0, FontFamily::Proportional),
                        p.dim,
                    );

                    let size_rect = Rect::from_min_size(
                        Pos2::new(rect.left() + name_w, rect.top()),
                        Vec2::new(size_w, row_h),
                    );
                    ui.painter().text(
                        Pos2::new(size_rect.right() - 10.0, size_rect.center().y),
                        Align2::RIGHT_CENTER,
                        human(size),
                        FontId::new(12.0, FontFamily::Proportional),
                        p.muted,
                    );

                    let cy = rect.center().y;
                    let right = rect.right() - 8.0;
                    let trash_r = Rect::from_center_size(Pos2::new(right - 13.0, cy), Vec2::splat(28.0));
                    let folder_r = Rect::from_center_size(Pos2::new(right - 43.0, cy), Vec2::splat(28.0));
                    let params_r = Rect::from_min_size(
                        Pos2::new(right - 70.0 - 54.0, cy - 13.0),
                        Vec2::new(54.0, 26.0),
                    );
                    let use_r = Rect::from_min_size(
                        Pos2::new(right - 70.0 - 54.0 - 8.0 - 48.0, cy - 13.0),
                        Vec2::new(48.0, 26.0),
                    );
                    let mut hit = false;
                    if pill_mini(ui, p, use_r, "使用", p.on_primary, p.primary, ui.id().with(("use", i))) {
                        use_now = Some(i);
                        hit = true;
                    }
                    if pill_mini(
                        ui,
                        p,
                        params_r,
                        "参数",
                        p.text,
                        p.field,
                        ui.id().with(("par", i)),
                    ) {
                        params_now = Some(id.clone());
                        hit = true;
                    }
                    if mini_icon(ui, p, folder_r, Icon::Folder, ui.id().with(("dir", i)), false) {
                        reveal_now = Some(path.clone());
                        hit = true;
                    }
                    if mini_icon(ui, p, trash_r, Icon::Trash, ui.id().with(("del", i)), true) {
                        delete_now = Some(i);
                        hit = true;
                    }
                    if resp.clicked() && !hit {
                        select_now = Some(i);
                    }
                }
                ui.add_space(20.0);
            });

        if let Some(i) = select_now {
            self.selected = Some(i);
        }
        if let Some(i) = use_now {
            self.use_model_in_chat(i);
        }
        if let Some(id) = params_now {
            self.open_params_editor(&id);
        }
        if let Some(path) = reveal_now {
            reveal(&path);
        }
        if let Some(i) = delete_now {
            self.confirm_delete = Some(i);
        }
    }

    fn server_ui(&mut self, ui: &mut egui::Ui, p: &Pal) {
        if !self.cfg.lines.is_empty() && self.versions.is_empty() && self.version_rx.is_none() {
            self.start_version_probe();
        }
        ui.add_space(18.0);
        let (active, busy) = match self.launcher.try_lock() {
            Ok(l) => (l.active(), false),
            Err(_) => (Vec::new(), true),
        };
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.label(
                    RichText::new("服务")
                        .font(theme::font_sb(26.0))
                        .color(p.text),
                );
                ui.label(
                    RichText::new(format!(
                        "OpenAI 兼容端点 · 127.0.0.1:{} · 正在加载模型时状态可能延迟",
                        self.port
                    ))
                    .size(12.0)
                    .color(p.dim),
                );
            });
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let (r, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                ui.painter().circle_filled(r.center(), 3.5, p.success);
                ui.label(RichText::new("运行中").size(12.0).color(p.muted));
            });
        });
        // 有历史错误时给一条可点击入口，避免日志一闪而过无处可查
        if self.error_log.is_some() {
            let resp = ui.add(
                egui::Label::new(
                    RichText::new("最近一次错误：…（点击查看）")
                        .size(11.5)
                        .color(p.danger),
                )
                .sense(Sense::click()),
            );
            if resp.clicked() {
                self.error_panel = true;
            }
            ui.add_space(8.0);
        }
        ui.add_space(14.0);

        egui::ScrollArea::vertical()
            .id_salt("server")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                // 接口
                card(ui, p, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("接口").font(theme::font_sb(15.0)).color(p.text),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if pill_button(ui, p, "打开网页").clicked() {
                                open_url(&format!("http://127.0.0.1:{}/", self.port));
                            }
                            if pill_button(ui, p, "复制地址").clicked() {
                                ui.ctx()
                                    .copy_text(format!("http://127.0.0.1:{}/v1", self.port));
                            }
                        });
                    });
                    ui.add_space(8.0);
                    for (method, path, desc) in [
                        ("GET", "/v1/models", "列出模型"),
                        ("POST", "/v1/chat/completions", "对话（流式 SSE）"),
                        ("POST", "/v1/completions", "文本补全"),
                        ("GET", "/health", "健康检查"),
                        ("GET", "/lines", "线路与运行状态"),
                        ("GET", "/", "内置网页界面"),
                    ] {
                        ui.horizontal(|ui| {
                            let (mr, _) = ui.allocate_exact_size(Vec2::new(38.0, 18.0), Sense::hover());
                            ui.painter().rect_filled(
                                mr,
                                CornerRadius::same(4),
                                theme::alpha(
                                    if method == "GET" { p.info } else { p.success },
                                    0.14,
                                ),
                            );
                            ui.painter().text(
                                mr.center(),
                                Align2::CENTER_CENTER,
                                method,
                                FontId::monospace(9.5),
                                if method == "GET" { p.info } else { p.success },
                            );
                            ui.label(
                                RichText::new(path)
                                    .size(12.5)
                                    .family(FontFamily::Monospace)
                                    .color(p.soft),
                            );
                            ui.label(RichText::new(desc).size(11.0).color(p.dim));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ghost_icon(ui, p, Icon::Copy, "复制完整地址").clicked() {
                                    ui.ctx().copy_text(format!(
                                        "http://127.0.0.1:{}{}",
                                        self.port, path
                                    ));
                                }
                            });
                        });
                    }
                });

                // 已加载
                card(ui, p, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("已加载模型")
                                .font(theme::font_sb(15.0))
                                .color(p.text),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(
                                RichText::new(format!("{} 个后端", active.len()))
                                    .size(11.0)
                                    .color(p.dim),
                            );
                        });
                    });
                    ui.add_space(6.0);
                    if busy {
                        ui.label(
                            RichText::new("正在拉起后端，加载完成后这里会刷新。")
                                .size(12.0)
                                .color(p.warning),
                        );
                    } else if active.is_empty() {
                        ui.label(
                            RichText::new("当前没有加载中的后端。发送第一条消息时会自动拉起。")
                                .size(12.0)
                                .color(p.dim),
                        );
                    } else {
                        for (line, port, model) in &active {
                            let stem = std::path::Path::new(model)
                                .file_stem()
                                .map(|s| s.to_string_lossy().to_string())
                                .unwrap_or_else(|| model.clone());
                            ui.horizontal(|ui| {
                                let (r, _) =
                                    ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                                ui.painter().circle_filled(r.center(), 3.0, p.success);
                                ui.label(
                                    RichText::new(theme::truncate(&stem, 28))
                                        .size(13.0)
                                        .color(p.text),
                                );
                                ui.label(
                                    RichText::new(format!("{line} · :{port}"))
                                        .size(11.0)
                                        .color(p.dim),
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if pill_button(ui, p, "停止").clicked() {
                                        self.stop_line_backend(line, ui.ctx(), true);
                                    }
                                    if ghost_icon(ui, p, Icon::External, "打开该后端网页").clicked() {
                                        open_url(&format!("http://127.0.0.1:{port}/"));
                                    }
                                });
                            });
                            ui.add_space(4.0);
                        }
                    }
                });

                // 线路
                card(ui, p, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("线路")
                                .font(theme::font_sb(15.0))
                                .color(p.text),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if pill_button(ui, p, "管理线路").clicked() {
                                self.settings_open = true;
                                self.settings_tab = SettingsTab::Runtime;
                                self.start_version_probe();
                            }
                        });
                    });
                    ui.add_space(6.0);
                    if self.cfg.lines.is_empty() {
                        ui.label(
                            RichText::new("还没有登记任何线路。去「设置 → 运行时」添加一份 llama.cpp。")
                                .size(12.0)
                                .color(p.warning),
                        );
                    }
                    for l in &self.cfg.lines {
                        let is_active = active.iter().any(|(n, _, _)| n == &l.name);
                        let models_n = self
                            .models
                            .iter()
                            .filter(|m| self.cfg.line_for(&m.id) == l.name)
                            .count();
                        ui.horizontal(|ui| {
                            let (r, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                            ui.painter().circle_filled(
                                r.center(),
                                3.0,
                                if is_active { p.success } else { p.dim },
                            );
                            ui.label(
                                RichText::new(&l.name).size(13.0).color(p.text),
                            );
                            if l.name == self.cfg.default_line {
                                badge(ui, p, "默认", p.info);
                            }
                            if !std::path::Path::new(&l.exe).is_file() {
                                badge(ui, p, "文件缺失", p.danger);
                            }
                            ui.label(
                                RichText::new(format!(
                                    "{} · {} 个模型 · {}",
                                    if is_active { "运行中" } else { "空闲" },
                                    models_n,
                                    self.versions
                                        .get(&l.name)
                                        .map(|v| short_version(v))
                                        .unwrap_or_else(|| "版本未检测".into())
                                ))
                                .size(11.0)
                                .color(p.dim),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ghost_icon(ui, p, Icon::Folder, "打开 exe 所在目录").clicked() {
                                    if let Some(d) = std::path::Path::new(&l.exe).parent() {
                                        let _ = std::process::Command::new("explorer.exe")
                                            .arg(d)
                                            .spawn();
                                    }
                                }
                            });
                        });
                        ui.add_space(4.0);
                    }
                });

                // 日志
                card(ui, p, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("后端日志")
                                .font(theme::font_sb(15.0))
                                .color(p.text),
                        );
                        ui.add_space(6.0);
                        for l in self.cfg.lines.iter() {
                            let sel = self.server_log_line == l.name;
                            if pill_choice(ui, p, &theme::truncate(&l.name, 12), sel).clicked() {
                                self.server_log_line = l.name.clone();
                                self.log_cache = None;
                            }
                        }
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ghost_icon(ui, p, Icon::Refresh, "刷新日志").clicked() {
                                self.log_cache = None;
                            }
                            if ghost_icon(ui, p, Icon::Folder, "打开日志目录").clicked() {
                                reveal(&runner::log_file(&self.server_log_line).to_string_lossy());
                            }
                        });
                    });
                    ui.add_space(8.0);
                    let line = self.server_log_line.clone();
                    let now = ui.input(|i| i.time);
                    let stale = self
                        .log_cache
                        .as_ref()
                        .map(|(l, t, _)| l != &line || now - *t > 1.5)
                        .unwrap_or(true);
                    if stale {
                        let text = runner::log_tail(&line, 5000);
                        self.log_cache = Some((line.clone(), now, text));
                    }
                    let text = self
                        .log_cache
                        .as_ref()
                        .map(|(_, _, t)| t.clone())
                        .unwrap_or_default();
                    egui::Frame::new()
                        .fill(p.code)
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::symmetric(10, 8))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            egui::ScrollArea::vertical()
                                .id_salt("server_log")
                                .max_height(210.0)
                                .stick_to_bottom(true)
                                .show(ui, |ui| {
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(if text.is_empty() {
                                                "（还没有日志，发送一条消息让后端启动）"
                                            } else {
                                                &text
                                            })
                                            .size(11.0)
                                            .family(FontFamily::Monospace)
                                            .color(p.soft),
                                        )
                                        .wrap(),
                                    );
                                });
                        });
                    if self.cfg.lines.len() > 1 {
                        ui.add_space(4.0);
                        hint(ui, p, "切换线路可查看对应后端的启动与推理日志。");
                    }
                });
                ui.add_space(20.0);
            });
    }
}

// ---------------------------------------------------------------------------
// 插件页（DSH 式「一切皆插件」：目录 + plugin.json + JSON-RPC 进程）
// ---------------------------------------------------------------------------

impl App {
    /// 从 plugins.json 重新读注册表，并刷新各插件目录里的清单缓存。
    fn refresh_plugins(&mut self) {
        self.plugins = Registry::load().plugins;
        self.plugin_meta = self
            .plugins
            .iter()
            .map(|e| {
                let m = crate::plugin::read_manifest(std::path::Path::new(&e.dir)).ok();
                (e.id.clone(), m)
            })
            .collect();
    }

    fn save_plugins(&mut self, now: f64) -> bool {
        let reg = Registry {
            plugins: self.plugins.clone(),
        };
        match reg.save() {
            Ok(()) => true,
            Err(e) => {
                self.toast = Some((format!("保存插件列表失败：{e}"), now + 6.0));
                false
            }
        }
    }

    fn add_plugin(&mut self, now: f64) {
        let Some(dir) = rfd::FileDialog::new()
            .set_title("选择插件目录（内含 plugin.json）")
            .pick_folder()
        else {
            return;
        };
        let mut reg = Registry {
            plugins: self.plugins.clone(),
        };
        match reg.install(&dir) {
            Ok(m) => {
                let name = m.display_name().to_string();
                self.plugins = reg.plugins;
                if self.save_plugins(now) {
                    self.refresh_plugins();
                    self.reload_tools();
                    self.toast = Some((format!("已添加插件：{name}"), now + 3.0));
                }
            }
            Err(e) => self.toast = Some((e, now + 6.0)),
        }
    }

    fn toggle_plugin(&mut self, id: &str, on: bool, now: f64) {
        let mut reg = Registry {
            plugins: self.plugins.clone(),
        };
        if reg.set_enabled(id, on) {
            self.plugins = reg.plugins;
            if self.save_plugins(now) {
                self.reload_tools();
                self.toast = Some((
                    format!("{id} 已{}", if on { "启用" } else { "停用" }),
                    now + 2.5,
                ));
            }
        }
    }

    fn remove_plugin(&mut self, id: &str, now: f64) {
        let mut reg = Registry {
            plugins: self.plugins.clone(),
        };
        if reg.remove(id) {
            self.plugins = reg.plugins;
            self.plugin_meta.remove(id);
            if self
                .plugin_log
                .as_ref()
                .map(|(n, _, _)| n == id)
                .unwrap_or(false)
            {
                self.plugin_log = None;
            }
            self.save_plugins(now);
            self.reload_tools();
            self.toast = Some((format!("已从列表移除 {id}（文件仍在磁盘上）"), now + 3.5));
        }
    }

    fn probe_plugin(&mut self, id: &str) {
        let Some(e) = self.plugins.iter().find(|p| p.id == id).cloned() else {
            return;
        };
        match crate::plugin::read_manifest(std::path::Path::new(&e.dir)) {
            Ok(m) => {
                let label = m.display_name().to_string();
                self.plugin_log = Some((
                    label,
                    vec!["正在启动插件进程…".into(), format!("目录：{}", e.dir)],
                    true,
                ));
                self.plugin_probe_rx =
                    Some((id.to_string(), crate::plugin::start_probe(e.dir.clone(), m)));
            }
            Err(err) => {
                self.plugin_log = Some((id.to_string(), vec![err], false));
            }
        }
    }

    fn poll_plugins(&mut self) {
        let done = match &self.plugin_probe_rx {
            None => None,
            Some((id, rx)) => match rx.try_recv() {
                Ok(r) => Some((id.clone(), r)),
                Err(std::sync::mpsc::TryRecvError::Empty) => None,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => Some((
                    id.clone(),
                    crate::plugin::Probe {
                        ok: false,
                        log: vec!["测试线程异常退出".into()],
                    },
                )),
            },
        };
        if let Some((id, r)) = done {
            self.plugin_log = Some((id, r.log, r.ok));
            self.plugin_probe_rx = None;
        }
    }

    fn plugins_ui(&mut self, ui: &mut egui::Ui, p: &Pal) {
        let now = ui.ctx().input(|i| i.time);
        ui.add_space(18.0);
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.label(RichText::new("插件").font(theme::font_sb(26.0)).color(p.text));
                let on = self.plugins.iter().filter(|x| x.enabled).count();
                let extra = if self.tool_defs.is_empty() {
                    String::new()
                } else {
                    format!(" · 已加载 {} 个工具", self.tool_defs.len())
                };
                ui.label(
                    RichText::new(format!(
                        "{} 个插件 · {} 个已启用 · 能力由 plugin.json 声明{}",
                        self.plugins.len(),
                        on,
                        extra
                    ))
                    .size(12.0)
                    .color(p.dim),
                );
            });
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if pill_button(ui, p, "添加插件…").clicked() {
                    self.add_plugin(now);
                }
                if pill_button(ui, p, "刷新").clicked() {
                    self.refresh_plugins();
                }
                if pill_button(ui, p, "打开插件目录").clicked() {
                    let d = crate::plugin::plugins_dir();
                    let _ = std::fs::create_dir_all(&d);
                    let _ = std::process::Command::new("explorer.exe").arg(d).spawn();
                }
            });
        });
        ui.add_space(6.0);
        hint(
            ui,
            p,
            "插件 = 一个目录 + plugin.json + 一个走 JSON-RPC 的进程。当前落在能力层（工具 / 命令 / 上下文），不加载 React UI 插件。",
        );
        ui.add_space(6.0);
        // MCP：配置文件驱动，改完点「重新加载工具」即可生效
        ui.horizontal(|ui| {
            ui.label(RichText::new("MCP 服务").size(12.0).color(p.muted));
            let mcp = crate::tool::mcp_path();
            ui.label(
                RichText::new(theme::truncate(&mcp.display().to_string(), 70))
                    .size(10.5)
                    .family(FontFamily::Monospace)
                    .color(p.dim),
            );
            if pill_button(ui, p, "编辑 mcp.json").clicked() {
                if !mcp.exists() {
                    if let Some(d) = mcp.parent() {
                        let _ = std::fs::create_dir_all(d);
                    }
                    let _ = std::fs::write(
                        &mcp,
                        "{\n  \"servers\": [\n    {\n      \"name\": \"fs\",\n      \"command\": \"npx\",\n      \"args\": [\"-y\", \"@modelcontextprotocol/server-filesystem\", \"D:\\\\code\"]\n    }\n  ]\n}\n",
                    );
                }
                let _ = std::process::Command::new("notepad.exe").arg(&mcp).spawn();
            }
            if pill_button(ui, p, "重新加载工具").clicked() {
                self.reload_tools();
                self.toast = Some(("正在重新加载工具…".into(), now + 2.0));
            }
        });
        ui.add_space(12.0);

        egui::ScrollArea::vertical()
            .id_salt("plugins")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                if let Some((name, lines, ok)) = self.plugin_log.clone() {
                    card(ui, p, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(format!("测试启动 · {name}"))
                                    .font(theme::font_sb(15.0))
                                    .color(p.text),
                            );
                            badge(
                                ui,
                                p,
                                if ok { "通过" } else { "失败" },
                                if ok { p.success } else { p.danger },
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if pill_button(ui, p, "关闭").clicked() {
                                    self.plugin_log = None;
                                }
                                if self.plugin_probe_rx.is_some() {
                                    ui.spinner();
                                }
                            });
                        });
                        ui.add_space(6.0);
                        egui::Frame::new()
                            .fill(p.code)
                            .corner_radius(CornerRadius::same(8))
                            .inner_margin(Margin::symmetric(10, 8))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                for line in &lines {
                                    ui.label(
                                        RichText::new(line)
                                            .size(11.0)
                                            .family(FontFamily::Monospace)
                                            .color(if line.starts_with('!') {
                                                p.warning
                                            } else {
                                                p.soft
                                            }),
                                    );
                                }
                            });
                    });
                }

                if self.plugins.is_empty() {
                    ui.add_space(26.0);
                    ui.vertical_centered(|ui| {
                        ui.label(
                            RichText::new("还没有插件")
                                .font(theme::font_sb(18.0))
                                .color(p.text),
                        );
                        ui.add_space(6.0);
                        ui.label(
                            RichText::new(
                                "点「添加插件…」选一个包含 plugin.json 的目录；插件文件不会被复制。",
                            )
                            .size(12.0)
                            .color(p.dim),
                        );
                        ui.add_space(14.0);
                        if pill_button(ui, p, "添加插件…").clicked() {
                            self.add_plugin(now);
                        }
                        ui.add_space(18.0);
                        egui::Frame::new()
                            .fill(p.code)
                            .corner_radius(CornerRadius::same(10))
                            .inner_margin(Margin::symmetric(14, 10))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(
                                        "// <插件目录>/plugin.json\n{\n  \"id\": \"my-plugin\",\n  \"name\": \"My Plugin\",\n  \"version\": \"1.0.0\",\n  \"entry\": [\"node\", \"main.js\"],\n  \"capabilities\": [\"tools\", \"commands\"]\n}",
                                    )
                                    .size(11.0)
                                    .family(FontFamily::Monospace)
                                    .color(p.soft),
                                );
                            });
                        ui.add_space(10.0);
                        ui.label(
                            RichText::new("测试启动会执行 initialize + ping，5 秒无响应即判失败。")
                                .size(11.0)
                                .color(p.dim),
                        );
                    });
                    ui.add_space(26.0);
                } else {
                    let items: Vec<PluginEntry> = self.plugins.clone();
                    for e in items {
                        let meta = self.plugin_meta.get(&e.id).cloned().flatten();
                        let broken = meta.is_none();
                        let (title, version, desc, caps, perms) = match &meta {
                            Some(m) => (
                                m.display_name().to_string(),
                                m.version.clone(),
                                m.description.clone(),
                                m.capabilities.clone(),
                                m.permissions.clone(),
                            ),
                            None => (
                                e.id.clone(),
                                String::new(),
                                String::new(),
                                Vec::new(),
                                Vec::new(),
                            ),
                        };
                        let mut toggle: Option<bool> = None;
                        let mut remove = false;
                        let mut probe = false;
                        let mut open = false;
                        card(ui, p, |ui| {
                            ui.horizontal(|ui| {
                                ui.vertical(|ui| {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new(&title)
                                                .font(theme::font_sb(15.0))
                                                .color(p.text),
                                        );
                                        if !version.is_empty() {
                                            badge(ui, p, &version, p.info);
                                        }
                                        badge(
                                            ui,
                                            p,
                                            if e.enabled { "已启用" } else { "已停用" },
                                            if e.enabled { p.success } else { p.dim },
                                        );
                                        if broken {
                                            badge(ui, p, "清单缺失", p.danger);
                                        }
                                    });
                                    let sub = if desc.is_empty() {
                                        e.id.clone()
                                    } else {
                                        format!("{} · {}", e.id, desc)
                                    };
                                    ui.label(RichText::new(sub).size(11.5).color(p.dim));
                                    if !caps.is_empty() || !perms.is_empty() {
                                        ui.horizontal(|ui| {
                                            for c in &caps {
                                                badge(ui, p, c, p.info);
                                            }
                                            for r in &perms {
                                                badge(ui, p, r, p.warning);
                                            }
                                        });
                                    }
                                    ui.label(
                                        RichText::new(theme::truncate(&e.dir, 90))
                                            .size(10.5)
                                            .family(FontFamily::Monospace)
                                            .color(p.dim),
                                    );
                                });
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if pill_button(ui, p, "移除").clicked() {
                                        remove = true;
                                    }
                                    if ghost_icon(ui, p, Icon::Folder, "打开插件目录").clicked() {
                                        open = true;
                                    }
                                    let label = if e.enabled { "已启用" } else { "已停用" };
                                    if pill_toggle(ui, p, label, e.enabled).clicked() {
                                        toggle = Some(!e.enabled);
                                    }
                                    let testing = self
                                        .plugin_probe_rx
                                        .as_ref()
                                        .map(|(id, _)| id == &e.id)
                                        .unwrap_or(false);
                                    let tlabel = if testing { "测试中…" } else { "测试启动" };
                                    if pill_button(ui, p, tlabel).clicked() && !testing {
                                        probe = true;
                                    }
                                });
                            });
                        });
                        if let Some(on) = toggle {
                            self.toggle_plugin(&e.id, on, now);
                        }
                        if remove {
                            self.remove_plugin(&e.id, now);
                        }
                        if open {
                            let _ = std::process::Command::new("explorer.exe")
                                .arg(&e.dir)
                                .spawn();
                        }
                        if probe {
                            self.probe_plugin(&e.id);
                        }
                    }
                }
                ui.add_space(24.0);
            });
    }
}

// ---------------------------------------------------------------------------
// 自动化任务页（DSH 调度的 llmS 版）
// ---------------------------------------------------------------------------

impl App {
    fn save_schedules(&mut self, now: f64) -> bool {
        match crate::schedule::save(&self.schedules) {
            Ok(()) => true,
            Err(e) => {
                self.toast = Some((format!("保存任务失败：{e}"), now + 6.0));
                false
            }
        }
    }

    fn push_sched_history(&mut self, idx: usize, rec: crate::schedule::RunRec) {
        if let Some(s) = self.schedules.get_mut(idx) {
            s.history.push(rec);
            if s.history.len() > 20 {
                let cut = s.history.len() - 20;
                s.history.drain(0..cut);
            }
        }
        let _ = crate::schedule::save(&self.schedules);
    }

    /// 触发一个任务：新建会话 → 写入提示词 → 走正常发送链路。
    fn run_schedule(&mut self, idx: usize, key: String, manual: bool) {
        let Some(s) = self.schedules.get(idx).cloned() else {
            return;
        };
        let model_id = if !s.model.is_empty() && self.models.iter().any(|m| m.id == s.model) {
            s.model.clone()
        } else {
            self.selected
                .and_then(|i| self.models.get(i).map(|m| m.id.clone()))
                .or_else(|| self.models.first().map(|m| m.id.clone()))
                .unwrap_or_default()
        };
        let now_ms = crate::schedule::now_ms();
        let mut rec = crate::schedule::RunRec {
            at: now_ms,
            ok: false,
            note: String::new(),
        };
        if model_id.is_empty() {
            rec.note = "没有可用模型".into();
            self.push_sched_history(idx, rec);
            return;
        }
        if self.pending.is_some()
            || self.tool_run_rx.is_some()
            || self.tool_approval.is_some()
        {
            rec.note = "上一轮还在生成，跳过本次".into();
            self.push_sched_history(idx, rec);
            return;
        }
        let mut c = Conv::new();
        c.title = s.name.clone();
        c.model = model_id.clone();
        c.workspace_id = self.current_ws.clone();
        c.msgs.push(Msg {
            from_user: true,
            text: s.prompt.clone(),
            reasoning: String::new(),
            tokens: 0,
            secs: 0.0,
            first_secs: 0.0,
            prompt_tokens: 0,
            images: Vec::new(),
            finished_at: 0,
            started_at: 0,
            think_started_at: 0,
            tool_calls: Vec::new(),
            tool_call_id: String::new(),
            tool_name: String::new(),
            streaming: false,
        });
        self.convs.push(c);
        self.active = self.convs.len() - 1;
        self.page = Page::Chat;
        self.tool_round = 0;
        self.spawn_request(model_id);
        rec.ok = true;
        rec.note = if manual {
            "手动运行".into()
        } else {
            "按计划触发".into()
        };
        if let Some(sc) = self.schedules.get_mut(idx) {
            sc.last_run = now_ms;
            sc.last_key = key;
        }
        self.push_sched_history(idx, rec);
    }

    /// 每 20 秒检查一次是否有任务到点。
    fn tick_schedules(&mut self, ui_time: f64) {
        if ui_time - self.last_sched_tick < 20.0 {
            return;
        }
        self.last_sched_tick = ui_time;
        if self.pending.is_some() || self.tool_run_rx.is_some() || self.tool_approval.is_some() {
            return;
        }
        let lt = crate::schedule::now_local();
        let key = lt.key();
        let due = self.schedules.iter().position(|s| {
            s.enabled && crate::schedule::due(&s.timing, &lt, &s.last_key, s.last_run)
        });
        if let Some(i) = due {
            self.run_schedule(i, key, false);
        }
    }

    fn automations_ui(&mut self, ui: &mut egui::Ui, p: &Pal) {
        let now = ui.ctx().input(|i| i.time);
        ui.add_space(18.0);
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.label(
                    RichText::new("自动化")
                        .font(theme::font_sb(26.0))
                        .color(p.text),
                );
                let on = self.schedules.iter().filter(|s| s.enabled).count();
                ui.label(
                    RichText::new(format!(
                        "{} 个任务 · {} 个启用 · 应用运行期间按本机时区调度",
                        self.schedules.len(),
                        on
                    ))
                    .size(12.0)
                    .color(p.dim),
                );
            });
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if pill_button(ui, p, "新建任务").clicked() {
                    self.sched_editor = Some(SchedEditor::blank());
                }
                if pill_button(ui, p, "刷新").clicked() {
                    self.schedules = crate::schedule::load();
                }
            });
        });
        ui.add_space(6.0);
        hint(
            ui,
            p,
            "到点后新建一个会话并自动发送提示词；同一时间只跑一个任务，正在生成时会跳过本次。",
        );
        ui.add_space(12.0);

        egui::ScrollArea::vertical()
            .id_salt("schedules")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                if self.schedules.is_empty() {
                    ui.add_space(26.0);
                    ui.vertical_centered(|ui| {
                        ui.label(
                            RichText::new("还没有自动化任务")
                                .font(theme::font_sb(18.0))
                                .color(p.text),
                        );
                        ui.add_space(6.0);
                        ui.label(
                            RichText::new("比如每天早上让模型总结计划，或每小时巡检一次日志。")
                                .size(12.0)
                                .color(p.dim),
                        );
                        ui.add_space(14.0);
                        if pill_button(ui, p, "新建任务").clicked() {
                            self.sched_editor = Some(SchedEditor::blank());
                        }
                    });
                    ui.add_space(26.0);
                } else {
                    let items: Vec<crate::schedule::Schedule> = self.schedules.clone();
                    for s in items {
                        let history_open = self.sched_history_open.as_deref() == Some(s.id.as_str());
                        let mut toggle: Option<bool> = None;
                        let mut run_now = false;
                        let mut edit = false;
                        let mut remove = false;
                        let mut hist = false;
                        card(ui, p, |ui| {
                            ui.horizontal(|ui| {
                                ui.vertical(|ui| {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new(&s.name)
                                                .font(theme::font_sb(15.0))
                                                .color(p.text),
                                        );
                                        badge(ui, p, &s.timing.describe(), p.info);
                                        badge(
                                            ui,
                                            p,
                                            if s.enabled { "已启用" } else { "已停用" },
                                            if s.enabled { p.success } else { p.dim },
                                        );
                                        let model = if s.model.is_empty() {
                                            "当前模型".to_string()
                                        } else {
                                            s.model.clone()
                                        };
                                        badge(ui, p, &model, p.muted);
                                    });
                                    ui.label(
                                        RichText::new(theme::truncate(&s.prompt, 140))
                                            .size(11.5)
                                            .color(p.soft),
                                    );
                                    let last = if s.last_run > 0 {
                                        format!("上次：{}", fmt_stamp(s.last_run))
                                    } else {
                                        "从未运行".to_string()
                                    };
                                    ui.label(RichText::new(last).size(10.5).color(p.dim));
                                });
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if pill_button(ui, p, "删除").clicked() {
                                        remove = true;
                                    }
                                    let hlabel = if history_open { "收起历史" } else { "历史" };
                                    if pill_button(ui, p, hlabel).clicked() {
                                        hist = true;
                                    }
                                    if pill_button(ui, p, "编辑").clicked() {
                                        edit = true;
                                    }
                                    if pill_button(ui, p, "立即运行").clicked() {
                                        run_now = true;
                                    }
                                    let label = if s.enabled { "已启用" } else { "已停用" };
                                    if pill_toggle(ui, p, label, s.enabled).clicked() {
                                        toggle = Some(!s.enabled);
                                    }
                                });
                            });
                            if history_open {
                                ui.add_space(6.0);
                                egui::Frame::new()
                                    .fill(p.code)
                                    .corner_radius(CornerRadius::same(8))
                                    .inner_margin(Margin::symmetric(10, 8))
                                    .show(ui, |ui| {
                                        ui.set_width(ui.available_width());
                                        if s.history.is_empty() {
                                            ui.label(
                                                RichText::new("还没有运行记录")
                                                    .size(11.0)
                                                    .color(p.dim),
                                            );
                                        }
                                        for r in s.history.iter().rev().take(8) {
                                            ui.label(
                                                RichText::new(format!(
                                                    "{} · {} · {}",
                                                    fmt_stamp(r.at),
                                                    r.note,
                                                    if r.ok { "成功" } else { "未运行" }
                                                ))
                                                .size(10.5)
                                                .family(FontFamily::Monospace)
                                                .color(if r.ok { p.soft } else { p.warning }),
                                            );
                                        }
                                    });
                            }
                        });
                        let idx = self.schedules.iter().position(|x| x.id == s.id);
                        if let Some(i) = idx {
                            if let Some(on) = toggle {
                                self.schedules[i].enabled = on;
                                self.save_schedules(now);
                            }
                            if run_now {
                                let key = crate::schedule::now_local().key();
                                self.run_schedule(i, key, true);
                            }
                            if edit {
                                self.sched_editor = Some(SchedEditor::from_schedule(&s));
                            }
                            if remove {
                                self.schedules.remove(i);
                                self.save_schedules(now);
                                if self.sched_history_open.as_deref() == Some(s.id.as_str()) {
                                    self.sched_history_open = None;
                                }
                            }
                        }
                        if hist {
                            self.sched_history_open = if history_open {
                                None
                            } else {
                                Some(s.id.clone())
                            };
                        }
                    }
                }
                ui.add_space(24.0);
            });
    }

    fn sched_editor_ui(&mut self, ctx: &egui::Context, p: &Pal) {
        let Some(mut ed) = self.sched_editor.clone() else {
            return;
        };
        let mut action: Option<u8> = None; // 1=保存 2=取消
        let mut err: Option<String> = None;
        let title = if ed.original.is_some() {
            "编辑自动化任务"
        } else {
            "新建自动化任务"
        };
        egui::Window::new(title)
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                ui.set_max_width(560.0);
                egui::Grid::new("sched_grid")
                    .num_columns(2)
                    .spacing([12.0, 8.0])
                    .show(ui, |ui| {
                        ui.label(RichText::new("名称").size(12.0).color(p.muted));
                        ui.add(
                            egui::TextEdit::singleline(&mut ed.name)
                                .desired_width(380.0)
                                .hint_text("例如：每日晨报"),
                        );
                        ui.end_row();

                        ui.label(RichText::new("提示词").size(12.0).color(p.muted));
                        ui.add(
                            egui::TextEdit::multiline(&mut ed.prompt)
                                .desired_width(380.0)
                                .desired_rows(4)
                                .hint_text("到点后自动发送给模型的内容"),
                        );
                        ui.end_row();

                        ui.label(RichText::new("模型").size(12.0).color(p.muted));
                        egui::ComboBox::from_id_salt("sched_model")
                            .width(380.0)
                            .selected_text(if ed.model.is_empty() {
                                "（使用当前选中）".to_string()
                            } else {
                                theme::truncate(&ed.model, 40)
                            })
                            .show_ui(ui, |ui| {
                                ui.selectable_value(
                                    &mut ed.model,
                                    String::new(),
                                    "（使用当前选中）",
                                );
                                for m in &self.models {
                                    ui.selectable_value(
                                        &mut ed.model,
                                        m.id.clone(),
                                        theme::truncate(&m.id, 46),
                                    );
                                }
                            });
                        ui.end_row();

                        ui.label(RichText::new("触发").size(12.0).color(p.muted));
                        egui::ComboBox::from_id_salt("sched_kind")
                            .width(180.0)
                            .selected_text(match ed.kind.as_str() {
                                "every" => "间隔",
                                "daily" => "每天",
                                "weekly" => "每周",
                                "cron" => "cron 表达式",
                                "once" => "指定时间",
                                _ => "未设置",
                            })
                            .show_ui(ui, |ui| {
                                for (k, label) in [
                                    ("every", "间隔"),
                                    ("daily", "每天"),
                                    ("weekly", "每周"),
                                    ("cron", "cron 表达式"),
                                    ("once", "指定时间"),
                                ] {
                                    ui.selectable_value(&mut ed.kind, k.to_string(), label);
                                }
                            });
                        ui.end_row();

                        ui.label("");
                        match ed.kind.as_str() {
                            "every" => {
                                ui.horizontal(|ui| {
                                    ui.add(
                                        egui::DragValue::new(&mut ed.minutes)
                                            .range(1..=1440)
                                            .suffix(" 分钟"),
                                    );
                                    ui.label(
                                        RichText::new("从上次运行起算")
                                            .size(11.0)
                                            .color(p.dim),
                                    );
                                });
                            }
                            "daily" => {
                                ui.horizontal(|ui| {
                                    ui.add(
                                        egui::DragValue::new(&mut ed.hour)
                                            .range(0..=23)
                                            .suffix(" 时"),
                                    );
                                    ui.add(
                                        egui::DragValue::new(&mut ed.minute)
                                            .range(0..=59)
                                            .suffix(" 分"),
                                    );
                                });
                            }
                            "weekly" => {
                                ui.horizontal(|ui| {
                                    egui::ComboBox::from_id_salt("sched_weekday")
                                        .width(80.0)
                                        .selected_text(format!(
                                            "周{}",
                                            crate::schedule::WEEKDAYS
                                                [(ed.weekday as usize).min(6)]
                                        ))
                                        .show_ui(ui, |ui| {
                                            for (i, w) in
                                                crate::schedule::WEEKDAYS.iter().enumerate()
                                            {
                                                ui.selectable_value(
                                                    &mut ed.weekday,
                                                    i as u32,
                                                    format!("周{w}"),
                                                );
                                            }
                                        });
                                    ui.add(
                                        egui::DragValue::new(&mut ed.hour)
                                            .range(0..=23)
                                            .suffix(" 时"),
                                    );
                                    ui.add(
                                        egui::DragValue::new(&mut ed.minute)
                                            .range(0..=59)
                                            .suffix(" 分"),
                                    );
                                });
                            }
                            "cron" => {
                                ui.vertical(|ui| {
                                    ui.add(
                                        egui::TextEdit::singleline(&mut ed.cron)
                                            .desired_width(380.0)
                                            .hint_text("分 时 日 月 周，例如 */30 9-18 * * 1-5"),
                                    );
                                    ui.label(
                                        RichText::new(
                                            "支持 *、a、a-b、*/n、a-b/n 与逗号列表；周：0/7=周日，1=周一",
                                        )
                                        .size(10.5)
                                        .color(p.dim),
                                    );
                                });
                            }
                            "once" => {
                                ui.vertical(|ui| {
                                    ui.add(
                                        egui::TextEdit::singleline(&mut ed.at)
                                            .desired_width(220.0)
                                            .hint_text("2026-12-01 09:00"),
                                    );
                                    ui.label(
                                        RichText::new("到点运行一次后不再触发")
                                            .size(10.5)
                                            .color(p.dim),
                                    );
                                });
                            }
                            _ => {}
                        }
                        ui.end_row();
                    });
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    if pill_button(ui, p, "保存").clicked() {
                        action = Some(1);
                    }
                    if pill_button(ui, p, "取消").clicked() {
                        action = Some(2);
                    }
                });
            });

        match action {
            Some(1) => {
                let prompt = ed.prompt.trim().to_string();
                let name = ed.name.trim().to_string();
                if prompt.is_empty() {
                    err = Some("提示词不能为空".into());
                }
                if ed.kind == "cron" && !crate::schedule::valid_cron(&ed.cron) {
                    err = Some("cron 表达式不合法（需要 5 段，例如 */30 9-18 * * 1-5）".into());
                }
                if ed.kind == "once" && crate::schedule::parse_at(&ed.at).is_none() {
                    err = Some("指定时间格式应为 YYYY-MM-DD HH:MM".into());
                }
                if let Some(e) = err {
                    self.toast = Some((e, ctx.input(|i| i.time) + 6.0));
                    self.sched_editor = Some(ed);
                    return;
                }
                let timing = crate::schedule::Timing {
                    kind: ed.kind.clone(),
                    minutes: ed.minutes.max(1),
                    hour: ed.hour.min(23),
                    minute: ed.minute.min(59),
                    weekday: ed.weekday.min(6),
                    cron: ed.cron.trim().to_string(),
                    at: ed.at.trim().to_string(),
                };
                let name = if name.is_empty() {
                    "未命名任务".to_string()
                } else {
                    name
                };
                if let Some(id) = &ed.original {
                    if let Some(s) = self.schedules.iter_mut().find(|s| &s.id == id) {
                        s.name = name;
                        s.prompt = prompt;
                        s.model = ed.model.clone();
                        s.timing = timing;
                    }
                } else {
                    let id = format!(
                        "sched-{}-{}",
                        crate::schedule::now_ms(),
                        self.schedules.len()
                    );
                    self.schedules.push(crate::schedule::Schedule {
                        id,
                        name,
                        prompt,
                        model: ed.model.clone(),
                        enabled: true,
                        timing,
                        last_run: 0,
                        last_key: String::new(),
                        history: Vec::new(),
                    });
                }
                self.sched_editor = None;
                let now = ctx.input(|i| i.time);
                if self.save_schedules(now) {
                    self.toast = Some(("任务已保存".into(), now + 2.5));
                }
            }
            Some(2) => {
                self.sched_editor = None;
            }
            _ => {
                self.sched_editor = Some(ed);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 工作区页
// ---------------------------------------------------------------------------

impl App {
    fn add_workspace(&mut self, now: f64) {
        let Some(dir) = rfd::FileDialog::new()
            .set_title("选择项目目录作为工作区")
            .pick_folder()
        else {
            return;
        };
        match crate::workspace::add(&mut self.workspaces, &dir) {
            Ok(w) => {
                if let Err(e) = crate::workspace::save(&self.workspaces) {
                    self.toast = Some((format!("保存工作区失败：{e}"), now + 6.0));
                } else {
                    self.current_ws = w.id.clone();
                    self.toast = Some((format!("已进入工作区：{}", w.title()), now + 3.0));
                }
            }
            Err(e) => self.toast = Some((e, now + 4.0)),
        }
    }

    fn workspaces_ui(&mut self, ui: &mut egui::Ui, p: &Pal) {
        let now = ui.ctx().input(|i| i.time);
        ui.add_space(18.0);
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.label(
                    RichText::new("工作区")
                        .font(theme::font_sb(26.0))
                        .color(p.text),
                );
                ui.label(
                    RichText::new(format!(
                        "{} 个工作区 · 会话按项目目录归属",
                        self.workspaces.len()
                    ))
                    .size(12.0)
                    .color(p.dim),
                );
            });
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if pill_button(ui, p, "添加工作区…").clicked() {
                    self.add_workspace(now);
                }
                if pill_button(ui, p, "全部会话").clicked() {
                    self.current_ws.clear();
                    self.toast = Some(("侧栏显示全部会话".into(), now + 2.0));
                }
                if pill_button(ui, p, "刷新").clicked() {
                    self.workspaces = crate::workspace::load();
                }
            });
        });
        ui.add_space(6.0);
        hint(
            ui,
            p,
            "工作区 = 项目目录 + 归属它的会话。进入某个工作区后，新会话自动归属它，侧栏只显示它的会话。",
        );
        ui.add_space(12.0);

        egui::ScrollArea::vertical()
            .id_salt("workspaces")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                if self.workspaces.is_empty() {
                    ui.add_space(26.0);
                    ui.vertical_centered(|ui| {
                        ui.label(
                            RichText::new("还没有工作区")
                                .font(theme::font_sb(18.0))
                                .color(p.text),
                        );
                        ui.add_space(6.0);
                        ui.label(
                            RichText::new("把一个项目目录加进来，之后的会话就有归属了。")
                                .size(12.0)
                                .color(p.dim),
                        );
                        ui.add_space(14.0);
                        if pill_button(ui, p, "添加工作区…").clicked() {
                            self.add_workspace(now);
                        }
                    });
                    ui.add_space(26.0);
                } else {
                    let items = self.workspaces.clone();
                    for w in items {
                        let count = self
                            .convs
                            .iter()
                            .filter(|c| c.workspace_id == w.id)
                            .count();
                        let current = self.current_ws == w.id;
                        let mut enter = false;
                        let mut open = false;
                        let mut remove = false;
                        card(ui, p, |ui| {
                            ui.horizontal(|ui| {
                                ui.vertical(|ui| {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new(w.title())
                                                .font(theme::font_sb(15.0))
                                                .color(p.text),
                                        );
                                        if current {
                                            badge(ui, p, "当前", p.success);
                                        }
                                        badge(ui, p, &format!("{count} 个会话"), p.info);
                                    });
                                    ui.label(
                                        RichText::new(&w.path)
                                            .size(10.5)
                                            .family(FontFamily::Monospace)
                                            .color(p.dim),
                                    );
                                });
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if pill_button(ui, p, "移除").clicked() {
                                        remove = true;
                                    }
                                    if ghost_icon(ui, p, Icon::External, "打开目录").clicked() {
                                        open = true;
                                    }
                                    if pill_button(ui, p, "进入").clicked() {
                                        enter = true;
                                    }
                                });
                            });
                        });
                        if enter {
                            self.current_ws = w.id.clone();
                            self.page = Page::Chat;
                            self.toast = Some((format!("已进入工作区：{}", w.title()), now + 2.5));
                        }
                        if open {
                            let _ = std::process::Command::new("explorer.exe")
                                .arg(&w.path)
                                .spawn();
                        }
                        if remove {
                            self.workspaces.retain(|x| x.id != w.id);
                            if self.current_ws == w.id {
                                self.current_ws.clear();
                            }
                            for c in self.convs.iter_mut() {
                                if c.workspace_id == w.id {
                                    c.workspace_id.clear();
                                }
                            }
                            match crate::workspace::save(&self.workspaces) {
                                Ok(()) => {
                                    self.toast = Some(("工作区已移除，会话保留".into(), now + 3.0))
                                }
                                Err(e) => {
                                    self.toast =
                                        Some((format!("保存工作区失败：{e}"), now + 6.0))
                                }
                            }
                        }
                    }
                }
                ui.add_space(24.0);
            });
    }
}

// ---------------------------------------------------------------------------
// 模型下载（Hugging Face / hf-mirror）
// ---------------------------------------------------------------------------

impl App {
    fn open_model_download(&mut self) {
        let save_dir = self
            .cfg
            .model_dirs
            .first()
            .map(PathBuf::from)
            .unwrap_or_else(|| crate::config::home().join("models"));
        let _ = std::fs::create_dir_all(&save_dir);
        self.model_dl = Some(ModelDownload {
            mirror: true,
            query: String::new(),
            sort: "relevance".into(),
            hits: Vec::new(),
            search_rx: None,
            repo: String::new(),
            files: Vec::new(),
            files_rx: None,
            dl: None,
            save_dir,
            msg: None,
        });
    }

    fn start_model_search(&mut self) {
        let Some(d) = self.model_dl.as_mut() else {
            return;
        };
        let q = d.query.trim().to_string();
        if q.is_empty() {
            d.msg = Some("先输入模型名，例如 qwen2.5 7b".into());
            return;
        }
        let base = if d.mirror { HF_MIRROR } else { HF_OFFICIAL };
        let url = crate::download::search_url(base, &q, &d.sort);
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            let r = crate::download::curl_get(&url, 30)
                .and_then(|body| crate::download::parse_search(&body));
            let _ = tx.send(r);
        });
        d.search_rx = Some(rx);
        d.hits.clear();
        d.msg = Some("正在搜索…".into());
    }

    fn start_files_fetch(&mut self, repo: String) {
        let Some(d) = self.model_dl.as_mut() else {
            return;
        };
        let base = if d.mirror { HF_MIRROR } else { HF_OFFICIAL };
        let url = crate::download::files_url(base, &repo);
        let fallback = format!("{base}/api/models/{repo}");
        let (tx, rx) = channel();
        let repo2 = repo.clone();
        std::thread::spawn(move || {
            let mut r = crate::download::curl_get(&url, 30)
                .and_then(|body| crate::download::parse_files(&body));
            // 部分镜像不支持 ?blobs=true，退回普通详情
            if r.is_err() {
                if let Ok(body) = crate::download::curl_get(&fallback, 30) {
                    if let Ok(files) = crate::download::parse_files(&body) {
                        r = Ok(files);
                    }
                }
            }
            let _ = tx.send((repo2, r));
        });
        d.repo = repo;
        d.files.clear();
        d.files_rx = Some(rx);
        d.msg = Some("正在读取仓库文件…".into());
    }

    fn start_model_download(&mut self, file: String, size: u64) {
        let Some(d) = self.model_dl.as_mut() else {
            return;
        };
        if d.dl.is_some() {
            d.msg = Some("已有一个下载在进行".into());
            return;
        }
        let base = if d.mirror { HF_MIRROR } else { HF_OFFICIAL };
        let url = crate::download::download_url(base, &d.repo, &file);
        let name = crate::download::safe_name(&file);
        let dest = crate::download::unique_path(&d.save_dir, &name);
        let part = d.save_dir.join(format!("{name}.part"));
        if let Some(parent) = part.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        match crate::download::spawn_download(&url, &part) {
            Ok(child) => {
                d.dl = Some(ActiveDownload {
                    dest: dest.clone(),
                    part,
                    child,
                    total: size,
                    started: std::time::Instant::now(),
                });
                d.msg = Some(format!("正在下载 {} → {}", name, dest.display()));
            }
            Err(e) => d.msg = Some(e),
        }
    }

    fn cancel_model_download(&mut self) {
        let Some(d) = self.model_dl.as_mut() else {
            return;
        };
        if let Some(mut dl) = d.dl.take() {
            let _ = dl.child.kill();
            let _ = dl.child.wait();
            let _ = std::fs::remove_file(&dl.part);
            d.msg = Some("已取消下载".into());
        }
    }

    fn poll_model_download(&mut self) {
        let mut done: Option<(bool, String)> = None;
        {
            let Some(d) = self.model_dl.as_mut() else {
                return;
            };
            if let Some(rx) = d.search_rx.take() {
                match rx.try_recv() {
                    Ok(Ok(hits)) => {
                        d.msg = Some(format!("找到 {} 个 GGUF 仓库", hits.len()));
                        d.hits = hits;
                    }
                    Ok(Err(e)) => d.msg = Some(e),
                    Err(std::sync::mpsc::TryRecvError::Empty) => d.search_rx = Some(rx),
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        d.msg = Some("搜索线程异常退出".into());
                    }
                }
            }
            if let Some(rx) = d.files_rx.take() {
                match rx.try_recv() {
                    Ok((repo, Ok(files))) => {
                        if repo == d.repo {
                            d.msg = Some(format!("{} 个 GGUF 文件", files.len()));
                            d.files = files;
                        }
                    }
                    Ok((_, Err(e))) => d.msg = Some(e),
                    Err(std::sync::mpsc::TryRecvError::Empty) => d.files_rx = Some(rx),
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        d.msg = Some("读取仓库线程异常退出".into());
                    }
                }
            }
            if let Some(dl) = d.dl.as_mut() {
                match dl.child.try_wait() {
                    Ok(Some(st)) => {
                        if st.success() {
                            let _ = std::fs::rename(&dl.part, &dl.dest);
                            done = Some((true, format!("已下载：{}", dl.dest.display())));
                        } else {
                            let _ = std::fs::remove_file(&dl.part);
                            done = Some((
                                false,
                                format!("下载失败（curl 退出码 {}）", st.code().unwrap_or(-1)),
                            ));
                        }
                        d.dl = None;
                    }
                    Ok(None) => {}
                    Err(e) => {
                        done = Some((false, format!("下载进程异常：{e}")));
                        d.dl = None;
                    }
                }
            }
            if let Some((ok, msg)) = &done {
                let _ = ok;
                d.msg = Some(msg.clone());
            }
        }
        if let Some((ok, _)) = done {
            if ok {
                self.reload();
            }
        }
    }

    fn model_download_ui(&mut self, ctx: &egui::Context, p: &Pal) {
        let Some(mut d) = self.model_dl.take() else {
            return;
        };
        let mut open = true;
        let mut do_search = false;
        let mut back = false;
        let mut open_repo: Option<String> = None;
        let mut start_file: Option<(String, u64)> = None;
        let mut cancel_dl = false;

        egui::Window::new("下载模型")
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .default_width(660.0)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut d.query)
                            .desired_width(300.0)
                            .hint_text("在 Hugging Face 上搜索 GGUF，例如 qwen2.5 7b"),
                    );
                    if pill_button(ui, p, "搜索").clicked() {
                        do_search = true;
                    }
                    ui.checkbox(&mut d.mirror, "镜像");
                    egui::ComboBox::from_id_salt("dl_sort")
                        .width(110.0)
                        .selected_text(match d.sort.as_str() {
                            "downloads" => "最多下载",
                            "recent" => "最近更新",
                            _ => "最佳匹配",
                        })
                        .show_ui(ui, |ui| {
                            for (k, label) in [
                                ("relevance", "最佳匹配"),
                                ("downloads", "最多下载"),
                                ("recent", "最近更新"),
                            ] {
                                ui.selectable_value(&mut d.sort, k.to_string(), label);
                            }
                        });
                });
                ui.label(
                    RichText::new(format!(
                        "下载目录：{}{}",
                        d.save_dir.display(),
                        if d.mirror {
                            "  ·  使用镜像 hf-mirror.com"
                        } else {
                            ""
                        }
                    ))
                    .size(10.5)
                    .color(p.dim),
                );
                if let Some(msg) = &d.msg {
                    ui.label(RichText::new(msg).size(11.0).color(p.warning));
                }
                if let Some(dl) = &d.dl {
                    let got = std::fs::metadata(&dl.part).map(|m| m.len()).unwrap_or(0);
                    let frac = if dl.total > 0 {
                        (got as f32 / dl.total as f32).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let secs = dl.started.elapsed().as_secs_f64().max(0.1);
                    let speed = got as f64 / 1024.0 / 1024.0 / secs;
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::ProgressBar::new(frac).desired_width(460.0).text(format!(
                                "{} / {} · {:.1} MB/s",
                                crate::download::human(got),
                                crate::download::human(dl.total),
                                speed
                            )),
                        );
                        if pill_button(ui, p, "取消下载").clicked() {
                            cancel_dl = true;
                        }
                    });
                }
                ui.add_space(6.0);

                if !d.repo.is_empty() {
                    ui.horizontal(|ui| {
                        if pill_button(ui, p, "返回搜索").clicked() {
                            back = true;
                        }
                        ui.label(
                            RichText::new(&d.repo)
                                .size(12.5)
                                .color(p.soft)
                                .family(FontFamily::Monospace),
                        );
                    });
                    ui.add_space(4.0);
                    egui::ScrollArea::vertical()
                        .id_salt("dl_files")
                        .max_height(320.0)
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            if d.files.is_empty() {
                                ui.label(
                                    RichText::new(if d.files_rx.is_some() {
                                        "正在读取文件列表…"
                                    } else {
                                        "这个仓库里没有 .gguf 文件"
                                    })
                                    .size(11.5)
                                    .color(p.dim),
                                );
                            }
                            for f in &d.files {
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(theme::truncate(&f.name, 58))
                                            .size(12.0)
                                            .family(FontFamily::Monospace)
                                            .color(p.text),
                                    );
                                    ui.with_layout(
                                        Layout::right_to_left(Align::Center),
                                        |ui| {
                                            if pill_button(ui, p, "下载").clicked() {
                                                start_file = Some((f.name.clone(), f.size));
                                            }
                                            ui.label(
                                                RichText::new(crate::download::human(f.size))
                                                    .size(11.0)
                                                    .color(p.dim),
                                            );
                                        },
                                    );
                                });
                            }
                        });
                } else {
                    egui::ScrollArea::vertical()
                        .id_salt("dl_hits")
                        .max_height(360.0)
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            if d.hits.is_empty() {
                                ui.label(
                                    RichText::new(if d.search_rx.is_some() {
                                        "正在搜索…"
                                    } else {
                                        "输入关键词搜索 GGUF 仓库；国内建议勾选「镜像」。"
                                    })
                                    .size(11.5)
                                    .color(p.dim),
                                );
                            }
                            let items: Vec<crate::download::Hit> = d.hits.clone();
                            for h in items {
                                egui::Frame::new()
                                    .fill(p.raised)
                                    .corner_radius(CornerRadius::same(8))
                                    .inner_margin(Margin::symmetric(10, 7))
                                    .show(ui, |ui| {
                                        ui.horizontal(|ui| {
                                            ui.vertical(|ui| {
                                                ui.label(
                                                    RichText::new(theme::truncate(&h.id, 64))
                                                        .size(12.5)
                                                        .color(p.text),
                                                );
                                                let meta = format!(
                                                    "下载 {}  ·  {}",
                                                    h.downloads,
                                                    if h.updated.is_empty() {
                                                        "更新时间未知"
                                                    } else {
                                                        &h.updated
                                                    }
                                                );
                                                ui.label(
                                                    RichText::new(meta).size(10.5).color(p.dim),
                                                );
                                            });
                                            ui.with_layout(
                                                Layout::right_to_left(Align::Center),
                                                |ui| {
                                                    if pill_button(ui, p, "查看文件").clicked() {
                                                        open_repo = Some(h.id.clone());
                                                    }
                                                },
                                            );
                                        });
                                    });
                                ui.add_space(4.0);
                            }
                        });
                }
            });

        if !open {
            if let Some(dl) = d.dl.as_mut() {
                let _ = dl.child.kill();
                let _ = dl.child.wait();
                let _ = std::fs::remove_file(&dl.part);
            }
            return;
        }
        self.model_dl = Some(d);
        if back {
            if let Some(d) = self.model_dl.as_mut() {
                d.repo.clear();
                d.files.clear();
                d.files_rx = None;
                d.msg = None;
            }
        }
        if do_search {
            self.start_model_search();
        }
        if let Some(repo) = open_repo {
            self.start_files_fetch(repo);
        }
        if let Some((file, size)) = start_file {
            self.start_model_download(file, size);
        }
        if cancel_dl {
            self.cancel_model_download();
        }
    }
}

// ---------------------------------------------------------------------------
// 检查更新 / 自动更新
// ---------------------------------------------------------------------------

impl App {
    fn start_update_check(&mut self) {
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            let _ = tx.send(crate::update::check_latest());
        });
        self.update_rx = Some(rx);
        self.update_info = None;
        self.update_ready = None;
        self.update_msg = Some((true, "正在检查更新…".into()));
    }

    fn poll_update(&mut self) {
        let mut got: Option<Result<crate::update::Release, String>> = None;
        if let Some(rx) = self.update_rx.take() {
            match rx.try_recv() {
                Ok(r) => got = Some(r),
                Err(std::sync::mpsc::TryRecvError::Empty) => self.update_rx = Some(rx),
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.update_msg = Some((false, "检查更新线程异常退出".into()));
                }
            }
        }
        if let Some(r) = got {
            match r {
                Ok(info) => {
                    let newer =
                        crate::update::is_newer(env!("CARGO_PKG_VERSION"), &info.tag);
                    self.update_msg = Some((
                        true,
                        if newer {
                            format!("发现新版本 {}（当前 v{}）", info.tag, env!("CARGO_PKG_VERSION"))
                        } else {
                            format!("已是最新版本（v{}）", env!("CARGO_PKG_VERSION"))
                        },
                    ));
                    self.update_info = Some(info);
                }
                Err(e) => {
                    self.update_msg = Some((false, format!("检查更新失败：{e}")));
                }
            }
        }

        let mut done: Option<Result<PathBuf, String>> = None;
        if let Some(dl) = self.update_dl.as_mut() {
            match dl.child.try_wait() {
                Ok(Some(st)) => {
                    if st.success() {
                        let _ = std::fs::rename(&dl.part, &dl.dest);
                        done = Some(Ok(dl.dest.clone()));
                    } else {
                        let _ = std::fs::remove_file(&dl.part);
                        done = Some(Err(format!(
                            "更新下载失败（curl 退出码 {}）",
                            st.code().unwrap_or(-1)
                        )));
                    }
                    self.update_dl = None;
                }
                Ok(None) => {}
                Err(e) => {
                    self.update_dl = None;
                    done = Some(Err(format!("更新下载进程异常：{e}")));
                }
            }
        }
        if let Some(r) = done {
            match r {
                Ok(p) => {
                    self.update_ready = Some(p.clone());
                    self.update_msg = Some((true, format!("更新已下载：{}", p.display())));
                }
                Err(e) => self.update_msg = Some((false, e)),
            }
        }
    }

    fn start_update_download(&mut self) {
        if self.update_dl.is_some() {
            return;
        }
        let Some(info) = self.update_info.clone() else {
            self.update_msg = Some((false, "还没有检查到可用更新".into()));
            return;
        };
        let Some(url) = info.asset_url.clone() else {
            self.update_msg = Some((false, "这个版本没有可下载的 exe 资产".into()));
            return;
        };
        let name = info
            .asset_name
            .clone()
            .unwrap_or_else(|| format!("llmS-{}-windows-x64.exe", info.tag));
        let dir = crate::config::home().join("updates");
        if let Err(e) = std::fs::create_dir_all(&dir) {
            self.update_msg = Some((false, format!("创建更新目录失败：{e}")));
            return;
        }
        let dest = crate::download::unique_path(&dir, &name);
        let part = dir.join(format!("{name}.part"));
        match crate::download::spawn_download(&url, &part) {
            Ok(child) => {
                self.update_dl = Some(ActiveDownload {
                    dest,
                    part,
                    child,
                    total: info.asset_size,
                    started: std::time::Instant::now(),
                });
                self.update_msg = Some((true, "正在下载更新…".into()));
            }
            Err(e) => self.update_msg = Some((false, e)),
        }
    }

    fn cancel_update_download(&mut self) {
        if let Some(mut dl) = self.update_dl.take() {
            let _ = dl.child.kill();
            let _ = dl.child.wait();
            let _ = std::fs::remove_file(&dl.part);
            self.update_msg = Some((true, "已取消更新下载".into()));
        }
    }

    /// 用批处理在进程退出后替换 exe 并重启。
    fn apply_update(&mut self) {
        let Some(new) = self.update_ready.clone() else {
            self.update_msg = Some((false, "还没有下载好更新".into()));
            return;
        };
        let cur = match std::env::current_exe() {
            Ok(p) => p,
            Err(e) => {
                self.update_msg = Some((false, format!("拿不到当前程序路径：{e}")));
                return;
            }
        };
        let dir = new.parent().unwrap_or(std::path::Path::new("."));
        let bat = dir.join("apply-update.bat");
        let script = format!(
            "@echo off\r\nfor /l %%i in (1,1,30) do (\r\n  copy /y \"{}\" \"{}\" >nul 2>nul && goto done\r\n  timeout /t 1 /nobreak >nul\r\n)\r\n:done\r\nstart \"\" \"{}\"\r\ndel \"%~f0\"\r\n",
            new.display(),
            cur.display(),
            cur.display()
        );
        if let Err(e) = std::fs::write(&bat, script) {
            self.update_msg = Some((false, format!("写入更新脚本失败：{e}")));
            return;
        }
        match std::process::Command::new("cmd")
            .args(["/c", "start", "", "/min"])
            .arg(&bat)
            .spawn()
        {
            Ok(_) => std::process::exit(0),
            Err(e) => {
                self.update_msg = Some((false, format!("启动更新脚本失败：{e}")));
            }
        }
    }

    fn update_ui(&mut self, ui: &mut egui::Ui, p: &Pal) {
        let newer = self
            .update_info
            .as_ref()
            .map(|i| crate::update::is_newer(env!("CARGO_PKG_VERSION"), &i.tag))
            .unwrap_or(false);
        let ready = self.update_ready.clone();
        let has_asset = self
            .update_info
            .as_ref()
            .map(|i| i.asset_url.is_some())
            .unwrap_or(false);

        ui.horizontal(|ui| {
            ui.label(
                RichText::new(format!("当前版本 v{}", env!("CARGO_PKG_VERSION")))
                    .size(13.0)
                    .color(p.text),
            );
            if pill_button(ui, p, "检查更新").clicked() {
                self.start_update_check();
            }
            if newer && ready.is_none() && self.update_dl.is_none() && has_asset {
                if pill_button(ui, p, "下载更新").clicked() {
                    self.start_update_download();
                }
            }
            if let Some(info) = &self.update_info {
                if !info.page.is_empty() && pill_button(ui, p, "打开发布页").clicked() {
                    open_url(&info.page);
                }
            }
        });

        if let Some((ok, msg)) = &self.update_msg {
            ui.add_space(4.0);
            ui.label(
                RichText::new(msg)
                    .size(11.5)
                    .color(if *ok { p.muted } else { p.danger }),
            );
        }

        if let Some(dl) = &self.update_dl {
            let got = std::fs::metadata(&dl.part).map(|m| m.len()).unwrap_or(0);
            let frac = if dl.total > 0 {
                (got as f32 / dl.total as f32).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let text = format!(
                "{} / {}",
                crate::download::human(got),
                crate::download::human(dl.total)
            );
            let mut cancel = false;
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.add(
                    egui::ProgressBar::new(frac)
                        .desired_width(360.0)
                        .text(text),
                );
                if pill_button(ui, p, "取消").clicked() {
                    cancel = true;
                }
            });
            if cancel {
                self.cancel_update_download();
            }
        }

        if let Some(path) = ready {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                if pill_button(ui, p, "立即更新并重启").clicked() {
                    self.apply_update();
                }
                if pill_button(ui, p, "打开所在目录").clicked() {
                    if let Some(d) = path.parent() {
                        reveal(&d.display().to_string());
                    }
                }
            });
            ui.label(
                RichText::new(format!("已下载：{}", path.display()))
                    .size(10.5)
                    .color(p.dim),
            );
        }

        if newer {
            if let Some(info) = &self.update_info {
                ui.add_space(6.0);
                if !info.body.trim().is_empty() {
                    egui::Frame::new()
                        .fill(p.code)
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::symmetric(10, 8))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.add(
                                egui::Label::new(
                                    RichText::new(theme::truncate(&info.body, 600))
                                        .size(11.0)
                                        .family(FontFamily::Monospace)
                                        .color(p.soft),
                                )
                                .wrap(),
                            );
                        });
                }
            }
        }
    }
}

fn open_url(url: &str) {
    #[cfg(windows)]
    {
        let _ = std::process::Command::new("rundll32")
            .args(["url.dll,FileProtocolHandler", url])
            .spawn();
    }
    #[cfg(not(windows))]
    {
        let _ = std::process::Command::new("xdg-open").arg(url).spawn();
    }
}



impl App {
    fn composer_single(&self) -> bool {
        self.attached.is_empty() && !self.input.contains('\n') && self.input.chars().count() < 44
    }

    fn composer_height(&self) -> f32 {
        let attach = if self.attached.is_empty() { 0.0 } else { 66.0 };
        let queue = self.queue_ui_height();
        queue + attach + if self.composer_single() { 54.0 } else { 108.0 }
    }

    /// 待发送队列卡片区域高度（最多显示 4 条，超出折叠提示）
    fn queue_ui_height(&self) -> f32 {
        if self.queue.is_empty() {
            return 0.0;
        }
        let shown = self.queue.len().min(4) as f32;
        26.0 + shown * 22.0 + if self.queue.len() > 4 { 16.0 } else { 0.0 }
    }

    fn composer(&mut self, ui: &mut egui::Ui, p: &Pal, width: f32) {
        let single = self.composer_single();
        let busy = self.pending.is_some();
        let can_send = !busy
            && self.selected.is_some()
            && (!self.input.trim().is_empty() || !self.attached.is_empty());
        let mut send_now = false;
        let mut stop_now = false;
        // 待发送队列摘要（先克隆，渲染时不再借用 self 可变部分）
        let queue_items: Vec<(String, bool)> = self
            .queue
            .iter()
            .take(4)
            .map(|q| (theme::truncate(&q.text.replace('\n', " "), 36), q.images.is_empty()))
            .collect();
        let queue_total = self.queue.len();
        let mut del: Option<usize> = None;
        let mut clear_now = false;
        let avail = ui.available_width();
        let w = avail.min(width);
        let pad = ((avail - w) * 0.5).max(0.0);
        ui.horizontal(|ui| {
        ui.add_space(pad);
        ui.allocate_ui_with_layout(Vec2::new(w, 0.0), Layout::top_down(Align::Min), |ui| {
            ui.set_width(w);
            let queue_h = self.queue_ui_height();
            let h = self.composer_height();
            let (rect, _) = ui.allocate_exact_size(Vec2::new(w, h), Sense::hover());
            let painter = ui.painter().clone();
            painter.rect_filled(rect, CornerRadius::same(24), p.surface);
            painter.rect_stroke(
                rect,
                CornerRadius::same(24),
                Stroke::new(1.0_f32, p.edge),
                StrokeKind::Inside,
            );
            // 队列非空时输入区整体下移（队列高度已计入 composer_height）
            let inner = rect.shrink2(Vec2::new(12.0, 8.0 + queue_h));
            // 待发送队列卡片（贴在 composer 大框内部顶端，上下留 6px）
            if queue_h > 0.0 {
                ui.scope_builder(
                    egui::UiBuilder::new().max_rect(Rect::from_min_size(
                        Pos2::new(rect.left() + 8.0, rect.top() + 4.0),
                        Vec2::new(w - 16.0, queue_h - 8.0),
                    )),
                    |ui| {
                        // 标题行：条数 + 清空按钮
                        ui.allocate_ui_with_layout(
                            Vec2::new(ui.available_width(), 22.0),
                            Layout::left_to_right(Align::Center),
                            |ui| {
                                let title_g = ui.painter().layout_no_wrap(
                                    format!("待发送 · {queue_total} 条"),
                                    FontId::proportional(11.5),
                                    p.dim,
                                );
                                ui.painter().galley(
                                    Pos2::new(ui.max_rect().left() + 12.0, ui.max_rect().top() + 5.0),
                                    title_g,
                                    p.dim,
                                );
                                let clear_g = ui.painter().layout_no_wrap(
                                    "清空".to_string(),
                                    FontId::proportional(11.0),
                                    p.muted,
                                );
                                let cw = clear_g.size().x + 14.0;
                                let cr = Rect::from_min_size(
                                    Pos2::new(ui.max_rect().right() - 12.0 - cw, ui.max_rect().top() + 4.0),
                                    Vec2::new(cw, 14.0),
                                );
                                let cres = ui
                                    .interact(cr, ui.id().with("queue_clear"), Sense::click());
                                let ch = ui
                                    .ctx()
                                    .animate_bool_with_time(cres.id, cres.hovered(), 0.12);
                                ui.painter().rect_filled(
                                    cr,
                                    CornerRadius::same(7),
                                    theme::hover_fill(p.surface, p, ch),
                                );
                                let col = if cres.hovered() { p.danger } else { p.muted };
                                ui.painter().galley(
                                    Pos2::new(cr.left() + 7.0, cr.center().y - clear_g.size().y * 0.5),
                                    clear_g,
                                    col,
                                );
                                if cres.clicked() {
                                    clear_now = true;
                                }
                            },
                        );
                        // 每条队列项：圆点 + 摘要 + 删除 ×
                        for (idx, (text, no_imgs)) in queue_items.iter().enumerate() {
                            let row = Rect::from_min_size(
                                Pos2::new(ui.max_rect().left() + 12.0, ui.max_rect().top() + 26.0 + idx as f32 * 22.0),
                                Vec2::new(ui.max_rect().width() - 24.0, 22.0),
                            );
                            let rr = ui.interact(row, ui.id().with(("queue_row", idx)), Sense::hover());
                            let rh = ui
                                .ctx()
                                .animate_bool_with_time(rr.id, rr.hovered(), 0.12);
                            if rh > 0.001 {
                                ui.painter().rect_filled(
                                    row,
                                    CornerRadius::same(6),
                                    theme::alpha(p.field, rh * 0.5),
                                );
                            }
                            ui.painter().circle_filled(
                                Pos2::new(row.left() + 7.0, row.center().y),
                                3.5,
                                p.info,
                            );
                            let tg = ui.painter().layout_no_wrap(
                                text.clone(),
                                FontId::proportional(12.0),
                                p.muted,
                            );
                            let tw = tg.size().x;
                            ui.painter().galley(
                                Pos2::new(row.left() + 16.0, row.center().y - tg.size().y * 0.5),
                                tg,
                                p.muted,
                            );
                            if !*no_imgs {
                                let tag_g = ui.painter().layout_no_wrap(
                                    format!("[图×{}]", self.queue[idx].images.len()),
                                    FontId::proportional(10.5),
                                    p.dim,
                                );
                                ui.painter().galley(
                                    Pos2::new(row.left() + 16.0 + tw + 8.0, row.center().y - tag_g.size().y * 0.5),
                                    tag_g,
                                    p.dim,
                                );
                            }
                            // × 删除热区（14px，hover 变红）
                            let x = Rect::from_center_size(
                                Pos2::new(row.right() - 8.0, row.center().y),
                                Vec2::splat(14.0),
                            );
                            let xr = ui.interact(x, ui.id().with(("queue_del", idx)), Sense::click());
                            let xh = ui
                                .ctx()
                                .animate_bool_with_time(xr.id, xr.hovered(), 0.12);
                            theme::icon(
                                ui.painter(),
                                x.shrink(4.0),
                                Icon::Close,
                                theme::alpha(p.danger, 0.4 + xh * 0.6),
                            );
                            if xr.clicked() {
                                del = Some(idx);
                            }
                        }
                        // 超过 4 条折叠提示
                        if queue_total > 4 {
                            let more = format!("还有 {} 条…", queue_total - 4);
                            let mg = ui.painter().layout_no_wrap(more, FontId::proportional(11.0), p.dim);
                            ui.painter().galley(
                                Pos2::new(
                                    ui.max_rect().left() + 12.0,
                                    ui.max_rect().top() + 26.0 + 4.0 * 22.0 + 2.0,
                                ),
                                mg,
                                p.dim,
                            );
                        }
                    },
                );
            }
            ui.scope_builder(egui::UiBuilder::new().max_rect(inner), |ui| {
                if !self.attached.is_empty() {
                    let paths = self.attached.clone();
                    let mut remove = None;
                    ui.horizontal(|ui| {
                        for (i, path) in paths.iter().enumerate() {
                            let size = Vec2::splat(52.0);
                            let (r, resp) = ui.allocate_exact_size(size, Sense::click());
                            if let Some(tex) = self.thumb(ui.ctx(), path) {
                                ui.painter().rect_filled(r, CornerRadius::same(8), p.field);
                                ui.painter().image(
                                    tex.id(),
                                    r.shrink(1.0),
                                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                                    Color32::WHITE,
                                );
                            } else {
                                theme::icon(ui.painter(), r.shrink(14.0), Icon::Image, p.dim);
                            }
                            let x = Rect::from_center_size(r.right_top() + Vec2::new(-7.0, 7.0), Vec2::splat(14.0));
                            let xr = ui.interact(x, ui.id().with(("rm", i)), Sense::click());
                            ui.painter().circle_filled(x.center(), 7.0, Color32::from_black_alpha(150));
                            theme::icon(ui.painter(), x.shrink(4.0), Icon::Close, Color32::WHITE);
                            if xr.clicked() {
                                remove = Some(i);
                            } else if resp.clicked() {
                                self.preview = Some(path.clone());
                            }
                        }
                    });
                    if let Some(i) = remove {
                        self.attached.remove(i);
                    }
                    ui.add_space(6.0);
                }
                if single {
                    ui.horizontal_centered(|ui| {
                        if add_key(ui, p).clicked() {
                            self.pick_files();
                        }
                        // 右侧控件从右往左排：发送 → 推理 → 模型，输入框吃掉剩余宽度。
                        // 旧写法预留 240px 不够，发送按钮会被挤出输入框。
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if send_circle(ui, p, can_send, busy).clicked() {
                                if busy {
                                    stop_now = true;
                                } else {
                                    send_now = true;
                                }
                            }
                            self.think_chip(ui, p);
                            self.model_chip(ui, p);
                            let input_w = ui.available_width().max(70.0);
                            let resp = ui.add_sized(
                                [input_w, 26.0],
                                egui::TextEdit::multiline(&mut self.input)
                                    .id_salt("composer")
                                    .frame(false)
                                    .desired_rows(1)
                                    .return_key(None)
                                    .margin(Margin::ZERO)
                                    .hint_text(RichText::new(if busy { "排队中：输入将等待发送…" } else { "输入消息…" }).size(16.0).color(p.dim)),
                            );
                            self.input_keys(ui, &resp, &mut send_now);
                        });
                    });
                } else {
                    let resp = ui.add_sized(
                        [ui.available_width(), 44.0],
                        egui::TextEdit::multiline(&mut self.input)
                            .id_salt("composer")
                            .frame(false)
                            .desired_rows(2)
                            .return_key(None)
                            .margin(Margin::ZERO)
                            .hint_text(RichText::new(if busy { "排队中：输入将等待发送…" } else { "输入消息…" }).size(16.0).color(p.dim)),
                    );
                    self.input_keys(ui, &resp, &mut send_now);
                    ui.add_space(4.0);
                    ui.horizontal_centered(|ui| {
                        if add_key(ui, p).clicked() {
                            self.pick_files();
                        }
                        self.model_chip(ui, p);
                        self.think_chip(ui, p);
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if send_circle(ui, p, can_send, busy).clicked() {
                                if busy {
                                    stop_now = true;
                                } else {
                                    send_now = true;
                                }
                            }
                        });
                    });
                }
            });
        });
        });
        if stop_now {
            if let Some(pd) = &self.pending {
                pd.cancel.store(true, Ordering::Relaxed);
            }
        }
        // 队列操作：scope 闭包内只记录动作，带出后再改 queue（避免可变借用冲突）
        if let Some(i) = del {
            if i < self.queue.len() {
                self.queue.remove(i);
            }
        }
        if clear_now {
            self.queue.clear();
        }
        if send_now && can_send {
            self.send();
        }
    }

    fn input_keys(&mut self, ui: &egui::Ui, resp: &egui::Response, send_now: &mut bool) {
        if self.focus_composer {
            resp.request_focus();
            self.focus_composer = false;
        }
        if resp.has_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
            if ui.input(|i| i.modifiers.shift) {
                self.input.push('\n');
            } else {
                *send_now = true;
            }
        }
    }

    fn pick_files(&mut self) {
        if let Some(files) = rfd::FileDialog::new()
            .add_filter("图片", &["png", "jpg", "jpeg", "webp", "bmp"])
            .pick_files()
        {
            for f in files {
                let s = f.to_string_lossy().to_string();
                if !self.attached.contains(&s) {
                    self.attached.push(s);
                }
            }
        }
    }

    fn model_chip(&mut self, ui: &mut egui::Ui, p: &Pal) {
        let label = self
            .current_model()
            .map(|m| theme::truncate(&m.id, 16))
            .unwrap_or_else(|| "选择模型".into());
        let galley = ui.painter().layout_no_wrap(label.clone(), FontId::proportional(12.0), p.muted);
        let w = 12.0 + 8.0 + galley.size().x + 8.0 + 12.0 + 12.0;
        let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 30.0), Sense::click());
        let h = ui.ctx().animate_bool_with_time(resp.id, resp.hovered(), 0.12);
        ui.painter().rect_filled(rect, CornerRadius::same(8), theme::hover_fill(p.field, p, h));
        ui.painter().rect_stroke(rect, CornerRadius::same(8), Stroke::new(1.0_f32, p.edge), StrokeKind::Inside);
        let mr = Rect::from_min_size(Pos2::new(rect.left() + 10.0, rect.center().y - 6.0), Vec2::splat(12.0));
        theme::mark(ui.painter(), mr, p.muted);
        ui.painter().text(
            Pos2::new(rect.left() + 28.0, rect.center().y),
            Align2::LEFT_CENTER,
            label,
            FontId::proportional(12.0),
            p.muted,
        );
        theme::icon(
            ui.painter(),
            Rect::from_center_size(Pos2::new(rect.right() - 12.0, rect.center().y), Vec2::splat(12.0)),
            Icon::ChevronDown,
            p.dim,
        );
        if resp.clicked() {
            self.model_menu = Some(Pos2::new(rect.left(), (rect.top() - 330.0).max(70.0)));
            self.model_menu_opened = ui.ctx().input(|i| i.time);
        }
    }

    /// 输入框旁的推理强度 chip
    fn think_chip(&mut self, ui: &mut egui::Ui, p: &Pal) {
        let label = if !self.params.reasoning {
            "推理·关".to_string()
        } else if self.params.effort >= 5 {
            "推理·默认".to_string()
        } else {
            let lv = ["minimal", "low", "medium", "high", "xhigh"]
                [(self.params.effort as usize).min(4)];
            format!("推理·{lv}")
        };
        let galley =
            ui.painter()
                .layout_no_wrap(label.clone(), FontId::proportional(12.0), p.muted);
        let w = 10.0 + galley.size().x + 10.0 + 8.0;
        let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 30.0), Sense::click());
        let h = ui.ctx().animate_bool_with_time(resp.id, resp.hovered(), 0.12);
        ui.painter()
            .rect_filled(rect, CornerRadius::same(8), theme::hover_fill(p.field, p, h));
        ui.painter().rect_stroke(
            rect,
            CornerRadius::same(8),
            Stroke::new(1.0_f32, p.edge),
            StrokeKind::Inside,
        );
        ui.painter().text(
            Pos2::new(rect.left() + 10.0, rect.center().y),
            Align2::LEFT_CENTER,
            label,
            FontId::proportional(12.0),
            p.muted,
        );
        if resp.clicked() {
            self.think_menu = Some(Pos2::new(rect.left(), (rect.top() - 280.0).max(70.0)));
            self.think_menu_opened = ui.ctx().input(|i| i.time);
        }
        resp.on_hover_text("推理强度（reasoning effort）：默认跟随模型模板，可选 minimal ~ xhigh");
    }
}

/// 弹层里的一行（标题 + 可选副标题），返回是否被点击
fn menu_row(ui: &mut egui::Ui, p: &Pal, label: &str, sub: &str, active: bool) -> bool {
    let h = if sub.is_empty() { 32.0 } else { 44.0 };
    let (r, resp) = ui.allocate_exact_size(Vec2::new(ui.available_width(), h), Sense::click());
    let hv = ui.ctx().animate_bool_with_time(resp.id, resp.hovered(), 0.1);
    if active || hv > 0.001 {
        ui.painter().rect_filled(
            r,
            CornerRadius::same(8),
            if active {
                theme::row_fill(p)
            } else {
                theme::hover_fill(p.raised, p, hv)
            },
        );
    }
    if sub.is_empty() {
        ui.painter().text(
            Pos2::new(r.left() + 10.0, r.center().y),
            Align2::LEFT_CENTER,
            label,
            FontId::proportional(13.0),
            p.text,
        );
    } else {
        ui.painter().text(
            Pos2::new(r.left() + 10.0, r.top() + 7.0),
            Align2::LEFT_TOP,
            label,
            FontId::proportional(13.5),
            p.text,
        );
        ui.painter().text(
            Pos2::new(r.left() + 10.0, r.top() + 25.0),
            Align2::LEFT_TOP,
            sub,
            FontId::proportional(11.0),
            p.dim,
        );
    }
    if active {
        theme::icon(
            ui.painter(),
            Rect::from_center_size(Pos2::new(r.right() - 14.0, r.center().y), Vec2::splat(12.0)),
            Icon::Check,
            p.primary,
        );
    }
    resp.clicked()
}

fn add_key(ui: &mut egui::Ui, p: &Pal) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(32.0), Sense::click());
    let h = ui.ctx().animate_bool_with_time(resp.id, resp.hovered(), 0.12);
    if h > 0.001 {
        ui.painter().rect_filled(rect, CornerRadius::same(16), theme::hover_fill(p.page, p, h));
    }
    theme::icon(ui.painter(), rect.shrink(8.0), Icon::Plus, p.muted);
    resp.on_hover_text("添加图片")
}

fn send_circle(ui: &mut egui::Ui, p: &Pal, can_send: bool, busy: bool) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(36.0), Sense::click());
    if busy {
        ui.painter().rect_filled(rect, CornerRadius::same(18), p.field);
        theme::icon(ui.painter(), rect.shrink(10.0), Icon::Stop, p.text);
    } else if can_send {
        ui.painter().rect_filled(rect, CornerRadius::same(18), p.primary);
        theme::icon(ui.painter(), rect.shrink(10.0), Icon::ArrowUp, p.on_primary);
    } else {
        ui.painter().rect_filled(rect, CornerRadius::same(18), theme::alpha(p.text, 0.10));
        theme::icon(ui.painter(), rect.shrink(10.0), Icon::ArrowUp, p.muted);
    }
    resp
}

fn fit(original: Vec2, max: Vec2) -> Vec2 {
    if original.x <= 0.0 || original.y <= 0.0 {
        return max;
    }
    let s = (max.x / original.x).min(max.y / original.y).min(1.0);
    original * s
}

fn human(n: u64) -> String {
    let gb = n as f64 / 1024.0 / 1024.0 / 1024.0;
    if gb >= 1.0 {
        format!("{gb:.1} GB")
    } else {
        format!("{:.0} MB", n as f64 / 1024.0 / 1024.0)
    }
}

fn fmt_tokens(n: usize) -> String {
    if n >= 10_000 {
        format!("{:.0}k", n as f64 / 1000.0)
    } else if n >= 1_000 {
        format!("{:.1}k", n as f64 / 1000.0)
    } else {
        n.to_string()
    }
}

/// 把 "version: 1.0.0-dev (build 12607, ...)" 缩成 "b12607"。
fn short_version(v: &str) -> String {
    if let Some(i) = v.find("build ") {
        let num: String = v[i + 6..]
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        if !num.is_empty() {
            return format!("b{num}");
        }
    }
    theme::truncate(v, 24)
}

fn same_model(path: &str, id: &str) -> bool {
    std::path::Path::new(path)
        .file_stem()
        .map(|s| s.to_string_lossy().eq_ignore_ascii_case(id))
        .unwrap_or(false)
}

/// 会话行上的相对时间，避免引入日期库。
fn rel_time(ms: u64) -> String {
    if ms == 0 {
        return "刚刚".into();
    }
    let now = theme::now_ms();
    let secs = now.saturating_sub(ms) / 1000;
    if secs < 60 {
        "刚刚".into()
    } else if secs < 3600 {
        format!("{} 分钟前", secs / 60)
    } else if secs < 86_400 {
        format!("{} 小时前", secs / 3600)
    } else {
        let days = secs / 86_400;
        if days == 1 {
            "昨天".into()
        } else if days < 30 {
            format!("{days} 天前")
        } else {
            format!("{} 个月前", days / 30)
        }
    }
}

/// 消息头时间戳：MM/DD HH:mm（本地时区，不引日期库，直接拆 UTC+8h 偏移）。
fn fmt_stamp(ms: u64) -> String {
    if ms == 0 {
        return String::new();
    }
    let secs = ms / 1000 + 8 * 3600; // 北京时间
    let days = secs / 86_400;
    let tod = secs % 86_400;
    // 从 1970-01-01（周四）推算月日
    let (y, mo, d) = {
        let mut y = 1970i64;
        let mut rem = days as i64;
        loop {
            let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
            let len = if leap { 366 } else { 365 };
            if rem >= len {
                rem -= len;
                y += 1;
            } else {
                break;
            }
        }
        let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
        let mlens = [
            31,
            if leap { 29 } else { 28 },
            31,
            30,
            31,
            30,
            31,
            31,
            30,
            31,
            30,
            31,
        ];
        let mut mo = 0usize;
        while rem >= mlens[mo] {
            rem -= mlens[mo];
            mo += 1;
        }
        (y, mo + 1, rem + 1)
    };
    format!("{mo:02}/{d:02} {:02}:{:02}", tod / 3600, (tod % 3600) / 60)
}

/// DSH 消息时间戳：当天 HH:mm，本年内 N月N日 HH:mm，跨年补年份。
fn fmt_msg_stamp(ms: u64) -> String {
    let secs = ms / 1000 + 8 * 3600; // 北京时间
    let days = secs / 86_400;
    let tod = secs % 86_400;
    let hhmm = format!("{:02}:{:02}", tod / 3600, (tod % 3600) / 60);
    // 估算当前天号（本地粗略即可）
    let now_days = theme::now_ms() / 1000 / 86_400;
    let (y, mo, d) = civil_from_days(days as i64);
    let (ny, _, _) = civil_from_days(now_days as i64);
    if days == now_days {
        hhmm
    } else if y == ny {
        format!("{mo}月{d}日 {hhmm}")
    } else {
        format!("{y}年{mo}月{d}日 {hhmm}")
    }
}

/// 天数 -> (年, 月, 日)
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

fn fmt_ctx(ctx: u32) -> String {
    if ctx >= 1024 && ctx % 1024 == 0 {
        format!("{}k", ctx / 1024)
    } else {
        ctx.to_string()
    }
}

/// 从文件名里猜量化格式，比如 Q4_K_M / Q8_0 / IQ4_XS / BF16。
fn quant_of(id: &str) -> String {
    let up = id.to_uppercase();
    let b: Vec<char> = up.chars().collect();
    let mut i = 0;
    while i < b.len() {
        let starts_iq = b[i] == 'I' && i + 1 < b.len() && b[i + 1] == 'Q';
        if b[i] == 'Q' || starts_iq {
            let start = i;
            let mut j = i + if starts_iq { 2 } else { 1 };
            let d0 = j;
            while j < b.len() && b[j].is_ascii_digit() {
                j += 1;
            }
            if j > d0 {
                let mut k = j;
                let mut groups = 0;
                while groups < 2
                    && k + 1 < b.len()
                    && b[k] == '_'
                    && b[k + 1].is_ascii_alphanumeric()
                {
                    let gs = k + 1;
                    let mut ge = gs;
                    while ge < b.len() && b[ge].is_ascii_alphanumeric() {
                        ge += 1;
                    }
                    if ge - gs > 2 {
                        break;
                    }
                    k = ge;
                    groups += 1;
                }
                return b[start..k].iter().collect();
            }
        }
        for tag in ["MXFP4", "BF16", "F16", "F32"] {
            let t: String = b[i..].iter().take(tag.len()).collect();
            if t == tag {
                return tag.to_string();
            }
        }
        i += 1;
    }
    "GGUF".into()
}

/// 从文件名里猜参数量，比如 1.7B / 8B / 8x7B。
fn params_of(id: &str) -> String {
    let up = id.to_uppercase();
    let b: Vec<char> = up.chars().collect();
    for i in 0..b.len() {
        if b[i] != 'B' || i == 0 {
            continue;
        }
        if !(b[i - 1].is_ascii_digit() || b[i - 1] == '.') {
            continue;
        }
        let mut s = i;
        while s > 0
            && (b[s - 1].is_ascii_digit() || b[s - 1] == '.' || b[s - 1] == 'X')
        {
            s -= 1;
        }
        let t: String = b[s..=i].iter().collect();
        if t.chars().next().map(|c| c.is_ascii_digit()).unwrap_or(false) {
            return t;
        }
    }
    String::new()
}

/// 探测一份 llama.cpp 构建的版本。必须在后台线程里调用（会等进程退出）。
fn probe_version(exe: &str) -> String {
    use std::process::{Command, Stdio};
    if !std::path::Path::new(exe).is_file() {
        return "文件不存在".into();
    }
    let mut cmd = Command::new(exe);
    cmd.arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    match cmd.output() {
        Ok(o) => {
            let mut s = String::from_utf8_lossy(&o.stdout).to_string();
            if !s.trim().is_empty() {
                s.push('\n');
            }
            s.push_str(&String::from_utf8_lossy(&o.stderr));
            for line in s.lines() {
                let t = line.trim();
                if !t.is_empty() {
                    return theme::truncate(t, 64);
                }
            }
            "无输出".into()
        }
        Err(e) => format!("检测失败：{e}"),
    }
}

fn reveal(path: &str) {
    let _ = std::process::Command::new("explorer.exe")
        .arg(format!("/select,\"{path}\""))
        .spawn();
}

// ---------------------------------------------------------------------------
// 模型选择弹层 / 设置页 / 弹窗
// ---------------------------------------------------------------------------

impl App {
    fn think_menu_ui(&mut self, ctx: &egui::Context, p: &Pal) {
        let Some(pos) = self.think_menu else { return };
        let screen = ctx.screen_rect();
        let now = ctx.input(|i| i.time);
        let mut close = false;
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            close = true;
        }
        egui::Area::new(Id::new("tm_bg"))
            .order(egui::Order::Foreground)
            .fixed_pos(screen.min)
            .show(ctx, |ui| {
                let r = ui.allocate_rect(screen, Sense::click());
                if r.clicked() && now - self.think_menu_opened > 0.15 {
                    close = true;
                }
            });
        let w = 250.0;
        let x = pos.x.min(screen.right() - w - 12.0).max(12.0);
        let y = pos.y.min(screen.bottom() - 340.0).max(60.0);
        egui::Area::new(Id::new("tm"))
            .order(egui::Order::Tooltip)
            .fixed_pos(Pos2::new(x, y))
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(p.raised)
                    .stroke(Stroke::new(1.0_f32, p.edge))
                    .corner_radius(CornerRadius::same(10))
                    .shadow(theme::soft_shadow(p))
                    .inner_margin(Margin::same(8))
                    .show(ui, |ui| {
                        ui.set_width(w - 16.0);
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("启用思考").size(13.0).color(p.text));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                switch(ui, p, &mut self.params.reasoning);
                            });
                        });
                        ui.add_space(6.0);
                        if self.params.reasoning {
                            if menu_row(ui, p, "默认（跟随模型模板）", "", self.params.effort >= 5) {
                                self.params.effort = 5;
                                close = true;
                            }
                            for (i, lv) in ["minimal", "low", "medium", "high", "xhigh"]
                                .iter()
                                .enumerate()
                            {
                                if menu_row(ui, p, lv, "", self.params.effort as usize == i) {
                                    self.params.effort = i as u8;
                                    close = true;
                                }
                            }
                        } else {
                            ui.label(RichText::new("思考已关闭").size(11.5).color(p.dim));
                        }
                        ui.add_space(2.0);
                        ui.label(
                            RichText::new("强度仅对 Inkling / Qwen 系生效；关闭时它们用 none，其余用 enable_thinking")
                                .size(10.5)
                                .color(p.dim),
                        );
                    });
            });
        if close {
            self.think_menu = None;
        }
    }

    fn model_menu_ui(&mut self, ctx: &egui::Context, p: &Pal) {
        let Some(pos) = self.model_menu else { return };
        let screen = ctx.screen_rect();
        let now = ctx.input(|i| i.time);
        let mut close = false;
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            close = true;
        }
        egui::Area::new(Id::new("mm_bg"))
            .order(egui::Order::Foreground)
            .fixed_pos(screen.min)
            .show(ctx, |ui| {
                let r = ui.allocate_rect(screen, Sense::click());
                if r.clicked() && now - self.model_menu_opened > 0.15 {
                    close = true;
                }
            });
        let w = 330.0;
        let x = pos.x.min(screen.right() - w - 12.0).max(12.0);
        let mut y = pos.y;
        let max_h = 380.0;
        if y + max_h > screen.bottom() - 12.0 {
            y = (screen.bottom() - max_h - 12.0).max(60.0);
        }
        egui::Area::new(Id::new("mm"))
            .order(egui::Order::Tooltip)
            .fixed_pos(Pos2::new(x, y))
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(p.raised)
                    .stroke(Stroke::new(1.0_f32, p.edge))
                    .corner_radius(CornerRadius::same(10))
                    .shadow(theme::soft_shadow(p))
                    .inner_margin(Margin::same(8))
                    .show(ui, |ui| {
                        ui.set_width(w - 16.0);
                        egui::Frame::new()
                            .fill(p.field)
                            .corner_radius(CornerRadius::same(8))
                            .inner_margin(Margin::symmetric(9, 5))
                            .show(ui, |ui| {
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.model_filter)
                                        .frame(false)
                                        .desired_width(f32::INFINITY)
                                        .hint_text(RichText::new("搜索模型").size(12.0).color(p.dim)),
                                );
                            });
                        ui.add_space(4.0);
                        egui::ScrollArea::vertical().max_height(max_h - 120.0).show(ui, |ui| {
                            let f = self.model_filter.to_lowercase();
                            for i in 0..self.models.len() {
                                let (id, size, line) = {
                                    let m = &self.models[i];
                                    (m.id.clone(), m.size, self.cfg.line_for(&m.id))
                                };
                                if !f.is_empty() && !id.to_lowercase().contains(&f) {
                                    continue;
                                }
                                let active = self.selected == Some(i);
                                let (r, resp) = ui.allocate_exact_size(
                                    Vec2::new(ui.available_width(), 50.0),
                                    Sense::click(),
                                );
                                let h = ui.ctx().animate_bool_with_time(resp.id, resp.hovered(), 0.1);
                                if active || h > 0.001 {
                                    ui.painter().rect_filled(
                                        r,
                                        CornerRadius::same(8),
                                        if active { theme::row_fill(p) } else { theme::hover_fill(p.raised, p, h) },
                                    );
                                }
                                ui.painter().text(
                                    Pos2::new(r.left() + 10.0, r.top() + 6.0),
                                    Align2::LEFT_TOP,
                                    theme::truncate(&id, 32),
                                    FontId::proportional(14.0),
                                    p.text,
                                );
                                let par = params_of(&id);
                                let sub = if par.is_empty() {
                                    format!("{}  ·  {}  ·  {}", quant_of(&id), human(size), line)
                                } else {
                                    format!("{}  ·  {}  ·  {}  ·  {}", quant_of(&id), par, human(size), line)
                                };
                                ui.painter().text(
                                    Pos2::new(r.left() + 10.0, r.top() + 27.0),
                                    Align2::LEFT_TOP,
                                    sub,
                                    FontId::proportional(11.0),
                                    p.dim,
                                );
                                if active {
                                    theme::icon(
                                        ui.painter(),
                                        Rect::from_center_size(
                                            Pos2::new(r.right() - 12.0, r.center().y),
                                            Vec2::splat(14.0),
                                        ),
                                        Icon::Check,
                                        p.text,
                                    );
                                }
                                if resp.clicked() {
                                    self.selected = Some(i);
                                    self.model_menu = None;
                                }
                            }
                        });
                        ui.add_space(4.0);
                        let sel_id = self
                            .selected
                            .and_then(|i| self.models.get(i))
                            .map(|m| m.id.clone());
                        if let Some(id) = sel_id {
                            if ghost_row(ui, p, Icon::Sliders, "加载参数…", false).clicked() {
                                self.open_params_editor(&id);
                                self.model_menu = None;
                            }
                        }
                    });
            });
        if close {
            self.model_menu = None;
        }
    }

    fn settings_page(&mut self, ctx: &egui::Context, p: &Pal) {
        if !self.settings_open {
            return;
        }
        let screen = ctx.screen_rect();
        egui::Area::new(Id::new("settings"))
            .order(egui::Order::Foreground)
            .fixed_pos(screen.min)
            .show(ctx, |ui| {
                let _ = ui.allocate_rect(screen, Sense::hover());
                let painter = ui.painter().clone();
                painter.rect_filled(screen, CornerRadius::ZERO, p.page);
                // 顶部
                painter.text(
                    Pos2::new(24.0, 18.0),
                    Align2::LEFT_TOP,
                    "设置",
                    theme::font_sb(24.0),
                    p.text,
                );
                let close_rect = Rect::from_center_size(Pos2::new(screen.right() - 36.0, 32.0), Vec2::splat(32.0));
                let close = ui.interact(close_rect, ui.id().with("settings_close"), Sense::click());
                if close.hovered() {
                    painter.rect_filled(close_rect, CornerRadius::same(8), p.hover);
                }
                theme::icon(&painter, close_rect.shrink(8.0), Icon::Close, if close.hovered() { p.text } else { p.muted });
                if close.clicked() {
                    self.settings_open = false;
                }
                // 左侧导航
                let compact = screen.width() < 900.0;
                let nav_w = if compact { 176.0 } else { 244.0 };
                let content_x = 16.0 + nav_w + 16.0;
                let content_w = (screen.width() - content_x - 16.0).clamp(220.0, 680.0);
                let nav = Rect::from_min_size(Pos2::new(16.0, 76.0), Vec2::new(nav_w, screen.height() - 92.0));
                ui.scope_builder(egui::UiBuilder::new().max_rect(nav), |ui| {
                    ui.set_width(nav_w);
                    for (tab, icon, label) in [
                        (SettingsTab::General, Icon::Sliders, "常规"),
                        (SettingsTab::Display, Icon::Sun, "显示"),
                        (SettingsTab::Runtime, Icon::Cpu, "运行时与版本"),
                        (SettingsTab::Models, Icon::Layers, "模型与线路"),
                        (SettingsTab::Sampling, Icon::Spark, "采样与惩罚"),
                        (SettingsTab::Transfer, Icon::Download, "导入导出"),
                        (SettingsTab::About, Icon::Info, "关于"),
                    ] {
                        if ghost_row(ui, p, icon, label, self.settings_tab == tab).clicked() {
                            self.settings_tab = tab;
                            if tab == SettingsTab::Runtime {
                                self.start_version_probe();
                            }
                        }
                        ui.add_space(2.0);
                    }
                });
                // 右侧内容
                let content = Rect::from_min_size(
                    Pos2::new(content_x, 76.0),
                    Vec2::new(content_w, screen.height() - 92.0),
                );
                ui.scope_builder(egui::UiBuilder::new().max_rect(content), |ui| {
                    ui.set_width(content.width());
                    egui::ScrollArea::vertical().id_salt("settings_scroll").show(ui, |ui| {
                        ui.add_space(4.0);
                        self.settings_tab_ui(ui, p);
                        ui.add_space(40.0);
                    });
                });
            });
        let modal_open = self.line_editor.is_some()
            || self.line_delete.is_some()
            || self.params_editor.is_some();
        if !modal_open
            && (ctx.input(|i| i.key_pressed(egui::Key::Escape))
                || ctx.input(|i| i.modifiers.command && i.key_pressed(egui::Key::Comma)))
        {
            self.settings_open = false;
        }
    }

    fn sidebar_overlay(&mut self, ctx: &egui::Context, p: &Pal) {
        let screen = ctx.screen_rect();
        let now = ctx.input(|i| i.time);
        let mut close = false;
        egui::Area::new(Id::new("sb_bg"))
            .order(egui::Order::Foreground)
            .fixed_pos(screen.min)
            .show(ctx, |ui| {
                ui.painter().rect_filled(
                    screen,
                    CornerRadius::ZERO,
                    Color32::from_black_alpha(70),
                );
                let r = ui.allocate_rect(screen, Sense::click());
                if r.clicked() && now - self.sidebar_overlay_opened > 0.15 {
                    close = true;
                }
            });
        let h = (screen.height() - 16.0).max(240.0);
        let rect = Rect::from_min_size(
            Pos2::new(8.0, 8.0),
            Vec2::new(SIDEBAR_W.min(screen.width() - 16.0), h),
        );
        egui::Area::new(Id::new("sb"))
            .order(egui::Order::Tooltip)
            .fixed_pos(rect.min)
            .show(ctx, |ui| {
                let (r, _) = ui.allocate_exact_size(rect.size(), Sense::hover());
                let painter = ui.painter().clone();
                painter.rect_filled(r, CornerRadius::same(16), p.sidebar);
                painter.rect_stroke(
                    r,
                    CornerRadius::same(16),
                    Stroke::new(1.0_f32, p.edge),
                    StrokeKind::Inside,
                );
                ui.scope_builder(egui::UiBuilder::new().max_rect(r.shrink(8.0)), |ui| {
                    self.sidebar(ui, p);
                });
            });
        if close {
            self.sidebar_open = false;
        }
    }

    fn settings_tab_ui(&mut self, ui: &mut egui::Ui, p: &Pal) {        match self.settings_tab {
            SettingsTab::General => {
                section(ui, p, "外观");
                hint(ui, p, "选择界面主题。颜色只用于状态，界面本身保持中性。");
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    let dark = self.dark;
                    if pill_toggle(ui, p, "暗色", dark).clicked() && !dark {
                        self.set_dark(ui.ctx(), true);
                    }
                    if pill_toggle(ui, p, "亮色", !dark).clicked() && dark {
                        self.set_dark(ui.ctx(), false);
                    }
                });
                ui.add_space(22.0);
                section(ui, p, "窗口");
                ui.horizontal(|ui| {
                    ui.label(RichText::new("启动时置顶").size(14.0).color(p.text));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if switch(ui, p, &mut self.topmost).hovered() {}
                    });
                });
                hint(ui, p, "让窗口浮在其他应用上方。");
                ui.add_space(14.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("自动生成会话标题").size(14.0).color(p.text));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        switch(ui, p, &mut self.auto_title);
                    });
                });
                hint(ui, p, "用第一条消息的前 18 个字作为标题。");
                ui.add_space(22.0);
                section(ui, p, "输入");
                hint(ui, p, "Enter 发送，Shift+Enter 换行，Esc 停止生成。");
            }
            SettingsTab::Display => {
                section(ui, p, "主题");
                hint(ui, p, "亮色与暗色使用同一套灰度与状态色。");
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    let dark = self.dark;
                    if pill_toggle(ui, p, "暗色", dark).clicked() && !dark {
                        self.set_dark(ui.ctx(), true);
                    }
                    if pill_toggle(ui, p, "亮色", !dark).clicked() && dark {
                        self.set_dark(ui.ctx(), false);
                    }
                });
                ui.add_space(22.0);
                section(ui, p, "布局");
                ui.horizontal(|ui| {
                    ui.label(RichText::new("显示侧栏").size(14.0).color(p.text));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        switch(ui, p, &mut self.sidebar_open);
                    });
                });
                hint(ui, p, "侧栏只放导航和最近会话；模型在输入框里切换。");
            }
            SettingsTab::Runtime => {
                section(ui, p, "运行时与版本");
                hint(
                    ui,
                    p,
                    "更换 llama.cpp 版本有两种做法：新增一条线路指向新的构建，或把现有线路的可执行文件直接换掉。每条线路是独立子进程、独立端口，模型按绑定分流。",
                );
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    if pill_button(ui, p, "添加线路").clicked() {
                        self.add_line();
                    }
                    if pill_button(ui, p, "重新检测版本").clicked() {
                        self.versions.clear();
                        self.start_version_probe();
                    }
                    if pill_button(ui, p, "打开配置").clicked() {
                        reveal(&crate::config::config_path().to_string_lossy());
                    }
                });
                ui.add_space(12.0);

                let running: Vec<String> = self
                    .launcher
                    .try_lock()
                    .map(|l| l.active().into_iter().map(|(n, _, _)| n).collect())
                    .unwrap_or_default();
                let mut set_def: Option<String> = None;
                let mut swap: Option<String> = None;
                let mut edit: Option<String> = None;
                let mut del: Option<String> = None;

                if self.cfg.lines.is_empty() {
                    egui::Frame::new()
                        .fill(p.field)
                        .stroke(Stroke::new(1.0_f32, p.edge))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(Margin::symmetric(14, 12))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new("还没有登记任何线路")
                                    .size(14.0)
                                    .color(p.text),
                            );
                            ui.add_space(4.0);
                            hint(
                                ui,
                                p,
                                "点「添加线路」，选择 llama-server.exe 或 llama.exe；官方新版统一 exe 需要把子命令填成 serve。",
                            );
                        });
                }

                for l in self.cfg.lines.clone() {
                    let name = l.name.clone();
                    let is_default = l.name == self.cfg.default_line;
                    let exists = std::path::Path::new(&l.exe).is_file();
                    let is_running = running.iter().any(|n| n == &name);
                    let bound = self
                        .models
                        .iter()
                        .filter(|m| self.cfg.line_for(&m.id) == l.name)
                        .count();
                    egui::Frame::new()
                        .fill(p.raised)
                        .stroke(Stroke::new(1.0_f32, p.edge))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(Margin::symmetric(14, 11))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(&l.name).size(14.0).color(p.text));
                                if is_default {
                                    badge(ui, p, "默认", p.info);
                                }
                                if is_running {
                                    badge(ui, p, "运行中", p.success);
                                }
                                if !exists {
                                    badge(ui, p, "文件缺失", p.danger);
                                }
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    let v = self
                                        .versions
                                        .get(&name)
                                        .cloned()
                                        .unwrap_or_else(|| {
                                            if self.version_rx.is_some() {
                                                "正在检测版本…".into()
                                            } else {
                                                "版本未检测".into()
                                            }
                                        });
                                    ui.label(RichText::new(theme::truncate(&v, 44)).size(11.0).color(p.dim));
                                });
                            });
                            ui.label(RichText::new(&l.exe).size(11.0).color(p.dim));
                            let sub = if l.subcommand.trim().is_empty() {
                                "直接运行".to_string()
                            } else {
                                format!("子命令 {}", l.subcommand)
                            };
                            let args = if l.args.is_empty() {
                                String::new()
                            } else {
                                format!("  ·  {}", theme::truncate(&l.args.join(" "), 40))
                            };
                            ui.label(
                                RichText::new(format!(
                                    "{sub}  ·  {bound} 个模型{}{}",
                                    args,
                                    if l.note.is_empty() {
                                        String::new()
                                    } else {
                                        format!("  ·  {}", l.note)
                                    }
                                ))
                                .size(11.0)
                                .color(p.dim),
                            );
                            ui.add_space(6.0);
                            ui.horizontal(|ui| {
                                if !is_default {
                                    if pill_button(ui, p, "设为默认").clicked() {
                                        set_def = Some(name.clone());
                                    }
                                }
                                if pill_button(ui, p, "更换文件").clicked() {
                                    swap = Some(name.clone());
                                }
                                if pill_button(ui, p, "编辑").clicked() {
                                    edit = Some(name.clone());
                                }
                                if pill_button(ui, p, "测试版本").clicked() {
                                    self.versions.remove(&name);
                                    self.start_version_probe();
                                }
                                if pill_button(ui, p, "删除").clicked() {
                                    del = Some(name.clone());
                                }
                            });
                        });
                    ui.add_space(8.0);
                }

                if let Some(name) = set_def {
                    self.set_default_line(ui.ctx(), &name);
                }
                if let Some(name) = swap {
                    self.swap_line_exe(ui.ctx(), &name);
                }
                if let Some(name) = edit {
                    self.edit_line(&name);
                }
                if let Some(name) = del {
                    self.line_delete = Some(name);
                }

                ui.add_space(18.0);
                section(ui, p, "怎么换版本");
                for step in [
                    "1. 下载另一份 llama.cpp 构建，解压到任意目录（可以是 b4567、b4700 或某个 fork）。",
                    "2. 「添加线路」起个名字（比如 b4700），选中它的 llama-server.exe；官方统一 exe 把子命令填 serve。",
                    "3. 在「模型与线路」里把模型绑定到新线路，或把新线路设为默认，下一条消息就会用新版本启动。",
                    "4. 想快速 A/B：保留两条线路分别指向新旧构建，模型绑定分开，互不影响。",
                ] {
                    ui.label(RichText::new(step).size(12.5).color(p.muted));
                    ui.add_space(5.0);
                }
                ui.add_space(8.0);
                hint(
                    ui,
                    p,
                    "更换文件会立即停掉该线路已经加载的后端，下一条消息用新二进制重启，不会串版本。",
                );
            }
            SettingsTab::Models => {
                section(ui, p, "线路");
                hint(ui, p, "每条线路是一个独立的 llama-server 子进程，按模型自动分流。");
                hint(
                    ui,
                    p,
                    "改某个模型走哪条线：到「模型库」点该行的「参数」，在弹窗里选择线路。",
                );
                ui.add_space(8.0);
                for l in self.cfg.lines.clone() {
                    egui::Frame::new()
                        .fill(p.raised)
                        .stroke(Stroke::new(1.0_f32, p.edge))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(Margin::symmetric(12, 9))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(&l.name).size(14.0).color(p.text));
                                if l.name == self.cfg.default_line {
                                    ui.label(RichText::new("默认").size(11.0).color(p.dim));
                                }
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    let n = self.models.iter().filter(|m| self.cfg.line_for(&m.id) == l.name).count();
                                    ui.label(RichText::new(format!("{n} 个模型")).size(12.0).color(p.dim));
                                });
                            });
                            ui.label(RichText::new(&l.exe).size(11.0).color(p.dim));
                        });
                    ui.add_space(6.0);
                }
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    if pill_button(ui, p, "刷新模型").clicked() {
                        self.reload();
                    }
                    if pill_button(ui, p, "打开配置目录").clicked() {
                        reveal(&crate::config::config_path().to_string_lossy());
                    }
                });
                ui.add_space(22.0);
                section(ui, p, "模型");
                egui::Frame::new()
                    .fill(p.field)
                    .stroke(Stroke::new(1.0_f32, p.edge))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::symmetric(9, 5))
                    .show(ui, |ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut self.filter)
                                .frame(false)
                                .desired_width(f32::INFINITY)
                                .hint_text(RichText::new("搜索模型").size(12.0).color(p.dim)),
                        );
                    });
                ui.add_space(6.0);
                let f = self.filter.to_lowercase();
                for i in 0..self.models.len() {
                    let (id, size, line) = {
                        let m = &self.models[i];
                        (m.id.clone(), m.size, self.cfg.line_for(&m.id))
                    };
                    if !f.is_empty() && !id.to_lowercase().contains(&f) {
                        continue;
                    }
                    let active = self.selected == Some(i);
                    let (r, resp) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 40.0), Sense::click());
                    let h = ui.ctx().animate_bool_with_time(resp.id, resp.hovered(), 0.1);
                    if active || h > 0.001 {
                        ui.painter().rect_filled(
                            r,
                            CornerRadius::same(8),
                            if active { theme::row_fill(p) } else { theme::hover_fill(p.page, p, h) },
                        );
                    }
                    ui.painter().text(
                        Pos2::new(r.left() + 10.0, r.top() + 5.0),
                        Align2::LEFT_TOP,
                        theme::truncate(&id, 34),
                        FontId::proportional(14.0),
                        p.text,
                    );
                    ui.painter().text(
                        Pos2::new(r.left() + 10.0, r.top() + 23.0),
                        Align2::LEFT_TOP,
                        format!("{}  ·  {}", human(size), line),
                        FontId::proportional(11.0),
                        p.dim,
                    );
                    if active {
                        theme::icon(
                            ui.painter(),
                            Rect::from_center_size(Pos2::new(r.right() - 12.0, r.center().y), Vec2::splat(14.0)),
                            Icon::Check,
                            p.text,
                        );
                    }
                    if resp.clicked() {
                        self.selected = Some(i);
                    }
                }
            }
            SettingsTab::Sampling => {
                section(ui, p, "预设");
                ui.horizontal_wrapped(|ui| {
                    for (name, temp, top_p, min_p) in [
                        ("精确", 0.2, 0.90, 0.05),
                        ("平衡", 0.8, 0.95, 0.05),
                        ("创造", 1.1, 0.98, 0.02),
                    ] {
                        let sel = (self.params.temperature - temp).abs() < 0.01
                            && (self.params.top_p - top_p).abs() < 0.01
                            && (self.params.min_p - min_p).abs() < 0.01;
                        if pill_toggle(ui, p, name, sel).clicked() {
                            self.params.temperature = temp;
                            self.params.top_p = top_p;
                            self.params.min_p = min_p;
                        }
                    }
                    ui.add_space(8.0);
                    if pill_button(ui, p, "恢复 llama.cpp 默认").clicked() {
                        // 只重置采样/惩罚相关字段，保留系统提示、推理开关、强度、max_tokens 与自定义 JSON
                        let mut d = Params::default();
                        d.system = std::mem::take(&mut self.params.system);
                        d.reasoning = self.params.reasoning;
                        d.effort = self.params.effort;
                        d.max_tokens = self.params.max_tokens;
                        d.custom_json = std::mem::take(&mut self.params.custom_json);
                        self.params = d;
                    }
                });
                ui.add_space(16.0);
                ui.spacing_mut().slider_width = (ui.available_width() - 180.0).clamp(120.0, 300.0);
                section(ui, p, "采样");
                ui.add(egui::Slider::new(&mut self.params.temperature, 0.0..=2.0).text("temperature"));
                ui.add(egui::Slider::new(&mut self.params.top_k, 0..=200).text("top_k"));
                ui.add(egui::Slider::new(&mut self.params.top_p, 0.0..=1.0).text("top_p"));
                ui.add(egui::Slider::new(&mut self.params.min_p, 0.0..=1.0).text("min_p"));
                ui.add(egui::Slider::new(&mut self.params.typical_p, 0.0..=1.0).text("typical_p"));
                ui.add(egui::Slider::new(&mut self.params.top_n_sigma, -1.0..=10.0).text("top_n_sigma"));
                ui.add(egui::Slider::new(&mut self.params.xtc_probability, 0.0..=1.0).text("xtc_probability"));
                ui.add(egui::Slider::new(&mut self.params.xtc_threshold, 0.0..=1.0).text("xtc_threshold"));
                hint(
                    ui,
                    p,
                    "llama.cpp 默认：temperature 0.80 · top_k 40 · top_p 0.95 · min_p 0.05 · typical_p 1.0 · top_n_sigma -1 · xtc_probability 0.0 · xtc_threshold 0.1（top_k 0、top_p/typical_p 1、min_p 0、top_n_sigma -1 表示关闭）",
                );

                section(ui, p, "惩罚与重复");
                ui.add(egui::Slider::new(&mut self.params.repeat_last_n, 0..=4096).text("repeat_last_n"));
                ui.add(egui::Slider::new(&mut self.params.repeat_penalty, 0.5..=2.0).text("repeat_penalty"));
                ui.add(egui::Slider::new(&mut self.params.presence_penalty, 0.0..=2.0).text("presence_penalty"));
                ui.add(egui::Slider::new(&mut self.params.frequency_penalty, 0.0..=2.0).text("frequency_penalty"));
                hint(
                    ui,
                    p,
                    "llama.cpp 默认：repeat_last_n 64（0=关）· repeat_penalty 1.0（1=关）· presence_penalty 0.0 · frequency_penalty 0.0",
                );

                section(ui, p, "DRY 防重复");
                ui.add(egui::Slider::new(&mut self.params.dry_multiplier, 0.0..=5.0).text("dry_multiplier"));
                ui.add(egui::Slider::new(&mut self.params.dry_base, 1.0..=4.0).text("dry_base"));
                ui.add(egui::Slider::new(&mut self.params.dry_allowed_length, 0..=32).text("dry_allowed_length"));
                ui.add(egui::Slider::new(&mut self.params.dry_penalty_last_n, 0..=4096).text("dry_penalty_last_n"));
                hint(
                    ui,
                    p,
                    "dry_multiplier=0 关闭 DRY。默认：multiplier 0.0 · base 1.75 · allowed_length 2 · penalty_last_n 64",
                );

                section(ui, p, "动态温度 / Mirostat / adaptive-p");
                ui.add(egui::Slider::new(&mut self.params.dynatemp_range, 0.0..=2.0).text("dynatemp_range"));
                ui.add(egui::Slider::new(&mut self.params.dynatemp_exp, 0.0..=3.0).text("dynatemp_exp"));
                ui.horizontal(|ui| {
                    ui.add(egui::Slider::new(&mut self.params.mirostat, 0..=2).text("mirostat"));
                    let mode = match self.params.mirostat {
                        0 => "关闭",
                        1 => "Mirostat",
                        _ => "Mirostat2",
                    };
                    ui.label(RichText::new(mode).size(12.0).color(p.muted));
                });
                ui.add(egui::Slider::new(&mut self.params.mirostat_lr, 0.0..=1.0).text("mirostat_lr（eta）"));
                ui.add(egui::Slider::new(&mut self.params.mirostat_ent, 0.0..=20.0).text("mirostat_ent（tau）"));
                ui.add(egui::Slider::new(&mut self.params.adaptive_target, -1.0..=1.0).text("adaptive_target"));
                ui.add(egui::Slider::new(&mut self.params.adaptive_decay, 0.0..=0.99).text("adaptive_decay"));
                hint(
                    ui,
                    p,
                    "默认：dynatemp_range 0.0（0=关）· dynatemp_exp 1.0 · mirostat 0（0=关闭 1=Mirostat 2=Mirostat2）· mirostat_lr 0.1 · mirostat_ent 5.0 · adaptive_target -1（-1=关）· adaptive_decay 0.9",
                );

                section(ui, p, "采样器顺序与随机性");
                ui.add(
                    egui::TextEdit::singleline(&mut self.params.samplers)
                        .desired_width(f32::INFINITY)
                        .hint_text("penalties;dry;top_n_sigma;top_k;typ_p;top_p;min_p;xtc;temperature"),
                );
                hint(
                    ui,
                    p,
                    "按 ';' 切分成数组发给后端，顺序即采样链顺序。默认链：penalties;dry;top_n_sigma;top_k;typ_p;top_p;min_p;xtc;temperature",
                );
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("seed").size(13.5).color(p.text));
                    ui.add(
                        egui::DragValue::new(&mut self.params.seed)
                            .speed(1.0)
                            .range(-1..=i64::MAX),
                    );
                    ui.label(RichText::new("-1 = 每次随机").size(12.0).color(p.dim));
                });
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("忽略 EOS（一直生成到 max_tokens 或上下文满）")
                            .size(14.0)
                            .color(p.text),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        switch(ui, p, &mut self.params.ignore_eos);
                    });
                });
                // max_tokens：-1 = 无上限（发给后端 n_predict=-1，生成到 EOS 或上下文满）。
                // 上限给到 1M 只是拖动范围，实际受模型上下文长度限制。
                ui.add(
                    egui::Slider::new(&mut self.params.max_tokens, -1..=1_048_576)
                        .logarithmic(true)
                        .text("max_tokens"),
                );
                section(ui, p, "推理与上下文");
                ui.horizontal(|ui| {
                    ui.label(RichText::new("启用思考（推理链）").size(14.0).color(p.text));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        switch(ui, p, &mut self.params.reasoning);
                    });
                });
                ui.add_space(12.0);
                if self.params.reasoning {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("推理强度").size(12.5).color(p.muted));
                        ui.add_space(6.0);
                        if pill_toggle(ui, p, "默认", self.params.effort >= 5).clicked() {
                            self.params.effort = 5;
                        }
                        for (i, name) in ["minimal", "low", "medium", "high", "xhigh"]
                            .iter()
                            .enumerate()
                        {
                            if pill_toggle(ui, p, name, self.params.effort as usize == i).clicked() {
                                self.params.effort = i as u8;
                            }
                        }
                    });
                    ui.add_space(6.0);
                    hint(
                        ui,
                        p,
                        "minimal 最省 token，xhigh 思考最深。仅对支持 reasoning_effort 的模型生效（Inkling、Qwen 系）；其余模型按各自模板默认行为。",
                    );
                } else {
                    hint(
                        ui,
                        p,
                        "关闭思考：Inkling / Qwen 系发送 reasoning_effort=none，其余模型发送 enable_thinking=false。",
                    );
                }
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("关闭推理内容解析").size(14.0).color(p.text));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        switch(ui, p, &mut self.params.reasoning_format_none);
                    });
                });
                hint(ui, p, "发送 reasoning_format=none，思考内容留在正文里。");
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("把思考内容带回上下文").size(14.0).color(p.text));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        switch(ui, p, &mut self.params.send_reasoning_context);
                    });
                });
                hint(ui, p, "历史里助手的推理内容以 reasoning_content 字段随请求带回。");

                section(ui, p, "自定义请求 JSON");
                ui.add(
                    egui::TextEdit::multiline(&mut self.params.custom_json)
                        .desired_rows(4)
                        .desired_width(f32::INFINITY)
                        .hint_text("{\"grammar\": \"root ::= ...\"}"),
                );
                hint(
                    ui,
                    p,
                    "解析成 JSON 对象后合并进每个请求体；可用于 grammar / json_schema 等 llama.cpp 高级机制。示例：{\"grammar\": \"root ::= ...\"}",
                );

                ui.add_space(20.0);
                section(ui, p, "系统提示");
                hint(ui, p, "留空则不发送 system 消息。");
                field(ui, p, &mut self.params.system, "你是一个简洁、可靠的本地助手。", 4);
            }
            SettingsTab::Transfer => {
                section(ui, p, "导出");
                hint(ui, p, "把当前会话导出为 Markdown，图片以文字说明保留。");
                ui.add_space(8.0);
                if pill_button(ui, p, "导出当前会话").clicked() {
                    self.export_md(ui.ctx());
                }
                ui.add_space(20.0);
                section(ui, p, "目录");
                if pill_button(ui, p, "打开导出目录").clicked() {
                    let d = PathBuf::from(std::env::var("USERPROFILE").unwrap_or_default()).join(".llama").join("exports");
                    let _ = std::fs::create_dir_all(&d);
                    let _ = std::process::Command::new("explorer.exe").arg(&d).spawn();
                }
                ui.add_space(8.0);
                if pill_button(ui, p, "打开配置目录").clicked() {
                    reveal(&crate::config::config_path().to_string_lossy());
                }
            }
            SettingsTab::About => {
                section(ui, p, "llmS");
                hint(ui, p, "本地多线路 llama.cpp 聊天客户端。");
                ui.add_space(16.0);
                let rows = [
                    ("版本", format!("v{}", env!("CARGO_PKG_VERSION"))),
                    ("端点", format!("http://127.0.0.1:{}/v1", self.port)),
                    ("线路", format!("{} 条", self.cfg.lines.len())),
                    ("模型", format!("{} 个", self.models.len())),
                    ("界面", "egui / Llama Matte Glass".to_string()),
                ];
                for (k, v) in rows {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(k).size(13.0).color(p.dim));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(RichText::new(v).size(13.0).color(p.text));
                        });
                    });
                    ui.add_space(6.0);
                }
                ui.add_space(16.0);
                section(ui, p, "版本更新");
                self.update_ui(ui, p);
                ui.add_space(16.0);
                hint(ui, p, "数据只在本机流转；不上传、不注册、不统计。");
            }
        }
    }

    fn dialogs(&mut self, ctx: &egui::Context, p: &Pal) {
        self.line_editor_ui(ctx, p);
        self.params_editor_ui(ctx, p);
        self.line_delete_ui(ctx, p);
        if let Some(i) = self.confirm_delete {
            let name = self.models.get(i).map(|m| m.id.clone()).unwrap_or_default();
            let path = self.models.get(i).map(|m| m.path.clone()).unwrap_or_default();
            let mut open = true;
            let mut act = 0;
            egui::Window::new("删除模型")
                .collapsible(false)
                .resizable(false)
                .open(&mut open)
                .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
                .show(ctx, |ui| {
                    ui.label(RichText::new(format!("确定删除 {name}？")).size(14.0).color(p.text));
                    ui.label(RichText::new(&path).size(11.0).color(p.dim));
                    ui.add_space(4.0);
                    ui.label(RichText::new("文件会从磁盘移除，无法恢复。").size(12.0).color(p.danger));
                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        if danger_button(ui, p, "删除").clicked() {
                            act = 1;
                        }
                        if pill_button(ui, p, "取消").clicked() {
                            act = 2;
                        }
                    });
                });
            if act == 1 {
                let _ = std::fs::remove_file(&path);
                self.reload();
                self.selected = None;
                self.confirm_delete = None;
            } else if act == 2 || !open {
                self.confirm_delete = None;
            }
        }
        if let Some(i) = self.confirm_conv {
            let title = self.convs.get(i).map(|c| c.title.clone()).unwrap_or_default();
            let mut open = true;
            let mut act = 0;
            egui::Window::new("删除会话")
                .collapsible(false)
                .resizable(false)
                .open(&mut open)
                .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
                .show(ctx, |ui| {
                    ui.label(RichText::new(format!("删除「{title}」？")).size(14.0).color(p.text));
                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        if danger_button(ui, p, "删除").clicked() {
                            act = 1;
                        }
                        if pill_button(ui, p, "取消").clicked() {
                            act = 2;
                        }
                    });
                });
            if act == 1 {
                if i < self.convs.len() {
                    delete_conv(&self.convs[i].id);
                    self.convs.remove(i);
                    if self.convs.is_empty() {
                        self.convs.push(Conv::new());
                    }
                    if i < self.active {
                        self.active -= 1;
                    }
                    self.active = self.active.min(self.convs.len() - 1);
                }
                self.confirm_conv = None;
            } else if act == 2 || !open {
                self.confirm_conv = None;
            }
        }
    }

    fn line_editor_ui(&mut self, ctx: &egui::Context, p: &Pal) {
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.line_editor = None;
            return;
        }
        let Some(mut ed) = self.line_editor.take() else { return };
        let mut open = true;
        let mut act = 0;
        let title = if ed.original.is_some() {
            "编辑线路"
        } else {
            "添加线路"
        };
        egui::Window::new(title)
            .collapsible(false)
            .resizable(false)
            .order(egui::Order::Foreground)
            .open(&mut open)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .show(ctx, |ui| {
                ui.set_width(500.0);
                ui.label(
                    RichText::new("一条线路 = 一份可执行文件 + 一组固定参数")
                        .size(12.0)
                        .color(p.dim),
                );
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    ui.add_sized(
                        [80.0, 30.0],
                        egui::Label::new(RichText::new("名称").size(13.0).color(p.muted)),
                    );
                    ui.add_sized(
                        [ui.available_width(), 32.0],
                        egui::TextEdit::singleline(&mut ed.name)
                            .hint_text("例如 b4700、fork、cpu"),
                    );
                });
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    ui.add_sized(
                        [80.0, 30.0],
                        egui::Label::new(RichText::new("可执行文件").size(13.0).color(p.muted)),
                    );
                    let bw = 62.0;
                    let fw = (ui.available_width() - bw - 8.0).max(120.0);
                    egui::Frame::new()
                        .fill(p.field)
                        .stroke(Stroke::new(1.0_f32, p.edge))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::symmetric(9, 5))
                        .show(ui, |ui| {
                            ui.set_width(fw);
                            ui.add(
                                egui::TextEdit::singleline(&mut ed.exe)
                                    .frame(false)
                                    .desired_width(f32::INFINITY)
                                    .hint_text("llama-server.exe 的完整路径"),
                            );
                        });
                    if pill_button(ui, p, "浏览").clicked() {
                        if let Some(f) = rfd::FileDialog::new()
                            .add_filter("可执行文件", &["exe"])
                            .pick_file()
                        {
                            ed.exe = f.to_string_lossy().to_string();
                        }
                    }
                });
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    ui.add_sized(
                        [80.0, 30.0],
                        egui::Label::new(RichText::new("子命令").size(13.0).color(p.muted)),
                    );
                    ui.add_sized(
                        [ui.available_width(), 32.0],
                        egui::TextEdit::singleline(&mut ed.subcommand)
                            .hint_text("llama-server.exe 留空；官方 llama.exe 填 serve"),
                    );
                });
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    ui.add_sized(
                        [80.0, 30.0],
                        egui::Label::new(RichText::new("附加参数").size(13.0).color(p.muted)),
                    );
                    ui.add_sized(
                        [ui.available_width(), 32.0],
                        egui::TextEdit::singleline(&mut ed.args)
                            .hint_text("空格分隔，例如 --jinja --flash-attn"),
                    );
                });
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    ui.add_sized(
                        [80.0, 30.0],
                        egui::Label::new(RichText::new("备注").size(13.0).color(p.muted)),
                    );
                    ui.add_sized(
                        [ui.available_width(), 32.0],
                        egui::TextEdit::singleline(&mut ed.note)
                            .hint_text("版本号、来源或用途"),
                    );
                });
                ui.add_space(14.0);
                ui.horizontal(|ui| {
                    if pill_button(ui, p, "保存").clicked() {
                        act = 1;
                    }
                    if pill_button(ui, p, "取消").clicked() {
                        act = 2;
                    }
                });
                ui.add_space(4.0);
                hint(ui, p, "保存后不会自动起进程；下一条走这条线的消息才会拉起后端。");
            });
        if act == 1 {
            self.line_editor = Some(ed);
            self.save_line_editor(ctx);
        } else if act == 2 || !open {
            // 丢弃草稿
        } else {
            self.line_editor = Some(ed);
        }
    }

    fn line_delete_ui(&mut self, ctx: &egui::Context, p: &Pal) {
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.line_delete = None;
            return;
        }
        let Some(name) = self.line_delete.clone() else { return };
        let mut open = true;
        let mut act = 0;
        egui::Window::new("删除线路")
            .collapsible(false)
            .resizable(false)
            .order(egui::Order::Foreground)
            .open(&mut open)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .show(ctx, |ui| {
                ui.label(
                    RichText::new(format!("删除线路 {name}？"))
                        .size(14.0)
                        .color(p.text),
                );
                ui.add_space(4.0);
                ui.label(
                    RichText::new("只删除登记，不会删磁盘上的 exe 和模型；绑定到它的模型会回到默认线路。")
                        .size(12.0)
                        .color(p.dim),
                );
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    if danger_button(ui, p, "删除").clicked() {
                        act = 1;
                    }
                    if pill_button(ui, p, "取消").clicked() {
                        act = 2;
                    }
                });
            });
        if act == 1 {
            self.line_delete = None;
            self.delete_line(ctx, &name);
        } else if act == 2 || !open {
            self.line_delete = None;
        }
    }

    fn params_editor_ui(&mut self, ctx: &egui::Context, p: &Pal) {
        let Some(mut ed) = self.params_editor.take() else { return };
        // 参数表按编辑器里选中的线路取；没有缓存则触发后台探测
        let line_specs = self.specs_for_line(&ed.line);
        let screen = ctx.screen_rect();
        let w = (screen.width() - 32.0).clamp(320.0, 560.0);
        let h = (screen.height() - 32.0).clamp(280.0, 700.0);
        let rect = Rect::from_center_size(screen.center(), Vec2::new(w, h));
        let mut act = 0u8;
        let mut close = false;
        egui::Area::new(Id::new("params_modal"))
            .order(egui::Order::Foreground)
            .fixed_pos(screen.min)
            .show(ctx, |ui| {
                let bg = ui.allocate_rect(screen, Sense::click());
                ui.painter()
                    .rect_filled(screen, CornerRadius::ZERO, p.overlay);
                ui.painter()
                    .rect_filled(rect, CornerRadius::same(12), p.raised);
                ui.painter().rect_stroke(
                    rect,
                    CornerRadius::same(12),
                    Stroke::new(1.0_f32, p.line),
                    StrokeKind::Inside,
                );

                let header_h = 46.0;
                let footer_h = 54.0;
                ui.painter().text(
                    Pos2::new(rect.left() + 18.0, rect.top() + header_h * 0.5),
                    Align2::LEFT_CENTER,
                    "加载参数",
                    theme::font_sb(16.0),
                    p.text,
                );
                let xr = Rect::from_center_size(
                    Pos2::new(rect.right() - 24.0, rect.top() + header_h * 0.5),
                    Vec2::splat(26.0),
                );
                let xresp = ui.interact(xr, ui.id().with("params_close"), Sense::click());
                if xresp.hovered() {
                    ui.painter().rect_filled(xr, CornerRadius::same(7), p.hover);
                }
                theme::icon(
                    ui.painter(),
                    xr.shrink(7.0),
                    Icon::Close,
                    if xresp.hovered() { p.text } else { p.muted },
                );
                if xresp.clicked() {
                    close = true;
                }

                let body = Rect::from_min_max(
                    Pos2::new(rect.left() + 18.0, rect.top() + header_h),
                    Pos2::new(rect.right() - 18.0, rect.bottom() - footer_h),
                );
                ui.scope_builder(egui::UiBuilder::new().max_rect(body), |ui| {
                    ui.set_width(body.width());
                    egui::ScrollArea::vertical()
                        .id_salt("params_scroll")
                        .max_height(body.height())
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            ui.set_width((body.width() - 10.0).max(240.0));
                            ui.add_space(2.0);
                            ui.label(
                                RichText::new(theme::truncate(&ed.model, 64))
                                    .size(13.0)
                                    .color(p.text),
                            );
                            ui.add_space(2.0);
                            hint(
                                ui,
                                p,
                                "下一次加载该模型时生效。改过参数会自动重启对应后端，旧进程不会继续占显存。",
                            );
                            ui.add_space(12.0);

                            ui.horizontal(|ui| {
                                ui.label(RichText::new("使用线路").size(14.0).color(p.text));
                                ui.add_space(4.0);
                                if self.cfg.lines.is_empty() {
                                    ui.label(
                                        RichText::new("还没有线路，去「设置 → 运行时」添加")
                                            .size(12.0)
                                            .color(p.warning),
                                    );
                                }
                                for l in self.cfg.lines.iter() {
                                    let label = if l.name == self.cfg.default_line {
                                        format!("{}（默认）", l.name)
                                    } else {
                                        l.name.clone()
                                    };
                                    if pill_choice(ui, p, &label, ed.line == l.name).clicked() {
                                        ed.line = l.name.clone();
                                    }
                                }
                            });
                            hint(
                                ui,
                                p,
                                "线路决定用哪份 llama.cpp 构建来跑这个模型；换版本就是换这里。",
                            );
                            ui.add_space(12.0);

                            ui.horizontal(|ui| {
                                let mut on = ed.ov.context.is_some();
                                if switch(ui, p, &mut on).clicked() {
                                    ed.ov.context = if on { Some(16384) } else { None };
                                }
                                ui.label(
                                    RichText::new("上下文长度").size(14.0).color(
                                        if ed.ov.context.is_some() { p.text } else { p.muted },
                                    ),
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if let Some(v) = ed.ov.context.as_mut() {
                                        ui.add(
                                            egui::DragValue::new(v)
                                                .speed(512.0)
                                                .range(512..=1_048_576),
                                        );
                                    } else {
                                        ui.label(
                                            RichText::new(format!("全局 {}", self.cfg.context))
                                                .size(12.0)
                                                .color(p.dim),
                                        );
                                    }
                                });
                            });
                            hint(
                                ui,
                                p,
                                "对应 -c。留空用设置里的全局值；显存不够时先降这里。",
                            );
                            ui.add_space(10.0);

                            ui.horizontal(|ui| {
                                let mut on = ed.ov.gpu_layers.is_some();
                                if switch(ui, p, &mut on).clicked() {
                                    ed.ov.gpu_layers = if on { Some(99) } else { None };
                                }
                                ui.label(
                                    RichText::new("GPU 卸载层数").size(14.0).color(
                                        if ed.ov.gpu_layers.is_some() { p.text } else { p.muted },
                                    ),
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if let Some(v) = ed.ov.gpu_layers.as_mut() {
                                        ui.add(
                                            egui::DragValue::new(v).speed(1.0).range(0..=999),
                                        );
                                    } else {
                                        ui.label(
                                            RichText::new("后端默认").size(12.0).color(p.dim),
                                        );
                                    }
                                });
                            });
                            hint(
                                ui,
                                p,
                                "对应 -ngl。99 = 全部放到 GPU，0 = 纯 CPU；具体层数以模型为准。",
                            );
                            ui.add_space(10.0);

                            ui.horizontal(|ui| {
                                let mut on = ed.ov.threads.is_some();
                                if switch(ui, p, &mut on).clicked() {
                                    ed.ov.threads = if on { Some(8) } else { None };
                                }
                                ui.label(
                                    RichText::new("CPU 线程").size(14.0).color(
                                        if ed.ov.threads.is_some() { p.text } else { p.muted },
                                    ),
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if let Some(v) = ed.ov.threads.as_mut() {
                                        ui.add(
                                            egui::DragValue::new(v).speed(1.0).range(1..=128),
                                        );
                                    } else {
                                        ui.label(
                                            RichText::new("自动").size(12.0).color(p.dim),
                                        );
                                    }
                                });
                            });
                            hint(ui, p, "对应 -t。一般留空让 llama.cpp 自己决定。");
                            ui.add_space(10.0);

                            ui.horizontal(|ui| {
                                let mut on = ed.ov.batch.is_some();
                                if switch(ui, p, &mut on).clicked() {
                                    ed.ov.batch = if on { Some(512) } else { None };
                                }
                                ui.label(
                                    RichText::new("batch / ubatch").size(14.0).color(
                                        if ed.ov.batch.is_some() { p.text } else { p.muted },
                                    ),
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if let Some(v) = ed.ov.ubatch.as_mut() {
                                        ui.add(
                                            egui::DragValue::new(v).speed(32.0).range(16..=4096),
                                        );
                                    }
                                    if let Some(v) = ed.ov.batch.as_mut() {
                                        ui.add(
                                            egui::DragValue::new(v).speed(32.0).range(32..=8192),
                                        );
                                    }
                                });
                            });
                            hint(ui, p, "对应 -b / -ub。长提示词处理慢时再调，通常不用碰。");
                            ui.add_space(10.0);

                            ui.horizontal(|ui| {
                                let mut mmap_off = ed.ov.mmap == Some(false);
                                if switch(ui, p, &mut mmap_off).clicked() {
                                    ed.ov.mmap = if mmap_off { Some(false) } else { None };
                                }
                                ui.label(RichText::new("禁用 mmap").size(14.0).color(p.text));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.label(
                                        RichText::new(if ed.ov.mmap == Some(false) {
                                            "--no-mmap"
                                        } else {
                                            "默认（开启）"
                                        })
                                        .size(12.0)
                                        .color(p.dim),
                                    );
                                });
                            });
                            hint(
                                ui,
                                p,
                                "模型在慢速移动硬盘上时，禁用 mmap 有时能减少卡顿。",
                            );
                            ui.add_space(10.0);
                            ui.horizontal(|ui| {
                                let mut kv_on = ed.ov.kv_q8 == Some(true);
                                if switch(ui, p, &mut kv_on).clicked() {
                                    ed.ov.kv_q8 = if kv_on { Some(true) } else { None };
                                }
                                ui.label(RichText::new("KV cache 量化 q8_0").size(14.0).color(p.text));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.label(
                                        RichText::new(if ed.ov.kv_q8 == Some(true) {
                                            "-ctk/-ctv q8_0"
                                        } else {
                                            "默认（f16）"
                                        })
                                        .size(12.0)
                                        .color(p.dim),
                                    );
                                });
                            });
                            hint(
                                ui,
                                p,
                                "显存吃紧（上下文大、模型大）时开启：KV 显存省一半，速度可提升数倍。16G 卡跑大模型建议开。",
                            );
                            ui.add_space(10.0);

                            // ===== 探测到的全部 llama.cpp 启动参数（按 help 分组） =====
                            if let Some(specs) = line_specs.clone() {
                                // 已启用但不在常用白名单里的参数，折叠时也要显示，避免"开了却看不见"
                                let active_hidden = specs.iter().any(|s| {
                                    !crate::cli_spec::is_common(&s.key)
                                        && ed.ov.extra.contains_key(&s.key)
                                });

                                // 渲染一组参数的闭包
                                let draw_specs = |ui: &mut egui::Ui,
                                                  ed: &mut ParamsEditor,
                                                  p: &Pal,
                                                  list: &[crate::cli_spec::ParamSpec]| {
                                    let mut last_group = String::new();
                                    for spec in list {
                                        if spec.group != last_group {
                                            last_group = spec.group.clone();
                                            ui.add_space(6.0);
                                            ui.label(
                                                RichText::new(&last_group)
                                                    .size(12.0)
                                                    .strong()
                                                    .color(p.muted),
                                            );
                                            ui.add_space(2.0);
                                        }
                                        let cur = ed.ov.extra.get(&spec.key).cloned().unwrap_or_default();
                                        // 开关是否启用只看键在不在：值为空也算启用，
                                        // 否则用户清空输入框时控件会突然消失，没法重新填。
                                        let on = ed.ov.extra.contains_key(&spec.key);
                                        ui.horizontal(|ui| {
                                            let mut on2 = on;
                                            if switch(ui, p, &mut on2).clicked() {
                                                if on2 {
                                                    // 带值参数用 help 里的默认值预填（如 flash-attn → auto），
                                                    // 不再塞一个非法的 "1"
                                                    let init = if spec.takes_value {
                                                        spec.default.clone().unwrap_or_default()
                                                    } else {
                                                        "1".into()
                                                    };
                                                    ed.ov.extra.insert(spec.key.clone(), init);
                                                } else {
                                                    ed.ov.extra.remove(&spec.key);
                                                }
                                            }
                                            ui.label(
                                                RichText::new(&spec.flag)
                                                    .size(12.5)
                                                    .monospace()
                                                    .color(if on { p.text } else { p.muted }),
                                            );
                                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                                if spec.takes_value && on {
                                                    if !spec.choices.is_empty() {
                                                        // 枚举型：下拉框（LM Studio 风格值框里放 ComboBox）
                                                        let selected = if cur.is_empty() {
                                                            spec.default.clone().unwrap_or_else(|| "选择".into())
                                                        } else {
                                                            cur.clone()
                                                        };
                                                        let mut picked: Option<String> = None;
                                                        lm_value_box(ui, p, 120.0, |ui| {
                                                            egui::ComboBox::from_id_salt(
                                                                ui.id().with(("pv1", spec.key.as_str())),
                                                            )
                                                            .selected_text(
                                                                RichText::new(selected.clone()).size(12.0),
                                                            )
                                                            .width(92.0)
                                                            .show_ui(ui, |ui| {
                                                                for c in &spec.choices {
                                                                    if ui.selectable_label(cur == *c, c).clicked() {
                                                                        picked = Some(c.clone());
                                                                    }
                                                                }
                                                            });
                                                        });
                                                        if let Some(c) = picked {
                                                            ed.ov.extra.insert(spec.key.clone(), c);
                                                        }
                                                    } else {
                                                        // 文本/数值：灰色圆角框，内容右对齐
                                                        let mut v = cur.clone();
                                                        lm_value_box(ui, p, 120.0, |ui| {
                                                            let w = ui.available_width();
                                                            ui.add_sized(
                                                                [w, 20.0],
                                                                egui::TextEdit::singleline(&mut v)
                                                                    .frame(false)
                                                                    .horizontal_align(Align::RIGHT)
                                                                    .margin(Margin::ZERO)
                                                                    .hint_text(
                                                                        spec.default
                                                                            .as_deref()
                                                                            .unwrap_or("值"),
                                                                    ),
                                                            );
                                                        });
                                                        if v != cur {
                                                            // 空值也保留键：允许清空后重新输入
                                                            ed.ov.extra.insert(spec.key.clone(), v);
                                                        }
                                                    }
                                                } else {
                                                    ui.label(
                                                        RichText::new(if spec.takes_value { "需赋值" } else { "开关" })
                                                            .size(10.5)
                                                            .color(p.dim),
                                                    );
                                                }
                                            });
                                        });
                                        if spec.takes_value && on && cur.is_empty() {
                                            ui.label(
                                                RichText::new(format!(
                                                    "需要填值{}",
                                                    spec.default
                                                        .as_ref()
                                                        .map(|d| format!("（默认 {d}）"))
                                                        .unwrap_or_default()
                                                ))
                                                .size(10.0)
                                                .color(p.warning),
                                            );
                                        }
                                        if !spec.doc.is_empty() {
                                            ui.label(
                                                RichText::new(theme::truncate(&spec.doc, 70))
                                                    .size(10.0)
                                                    .color(p.dim),
                                            );
                                        }
                                    }
                                };

                                let common: Vec<_> = specs.iter()
                                    .filter(|s| crate::cli_spec::is_common(&s.key))
                                    .cloned().collect();
                                let advanced: Vec<_> = specs.iter()
                                    .filter(|s| !crate::cli_spec::is_common(&s.key))
                                    .cloned().collect();

                                section(ui, p, &format!("常用启动参数（{} 项）", common.len()));
                                hint(
                                    ui,
                                    p,
                                    "从当前线路的 llama-server --help 自动解析。开关=启用，数值=传参；留空用后端默认。",
                                );
                                ui.add_space(8.0);
                                draw_specs(ui, &mut ed, p, &common);

                                ui.add_space(12.0);
                                let adv_active = advanced.iter()
                                    .filter(|s| ed.ov.extra.contains_key(&s.key)).count();
                                let label = if ed.show_all_params || active_hidden {
                                    format!("收起高级参数（{} 项{}）", advanced.len(),
                                        if adv_active > 0 { format!("，已启用 {adv_active}") } else { String::new() })
                                } else {
                                    format!("展开全部参数（还有 {} 项）", advanced.len())
                                };
                                if pill_button(ui, p, &label).clicked() {
                                    ed.show_all_params = !ed.show_all_params;
                                }
                                if ed.show_all_params || active_hidden {
                                    ui.add_space(6.0);
                                    hint(ui, p, "高级参数来自 speculative / example-specific 等分组，平时用不到；已启用的项会一直显示。");
                                    draw_specs(ui, &mut ed, p, &advanced);
                                }
                            } else {
                                ui.label(
                                    RichText::new("正在探测该线路的参数表…（需要跑一次 --help）")
                                        .size(11.5)
                                        .color(p.dim),
                                );
                            }
                        });
                });

                let footer = Rect::from_min_max(
                    Pos2::new(rect.left() + 18.0, rect.bottom() - footer_h + 8.0),
                    Pos2::new(rect.right() - 18.0, rect.bottom() - 8.0),
                );
                ui.scope_builder(egui::UiBuilder::new().max_rect(footer), |ui| {
                    ui.horizontal(|ui| {
                        if pill_button(ui, p, "保存").clicked() {
                            act = 1;
                        }
                        if pill_button(ui, p, "清除覆盖").clicked() {
                            act = 2;
                        }
                        if pill_button(ui, p, "取消").clicked() {
                            act = 3;
                        }
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(
                                RichText::new("下次加载生效")
                                    .size(11.0)
                                    .color(p.dim),
                            );
                        });
                    });
                });

                if bg.clicked() {
                    if let Some(pos) = ctx.input(|i| i.pointer.interact_pos()) {
                        if !rect.contains(pos) {
                            close = true;
                        }
                    }
                }
            });
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            close = true;
        }
        if act == 1 {
            let old_line = self.cfg.line_for(&ed.model);
            let key = ed.model.to_lowercase();
            if ed.line.is_empty() || ed.line == self.cfg.default_line {
                self.cfg.bindings.remove(&key);
            } else {
                self.cfg.bindings.insert(key, ed.line.clone());
            }
            self.cfg.set_overrides(&ed.model, ed.ov.clone());
            match self.cfg.save() {
                Ok(_) => self.set_toast(ctx, format!("已保存 {} 的加载设置", ed.model)),
                Err(e) => self.set_toast(ctx, format!("保存失败：{e}")),
            }
            let new_line = self.cfg.line_for(&ed.model);
            if self.pending.is_none() && old_line != new_line && !old_line.is_empty() {
                self.stop_line_backend(&old_line, ctx, false);
            }
        } else if act == 2 {
            self.cfg.set_overrides(&ed.model, ModelOverride::default());
            let _ = self.cfg.save();
            self.set_toast(ctx, format!("已清除 {} 的加载参数", ed.model));
        } else if act == 0 && !close {
            self.params_editor = Some(ed);
        }
    }

    /// 「加载模型」确认弹窗（LM Studio 式）：确认线路/上下文/显存估算后再真正加载。
    fn load_dialog_ui(&mut self, ctx: &egui::Context, p: &Pal) {
        let Some(mut dlg) = self.load_dialog.take() else { return };
        let screen = ctx.screen_rect();
        let w = (screen.width() * 0.5).clamp(430.0, 560.0);
        let h = (screen.height() * 0.9).clamp(420.0, 700.0);
        let rect = Rect::from_center_size(screen.center(), Vec2::new(w, h));
        let mut act = 0u8;
        let mut close = false;
        egui::Area::new(Id::new("load_dialog_modal"))
            .order(egui::Order::Foreground)
            .fixed_pos(screen.min)
            .show(ctx, |ui| {
                let bg = ui.allocate_rect(screen, Sense::click());
                ui.painter()
                    .rect_filled(screen, CornerRadius::ZERO, p.overlay);
                ui.painter()
                    .rect_filled(rect, CornerRadius::same(12), p.raised);
                ui.painter().rect_stroke(
                    rect,
                    CornerRadius::same(12),
                    Stroke::new(1.0_f32, p.line),
                    StrokeKind::Inside,
                );

                let header_h = 46.0;
                let footer_h = 54.0;
                ui.painter().text(
                    Pos2::new(rect.left() + 18.0, rect.top() + header_h * 0.5),
                    Align2::LEFT_CENTER,
                    "加载模型",
                    theme::font_sb(16.0),
                    p.text,
                );
                let xr = Rect::from_center_size(
                    Pos2::new(rect.right() - 24.0, rect.top() + header_h * 0.5),
                    Vec2::splat(26.0),
                );
                let xresp = ui.interact(xr, ui.id().with("load_dialog_close"), Sense::click());
                if xresp.hovered() {
                    ui.painter().rect_filled(xr, CornerRadius::same(7), p.hover);
                }
                theme::icon(
                    ui.painter(),
                    xr.shrink(7.0),
                    Icon::Close,
                    if xresp.hovered() { p.text } else { p.muted },
                );
                if xresp.clicked() {
                    close = true;
                }

                let body = Rect::from_min_max(
                    Pos2::new(rect.left() + 18.0, rect.top() + header_h),
                    Pos2::new(rect.right() - 18.0, rect.bottom() - footer_h),
                );
                ui.scope_builder(egui::UiBuilder::new().max_rect(body), |ui| {
                    ui.set_width(body.width());
                    egui::ScrollArea::vertical()
                        .id_salt("load_dialog_scroll")
                        .max_height(body.height())
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            ui.set_width((body.width() - 10.0).max(240.0));
                            ui.add_space(2.0);
                            let model_label = self
                                .models
                                .get(dlg.model_idx)
                                .map(|m| m.id.clone())
                                .unwrap_or_default();
                            ui.label(
                                RichText::new(theme::truncate(&model_label, 64))
                                    .size(13.0)
                                    .color(p.text),
                            );
                            ui.add_space(6.0);

                            // ===== 顶部实时显存估算条 =====
                            let (gpu_gb, total_gb) = self
                                .models
                                .get(dlg.model_idx)
                                .map(|m| self.vram_estimate(m, dlg.context, dlg.gpu_layers, dlg.kv_q8))
                                .unwrap_or((0.0, 0.0));
                            egui::Frame::new()
                                .fill(theme::alpha(p.field, 0.6))
                                .corner_radius(CornerRadius::same(10))
                                .inner_margin(Margin::symmetric(12, 8))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new("预计显存占用")
                                                .size(12.0)
                                                .color(p.soft),
                                        );
                                        badge(ui, p, "估算", p.info);
                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            let total_g = ui.painter().layout_no_wrap(
                                                format!("{total_gb:.1} GB"),
                                                FontId::monospace(13.0),
                                                p.text,
                                            );
                                            let gpu_g = ui.painter().layout_no_wrap(
                                                format!("{gpu_gb:.1} GB"),
                                                FontId::monospace(13.0),
                                                p.text,
                                            );
                                            let gpu_lab = ui.painter().layout_no_wrap(
                                                "GPU".to_string(),
                                                FontId::proportional(11.0),
                                                p.muted,
                                            );
                                            let total_lab = ui.painter().layout_no_wrap(
                                                "Total".to_string(),
                                                FontId::proportional(11.0),
                                                p.muted,
                                            );
                                            let h = total_g.size().y.max(gpu_g.size().y);
                                            let cy = ui.cursor().center().y;
                                            let mut x = ui.cursor().right();
                                            // Total 值
                                            x -= total_g.size().x;
                                            ui.painter().galley(
                                                Pos2::new(x, cy - h * 0.5),
                                                total_g,
                                                p.text,
                                            );
                                            // Total 标签
                                            x -= 6.0 + total_lab.size().x;
                                            ui.painter().galley(
                                                Pos2::new(x, cy - total_lab.size().y * 0.5),
                                                total_lab,
                                                p.muted,
                                            );
                                            // 间隔
                                            x -= 18.0;
                                            // GPU 值
                                            x -= gpu_g.size().x;
                                            ui.painter().galley(
                                                Pos2::new(x, cy - h * 0.5),
                                                gpu_g,
                                                p.text,
                                            );
                                            // GPU 标签
                                            x -= 6.0 + gpu_lab.size().x;
                                            ui.painter().galley(
                                                Pos2::new(x, cy - gpu_lab.size().y * 0.5),
                                                gpu_lab,
                                                p.muted,
                                            );
                                        });
                                    });
                                });
                            hint(
                                ui,
                                p,
                                "纯算术粗估：权重（按文件大小）+ KV cache（随上下文线性增长）+ 计算缓冲，实际以后端日志为准。",
                            );
                            ui.add_space(10.0);

                            // ===== 参数控件 =====
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("使用线路").size(14.0).color(p.text));
                                ui.add_space(4.0);
                                for l in self.cfg.lines.iter() {
                                    let label = if l.name == self.cfg.default_line {
                                        format!("{}（默认）", l.name)
                                    } else {
                                        l.name.clone()
                                    };
                                    if pill_choice(ui, p, &label, dlg.line == l.name).clicked() {
                                        dlg.line = l.name.clone();
                                    }
                                }
                            });
                            hint(
                                ui,
                                p,
                                "线路决定用哪份 llama.cpp 构建来跑这个模型。",
                            );
                            ui.add_space(10.0);

                            ui.spacing_mut().slider_width =
                                (ui.available_width() - 90.0).clamp(120.0, 420.0);
                            // 上限直接取模型 GGUF 里的训练上下文（每个模型不一样）；
                            // 元数据缺失时退回 131072，不替用户做更保守的猜测。
                            let ctx_max = self.model_ctx_max(dlg.model_idx);
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("上下文长度").size(14.0).color(p.text));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    lm_value_box(ui, p, 104.0, |ui| {
                                        ui.add(
                                            egui::DragValue::new(&mut dlg.context)
                                                .speed(256.0)
                                                .range(512..=ctx_max),
                                        )
                                    });
                                    ui.label(RichText::new("tok").size(11.5).color(p.dim));
                                });
                            });
                            ui.add(
                                egui::Slider::new(&mut dlg.context, 512..=ctx_max)
                                    .logarithmic(true)
                                    .show_value(false),
                            );
                            let beyond = dlg.context > ctx_max;
                            hint(
                                ui,
                                p,
                                if beyond {
                                    "当前值超过该模型 GGUF 声明的训练上下文，后端可能截断或报错（对应 -c）。"
                                } else {
                                    "对应 -c。上限取自模型 GGUF 的训练上下文；上下文越大 KV cache 显存越多（看上方估算条）。"
                                },
                            );
                            ui.add_space(10.0);

                            let ngl_max = self
                                .models
                                .get(dlg.model_idx)
                                .map(|m| m.layers.max(1))
                                .unwrap_or(1) as i32;
                            let ngl_max = if ngl_max <= 0 { 99 } else { ngl_max };
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("GPU 卸载层数 (ngl)").size(14.0).color(p.text));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    lm_value_box(ui, p, 104.0, |ui| {
                                        ui.add(
                                            egui::DragValue::new(&mut dlg.gpu_layers)
                                                .speed(1.0)
                                                .range(0..=ngl_max),
                                        )
                                    });
                                    ui.label(RichText::new("层").size(11.5).color(p.dim));
                                });
                            });
                            ui.add(
                                egui::Slider::new(&mut dlg.gpu_layers, 0..=ngl_max)
                                    .show_value(false),
                            );
                            hint(
                                ui,
                                p,
                                "对应 -ngl。全部上 GPU 最快；显存不够就逐级下调，剩下的层跑在 CPU。",
                            );
                            ui.add_space(10.0);

                            ui.horizontal(|ui| {
                                ui.label(RichText::new("CPU 线程").size(14.0).color(p.text));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    lm_value_box(ui, p, 104.0, |ui| {
                                        ui.add(
                                            egui::DragValue::new(&mut dlg.threads)
                                                .speed(1.0)
                                                .range(0u32..=64),
                                        )
                                    });
                                    ui.label(RichText::new("线程").size(11.5).color(p.dim));
                                });
                            });
                            ui.add(
                                egui::Slider::new(&mut dlg.threads, 0u32..=64).show_value(false),
                            );
                            hint(
                                ui,
                                p,
                                "对应 -t。0 = 自动（不传该参数），一般保持自动即可。",
                            );
                            ui.add_space(10.0);

                            ui.horizontal(|ui| {
                                if switch(ui, p, &mut dlg.kv_q8).clicked() {}
                                ui.label(RichText::new("KV cache 量化 q8_0").size(14.0).color(p.text));
                            });
                            hint(
                                ui,
                                p,
                                "对应 -ctk/-ctv q8_0：KV 显存省一半，速度可提升数倍；显存吃紧时建议开启。",
                            );
                            ui.add_space(10.0);

                            ui.horizontal(|ui| {
                                if switch(ui, p, &mut dlg.mmap_off).clicked() {}
                                ui.label(RichText::new("禁用 mmap").size(14.0).color(p.text));
                            });
                            hint(
                                ui,
                                p,
                                "对应 --no-mmap。模型在慢速移动硬盘上时，禁用 mmap 有时能减少卡顿。",
                            );
                            ui.add_space(10.0);

                            ui.horizontal(|ui| {
                                if switch(ui, p, &mut dlg.remember).clicked() {}
                                ui.label(RichText::new("记住该模型的参数").size(14.0).color(p.text));
                            });
                            hint(
                                ui,
                                p,
                                "开启后把这次选的参数写入该模型的配置，下次加载直接沿用。",
                            );
                            ui.add_space(10.0);

                            // ===== 其余启动参数 =====
                            // 模型级 extra（--help 探测表里的项）在这里展示、可增删，
                            // 确认时原样写回，否则会把之前配的参数吃掉。
                            section(ui, p, "其余启动参数");
                            if let Some(specs) = self.specs_for_line(&dlg.line.clone()) {
                                let mut del: Option<String> = None;
                                // 1) 已保存的自定义参数（探测表里有定义的）
                                let mut active: Vec<&crate::cli_spec::ParamSpec> = specs
                                    .iter()
                                    .filter(|s| dlg.extra.contains_key(&s.key))
                                    .collect();
                                active.sort_by(|a, b| a.key.cmp(&b.key));
                                if active.is_empty() && dlg.extra.is_empty() && !dlg.show_all {
                                    hint(ui, p, "没有额外的自定义参数；下面的「展开全部参数」可以加任意 llama.cpp 支持的项。");
                                }
                                for spec in &active {
                                    let cur = dlg.extra.get(&spec.key).cloned().unwrap_or_default();
                                    ui.horizontal(|ui| {
                                        let mut on2 = true;
                                        if switch(ui, p, &mut on2).clicked() {
                                            del = Some(spec.key.clone());
                                        }
                                        ui.label(
                                            RichText::new(&spec.flag)
                                                .size(12.5)
                                                .monospace()
                                                .color(p.text),
                                        );
                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            if spec.takes_value {
                                                if !spec.choices.is_empty() {
                                                    // 枚举型：下拉框（LM Studio 风格值框里放 ComboBox）
                                                    let selected = if cur.is_empty() {
                                                        spec.default.clone().unwrap_or_else(|| "选择".into())
                                                    } else {
                                                        cur.clone()
                                                    };
                                                    let mut picked: Option<String> = None;
                                                    lm_value_box(ui, p, 120.0, |ui| {
                                                        egui::ComboBox::from_id_salt(
                                                            ui.id().with(("pv2", spec.key.as_str())),
                                                        )
                                                        .selected_text(
                                                            RichText::new(selected.clone()).size(12.0),
                                                        )
                                                        .width(92.0)
                                                        .show_ui(ui, |ui| {
                                                            for c in &spec.choices {
                                                                if ui.selectable_label(cur == *c, c).clicked() {
                                                                    picked = Some(c.clone());
                                                                }
                                                            }
                                                        });
                                                    });
                                                    if let Some(c) = picked {
                                                        dlg.extra.insert(spec.key.clone(), c);
                                                    }
                                                } else {
                                                    // 文本/数值：灰色圆角框，内容右对齐
                                                    let mut v = cur.clone();
                                                    lm_value_box(ui, p, 120.0, |ui| {
                                                        let w = ui.available_width();
                                                        ui.add_sized(
                                                            [w, 20.0],
                                                            egui::TextEdit::singleline(&mut v)
                                                                .frame(false)
                                                                .horizontal_align(Align::RIGHT)
                                                                .margin(Margin::ZERO)
                                                                .hint_text(
                                                                    spec.default
                                                                        .as_deref()
                                                                        .unwrap_or("值"),
                                                                ),
                                                        );
                                                    });
                                                    if v != cur {
                                                        // 空值也保留：允许清空后重新输入
                                                        dlg.extra.insert(spec.key.clone(), v);
                                                    }
                                                }
                                            }
                                        });
                                    });
                                    if spec.takes_value && cur.is_empty() {
                                        ui.label(
                                            RichText::new(format!(
                                                "需要填值{}",
                                                spec.default
                                                    .as_ref()
                                                    .map(|d| format!("（默认 {d}）"))
                                                    .unwrap_or_default()
                                            ))
                                            .size(10.0)
                                            .color(p.warning),
                                        );
                                    }
                                    if !spec.doc.is_empty() {
                                        ui.label(
                                            RichText::new(theme::truncate(&spec.doc, 64))
                                                .size(10.0)
                                                .color(p.dim),
                                        );
                                    }
                                }
                                // 2) 探测表里没有的原始 key（旧版本遗留/手写），黄色警示
                                let known: std::collections::HashSet<&String> =
                                    specs.iter().map(|s| &s.key).collect();
                                let raw: Vec<String> = dlg
                                    .extra
                                    .keys()
                                    .filter(|k| !known.contains(*k))
                                    .cloned()
                                    .collect();
                                for k in raw {
                                    let cur = dlg.extra.get(&k).cloned().unwrap_or_default();
                                    ui.horizontal(|ui| {
                                        let mut on2 = true;
                                        if switch(ui, p, &mut on2).clicked() {
                                            del = Some(k.clone());
                                        }
                                        ui.label(
                                            RichText::new(format!("--{k}"))
                                                .size(12.5)
                                                .monospace()
                                                .color(p.warning),
                                        );
                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            let mut v = cur.clone();
                                            ui.add_sized(
                                                [110.0, 22.0],
                                                egui::TextEdit::singleline(&mut v),
                                            );
                                            if v != cur {
                                                // 空值也保留：允许清空后重新输入
                                                dlg.extra.insert(k.clone(), v);
                                            }
                                        });
                                    });
                                    ui.label(
                                        RichText::new("（当前线路 --help 里没有这个参数，请确认拼写）")
                                            .size(10.0)
                                            .color(p.warning),
                                    );
                                }
                                // 3) 常用参数白名单 + 展开探测表里的全部参数，任意增删
                                let common: Vec<_> = specs
                                    .iter()
                                    .filter(|s| crate::cli_spec::is_common(&s.key))
                                    .cloned()
                                    .collect();
                                let active_hidden = specs.iter().any(|s| {
                                    !crate::cli_spec::is_common(&s.key)
                                        && dlg.extra.contains_key(&s.key)
                                });
                                let advanced: Vec<_> = specs
                                    .iter()
                                    .filter(|s| !crate::cli_spec::is_common(&s.key))
                                    .cloned()
                                    .collect();
                                ui.add_space(8.0);
                                section(ui, p, &format!("常用启动参数（{} 项）", common.len()));
                                hint(
                                    ui,
                                    p,
                                    "从当前线路 llama-server --help 自动解析。开关=启用，数值=传参；留空用后端默认。",
                                );
                                ui.add_space(4.0);
                                let mut last_group = String::new();
                                for spec in &common {
                                    if spec.group != last_group {
                                        last_group = spec.group.clone();
                                        ui.add_space(3.0);
                                        ui.label(
                                            RichText::new(&last_group)
                                                .size(11.5)
                                                .strong()
                                                .color(p.muted),
                                        );
                                    }
                                    let cur = dlg.extra.get(&spec.key).cloned().unwrap_or_default();
                                    let on = dlg.extra.contains_key(&spec.key);
                                    ui.horizontal(|ui| {
                                        let mut on2 = on;
                                        if switch(ui, p, &mut on2).clicked() {
                                            if on2 {
                                                let init = if spec.takes_value {
                                                    spec.default.clone().unwrap_or_default()
                                                } else {
                                                    "1".into()
                                                };
                                                dlg.extra.insert(spec.key.clone(), init);
                                            } else {
                                                dlg.extra.remove(&spec.key);
                                            }
                                        }
                                        ui.label(
                                            RichText::new(&spec.flag)
                                                .size(12.0)
                                                .monospace()
                                                .color(if on { p.text } else { p.muted }),
                                        );
                                        ui.with_layout(
                                            Layout::right_to_left(Align::Center),
                                            |ui| {
                                                if spec.takes_value && on {
                                                    if !spec.choices.is_empty() {
                                                        // 枚举型：下拉框（LM Studio 风格值框里放 ComboBox）
                                                        let selected = if cur.is_empty() {
                                                            spec.default.clone().unwrap_or_else(|| "选择".into())
                                                        } else {
                                                            cur.clone()
                                                        };
                                                        let mut picked: Option<String> = None;
                                                        lm_value_box(ui, p, 120.0, |ui| {
                                                            egui::ComboBox::from_id_salt(
                                                                ui.id().with(("pv3", spec.key.as_str())),
                                                            )
                                                            .selected_text(
                                                                RichText::new(selected.clone()).size(12.0),
                                                            )
                                                            .width(92.0)
                                                            .show_ui(ui, |ui| {
                                                                for c in &spec.choices {
                                                                    if ui.selectable_label(cur == *c, c).clicked() {
                                                                        picked = Some(c.clone());
                                                                    }
                                                                }
                                                            });
                                                        });
                                                        if let Some(c) = picked {
                                                            dlg.extra.insert(spec.key.clone(), c);
                                                        }
                                                    } else {
                                                        // 文本/数值：灰色圆角框，内容右对齐
                                                        let mut v = cur.clone();
                                                        lm_value_box(ui, p, 120.0, |ui| {
                                                            let w = ui.available_width();
                                                            ui.add_sized(
                                                                [w, 20.0],
                                                                egui::TextEdit::singleline(&mut v)
                                                                    .frame(false)
                                                                    .horizontal_align(Align::RIGHT)
                                                                    .margin(Margin::ZERO)
                                                                    .hint_text(
                                                                        spec.default
                                                                            .as_deref()
                                                                            .unwrap_or("值"),
                                                                    ),
                                                            );
                                                        });
                                                        if v != cur {
                                                            // 空值也保留：允许清空后重新输入
                                                            dlg.extra.insert(spec.key.clone(), v);
                                                        }
                                                    }
                                                }
                                            },
                                        );
                                    });
                                    if spec.takes_value && on && cur.is_empty() {
                                        ui.label(
                                            RichText::new(format!(
                                                "需要填值{}",
                                                spec.default
                                                    .as_ref()
                                                    .map(|d| format!("（默认 {d}）"))
                                                    .unwrap_or_default()
                                            ))
                                            .size(10.0)
                                            .color(p.warning),
                                        );
                                    }
                                    if !spec.doc.is_empty() {
                                        ui.label(
                                            RichText::new(theme::truncate(&spec.doc, 64))
                                                .size(10.0)
                                                .color(p.dim),
                                        );
                                    }
                                }

                                ui.add_space(10.0);
                                let adv_active = advanced
                                    .iter()
                                    .filter(|s| dlg.extra.contains_key(&s.key))
                                    .count();
                                let label = if dlg.show_all || active_hidden {
                                    format!(
                                        "收起全部参数（{} 项{}）",
                                        advanced.len(),
                                        if adv_active > 0 {
                                            format!("，已启用 {adv_active}")
                                        } else {
                                            String::new()
                                        }
                                    )
                                } else {
                                    format!("展开全部参数（还有 {} 项）", advanced.len())
                                };
                                if pill_button(ui, p, &label).clicked() {
                                    dlg.show_all = !dlg.show_all;
                                }
                                if dlg.show_all || active_hidden {
                                    ui.add_space(6.0);
                                    hint(ui, p, "从当前线路 llama-server --help 自动解析。开关=启用，数值=传参；留空用后端默认。");
                                    let mut last_group = String::new();
                                    for spec in &advanced {
                                        if spec.group != last_group {
                                            last_group = spec.group.clone();
                                            ui.add_space(4.0);
                                            ui.label(
                                                RichText::new(&last_group)
                                                    .size(11.5)
                                                    .strong()
                                                    .color(p.muted),
                                            );
                                        }
                                        let cur =
                                            dlg.extra.get(&spec.key).cloned().unwrap_or_default();
                                        let on = dlg.extra.contains_key(&spec.key);
                                        ui.horizontal(|ui| {
                                            let mut on2 = on;
                                            if switch(ui, p, &mut on2).clicked() {
                                                if on2 {
                                                    let init = if spec.takes_value {
                                                        spec.default.clone().unwrap_or_default()
                                                    } else {
                                                        "1".into()
                                                    };
                                                    dlg.extra.insert(spec.key.clone(), init);
                                                } else {
                                                    dlg.extra.remove(&spec.key);
                                                }
                                            }
                                            ui.label(
                                                RichText::new(&spec.flag)
                                                    .size(12.0)
                                                    .monospace()
                                                    .color(if on { p.text } else { p.muted }),
                                            );
                                            ui.with_layout(
                                                Layout::right_to_left(Align::Center),
                                                |ui| {
                                                    if spec.takes_value && on {
                                                        if !spec.choices.is_empty() {
                                                            // 枚举型：下拉框（LM Studio 风格值框里放 ComboBox）
                                                            let selected = if cur.is_empty() {
                                                                spec.default.clone().unwrap_or_else(|| "选择".into())
                                                            } else {
                                                                cur.clone()
                                                            };
                                                            let mut picked: Option<String> = None;
                                                            lm_value_box(ui, p, 120.0, |ui| {
                                                                egui::ComboBox::from_id_salt(
                                                                    ui.id().with(("pv4", spec.key.as_str())),
                                                                )
                                                                .selected_text(
                                                                    RichText::new(selected.clone()).size(12.0),
                                                                )
                                                                .width(92.0)
                                                                .show_ui(ui, |ui| {
                                                                    for c in &spec.choices {
                                                                        if ui.selectable_label(cur == *c, c).clicked() {
                                                                            picked = Some(c.clone());
                                                                        }
                                                                    }
                                                                });
                                                            });
                                                            if let Some(c) = picked {
                                                                dlg.extra.insert(spec.key.clone(), c);
                                                            }
                                                        } else {
                                                            // 文本/数值：灰色圆角框，内容右对齐
                                                            let mut v = cur.clone();
                                                            lm_value_box(ui, p, 120.0, |ui| {
                                                                let w = ui.available_width();
                                                                ui.add_sized(
                                                                    [w, 20.0],
                                                                    egui::TextEdit::singleline(&mut v)
                                                                        .frame(false)
                                                                        .horizontal_align(Align::RIGHT)
                                                                        .margin(Margin::ZERO)
                                                                        .hint_text(
                                                                            spec.default
                                                                                .as_deref()
                                                                                .unwrap_or("值"),
                                                                        ),
                                                                );
                                                            });
                                                            if v != cur {
                                                                // 空值也保留：允许清空后重新输入
                                                                dlg.extra.insert(spec.key.clone(), v);
                                                            }
                                                        }
                                                    }
                                                },
                                            );
                                        });
                                        if spec.takes_value && on && cur.is_empty() {
                                            ui.label(
                                                RichText::new(format!(
                                                    "需要填值{}",
                                                    spec.default
                                                        .as_ref()
                                                        .map(|d| format!("（默认 {d}）"))
                                                        .unwrap_or_default()
                                                ))
                                                .size(10.0)
                                                .color(p.warning),
                                            );
                                        }
                                        if !spec.doc.is_empty() {
                                            ui.label(
                                                RichText::new(theme::truncate(&spec.doc, 64))
                                                    .size(10.0)
                                                    .color(p.dim),
                                            );
                                        }
                                    }
                                }
                                if let Some(k) = del {
                                    dlg.extra.remove(&k);
                                }
                            } else {
                                hint(
                                    ui,
                                    p,
                                    "该线路的参数表还没探测好（需要跑一次 --help）；已有的自定义参数会原样保留。",
                                );
                            }
                            ui.add_space(4.0);
                        });
                });

                let footer = Rect::from_min_max(
                    Pos2::new(rect.left() + 18.0, rect.bottom() - footer_h + 8.0),
                    Pos2::new(rect.right() - 18.0, rect.bottom() - 8.0),
                );
                ui.scope_builder(egui::UiBuilder::new().max_rect(footer), |ui| {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        // 主按钮「加载模型」（primary 样式）
                        let g = ui.painter().layout_no_wrap(
                            "加载模型".to_string(),
                            FontId::new(13.0, FontFamily::Proportional),
                            p.on_primary,
                        );
                        let wr = g.size().x + 28.0;
                        let (br, bresp) = ui.allocate_exact_size(Vec2::new(wr, 34.0), Sense::click());
                        let hov = ui.ctx().animate_bool_with_time(bresp.id, bresp.hovered(), 0.12);
                        ui.painter().rect_filled(
                            br,
                            CornerRadius::same(8),
                            theme::mix(p.primary, Color32::WHITE, hov * 0.08),
                        );
                        ui.painter().text(
                            br.center(),
                            Align2::CENTER_CENTER,
                            "加载模型",
                            FontId::new(13.0, FontFamily::Proportional),
                            p.on_primary,
                        );
                        if bresp.clicked() {
                            act = 1;
                        }
                        ui.add_space(8.0);
                        if pill_button(ui, p, "取消").clicked() {
                            act = 2;
                        }
                    });
                });

                if bg.clicked() {
                    if let Some(pos) = ctx.input(|i| i.pointer.interact_pos()) {
                        if !rect.contains(pos) {
                            close = true;
                        }
                    }
                }
            });
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            close = true;
        }
        if act == 1 {
            let id = self
                .models
                .get(dlg.model_idx)
                .map(|m| m.id.clone())
                .unwrap_or_default();
            if dlg.remember {
                let mut ov = crate::config::ModelOverride::default();
                ov.context = Some(dlg.context);
                ov.gpu_layers = Some(dlg.gpu_layers);
                ov.threads = if dlg.threads > 0 { Some(dlg.threads) } else { None };
                ov.kv_q8 = if dlg.kv_q8 { Some(true) } else { None };
                ov.mmap = if dlg.mmap_off { Some(false) } else { None };
                // 带上模型原有的其余启动参数，绝不能丢
                ov.extra = dlg.extra.clone();
                self.cfg.set_overrides(&id, ov);
            }
            // 线路绑定立即生效
            let key = id.to_lowercase();
            if dlg.line == self.cfg.default_line {
                self.cfg.bindings.remove(&key);
            } else {
                self.cfg.bindings.insert(key, dlg.line.clone());
            }
            let _ = self.cfg.save();
            self.load_model(dlg.model_idx, ctx);
        } else if act == 2 || close {
            self.load_dialog = None;
        } else {
            // 保持打开：把状态放回去
            self.load_dialog = Some(dlg);
        }
    }

    /// 错误详情面板：完整错误文本，可复制 / 打开日志与配置目录
    fn error_panel_ui(&mut self, ctx: &egui::Context, p: &Pal) {
        if !self.error_panel {
            return;
        }
        let Some(text) = self.error_log.clone() else { return };
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.error_panel = false;
            return;
        }
        let screen = ctx.screen_rect();
        let size = Vec2::new(
            (screen.width() - 80.0).min(760.0),
            (screen.height() - 120.0).min(560.0),
        );
        let card = Rect::from_center_size(screen.center(), size);
        // 「打开日志目录」优先用当前线路，未选模型时退回服务页选中的线路
        let mut line = self
            .current_model()
            .map(|m| self.cfg.line_for(&m.id))
            .unwrap_or_default();
        if line.is_empty() {
            line = self.server_log_line.clone();
        }
        let mut do_copy = false;
        let mut do_log = false;
        let mut do_cfg = false;
        let mut do_close = false;
        let mut outside = false;
        egui::Area::new(Id::new("errpanel"))
            .order(egui::Order::Foreground)
            .fixed_pos(screen.min)
            .show(ctx, |ui| {
                let bg = ui.allocate_rect(screen, Sense::click());
                ui.painter().rect_filled(screen, CornerRadius::ZERO, p.overlay);
                ui.scope_builder(egui::UiBuilder::new().max_rect(card), |ui| {
                    egui::Frame::new()
                        .fill(p.raised)
                        .stroke(Stroke::new(1.0_f32, p.edge))
                        .corner_radius(CornerRadius::same(12))
                        .inner_margin(Margin::same(16))
                        .show(ui, |ui| {
                            ui.set_min_size(size - Vec2::splat(32.0));
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new("最近一次错误")
                                        .font(theme::font_sb(14.0))
                                        .color(p.text),
                                );
                                ui.with_layout(
                                    Layout::right_to_left(Align::Center),
                                    |ui| {
                                        let (r, resp) = ui
                                            .allocate_exact_size(Vec2::splat(28.0), Sense::click());
                                        if resp.hovered() {
                                            ui.painter().rect_filled(
                                                r,
                                                CornerRadius::same(7),
                                                p.hover,
                                            );
                                        }
                                        theme::icon(
                                            ui.painter(),
                                            r.shrink(7.0),
                                            Icon::Close,
                                            p.muted,
                                        );
                                        if resp.clicked() {
                                            do_close = true;
                                        }
                                    },
                                );
                            });
                            ui.add_space(8.0);
                            let body_h = (ui.available_height() - 48.0).max(80.0);
                            egui::ScrollArea::vertical()
                                .id_salt("errlog")
                                .max_height(body_h)
                                .show(ui, |ui| {
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(text.clone())
                                                .size(12.0)
                                                .family(FontFamily::Monospace)
                                                .color(p.soft),
                                        )
                                        .wrap(),
                                    );
                                });
                            ui.add_space(8.0);
                            ui.horizontal(|ui| {
                                if pill_button(ui, p, "复制全文").clicked() {
                                    do_copy = true;
                                }
                                if pill_button(ui, p, "打开日志目录").clicked() {
                                    do_log = true;
                                }
                                if pill_button(ui, p, "打开配置目录").clicked() {
                                    do_cfg = true;
                                }
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if pill_button(ui, p, "关闭").clicked() {
                                        do_close = true;
                                    }
                                });
                            });
                        });
                });
                // 点卡片外区域关闭
                if bg.clicked() {
                    if let Some(pos) = ctx.input(|i| i.pointer.interact_pos()) {
                        if !card.contains(pos) {
                            outside = true;
                        }
                    }
                }
            });
        if do_copy {
            ctx.copy_text(text.clone());
            self.set_toast(ctx, "已复制");
        }
        if do_log {
            if let Some(dir) = runner::log_file(&line).parent() {
                let _ = std::process::Command::new("explorer.exe").arg(dir).spawn();
            }
        }
        if do_cfg {
            reveal(&crate::config::config_path().to_string_lossy());
        }
        if do_close || outside {
            self.error_panel = false;
        }
    }

    fn toast_ui(&mut self, ctx: &egui::Context, p: &Pal) {
        let Some((text, until)) = self.toast.clone() else { return };
        let now = ctx.input(|i| i.time);
        if now >= until {
            self.toast = None;
            return;
        }
        let fade = ((until - now) / 0.35).clamp(0.0, 1.0) as f32;
        // 聊天页的输入框浮在底部，toast 要抬到输入框上方，别压住它
        let lift = if self.page == Page::Chat && !self.cur().msgs.is_empty() {
            self.composer_height() + 42.0
        } else {
            24.0
        };
        // 有完整错误记录时，toast 可点击打开详情面板
        let has_log = self.error_log.is_some();
        let shown = if has_log {
            format!("{text}（点击查看）")
        } else {
            text
        };
        let mut open_log = false;
        egui::Area::new(Id::new("toast"))
            .order(egui::Order::Foreground)
            .anchor(Align2::CENTER_BOTTOM, Vec2::new(0.0, -lift))
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(theme::alpha(p.text, 0.96 * fade))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::symmetric(12, 6))
                    .show(ui, |ui| {
                        let resp = ui.add(
                            egui::Label::new(
                                RichText::new(shown.clone())
                                    .size(12.0)
                                    .color(theme::alpha(p.page, fade)),
                            )
                            .sense(Sense::click()),
                        );
                        if resp.clicked() {
                            open_log = true;
                        }
                    });
            });
        if open_log && has_log {
            self.error_panel = true;
        }
        ctx.request_repaint_after(Duration::from_millis(60));
    }

    fn preview_ui(&mut self, ctx: &egui::Context, p: &Pal) {
        let Some(path) = self.preview.clone() else { return };
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.preview = None;
            return;
        }
        let Some(tex) = self.preview_texture(ctx, &path) else {
            self.preview = None;
            return;
        };
        let screen = ctx.screen_rect();
        let size = fit(tex.size_vec2(), screen.size() * 0.86);
        let close = Arc::new(AtomicBool::new(false));
        let c2 = close.clone();
        egui::Area::new(Id::new("preview"))
            .order(egui::Order::Foreground)
            .fixed_pos(screen.min)
            .show(ctx, |ui| {
                let resp = ui.allocate_rect(screen, Sense::click());
                let painter = ui.painter().clone();
                painter.rect_filled(screen, CornerRadius::ZERO, p.overlay);
                let img = Rect::from_center_size(screen.center(), size);
                painter.rect_filled(img.expand(6.0), CornerRadius::same(10), p.raised);
                ui.put(
                    img,
                    egui::Image::new((tex.id(), size))
                        .fit_to_exact_size(size)
                        .corner_radius(CornerRadius::same(8)),
                );
                let x = Rect::from_center_size(Pos2::new(img.right() + 2.0, img.top() - 18.0), Vec2::splat(28.0));
                painter.circle_filled(x.center(), 14.0, p.raised);
                theme::icon(&painter, x.shrink(8.0), Icon::Close, p.muted);
                let xr = ui.interact(x, ui.id().with("pclose"), Sense::click());
                if xr.clicked() {
                    c2.store(true, Ordering::Relaxed);
                } else if resp.clicked() {
                    if let Some(pos) = ctx.input(|i| i.pointer.interact_pos()) {
                        if !img.contains(pos) {
                            c2.store(true, Ordering::Relaxed);
                        }
                    }
                }
                let name = std::path::Path::new(&path)
                    .file_name()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_default();
                painter.text(
                    Pos2::new(img.left(), img.bottom() + 12.0),
                    Align2::LEFT_TOP,
                    name,
                    FontId::proportional(12.0),
                    p.muted,
                );
            });
        if close.load(Ordering::Relaxed) {
            self.preview = None;
        }
    }

    fn drop_overlay(&self, ctx: &egui::Context, p: &Pal) {
        if ctx.input(|i| i.raw.hovered_files.is_empty()) {
            return;
        }
        let screen = ctx.screen_rect();
        egui::Area::new(Id::new("drop"))
            .order(egui::Order::Foreground)
            .fixed_pos(screen.min)
            .show(ctx, |ui| {
                ui.painter().rect_filled(screen, CornerRadius::ZERO, p.overlay);
                let r = screen.shrink(18.0);
                ui.painter().rect_filled(r, CornerRadius::same(14), p.sidebar);
                ui.painter().rect_stroke(r, CornerRadius::same(14), Stroke::new(1.0_f32, p.line), StrokeKind::Inside);
                ui.painter().text(
                    r.center(),
                    Align2::CENTER_CENTER,
                    "松开以添加图片",
                    FontId::new(16.0, FontFamily::Proportional),
                    p.text,
                );
            });
    }
}

fn pill_toggle(ui: &mut egui::Ui, p: &Pal, label: &str, selected: bool) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(78.0, 34.0), Sense::click());
    let h = ui.ctx().animate_bool_with_time(resp.id, resp.hovered(), 0.12);
    ui.painter().rect_filled(
        rect,
        CornerRadius::same(8),
        if selected {
            theme::row_fill(p)
        } else {
            theme::hover_fill(p.page, p, h)
        },
    );
    if selected {
        ui.painter().rect_stroke(rect, CornerRadius::same(8), Stroke::new(1.0_f32, p.line), StrokeKind::Inside);
    }
    ui.painter().text(
        rect.center(),
        Align2::CENTER_CENTER,
        label,
        FontId::new(13.0, FontFamily::Proportional),
        if selected { p.text } else { p.muted },
    );
    resp
}

/// 宽度随文字变化的单选胶囊（线路名可能比固定 78px 长）。
fn pill_choice(ui: &mut egui::Ui, p: &Pal, label: &str, selected: bool) -> egui::Response {
    let galley = ui.painter().layout_no_wrap(
        label.to_string(),
        FontId::new(12.5, FontFamily::Proportional),
        p.text,
    );
    let (rect, resp) = ui.allocate_exact_size(
        Vec2::new(galley.size().x + 22.0, 30.0),
        Sense::click(),
    );
    let h = ui.ctx().animate_bool_with_time(resp.id, resp.hovered(), 0.12);
    ui.painter().rect_filled(
        rect,
        CornerRadius::same(8),
        if selected {
            theme::row_fill(p)
        } else {
            theme::hover_fill(p.field, p, h)
        },
    );
    ui.painter().rect_stroke(
        rect,
        CornerRadius::same(8),
        Stroke::new(1.0_f32, if selected { p.line } else { p.edge }),
        StrokeKind::Inside,
    );
    ui.painter().text(
        rect.center(),
        Align2::CENTER_CENTER,
        label,
        FontId::new(12.5, FontFamily::Proportional),
        if selected { p.text } else { p.muted },
    );
    resp
}

fn pill_button(ui: &mut egui::Ui, p: &Pal, label: &str) -> egui::Response {
    let galley = ui.painter().layout_no_wrap(label.to_string(), FontId::new(13.0, FontFamily::Proportional), p.text);
    let w = galley.size().x + 24.0;
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 34.0), Sense::click());
    let h = ui.ctx().animate_bool_with_time(resp.id, resp.hovered(), 0.12);
    ui.painter().rect_filled(rect, CornerRadius::same(8), theme::hover_fill(p.field, p, h));
    ui.painter().rect_stroke(rect, CornerRadius::same(8), Stroke::new(1.0_f32, p.edge), StrokeKind::Inside);
    ui.painter().text(rect.center(), Align2::CENTER_CENTER, label, FontId::new(13.0, FontFamily::Proportional), p.text);
    resp
}

/// LM Studio 风格的值框：灰色圆角底、右对齐内容。
/// 传入宽度（含内边距），闭包里放 TextEdit / DragValue / ComboBox。
fn lm_value_box<R>(
    ui: &mut egui::Ui,
    p: &Pal,
    width: f32,
    add: impl FnOnce(&mut egui::Ui) -> R,
) -> R {
    egui::Frame::new()
        .fill(p.field)
        .stroke(Stroke::new(1.0_f32, theme::alpha(p.edge, 0.85)))
        .corner_radius(CornerRadius::same(7))
        .inner_margin(Margin::symmetric(9, 5))
        .show(ui, |ui| {
            ui.set_width((width - 18.0).max(40.0));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| add(ui))
                .inner
        })
        .inner
}

fn danger_button(ui: &mut egui::Ui, p: &Pal, label: &str) -> egui::Response {
    let galley = ui.painter().layout_no_wrap(label.to_string(), FontId::new(13.0, FontFamily::Proportional), p.on_primary);
    let w = galley.size().x + 24.0;
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 34.0), Sense::click());
    let h = ui.ctx().animate_bool_with_time(resp.id, resp.hovered(), 0.12);
    ui.painter().rect_filled(rect, CornerRadius::same(8), theme::mix(p.danger, Color32::WHITE, h * 0.1));
    ui.painter().text(rect.center(), Align2::CENTER_CENTER, label, FontId::new(13.0, FontFamily::Proportional), p.on_primary);
    resp
}

// ---------------------------------------------------------------------------
// eframe
// ---------------------------------------------------------------------------

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let p = theme::palette(self.dark);
        if !self.caption_ok {
            self.caption_ok = theme::native_caption(self.dark, &p);
        }
        self.poll(ctx);
        self.poll_versions();
        self.sync_backends();
        self.poll_load(ctx);
        self.poll_specs();
        self.poll_scan();
        self.poll_plugins();
        self.poll_tools();
        self.poll_tool_run(ctx);
        self.poll_model_download();
        self.poll_update();
        self.tick_schedules(ctx.input(|i| i.time));

        // 截图模式：给验证脚本用。等界面画稳后抓一帧，然后自己退出。
        if let Some(path) = self.shot_path.clone() {
            self.shot_frames += 1;
            if !self.shot_taken {
                if self.shot_frames == 30 {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(
                        egui::UserData::default(),
                    ));
                }
                let img = ctx.input(|i| {
                    i.events.iter().find_map(|e| match e {
                        egui::Event::Screenshot { image, .. } => Some(image.clone()),
                        _ => None,
                    })
                });
                if let Some(img) = img {
                    let w = img.width() as u32;
                    let h = img.height() as u32;
                    let mut buf = Vec::with_capacity((w * h * 4) as usize);
                    for px in img.pixels.iter() {
                        buf.extend_from_slice(&[px.r(), px.g(), px.b(), px.a()]);
                    }
                    if let Some(im) = image::RgbaImage::from_raw(w, h, buf) {
                        if let Some(d) = std::path::Path::new(&path).parent() {
                            let _ = std::fs::create_dir_all(d);
                        }
                        let _ = im.save(&path);
                    }
                    self.shot_taken = true;
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
                if self.shot_frames > 900 {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
                ctx.request_repaint();
            }
        }

        // 极窄/极高缩放的显示器上把 UI 整体缩小一次，避免内容被裁掉。
        if !self.fit_zoom_done {
            let w = ctx.screen_rect().width();
            if w > 1.0 {
                if w < 900.0 {
                    let z = ctx.zoom_factor() * (w / 900.0).clamp(0.35, 1.0);
                    ctx.set_zoom_factor(z);
                }
                self.fit_zoom_done = true;
            }
        }

        // 首次渲染时按显示器尺寸收一下窗口，避免高 DPI 下窗口超出屏幕。
        if !self.window_clamped {
            if let Some(mon) = ctx.input(|i| i.viewport().monitor_size) {
                let ppp = ctx.pixels_per_point().max(1.0);
                let logical = mon / ppp;
                let w = 1000.0_f32.min(logical.x - 48.0).max(600.0);
                let h = 680.0_f32.min(logical.y - 80.0).max(400.0);
                if w < 1000.0 || h < 680.0 {
                    ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(egui::vec2(w, h)));
                }
                self.window_clamped = true;
            }
        }

        if self.settings_open {
            self.settings_page(ctx, &p);
            // 设置页是 Foreground 层，线路编辑器/删除确认要后画且同层，才能盖在它上面
            self.line_editor_ui(ctx, &p);
            self.line_delete_ui(ctx, &p);
            self.error_panel_ui(ctx, &p);
            self.tool_approval_ui(ctx, &p);
            self.toast_ui(ctx, &p);
            return;
        }

        if ctx.input(|i| i.modifiers.command && i.key_pressed(egui::Key::T)) {
            self.topmost = !self.topmost;
            ctx.send_viewport_cmd(egui::ViewportCommand::WindowLevel(if self.topmost {
                egui::WindowLevel::AlwaysOnTop
            } else {
                egui::WindowLevel::Normal
            }));
        }
        if ctx.input(|i| i.modifiers.command && i.key_pressed(egui::Key::N)) {
            self.new_conv();
        }
        if ctx.input(|i| i.modifiers.command && i.key_pressed(egui::Key::K)) {
            self.search_open = true;
            self.focus_search = true;
        }
        if ctx.input(|i| i.modifiers.command && i.key_pressed(egui::Key::Comma)) {
            self.settings_open = !self.settings_open;
            self.settings_tab = SettingsTab::General;
        }
        if ctx.input(|i| i.key_pressed(egui::Key::Escape))
            && !self.settings_open
            && self.params_editor.is_none()
            && self.load_dialog.is_none()
            && self.line_editor.is_none()
            && self.line_delete.is_none()
        {
            if let Some(pd) = &self.pending {
                pd.cancel.store(true, Ordering::Relaxed);
            }
        }

        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        for f in dropped {
            if let Some(path) = f.path {
                let s = path.to_string_lossy().to_string();
                if is_image(&s) && !self.attached.contains(&s) {
                    self.attached.push(s);
                }
            }
        }

        let screen = ctx.screen_rect();
        // screen_rect 已经是逻辑点，不能再除 pixels_per_point（高 DPI 会误判成窄屏）。
        // 阈值放到 760：正常窗口侧栏参与布局、把主区往右推，底部输入框不会被盖住；
        // 只有真正窄的窗口才用覆盖式侧栏。
        let narrow = screen.width() < 760.0;
        if narrow != self.narrow_mode {
            self.narrow_mode = narrow;
            self.sidebar_open = !narrow;
        }

        egui::TopBottomPanel::top("topbar")
            .exact_height(56.0)
            .frame(egui::Frame::new().fill(p.page).inner_margin(Margin::symmetric(16, 0)))
            .show(ctx, |ui| self.top_bar(ui, &p));

        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(p.page).inner_margin(Margin::same(0)))
            .show(ctx, |ui| {
                let rect = ui.max_rect();
                let mut left = 16.0;
                if !narrow && self.sidebar_open {
                    let srect = Rect::from_min_size(
                        Pos2::new(rect.left() + 8.0, rect.top() + 8.0),
                        Vec2::new(SIDEBAR_W, rect.height() - 16.0),
                    );
                    let painter = ui.painter().clone();
                    painter.rect_filled(srect, CornerRadius::same(16), p.sidebar);
                    painter.rect_stroke(
                        srect,
                        CornerRadius::same(16),
                        Stroke::new(1.0_f32, p.edge),
                        StrokeKind::Inside,
                    );
                    ui.scope_builder(egui::UiBuilder::new().max_rect(srect.shrink(8.0)), |ui| {
                        self.sidebar(ui, &p);
                    });
                    left = 8.0 + SIDEBAR_W + 16.0;
                }
                let main = Rect::from_min_max(
                    Pos2::new(rect.left() + left, rect.top()),
                    Pos2::new(rect.right() - 16.0, rect.bottom()),
                );
                ui.scope_builder(egui::UiBuilder::new().max_rect(main), |ui| {
                    self.main_ui(ui, &p);
                });
            });

        self.dialogs(ctx, &p);
        self.model_menu_ui(ctx, &p);
        self.think_menu_ui(ctx, &p);
        self.load_dialog_ui(ctx, &p);
        if narrow && self.sidebar_open {
            self.sidebar_overlay(ctx, &p);
        }
        self.settings_page(ctx, &p);
        self.error_panel_ui(ctx, &p);
        self.tool_approval_ui(ctx, &p);
        self.sched_editor_ui(ctx, &p);
        self.model_download_ui(ctx, &p);
        self.toast_ui(ctx, &p);
        self.preview_ui(ctx, &p);
        self.drop_overlay(ctx, &p);

        if self.pending.is_some() || self.tool_run_rx.is_some() || self.tool_approval.is_some() {
            ctx.request_repaint_after(Duration::from_millis(60));
        }
        if self.schedules.iter().any(|s| s.enabled) {
            ctx.request_repaint_after(Duration::from_secs(20));
        }
        if self
            .model_dl
            .as_ref()
            .map(|d| d.dl.is_some() || d.search_rx.is_some() || d.files_rx.is_some())
            .unwrap_or(false)
        {
            ctx.request_repaint_after(Duration::from_millis(250));
        }
        if self.update_rx.is_some() || self.update_dl.is_some() {
            ctx.request_repaint_after(Duration::from_millis(250));
        }
    }
}

pub fn run(port: u16, launcher: Arc<Mutex<Launcher>>) -> Result<(), String> {
    let demo = std::env::var("LLAMALINE_DEMO").is_ok();
    let shot = std::env::var("LLAMALINE_SHOT").is_ok();
    let topmost = demo || std::env::var("LLAMALINE_TOPMOST").is_ok();
    let size = if shot {
        [1180.0, 780.0]
    } else {
        [1000.0, 680.0]
    };
    let mut vb = egui::ViewportBuilder::default()
        .with_inner_size(size)
        .with_min_inner_size([600.0, 400.0])
        .with_title("llmS")
        .with_icon(theme::app_icon());
    if topmost {
        vb = vb.with_always_on_top();
    }
    let opts = eframe::NativeOptions {
        viewport: vb,
        ..Default::default()
    };
    eframe::run_native(
        "llmS",
        opts,
        Box::new(move |cc| Ok(Box::new(App::new(cc, port, launcher)))),
    )
    .map_err(|e| e.to_string())
}

#[cfg(test)]
mod sampling_tests {
    use super::*;

    #[test]
    fn sampling_defaults_match_llamacpp() {
        let j = sampling_json(&Params::default());
        assert_eq!(j["temperature"], serde_json::json!(0.8));
        assert_eq!(j["top_k"], serde_json::json!(40));
        assert_eq!(j["min_p"], serde_json::json!(0.05));
        assert_eq!(j["repeat_penalty"], serde_json::json!(1.0));
        assert_eq!(j["dry_multiplier"], serde_json::json!(0.0));
        assert_eq!(j["mirostat"], serde_json::json!(0));
        assert_eq!(j["seed"], serde_json::json!(-1));
        assert_eq!(
            j["samplers"],
            serde_json::json!([
                "penalties",
                "dry",
                "top_n_sigma",
                "top_k",
                "typ_p",
                "top_p",
                "min_p",
                "xtc",
                "temperature"
            ])
        );
    }

    #[test]
    fn custom_json_override_merges() {
        let mut body = serde_json::json!({"temperature": 0.5});
        merge_custom_json(&mut body, "{\"temperature\": 0.1, \"grammar\": \"root ::= x\"}");
        assert_eq!(body["temperature"], serde_json::json!(0.1));
        assert_eq!(body["grammar"], serde_json::json!("root ::= x"));
    }
}
