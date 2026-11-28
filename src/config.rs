use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;

/// 一条"线路"：一份独立的 llama.cpp 构建。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Line {
    pub name: String,
    /// 可执行文件绝对路径。
    pub exe: String,
    /// 子命令。官方 llama.exe 用 "serve"；fork 的 llama-server.exe 留空。
    #[serde(default = "default_subcommand")]
    pub subcommand: String,
    /// 额外启动参数，原样追加。
    #[serde(default)]
    pub args: Vec<String>,
    /// 备注：版本、来源、用途。
    #[serde(default)]
    pub note: String,
}

fn default_subcommand() -> String {
    String::new()
}

/// 单个模型的加载参数覆盖。None 表示用全局/后端默认值。
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelOverride {
    /// -c，0 或 None 表示不传
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<u32>,
    /// -ngl：卸载到 GPU 的层数，0 = 纯 CPU
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_layers: Option<i32>,
    /// -t：CPU 线程数
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threads: Option<u32>,
    /// -b：prompt batch
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch: Option<u32>,
    /// -ub：micro batch
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ubatch: Option<u32>,
    /// Some(false) -> 禁用 mmap；None 用默认（开启）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mmap: Option<bool>,
    /// Some(true) -> KV cache 量化为 q8_0（-ctk/-ctv）；显存紧张时速度可提升数倍
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_q8: Option<bool>,
    /// 任意 llama.cpp 启动参数：key = 长选项名（无 -- 前缀），value = "1" 表示布尔开关开，其余为参数值。
    /// 内容由 --help 探测结果驱动，不硬编码字段。
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra: std::collections::BTreeMap<String, String>,
}

impl ModelOverride {
    pub fn is_empty(&self) -> bool {
        self.context.is_none()
            && self.gpu_layers.is_none()
            && self.threads.is_none()
            && self.batch.is_none()
            && self.ubatch.is_none()
            && self.mmap.is_none()
            && self.kv_q8.is_none()
            && self.extra.is_empty()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    pub lines: Vec<Line>,
    pub default_line: String,
    /// 模型 id（小写 stem） -> 线路名
    #[serde(default)]
    pub bindings: BTreeMap<String, String>,
    /// 模型 id（小写 stem） -> 加载参数
    #[serde(default)]
    pub model_overrides: BTreeMap<String, ModelOverride>,
    /// 扫描 gguf 的目录
    #[serde(default)]
    pub model_dirs: Vec<String>,
    #[serde(default = "default_port")]
    pub port: u16,
    /// 上下文长度，传给后端 -c
    #[serde(default = "default_ctx")]
    pub context: u32,
}

fn default_port() -> u16 {
    11434
}
fn default_ctx() -> u32 {
    8192
}

pub fn home() -> PathBuf {
    let p = std::env::var("USERPROFILE").unwrap_or_else(|_| ".".into());
    PathBuf::from(p).join(".llama")
}

pub fn config_path() -> PathBuf {
    home().join("lines.json")
}

impl Default for Config {
    fn default() -> Self {
        let mut model_dirs = Vec::new();
        let h = std::env::var("USERPROFILE").unwrap_or_default();
        if !h.is_empty() {
            model_dirs.push(format!("{h}\\.llama\\models"));
        }
        Config {
            lines: Vec::new(),
            default_line: "main".into(),
            bindings: BTreeMap::new(),
            model_overrides: BTreeMap::new(),
            model_dirs,
            port: default_port(),
            context: default_ctx(),
        }
    }
}

impl Config {
    pub fn load() -> Config {
        let p = config_path();
        match std::fs::read_to_string(&p) {
            Ok(s) => serde_json::from_str(&s).unwrap_or_else(|e| {
                let msg = format!(
                    "配置解析失败（{}）：{}。已按默认配置启动，请检查 JSON 语法。",
                    p.display(),
                    e
                );
                eprintln!("{msg}");
                let _ = std::fs::write(home().join("last-error.txt"), &msg);
                Config::default()
            }),
            Err(_) => Config::default(),
        }
    }

    pub fn save(&self) -> Result<(), String> {
        let p = config_path();
        if let Some(dir) = p.parent() {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        let s = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        std::fs::write(&p, s).map_err(|e| e.to_string())
    }

    pub fn line(&self, name: &str) -> Option<&Line> {
        self.lines.iter().find(|l| l.name == name)
    }

    /// 取某个模型的加载参数覆盖（键不区分大小写）。
    pub fn overrides_for(&self, model: &str) -> Option<&ModelOverride> {
        let key = model.to_lowercase();
        if let Some(o) = self.model_overrides.get(&key) {
            return Some(o);
        }
        self.model_overrides
            .iter()
            .find(|(k, _)| key.ends_with(k.as_str()) || k.ends_with(key.as_str()))
            .map(|(_, v)| v)
    }

    /// 写入（或清除）某个模型的加载参数。
    pub fn set_overrides(&mut self, model: &str, ov: ModelOverride) {
        let key = model.to_lowercase();
        if ov.is_empty() {
            self.model_overrides.remove(&key);
        } else {
            self.model_overrides.insert(key, ov);
        }
    }

    /// 某模型应当走哪条线：先查绑定，再落默认线。
    pub fn line_for(&self, model: &str) -> String {
        let key = model.to_lowercase();
        if let Some(l) = self.bindings.get(&key) {
            return l.clone();
        }
        // 允许绑定里写完整 id 或 stem，做一次后缀匹配兜底
        for (k, v) in &self.bindings {
            if key.ends_with(k.as_str()) || k.ends_with(key.as_str()) {
                return v.clone();
            }
        }
        self.default_line.clone()
    }
}
