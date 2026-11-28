use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// 模型对思考控制的支持方式（从 GGUF 内嵌 chat_template 探测）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ThinkKind {
    /// 模板里有顶层 reasoning_effort（Inkling 2 Mini、Qwen3.8 等）
    Effort,
    /// 模板里有 enable_thinking 开关（LFM3 等）
    Toggle,
    /// 模板里没有思考开关；发送这些参数无效甚至报错
    #[default]
    None,
}

/// GGUF 元数据（显存估算用）。字段缺失时为 0。
#[derive(Debug, Clone, Default)]
pub struct GgufMeta {
    pub think: ThinkKind,
    pub layers: u32,
    pub n_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub hidden: u32,
    pub ctx_train: u32,
}

#[derive(Debug, Clone)]
pub struct Model {
    pub id: String,
    pub path: String,
    pub size: u64,
    pub think: ThinkKind,
    pub layers: u32,
    pub n_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub hidden: u32,
    pub ctx_train: u32,
    /// 目录里能找到 mmproj 视觉投影
    pub vision: bool,
}

// ------------------------------------------------------------------
// 轻量 GGUF 元数据读取：一次遍历 KV 区，取 chat_template 思考开关
// 与显存估算所需的结构参数；数组/长字符串用 seek 跳过，不读内容。
// ------------------------------------------------------------------

fn read_u32(f: &mut std::fs::File) -> Option<u32> {
    let mut b = [0u8; 4];
    f.read_exact(&mut b).ok()?;
    Some(u32::from_le_bytes(b))
}

fn read_u64(f: &mut std::fs::File) -> Option<u64> {
    let mut b = [0u8; 8];
    f.read_exact(&mut b).ok()?;
    Some(u64::from_le_bytes(b))
}

fn skip_bytes(f: &mut std::fs::File, n: u64) -> Option<()> {
    let pos = f.stream_position().ok()?;
    f.seek(SeekFrom::Start(pos.saturating_add(n))).ok()?;
    Some(())
}

fn read_str(f: &mut std::fs::File) -> Option<String> {
    let len = read_u64(f)?;
    if len == 0 || len > 64 * 1024 * 1024 {
        skip_bytes(f, len)?;
        return Some(String::new());
    }
    let mut b = vec![0u8; len as usize];
    f.read_exact(&mut b).ok()?;
    Some(String::from_utf8_lossy(&b).to_string())
}

fn skip_str(f: &mut std::fs::File) -> Option<()> {
    let len = read_u64(f)?;
    if len > 256 * 1024 * 1024 {
        return None;
    }
    skip_bytes(f, len)
}

fn skip_value(f: &mut std::fs::File, vt: u32) -> Option<()> {
    match vt {
        0 | 1 | 7 => skip_bytes(f, 1)?,
        2 | 3 => skip_bytes(f, 2)?,
        4 | 5 | 6 => skip_bytes(f, 4)?,
        10 | 11 | 12 => skip_bytes(f, 8)?,
        8 => skip_str(f)?,
        9 => {
            let et = read_u32(f)?;
            let count = read_u64(f)?;
            if count > 100_000_000 {
                return None;
            }
            for _ in 0..count {
                skip_value(f, et)?;
            }
        }
        _ => return None,
    }
    Some(())
}

/// 读取 GGUF 元数据：同一次 KV 遍历里同时取 tokenizer.chat_template
/// （判定 ThinkKind）与显存估算用的结构参数。文件损坏时返回能拿到的部分。
///
/// GGUF 的 key 前缀是架构名（如 `llama.block_count`、
/// `qwen2.attention.head_count_kv`），所以只做后缀匹配。
/// `.attention.head_count_kv` 必须先于 `.attention.head_count` 判断，
/// 否则会被后者吞掉；`.context_length_train` 同理先于 `.context_length`。
pub fn probe_meta(path: &Path) -> GgufMeta {
    let mut meta = GgufMeta::default();
    let Ok(mut f) = std::fs::File::open(path) else {
        return meta;
    };
    let mut magic = [0u8; 4];
    if f.read_exact(&mut magic).is_err() || &magic != b"GGUF" {
        return meta;
    }
    if read_u32(&mut f).is_none() {
        return meta;
    }
    if read_u64(&mut f).is_none() {
        return meta;
    }
    let kvs = match read_u64(&mut f) {
        Some(v) if v < 4096 => v,
        _ => return meta,
    };
    for _ in 0..kvs {
        let key = match read_str(&mut f) {
            Some(k) => k,
            None => return meta,
        };
        let vt = match read_u32(&mut f) {
            Some(v) => v,
            None => return meta,
        };
        if key == "tokenizer.chat_template" {
            let t = match vt {
                8 => read_str(&mut f).unwrap_or_default(),
                9 => {
                    // 多模板数组：把字符串元素拼在一起
                    let et = read_u32(&mut f).unwrap_or(8);
                    let count = read_u64(&mut f).unwrap_or(0);
                    let mut all = String::new();
                    if et == 8 {
                        for _ in 0..count.min(32) {
                            if let Some(s) = read_str(&mut f) {
                                all.push_str(&s);
                            }
                        }
                    }
                    all
                }
                _ => String::new(),
            };
            meta.think = if t.contains("reasoning_effort") {
                ThinkKind::Effort
            } else if t.contains("enable_thinking") {
                ThinkKind::Toggle
            } else {
                ThinkKind::None
            };
            continue;
        }
        // 结构参数绝大多数是 vt=4 (u32)，兼容 vt=10 (u64)，其余跳过。
        let num = |f: &mut std::fs::File, vt: u32| -> Option<u32> {
            match vt {
                4 => read_u32(f),
                10 => read_u64(f).map(|v| v as u32),
                _ => None,
            }
        };
        let mut matched = true;
        if key.ends_with(".attention.head_count_kv") {
            if let Some(v) = num(&mut f, vt) {
                meta.kv_heads = v;
            } else {
                matched = false;
            }
        } else if key.ends_with(".context_length_train") {
            if let Some(v) = num(&mut f, vt) {
                meta.ctx_train = v;
            } else {
                matched = false;
            }
        } else if key.ends_with(".block_count") {
            if let Some(v) = num(&mut f, vt) {
                meta.layers = v;
            } else {
                matched = false;
            }
        } else if key.ends_with(".attention.head_count") {
            if let Some(v) = num(&mut f, vt) {
                meta.n_heads = v;
            } else {
                matched = false;
            }
        } else if key.ends_with(".attention.key_length") {
            if let Some(v) = num(&mut f, vt) {
                meta.head_dim = v;
            } else {
                matched = false;
            }
        } else if key.ends_with(".embedding_length") {
            if let Some(v) = num(&mut f, vt) {
                meta.hidden = v;
            } else {
                matched = false;
            }
        } else if key.ends_with(".context_length") {
            if let Some(v) = num(&mut f, vt) {
                meta.ctx_train = v;
            } else {
                matched = false;
            }
        } else {
            matched = false;
        }
        if !matched && skip_value(&mut f, vt).is_none() {
            return meta;
        }
    }
    meta
}

/// 从 chat_template 判断该模型用哪种思考控制参数。
pub fn probe_think(path: &Path) -> ThinkKind {
    probe_meta(path).think
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            walk(&p, out);
        } else if let Some(ext) = p.extension() {
            if ext.eq_ignore_ascii_case("gguf") {
                out.push(p);
            }
        }
    }
}

/// 扫描配置目录下的所有 gguf，按文件名 stem 作为模型 id。
pub fn scan(dirs: &[String]) -> Vec<Model> {
    let mut files = Vec::new();
    for d in dirs {
        let p = PathBuf::from(d);
        if p.is_dir() {
            walk(&p, &mut files);
        }
    }

    let mut out: Vec<Model> = Vec::new();
    for f in files {
        let name = f
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        let lower = name.to_lowercase();
        // 跳过视觉投影与非完整下载
        if lower.contains("mmproj") || lower.ends_with(".part") {
            continue;
        }
        let stem = f
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        if stem.is_empty() {
            continue;
        }
        if out.iter().any(|m| m.id.eq_ignore_ascii_case(&stem)) {
            continue;
        }
        let size = std::fs::metadata(&f).map(|m| m.len()).unwrap_or(0);
        let meta = probe_meta(&f);
        out.push(Model {
            id: stem,
            path: f.to_string_lossy().to_string(),
            size,
            think: meta.think,
            layers: meta.layers,
            n_heads: meta.n_heads,
            kv_heads: meta.kv_heads,
            head_dim: meta.head_dim,
            hidden: meta.hidden,
            ctx_train: meta.ctx_train,
            vision: crate::runner::find_mmproj(&f.to_string_lossy()).is_some(),
        });
    }
    out.sort_by(|a, b| a.id.to_lowercase().cmp(&b.id.to_lowercase()));
    out
}

/// 把请求里的 model 字段解析成磁盘上的 gguf 路径。
pub fn resolve_path(model_field: &str, models: &[Model]) -> Option<PathBuf> {
    // 直接给了绝对路径
    let p = PathBuf::from(model_field);
    if p.is_file() {
        return Some(p);
    }

    // 注意：模型 id 自己可能含小数点（如 LFM3-1.7B-Q8_0），
    // 绝不能用 file_stem()——它会在最后一个点处截断。
    // 只做两件事：去掉目录部分、去掉结尾的 .gguf。
    let base = model_field
        .rsplit(['\\', '/'])
        .next()
        .unwrap_or(model_field);
    let mut key = base.to_string();
    if key.to_lowercase().ends_with(".gguf") {
        key.truncate(key.len() - 5);
    }
    let key = key.to_lowercase();

    models
        .iter()
        .find(|m| m.id.to_lowercase() == key)
        .map(|m| PathBuf::from(&m.path))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn w_u32(buf: &mut Vec<u8>, v: u32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn w_u64(buf: &mut Vec<u8>, v: u64) {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    /// GGUF 字符串编码：u64 长度 + 字节
    fn w_str(buf: &mut Vec<u8>, s: &str) {
        w_u64(buf, s.len() as u64);
        buf.extend_from_slice(s.as_bytes());
    }

    /// 一个数值 KV：key 字符串 + vt u32 + u32 值
    fn w_kv_u32(buf: &mut Vec<u8>, key: &str, v: u32) {
        w_str(buf, key);
        w_u32(buf, 4); // vt = GGUF_TYPE_UINT32
        w_u32(buf, v);
    }

    #[test]
    fn probe_meta_reads_struct_fields_and_think() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF"); // magic
        w_u32(&mut buf, 3); // version
        w_u64(&mut buf, 0); // tensor_count
        w_u64(&mut buf, 7); // kv_count
        w_kv_u32(&mut buf, "llama.block_count", 32);
        w_kv_u32(&mut buf, "llama.attention.head_count", 8);
        w_kv_u32(&mut buf, "llama.attention.head_count_kv", 4);
        w_kv_u32(&mut buf, "llama.attention.key_length", 128);
        w_kv_u32(&mut buf, "llama.embedding_length", 4096);
        w_kv_u32(&mut buf, "llama.context_length", 131072);
        // tokenizer.chat_template: vt=8 (string)，内容含 reasoning_effort
        w_str(&mut buf, "tokenizer.chat_template");
        w_u32(&mut buf, 8);
        w_str(&mut buf, "{% if reasoning_effort %}think{% endif %}");

        let dir = std::env::temp_dir().join(format!("gguf-meta-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("mini.gguf");
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(&buf).unwrap();
        drop(f);

        let meta = probe_meta(&path);
        assert_eq!(meta.layers, 32);
        assert_eq!(meta.n_heads, 8);
        assert_eq!(meta.kv_heads, 4);
        assert_eq!(meta.head_dim, 128);
        assert_eq!(meta.hidden, 4096);
        assert_eq!(meta.ctx_train, 131072);
        assert_eq!(meta.think, ThinkKind::Effort);

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
