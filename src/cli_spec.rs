//! 从 llama.cpp 的 `--help` 输出解析参数规格表。
//!
//! 目的：UI 和命令行生成都从「这条线路实际用的 exe 支持的词表」出发，
//! 而不是在代码里硬编码字段。llama.cpp 加参数 → 探测结果自动多一行 → UI 自动多一个控件。

use std::collections::BTreeMap;

/// 一个参数的规格：主 flag、是否接受值、帮助文本、所属分组
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamSpec {
    /// 用于保存和比较的主键，取最长的长选项（去掉前导 --）
    pub key: String,
    /// 生成命令行时使用的 flag（优先长选项）
    pub flag: String,
    /// 是否接受一个值（false = 布尔开关）
    pub takes_value: bool,
    /// 帮助里声明的默认值（`(default: xxx)`），用于开关打开时预填；没有则为 None
    pub default: Option<String>,
    /// 该行的帮助摘要
    pub doc: String,
    /// 分组标题（来自 help 里的 ----- xxx -----）
    pub group: String,
    /// --help 占位符里列出的可选值，如 [on|off|auto] → ["on","off","auto"]；没有则空
    pub choices: Vec<String>,
}

/// 解析 `--help` 文本，返回按出现顺序、以 key 去重后的参数表。
pub fn parse_help(text: &str) -> Vec<ParamSpec> {
    let mut out: Vec<ParamSpec> = Vec::new();
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    let mut group = "其他".to_string();

    for raw in text.lines() {
        let line = raw.trim_end();
        // 分组标题：----- common params -----
        let t = line.trim();
        if t.starts_with("-----") && t.ends_with("-----") {
            let g = t.trim_matches('-').trim();
            if !g.is_empty() {
                group = title_case(g);
            }
            continue;
        }
        // 参数行格式：  -x, --long-name VALUE    说明文字
        // 参数说明的续行缩进很深（如 flash-attn 的默认值在第二行），
        // 要拼回上一个参数的 doc，否则默认值取不到。
        if line.len() < 6 {
            continue;
        }
        if line.starts_with("    ") {
            if let Some(last) = out.last_mut() {
                let cont = line.trim();
                if !cont.is_empty() {
                    // 默认值可能写在续行里（如 flash-attn），先补进 spec
                    if last.default.is_none() {
                        if let Some(d) = parse_default(cont) {
                            last.default = Some(d);
                        }
                    }
                    let c = clean_doc(cont);
                    if !c.is_empty() {
                        if !last.doc.is_empty() {
                            last.doc.push(' ');
                        }
                        last.doc.push_str(&c);
                    }
                }
            }
            continue;
        }
        let lead = line.len() - line.trim_start().len();
        if lead > 6 {
            continue;
        }
        let t = line.trim();
        if !t.starts_with('-') {
            continue;
        }
        // 拆出选项列表部分（到两个及以上空格为止）
        let opts_end = find_opts_end(t);
        if opts_end == 0 {
            continue;
        }
        let opts_part = &t[..opts_end];
        let doc = t[opts_end..].trim().to_string();

        // 提取所有 --xxx 形式的长选项，取最长的做 key
        let longs: Vec<&str> = opts_part
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|s| s.starts_with("--") && !s.contains('='))
            .collect();
        if longs.is_empty() {
            // 只有短选项（极少），用短选项做 key
            let shorts: Vec<&str> = opts_part
                .split(|c: char| c == ',' || c.is_whitespace())
                .filter(|s| s.starts_with('-') && !s.starts_with("--") && s.len() >= 2)
                .collect();
            if let Some(s) = shorts.first() {
                let flag = s.to_string();
                if seen.contains_key(&flag) {
                    continue;
                }
                seen.insert(flag.clone(), out.len());
                out.push(ParamSpec {
                    key: flag.clone(),
                    flag,
                    takes_value: infer_value(opts_part, &doc),
                    default: parse_default(&doc),
                    doc: clean_doc(&doc),
                    group: group.clone(),
                    choices: parse_choices(opts_part),
                });
            }
            continue;
        }
        // 优先选：既做 key 又做生成用的 flag；排除 --no-xxx 否定式（单独一条也可保留）
        let best = longs
            .iter()
            .max_by_key(|s| s.len())
            .copied()
            .unwrap_or(longs[0]);
        let key = best.trim_start_matches("--").to_string();
        if key.is_empty() || seen.contains_key(&key) {
            continue;
        }
        seen.insert(key.clone(), out.len());
        out.push(ParamSpec {
            flag: best.to_string(),
            key,
            takes_value: infer_value(opts_part, &doc),
            default: parse_default(&doc),
            doc: clean_doc(&doc),
            group: group.clone(),
            choices: parse_choices(opts_part),
        });
    }
    out
}

/// 找选项部分结束位置。
/// 选项形如 `-t,    --threads N`——token 之间逗号+空格；
/// 选项列表与说明之间是大段空格后跟说明文字（小写字母/括号）。
fn find_opts_end(t: &str) -> usize {
    let b = t.as_bytes();
    let mut i = 0usize;
    while i < b.len() {
        if b[i] != b' ' {
            i += 1;
            continue;
        }
        // 找到连续空白的起点，跳到其后第一个非空白字符
        let ws = i;
        while i < b.len() && b[i] == b' ' { i += 1; }
        if i >= b.len() { return 0; }
        let next = b[i];
        // 说明文字：不是 '-' 开头，且不是占位符（大写/尖括号/方括号）
        let is_desc = next != b'-'
            && !(next.is_ascii_uppercase()
                || next == b'<' || next == b'[' || next.is_ascii_digit());
        // 单空格后跟小写参数占位符也算选项区（如 `--cpu-strict <0|1>`）
        if is_desc && i - ws >= 2 {
            return i;
        }
        // 单空格但后面直接是描述（少数），也认：前面 token 以 ',' 结尾才是选项分隔
        if is_desc && ws > 0 && b[ws - 1] != b',' && i - ws == 1 {
            return i;
        }
    }
    0
}

/// 判断该参数是否带值：选项部分出现大写占位符（N/MODE/FILE...）或 `[a|b]` 形式
fn infer_value(opts: &str, _doc: &str) -> bool {
    for tok in opts.split(|c: char| c == ',' || c.is_whitespace()) {
        if tok.is_empty() || tok.starts_with('-') {
            continue;
        }
        // --help 等无值项后面不会出现 token
        if tok.chars().all(|c| c.is_uppercase() || c == '_' || c.is_ascii_digit())
            || tok.starts_with('<')
            || tok.starts_with('[')
            || tok.contains('|')
        {
            return true;
        }
    }
    false
}

/// 从选项占位符里取枚举候选：`[on|off|auto]`、`<0|1>` 等。
fn parse_choices(opts: &str) -> Vec<String> {
    for tok in opts.split(|c: char| c == ',' || c.is_whitespace()) {
        if tok.contains('|') {
            let t = tok.trim_matches(|c| c == '[' || c == ']' || c == '<' || c == '>');
            let v: Vec<String> = t
                .split('|')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            if v.len() >= 2 {
                return v;
            }
        }
    }
    Vec::new()
}

fn clean_doc(doc: &str) -> String {
    let mut s = doc.trim().to_string();
    // 默认值可能写作 "(default: x)"、", default: x" 或 "(..., default: x)"，
    // 提示文本里都截掉，避免重复。
    for pat in [" (default:", ", default:", "(default:"] {
        if let Some(i) = s.find(pat) {
            s.truncate(i);
        }
    }
    if let Some(i) = s.find(" (env:") {
        s.truncate(i);
    }
    s.trim().to_string()
}

/// 从 help 文本里取 `default: xxx`；取不到返回 None。
/// 兼容 `(default: 2048)`、`(..., default: 'auto')`、`default: 40, 0 = disabled`
/// （逗号后是补充说明，只取第一个值）。
fn parse_default(doc: &str) -> Option<String> {
    let i = doc.find("default:")?;
    let rest = doc[i + "default:".len()..].trim_start();
    let end = rest.find(')')?;
    let mut v = rest[..end].trim();
    if let Some((head, _)) = v.split_once(',') {
        v = head.trim();
    }
    let v = v.trim_matches(|c| c == '\'' || c == '"').trim();
    if v.is_empty() {
        None
    } else {
        Some(v.to_string())
    }
}

fn title_case(s: &str) -> String {
    let mut out = String::new();
    let mut upper = true;
    for c in s.chars() {
        if upper && c.is_ascii_lowercase() {
            out.push(c.to_ascii_uppercase());
        } else {
            out.push(c);
        }
        upper = c == ' ';
    }
    out
}

/// 常用参数白名单：这些默认显示，其余折叠。
/// 只影响 UI 展示，不影响参数生成（extra 里任何 key 都会发）。
const COMMON_KEYS: &[&str] = &[
    "threads",
    "threads-batch",
    "ctx-size",
    "predict",
    "batch-size",
    "ubatch-size",
    "flash-attn",
    "cache-type-k",
    "cache-type-v",
    "load-mode",
    "lazy-mode",
    "device",
    "override-tensor",
    "cpu-moe",
    "n-cpu-moe",
    "n-cpu-ffn",
    "n-gpu-layers",
    "gpu-layers",
    "split-mode",
    "tensor-split",
    "main-gpu",
    "fit",
    "fit-ctx",
    "moe-cache-mib",
    "cache-ram",
    "kv-unified",
    "parallel",
    "cont-batching",
    "mmproj",
    "no-mmproj",
    "reverse-prompt",
    "seed",
    "verbosity",
    "reasoning",
    "alias",
    "timeout",
];

pub fn is_common(key: &str) -> bool {
    let k = key.trim_start_matches("--").trim_start_matches('-');
    COMMON_KEYS.iter().any(|c| *c == k)
}

/// 参数值（来自 ModelOverride.extra）：布尔开关用 "1"/"0"，带值项用值本身
pub fn spec_args(specs: &[ParamSpec], extra: &BTreeMap<String, String>) -> Vec<String> {
    let mut out = Vec::new();
    for s in specs {
        let Some(v) = extra.get(&s.key) else { continue };
        let v = v.trim();
        if v.is_empty() {
            continue;
        }
        // 0/false 只对布尔开关表示"关闭"；带值参数里 0 是合法值（如 --main-gpu 0）
        if !s.takes_value && (v == "0" || v.eq_ignore_ascii_case("false")) {
            continue;
        }
        out.push(s.flag.clone());
        if s.takes_value {
            out.push(v.to_string());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_common_params() {
        let txt = "----- common params -----\n\
                   -t,    --threads N                      number of CPU threads\n\
                   -fa,   --flash-attn [on|off|auto]       set Flash Attention\n\
                   -cmoe, --cpu-moe                        keep all MoE weights in CPU\n\
                   -ncmoe, --n-cpu-moe N                   keep first N layers in CPU\n";
        let specs = parse_help(txt);
        assert_eq!(specs.len(), 4);
        assert_eq!(specs[0].key, "threads");
        assert!(specs[0].takes_value);
        assert_eq!(specs[1].key, "flash-attn");
        assert!(specs[2].takes_value == false);
        assert_eq!(specs[2].group, "Common Params");
        assert!(specs[3].takes_value);
    }

    #[test]
    fn parses_default_value_from_continuation() {
        // llama-server 的 --flash-attn 默认值写在续行里；--batch-size 写在首行。
        let txt = "  -fa,   --flash-attn [on|off|auto]   set Flash Attention\n                                          use ('on', 'off', or 'auto', default: 'auto')\n  -b,    --batch-size N                logical maximum batch size (default: 2048)\n";
        let specs = parse_help(txt);
        let fa = specs.iter().find(|s| s.key == "flash-attn").unwrap();
        assert_eq!(fa.default.as_deref(), Some("auto"));
        let b = specs.iter().find(|s| s.key == "batch-size").unwrap();
        assert_eq!(b.default.as_deref(), Some("2048"));
    }

    #[test]
    fn parses_enum_choices() {
        let specs = parse_help("  -fa, --flash-attn [on|off|auto]   set Flash Attention\n");
        assert_eq!(specs[0].choices, vec!["on", "off", "auto"]);
        let specs = parse_help("  -ctk, --cache-type-k [f32|f16|q8_0]   kv cache type\n");
        assert_eq!(specs[0].choices, vec!["f32", "f16", "q8_0"]);
    }

    #[test]
    fn generates_args() {
        let specs = parse_help("-cmoe, --cpu-moe   keep MoE in CPU\n-ncmoe, --n-cpu-moe N   first N layers\n");
        let mut extra = BTreeMap::new();
        extra.insert("cpu-moe".into(), "1".into());
        extra.insert("n-cpu-moe".into(), "8".into());
        let args = spec_args(&specs, &extra);
        assert_eq!(args, vec!["--cpu-moe", "--n-cpu-moe", "8"]);
    }

    #[test]
    fn keeps_numeric_one_as_value() {
        let specs = parse_help("-np, --parallel N   number of slots\n");
        let mut extra = BTreeMap::new();
        extra.insert("parallel".into(), "1".into());
        let args = spec_args(&specs, &extra);
        assert_eq!(args, vec!["--parallel", "1"]);
    }

    #[test]
    fn keeps_zero_for_value_params() {
        let specs = parse_help(
            "-mg, --main-gpu N   main GPU\n-ncmoe, --n-cpu-moe N   first N layers\n-cmoe, --cpu-moe   keep MoE in CPU\n",
        );
        let mut extra = BTreeMap::new();
        extra.insert("main-gpu".into(), "0".into());
        extra.insert("n-cpu-moe".into(), "0".into());
        extra.insert("cpu-moe".into(), "false".into());
        let args = spec_args(&specs, &extra);
        assert_eq!(args, vec!["--main-gpu", "0", "--n-cpu-moe", "0"]);
    }
}
