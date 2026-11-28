//! 模型下载（Hugging Face / hf-mirror）：
//! - 搜索 GGUF 仓库、列出仓库里的 .gguf 文件；
//! - 实际网络请求用系统 curl（Windows 10+ 自带），避免给 GUI 引入异步 HTTP 依赖；
//! - 下载由 GUI 轮询 .part 文件大小显示进度。

use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Default)]
pub struct Hit {
    pub id: String,
    pub downloads: u64,
    pub updated: String,
}

#[derive(Deserialize)]
struct RawHit {
    #[serde(default)]
    id: String,
    #[serde(default)]
    downloads: u64,
    #[serde(default, alias = "lastModified", alias = "last_modified")]
    updated: String,
}

#[derive(Clone, Debug, Default)]
pub struct FileEntry {
    pub name: String,
    pub size: u64,
}

#[derive(Deserialize)]
struct RawModel {
    #[serde(default)]
    siblings: Vec<RawSibling>,
}

#[derive(Deserialize)]
struct RawSibling {
    #[serde(default)]
    rfilename: String,
    #[serde(default)]
    size: u64,
}

pub fn parse_search(body: &str) -> Result<Vec<Hit>, String> {
    let arr: Vec<RawHit> = serde_json::from_str(body).map_err(|e| format!("搜索结果解析失败：{e}"))?;
    Ok(arr
        .into_iter()
        .filter(|h| !h.id.trim().is_empty())
        .map(|h| Hit {
            id: h.id,
            downloads: h.downloads,
            updated: h.updated,
        })
        .collect())
}

pub fn parse_files(body: &str) -> Result<Vec<FileEntry>, String> {
    let m: RawModel = serde_json::from_str(body).map_err(|e| format!("仓库信息解析失败：{e}"))?;
    let mut out: Vec<FileEntry> = m
        .siblings
        .into_iter()
        .filter(|s| s.rfilename.to_lowercase().ends_with(".gguf"))
        .map(|s| FileEntry {
            name: s.rfilename,
            size: s.size,
        })
        .collect();
    out.sort_by(|a, b| a.size.cmp(&b.size).then(a.name.cmp(&b.name)));
    Ok(out)
}

/// 百分号编码（保留 - _ . ~，其余按 UTF-8 字节转义）。
pub fn encode(s: &str) -> String {
    let mut out = String::new();
    for b in s.as_bytes() {
        let c = *b as char;
        if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '~') {
            out.push(c);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

pub fn search_url(base: &str, q: &str, sort: &str) -> String {
    let mut u = format!(
        "{}/api/models?search={}&filter=gguf&limit=30",
        base.trim_end_matches('/'),
        encode(q)
    );
    match sort {
        "downloads" => u.push_str("&sort=downloads&direction=-1"),
        "recent" => u.push_str("&sort=lastModified&direction=-1"),
        _ => {}
    }
    u
}

pub fn files_url(base: &str, repo: &str) -> String {
    format!(
        "{}/api/models/{}?blobs=true",
        base.trim_end_matches('/'),
        repo
    )
}

pub fn download_url(base: &str, repo: &str, file: &str) -> String {
    let fname: Vec<String> = file.split('/').map(encode).collect();
    format!(
        "{}/{}/resolve/main/{}",
        base.trim_end_matches('/'),
        repo,
        fname.join("/")
    )
}

/// 只取文件名部分并清理 Windows 非法字符。
pub fn safe_name(file: &str) -> String {
    let base = file.rsplit(['/', '\\']).next().unwrap_or(file);
    let s: String = base
        .chars()
        .map(|c| {
            if matches!(c, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*') {
                '_'
            } else {
                c
            }
        })
        .collect();
    let s = s.trim().trim_end_matches('.').to_string();
    if s.is_empty() {
        "model.gguf".into()
    } else {
        s
    }
}

pub fn unique_path(dir: &Path, name: &str) -> PathBuf {
    let p = dir.join(name);
    if !p.exists() {
        return p;
    }
    let stem = Path::new(name)
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| name.to_string());
    let ext = Path::new(name)
        .extension()
        .map(|s| format!(".{}", s.to_string_lossy()))
        .unwrap_or_default();
    for i in 1..1000 {
        let c = dir.join(format!("{stem}-{i}{ext}"));
        if !c.exists() {
            return c;
        }
    }
    p
}

pub fn human(n: u64) -> String {
    if n == 0 {
        return "大小未知".into();
    }
    let gb = n as f64 / 1024.0 / 1024.0 / 1024.0;
    if gb >= 1.0 {
        format!("{gb:.2} GB")
    } else {
        format!("{:.0} MB", n as f64 / 1024.0 / 1024.0)
    }
}

/// 启动 curl 下载到 .part 文件，返回子进程（GUI 轮询大小/退出）。
pub fn spawn_download(url: &str, part: &Path) -> Result<std::process::Child, String> {
    #[cfg(windows)]
    let bin = "curl.exe";
    #[cfg(not(windows))]
    let bin = "curl";
    std::process::Command::new(bin)
        .arg("-L")
        .arg("--fail")
        .arg("-sS")
        .arg("-o")
        .arg(part)
        .arg(url)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map_err(|e| format!("启动 curl 下载失败：{e}"))
}

/// 走系统 curl 拉文本（搜索/仓库信息）。
pub fn curl_get(url: &str, timeout: u32) -> Result<String, String> {
    #[cfg(windows)]
    let bin = "curl.exe";
    #[cfg(not(windows))]
    let bin = "curl";
    let out = std::process::Command::new(bin)
        .args(["-sL", "--max-time", &timeout.to_string(), url])
        .output()
        .map_err(|e| format!("调用 curl 失败：{e}"))?;
    if !out.status.success() {
        return Err(format!(
            "网络请求失败（{}）：{}",
            out.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_search_results() {
        let body = r#"[
            {"id":"bartowski/Qwen2.5-7B-Instruct-GGUF","downloads":12345,"lastModified":"2026-01-02"},
            {"id":"","downloads":1},
            {"id":"unsloth/Llama-3.2-3B-Instruct-GGUF","downloads":900,"last_modified":"2026-02-03"}
        ]"#;
        let hits = parse_search(body).unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].downloads, 12345);
        assert_eq!(hits[1].updated, "2026-02-03");
    }

    #[test]
    fn parses_and_sorts_files() {
        let body = r#"{"siblings":[
            {"rfilename":"README.md","size":10},
            {"rfilename":"model-Q8_0.gguf","size":9000},
            {"rfilename":"model-Q4_K_M.gguf","size":4000}
        ]}"#;
        let files = parse_files(body).unwrap();
        assert_eq!(files.len(), 2);
        assert_eq!(files[0].name, "model-Q4_K_M.gguf");
        assert_eq!(files[0].size, 4000);
        // 没有 size 也能解析
        let files2 = parse_files(r#"{"siblings":[{"rfilename":"a.gguf"}]}"#).unwrap();
        assert_eq!(files2[0].size, 0);
    }

    #[test]
    fn builds_urls() {
        let base = "https://hf-mirror.com/";
        assert_eq!(
            search_url(base, "qwen 2.5", "downloads"),
            "https://hf-mirror.com/api/models?search=qwen%202.5&filter=gguf&limit=30&sort=downloads&direction=-1"
        );
        assert_eq!(
            files_url(base, "a/b"),
            "https://hf-mirror.com/api/models/a/b?blobs=true"
        );
        assert_eq!(
            download_url(base, "a/b", "sub dir/model q4.gguf"),
            "https://hf-mirror.com/a/b/resolve/main/sub%20dir/model%20q4.gguf"
        );
    }

    #[test]
    fn sanitizes_names() {
        assert_eq!(safe_name("sub/dir/model:q4.gguf"), "model_q4.gguf");
        assert_eq!(safe_name(".."), "model.gguf");
        assert_eq!(safe_name("ok.gguf"), "ok.gguf");
    }

    #[test]
    fn human_sizes() {
        assert_eq!(human(0), "大小未知");
        assert_eq!(human(512 * 1024 * 1024), "512 MB");
        assert_eq!(human(2 * 1024 * 1024 * 1024), "2.00 GB");
    }

    /// 需要外网，默认跳过：cargo test network_mirror -- --ignored
    #[test]
    #[ignore]
    fn network_mirror_search_and_files() {
        let base = "https://hf-mirror.com";
        let body = curl_get(&search_url(base, "smollm2", "downloads"), 30).unwrap();
        let hits = parse_search(&body).unwrap();
        assert!(!hits.is_empty(), "镜像搜索没有结果");
        let body = curl_get(&files_url(base, &hits[0].id), 30).unwrap();
        let files = parse_files(&body).unwrap();
        assert!(!files.is_empty(), "仓库里没有 GGUF 文件");
    }
}
