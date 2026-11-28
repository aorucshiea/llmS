//! 检查更新：查询 GitHub Releases 最新版本，比较本地版本，下载新 exe。

use serde::Deserialize;

#[derive(Clone, Debug, Default)]
pub struct Release {
    pub tag: String,
    pub name: String,
    pub body: String,
    pub page: String,
    pub asset_url: Option<String>,
    pub asset_name: Option<String>,
    pub asset_size: u64,
}

#[derive(Deserialize)]
struct RawRelease {
    #[serde(default)]
    tag_name: String,
    #[serde(default)]
    name: String,
    #[serde(default)]
    body: String,
    #[serde(default)]
    html_url: String,
    #[serde(default)]
    assets: Vec<RawAsset>,
}

#[derive(Deserialize)]
struct RawAsset {
    #[serde(default)]
    name: String,
    #[serde(default)]
    browser_download_url: String,
    #[serde(default)]
    size: u64,
}

pub fn api_url() -> &'static str {
    "https://api.github.com/repos/aorucshiea/llmS/releases/latest"
}

pub fn parse_release(body: &str) -> Result<Release, String> {
    let r: RawRelease =
        serde_json::from_str(body).map_err(|e| format!("更新信息解析失败：{e}"))?;
    if r.tag_name.trim().is_empty() {
        return Err("更新信息缺少 tag_name".into());
    }
    let asset = r
        .assets
        .into_iter()
        .find(|a| a.name.to_lowercase().ends_with(".exe") && !a.browser_download_url.is_empty());
    Ok(Release {
        tag: r.tag_name,
        name: r.name,
        body: r.body,
        page: r.html_url,
        asset_url: asset.as_ref().map(|a| a.browser_download_url.clone()),
        asset_name: asset.as_ref().map(|a| a.name.clone()),
        asset_size: asset.map(|a| a.size).unwrap_or(0),
    })
}

fn ver_parts(v: &str) -> Vec<u64> {
    v.trim()
        .trim_start_matches(|c: char| c == 'v' || c == 'V')
        .split(|c: char| !c.is_ascii_digit() && c != '.')
        .next()
        .unwrap_or("")
        .split('.')
        .map(|s| s.parse().unwrap_or(0))
        .collect()
}

/// 远端 tag 是否比当前版本新（逐段比较，缺失段按 0）。
pub fn is_newer(current: &str, tag: &str) -> bool {
    let a = ver_parts(current);
    let b = ver_parts(tag);
    for i in 0..a.len().max(b.len()) {
        let x = a.get(i).copied().unwrap_or(0);
        let y = b.get(i).copied().unwrap_or(0);
        if y > x {
            return true;
        }
        if y < x {
            return false;
        }
    }
    false
}

/// 阻塞检查最新版本，调用方应放后台线程。
pub fn check_latest() -> Result<Release, String> {
    let body = crate::download::curl_get(api_url(), 30)?;
    parse_release(&body)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> String {
        r#"{
          "tag_name": "v0.3.0",
          "name": "llmS v0.3.0",
          "body": "notes",
          "html_url": "https://example.com",
          "assets": [
            {"name": "README.md", "browser_download_url": "https://x/readme", "size": 10},
            {"name": "llmS-v0.3.0-windows-x64.exe", "browser_download_url": "https://x/app.exe", "size": 123}
          ]
        }"#
        .to_string()
    }

    #[test]
    fn parses_release_and_picks_exe() {
        let r = parse_release(&sample()).unwrap();
        assert_eq!(r.tag, "v0.3.0");
        assert_eq!(r.page, "https://example.com");
        assert_eq!(r.asset_name.as_deref(), Some("llmS-v0.3.0-windows-x64.exe"));
        assert_eq!(r.asset_size, 123);
    }

    #[test]
    fn rejects_invalid_json() {
        assert!(parse_release("<html>").is_err());
        assert!(parse_release(r#"{"tag_name":""}"#).is_err());
    }

    #[test]
    fn compares_versions() {
        assert!(is_newer("0.2.0", "v0.3.0"));
        assert!(is_newer("0.2.0", "v0.2.1"));
        assert!(is_newer("0.2", "v0.2.1"));
        assert!(!is_newer("0.2.0", "v0.2.0"));
        assert!(!is_newer("0.3.0", "v0.2.9"));
        assert!(!is_newer("0.2.0", "v0.2.0-rc1"));
    }

    #[test]
    fn missing_asset_is_error_for_download_but_parses() {
        let r = parse_release(
            r#"{"tag_name":"v9.0.0","assets":[{"name":"x.zip","browser_download_url":"u"}]}"#,
        )
        .unwrap();
        assert!(r.asset_url.is_none());
    }
}
