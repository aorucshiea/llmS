//! 工作区（DSH 工作区概念的 llmS 版）：
//! - 一个工作区 = 项目目录 + 归属它的会话；
//! - 存 `%USERPROFILE%\.llama\workspaces.json`。

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Workspace {
    pub id: String,
    #[serde(default)]
    pub name: String,
    pub path: String,
}

impl Workspace {
    pub fn title(&self) -> &str {
        if self.name.trim().is_empty() {
            &self.path
        } else {
            &self.name
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct WorkspaceFile {
    #[serde(default)]
    pub workspaces: Vec<Workspace>,
}

pub fn path() -> PathBuf {
    crate::config::home().join("workspaces.json")
}

pub fn load() -> Vec<Workspace> {
    std::fs::read_to_string(path())
        .ok()
        .and_then(|s| serde_json::from_str::<WorkspaceFile>(&s).ok())
        .map(|f| f.workspaces)
        .unwrap_or_default()
}

pub fn save(list: &[Workspace]) -> Result<(), String> {
    let p = path();
    if let Some(d) = p.parent() {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    let s = serde_json::to_string_pretty(&WorkspaceFile {
        workspaces: list.to_vec(),
    })
    .map_err(|e| e.to_string())?;
    std::fs::write(&p, s).map_err(|e| e.to_string())
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// 添加一个目录为工作区（同名目录去重）。
pub fn add(list: &mut Vec<Workspace>, dir: &Path) -> Result<Workspace, String> {
    let p = dir.display().to_string();
    if list.iter().any(|w| w.path.eq_ignore_ascii_case(&p)) {
        return Err("该目录已经是工作区".into());
    }
    let name = dir
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| p.clone());
    let w = Workspace {
        id: format!("ws-{}-{}", now_ms(), list.len()),
        name,
        path: p,
    };
    list.push(w.clone());
    Ok(w)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_dedupes_and_names() {
        let mut list = Vec::new();
        let w = add(&mut list, Path::new("D:\\code\\llamaline")).unwrap();
        assert_eq!(w.name, "llamaline");
        assert_eq!(list.len(), 1);
        assert!(add(&mut list, Path::new("D:\\code\\llamaline")).is_err());
        assert!(add(&mut list, Path::new("D:\\code\\other")).is_ok());
        assert_eq!(list.len(), 2);
    }

    #[test]
    fn serde_roundtrip_and_defaults() {
        let f = WorkspaceFile {
            workspaces: vec![Workspace {
                id: "w".into(),
                name: String::new(),
                path: "D:\\x".into(),
            }],
        };
        let back: WorkspaceFile =
            serde_json::from_str(&serde_json::to_string(&f).unwrap()).unwrap();
        assert_eq!(back.workspaces.len(), 1);
        // 名称空时退回路径
        assert_eq!(back.workspaces[0].title(), "D:\\x");
        let empty: WorkspaceFile = serde_json::from_str("{}").unwrap();
        assert!(empty.workspaces.is_empty());
    }
}
