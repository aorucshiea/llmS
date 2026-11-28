//! 自动化任务（DSH 调度的 llmS 版）：
//! - 任务存 `%USERPROFILE%\.llama\schedules.json`；
//! - 支持 间隔 / 每天 / 每周 / cron(5 段) / 指定时间；
//! - 应用运行期间每 20 秒检查一次，到点新建会话并走正常对话链路。

use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

/// 任务触发时机
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Timing {
    /// every / daily / weekly / cron / once
    #[serde(default = "default_kind")]
    pub kind: String,
    /// every：间隔分钟
    #[serde(default = "default_minutes")]
    pub minutes: u32,
    /// daily / weekly / once：时
    #[serde(default)]
    pub hour: u32,
    /// daily / weekly / once：分
    #[serde(default)]
    pub minute: u32,
    /// weekly：周一=0 … 周日=6
    #[serde(default)]
    pub weekday: u32,
    /// cron：分 时 日 月 周
    #[serde(default)]
    pub cron: String,
    /// once：本地时间 "YYYY-MM-DD HH:MM"
    #[serde(default)]
    pub at: String,
}

fn default_kind() -> String {
    "daily".into()
}

fn default_minutes() -> u32 {
    30
}

impl Default for Timing {
    fn default() -> Self {
        Timing {
            kind: default_kind(),
            minutes: default_minutes(),
            hour: 9,
            minute: 0,
            weekday: 0,
            cron: "0 9 * * *".into(),
            at: String::new(),
        }
    }
}

impl Timing {
    pub fn describe(&self) -> String {
        match self.kind.as_str() {
            "every" => format!("每 {} 分钟", self.minutes.max(1)),
            "daily" => format!("每天 {:02}:{:02}", self.hour, self.minute),
            "weekly" => format!(
                "每周{} {:02}:{:02}",
                WEEKDAYS[(self.weekday as usize).min(6)],
                self.hour,
                self.minute
            ),
            "cron" => format!("cron：{}", self.cron.trim()),
            "once" => format!("指定时间：{}", self.at.trim()),
            _ => "未设置".into(),
        }
    }
}

pub const WEEKDAYS: [&str; 7] = ["一", "二", "三", "四", "五", "六", "日"];

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RunRec {
    pub at: u64,
    pub ok: bool,
    pub note: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Schedule {
    pub id: String,
    pub name: String,
    pub prompt: String,
    /// 空 = 用当前选中的模型
    #[serde(default)]
    pub model: String,
    #[serde(default = "yes")]
    pub enabled: bool,
    pub timing: Timing,
    /// 上次触发（epoch ms），0 = 从未
    #[serde(default)]
    pub last_run: u64,
    /// 上次触发的本地分钟键，防同一分钟重复触发
    #[serde(default)]
    pub last_key: String,
    /// 最近 20 条运行记录
    #[serde(default)]
    pub history: Vec<RunRec>,
}

fn yes() -> bool {
    true
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct ScheduleFile {
    #[serde(default)]
    pub schedules: Vec<Schedule>,
}

pub fn path() -> PathBuf {
    crate::config::home().join("schedules.json")
}

pub fn load() -> Vec<Schedule> {
    std::fs::read_to_string(path())
        .ok()
        .and_then(|s| serde_json::from_str::<ScheduleFile>(&s).ok())
        .map(|f| f.schedules)
        .unwrap_or_default()
}

pub fn save(list: &[Schedule]) -> Result<(), String> {
    let p = path();
    if let Some(d) = p.parent() {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    let s = serde_json::to_string_pretty(&ScheduleFile {
        schedules: list.to_vec(),
    })
    .map_err(|e| e.to_string())?;
    std::fs::write(&p, s).map_err(|e| e.to_string())
}

/// 本地时间快照
#[derive(Clone, Debug)]
pub struct LocalTime {
    pub year: i64,
    pub month: u32,
    pub day: u32,
    pub hour: u32,
    pub minute: u32,
    /// 周一=0 … 周日=6
    pub weekday: u32,
    /// 本地日历分钟序号（用于比较指定时间）
    pub minute_index: i64,
}

impl LocalTime {
    pub fn key(&self) -> String {
        format!(
            "{:04}-{:02}-{:02} {:02}:{:02}",
            self.year, self.month, self.day, self.hour, self.minute
        )
    }
}

#[cfg(windows)]
mod win {
    #[repr(C)]
    #[derive(Default)]
    pub struct SystemTime {
        pub year: u16,
        pub month: u16,
        pub day_of_week: u16,
        pub day: u16,
        pub hour: u16,
        pub minute: u16,
        pub second: u16,
        pub millis: u16,
    }

    #[link(name = "kernel32")]
    extern "system" {
        #[link_name = "GetLocalTime"]
        pub fn get_local_time(lp: *mut SystemTime);
    }
}

pub fn now_local() -> LocalTime {
    #[cfg(windows)]
    {
        let mut st = win::SystemTime::default();
        unsafe { win::get_local_time(&mut st) };
        let days = civil_to_days(st.year as i64, st.month as u32, st.day as u32);
        let weekday = ((days + 3).rem_euclid(7)) as u32; // 1970-01-01 是周四
        return LocalTime {
            year: st.year as i64,
            month: st.month as u32,
            day: st.day as u32,
            hour: st.hour as u32,
            minute: st.minute as u32,
            weekday,
            minute_index: days * 1440 + st.hour as i64 * 60 + st.minute as i64,
        };
    }
    #[cfg(not(windows))]
    {
        // 非 Windows 回退到 UTC（主要用于测试）
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        let days = secs.div_euclid(86400);
        let rem = secs.rem_euclid(86400);
        let (year, month, day) = days_to_civil(days);
        let weekday = ((days + 3).rem_euclid(7)) as u32;
        LocalTime {
            year,
            month,
            day,
            hour: (rem / 3600) as u32,
            minute: ((rem % 3600) / 60) as u32,
            weekday,
            minute_index: days * 1440 + rem / 60,
        }
    }
}

pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// 公历日期 → 1970-01-01 起的天数
pub fn civil_to_days(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = ((m as i64 + 9) % 12) as i64;
    let doy = (153 * mp + 2) / 5 + d as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

/// 天数 → 公历日期
pub fn days_to_civil(z: i64) -> (i64, u32, u32) {
    let z = z + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// 判断某个 cron 字段是否命中（支持 *、a、a-b、*/n、a-b/n、逗号列表）
fn field_match(field: &str, v: u32, max: u32) -> bool {
    let field = field.trim();
    if field.is_empty() {
        return false;
    }
    for part in field.split(',') {
        let part = part.trim();
        let (range, step) = match part.split_once('/') {
            Some((r, s)) => (r.trim(), s.trim().parse::<u32>().unwrap_or(1).max(1)),
            None => (part, 1),
        };
        let (lo, hi) = if range == "*" {
            (0, max)
        } else if let Some((a, b)) = range.split_once('-') {
            (
                a.trim().parse::<u32>().unwrap_or(u32::MAX),
                b.trim().parse::<u32>().unwrap_or(u32::MAX),
            )
        } else {
            let x = range.parse::<u32>().unwrap_or(u32::MAX);
            (x, x)
        };
        if v >= lo && v <= hi && (v - lo) % step == 0 {
            return true;
        }
    }
    false
}

/// 5 段 cron 是否命中当前本地时间
pub fn cron_match(expr: &str, lt: &LocalTime) -> bool {
    let f: Vec<&str> = expr.split_whitespace().collect();
    if f.len() != 5 {
        return false;
    }
    let cron_dow = (lt.weekday + 1) % 7; // 周一=0 → cron 周一=1；周日=6 → cron 0
    let dom_any = f[2].trim() == "*";
    let dow_any = f[4].trim() == "*";
    let minute_ok = field_match(f[0], lt.minute, 59);
    let hour_ok = field_match(f[1], lt.hour, 23);
    let month_ok = field_match(f[3], lt.month, 12);
    let dom_ok = field_match(f[2], lt.day, 31);
    let dow_ok = field_match(f[4], cron_dow, 6) || (cron_dow == 0 && field_match(f[4], 7, 7));
    let day_ok = if !dom_any && !dow_any {
        // 标准 cron：日与周都限定时取「或」
        dom_ok || dow_ok
    } else {
        dom_ok && dow_ok
    };
    minute_ok && hour_ok && month_ok && day_ok
}

/// cron 表达式是否基本合法（5 段且各段可解析）
pub fn valid_cron(expr: &str) -> bool {
    let f: Vec<&str> = expr.split_whitespace().collect();
    if f.len() != 5 {
        return false;
    }
    let checks = [(0usize, 59u32), (1, 23), (2, 31), (3, 12), (4, 7)];
    for (i, max) in checks {
        for part in f[i].split(',') {
            let (range, step_ok) = match part.split_once('/') {
                Some((r, s)) => (r, s.parse::<u32>().is_ok()),
                None => (part, true),
            };
            if !step_ok {
                return false;
            }
            let r = range.trim();
            if r == "*" {
                continue;
            }
            let ok = if let Some((a, b)) = r.split_once('-') {
                a.trim().parse::<u32>().map(|x| x <= max).unwrap_or(false)
                    && b.trim().parse::<u32>().map(|x| x <= max).unwrap_or(false)
            } else {
                r.parse::<u32>().map(|x| x <= max).unwrap_or(false)
            };
            if !ok {
                return false;
            }
        }
    }
    true
}

/// 解析 "YYYY-MM-DD HH:MM" 为本地分钟序号
pub fn parse_at(s: &str) -> Option<i64> {
    let s = s.trim();
    let (date, time) = s.split_once(' ')?;
    let mut d = date.split('-');
    let y = d.next()?.parse::<i64>().ok()?;
    let m = d.next()?.parse::<u32>().ok()?;
    let day = d.next()?.parse::<u32>().ok()?;
    let mut t = time.split(':');
    let hh = t.next()?.parse::<u32>().ok()?;
    let mm = t.next()?.parse::<u32>().ok()?;
    if m == 0 || m > 12 || day == 0 || day > 31 || hh > 23 || mm > 59 {
        return None;
    }
    Some(civil_to_days(y, m, day) * 1440 + hh as i64 * 60 + mm as i64)
}

/// 到点判定。`last_key` 用于防止同一分钟重复触发。
pub fn due(t: &Timing, lt: &LocalTime, last_key: &str, last_run: u64) -> bool {
    let key = lt.key();
    match t.kind.as_str() {
        "every" => {
            if last_run == 0 {
                return true;
            }
            let every_ms = (t.minutes.max(1) as u64) * 60_000;
            now_ms().saturating_sub(last_run) >= every_ms
        }
        "daily" => lt.hour == t.hour && lt.minute == t.minute && last_key != key,
        "weekly" => {
            lt.weekday == t.weekday.min(6)
                && lt.hour == t.hour
                && lt.minute == t.minute
                && last_key != key
        }
        "cron" => cron_match(&t.cron, lt) && last_key != key,
        "once" => match parse_at(&t.at) {
            Some(at) => last_run == 0 && lt.minute_index >= at,
            None => false,
        },
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lt(y: i64, m: u32, d: u32, hh: u32, mm: u32) -> LocalTime {
        let days = civil_to_days(y, m, d);
        LocalTime {
            year: y,
            month: m,
            day: d,
            hour: hh,
            minute: mm,
            weekday: ((days + 3).rem_euclid(7)) as u32,
            minute_index: days * 1440 + hh as i64 * 60 + mm as i64,
        }
    }

    #[test]
    fn date_roundtrip() {
        for (y, m, d) in [(2026, 11, 28), (2024, 2, 29), (1970, 1, 1), (1999, 12, 31)] {
            let days = civil_to_days(y, m, d);
            assert_eq!(days_to_civil(days), (y, m, d));
        }
        // 2026-11-28 是周六（周一=0 → 5）
        assert_eq!(lt(2026, 11, 28, 0, 0).weekday, 5);
    }

    #[test]
    fn cron_common_patterns() {
        let sat = lt(2026, 11, 28, 9, 30);
        assert!(cron_match("30 9 * * *", &sat));
        assert!(cron_match("*/15 * * * *", &sat));
        assert!(cron_match("0-45/15 9 * * 6", &sat)); // 周六 cron=6
        assert!(!cron_match("31 9 * * *", &sat));
        assert!(!cron_match("30 9 * * 1-5", &sat));
        assert!(cron_match("30 9 * * *", &lt(2026, 11, 28, 9, 30)));
    }

    #[test]
    fn cron_validation() {
        assert!(valid_cron("0 9 * * *"));
        assert!(valid_cron("*/30 9-18 * * 1-5"));
        assert!(!valid_cron("0 9 * *"));
        assert!(!valid_cron("61 9 * * *"));
        assert!(!valid_cron("abc 9 * * *"));
    }

    #[test]
    fn due_daily_and_once() {
        let t = Timing {
            kind: "daily".into(),
            hour: 9,
            minute: 30,
            ..Default::default()
        };
        let now = lt(2026, 11, 28, 9, 30);
        assert!(due(&t, &now, "", 0));
        assert!(!due(&t, &now, &now.key(), 1));
        assert!(!due(&t, &lt(2026, 11, 28, 9, 31), "", 0));

        let once = Timing {
            kind: "once".into(),
            at: "2026-11-28 09:00".into(),
            ..Default::default()
        };
        assert!(due(&once, &now, "", 0));
        assert!(!due(&once, &lt(2026, 11, 28, 8, 59), "", 0));
        assert!(!due(&once, &now, "", 1));
    }

    #[test]
    fn due_every() {
        let t = Timing {
            kind: "every".into(),
            minutes: 30,
            ..Default::default()
        };
        let now = lt(2026, 11, 28, 12, 0);
        assert!(!due(&t, &now, "", now_ms()));
        assert!(due(&t, &now, "", now_ms() - 31 * 60_000));
        assert!(due(&t, &now, "", 0));
    }

    #[test]
    fn schedule_serde() {
        let s = Schedule {
            id: "x".into(),
            name: "晨报".into(),
            prompt: "总结今天的计划".into(),
            model: String::new(),
            enabled: true,
            timing: Timing::default(),
            last_run: 0,
            last_key: String::new(),
            history: vec![RunRec {
                at: 1,
                ok: true,
                note: "已触发".into(),
            }],
        };
        let text = serde_json::to_string(&s).unwrap();
        let back: Schedule = serde_json::from_str(&text).unwrap();
        assert_eq!(back.name, "晨报");
        assert_eq!(back.history.len(), 1);
        // 缺省字段容错
        let mini: Schedule = serde_json::from_str(
            r#"{"id":"a","name":"b","prompt":"c","timing":{"kind":"every"}}"#,
        )
        .unwrap();
        assert!(mini.enabled);
    }
}
