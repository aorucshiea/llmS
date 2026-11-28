//! 视觉系统：按 llama.cpp WebUI 的「Llama UI — Matte Glass」规范实现。
//!
//! 原则：页面只有中性灰；颜色只用于状态；平面填充 + 细边 + 轻阴影；
//! 圆角、字号、间距都取自同一套尺度。

use eframe::egui;
use egui::{
    Color32, CornerRadius, FontFamily, FontId, Pos2, Rect, Shape, Stroke, StrokeKind, Vec2,
};
use std::sync::Arc;

#[derive(Clone, Copy)]
pub struct Pal {
    pub page: Color32,
    pub sidebar: Color32,
    pub surface: Color32,
    pub raised: Color32,
    pub field: Color32,
    pub bubble: Color32,
    pub code: Color32,
    pub text: Color32,
    pub soft: Color32,
    pub muted: Color32,
    pub dim: Color32,
    pub line: Color32,
    pub line_soft: Color32,
    pub edge: Color32,
    pub hover: Color32,
    pub selected: Color32,
    pub primary: Color32,
    pub on_primary: Color32,
    pub success: Color32,
    pub warning: Color32,
    pub danger: Color32,
    pub info: Color32,
    pub overlay: Color32,
    pub shadow: Color32,
}

fn c(r: u8, g: u8, b: u8) -> Color32 {
    Color32::from_rgb(r, g, b)
}

fn ca(r: u8, g: u8, b: u8, a: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(r, g, b, a)
}

pub fn palette(dark: bool) -> Pal {
    if dark {
        Pal {
            page: c(13, 13, 13),
            sidebar: c(28, 28, 28),
            surface: c(32, 32, 32),
            raised: c(22, 22, 22),
            field: c(35, 35, 35),
            bubble: c(24, 24, 24),
            code: c(26, 26, 26),
            text: c(250, 250, 250),
            soft: ca(250, 250, 250, 178),
            muted: c(163, 163, 163),
            dim: c(115, 115, 115),
            line: ca(255, 255, 255, 46),
            line_soft: ca(255, 255, 255, 20),
            edge: ca(255, 255, 255, 15),
            hover: ca(255, 255, 255, 16),
            selected: ca(255, 255, 255, 14),
            primary: c(229, 229, 229),
            on_primary: c(23, 23, 23),
            success: c(74, 222, 128),
            warning: c(251, 191, 36),
            danger: c(248, 113, 113),
            info: c(96, 165, 250),
            overlay: ca(0, 0, 0, 150),
            shadow: ca(0, 0, 0, 110),
        }
    } else {
        Pal {
            page: c(250, 250, 250),
            sidebar: c(249, 249, 249),
            surface: c(249, 249, 249),
            raised: c(255, 255, 255),
            field: c(255, 255, 255),
            bubble: c(243, 243, 243),
            code: c(245, 245, 245),
            text: c(10, 10, 10),
            soft: ca(10, 10, 10, 178),
            muted: c(115, 115, 115),
            dim: c(163, 163, 163),
            line: c(212, 212, 212),
            line_soft: c(229, 229, 229),
            edge: c(229, 229, 229),
            hover: ca(0, 0, 0, 10),
            selected: ca(0, 0, 0, 14),
            primary: c(23, 23, 23),
            on_primary: c(250, 250, 250),
            success: c(22, 163, 74),
            warning: c(180, 83, 9),
            danger: c(220, 38, 38),
            info: c(37, 99, 235),
            overlay: ca(0, 0, 0, 102),
            shadow: ca(0, 0, 0, 32),
        }
    }
}

pub fn mix(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    Color32::from_rgba_unmultiplied(
        (a.r() as f32 + (b.r() as f32 - a.r() as f32) * t) as u8,
        (a.g() as f32 + (b.g() as f32 - a.g() as f32) * t) as u8,
        (a.b() as f32 + (b.b() as f32 - a.b() as f32) * t) as u8,
        (a.a() as f32 + (b.a() as f32 - a.a() as f32) * t) as u8,
    )
}

pub fn alpha(color: Color32, a: f32) -> Color32 {
    Color32::from_rgba_unmultiplied(
        color.r(),
        color.g(),
        color.b(),
        (color.a() as f32 * a.clamp(0.0, 1.0)) as u8,
    )
}

pub fn row_fill(p: &Pal) -> Color32 {
    mix(p.page, p.text, 0.10)
}

pub fn hover_fill(base: Color32, p: &Pal, t: f32) -> Color32 {
    mix(base, p.text, 0.05 * t.clamp(0.0, 1.0))
}

pub fn soft_shadow(p: &Pal) -> egui::epaint::Shadow {    egui::epaint::Shadow {
        offset: [0, 10],
        blur: 28,
        spread: 0,
        color: p.shadow,
    }
}

// ---------------------------------------------------------------------------
// 字体与全局样式
// ---------------------------------------------------------------------------

fn font_bytes(name: &str) -> Option<Vec<u8>> {
    std::fs::read(format!(r"C:\Windows\Fonts\{name}")).ok()
}

fn add_font(
    fonts: &mut egui::FontDefinitions,
    key: &str,
    file: &str,
    list: &mut Vec<String>,
) {
    if let Some(bytes) = font_bytes(file) {
        fonts
            .font_data
            .insert(key.to_string(), Arc::new(egui::FontData::from_owned(bytes)));
        list.push(key.to_string());
    }
}

pub fn install_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    let mut ui = Vec::new();
    let mut sb = Vec::new();
    let mut mono = Vec::new();

    add_font(&mut fonts, "ui", "SegUIVar.ttf", &mut ui);
    if ui.is_empty() {
        add_font(&mut fonts, "ui", "segoeui.ttf", &mut ui);
    }
    add_font(&mut fonts, "cjk", "msyh.ttc", &mut ui);
    add_font(&mut fonts, "emoji", "seguiemj.ttf", &mut ui);

    add_font(&mut fonts, "sb", "seguisb.ttf", &mut sb);
    add_font(&mut fonts, "cjk-sb", "msyhbd.ttc", &mut sb);
    add_font(&mut fonts, "emoji-sb", "seguiemj.ttf", &mut sb);

    add_font(&mut fonts, "mono", "CascadiaMono.ttf", &mut mono);
    if mono.is_empty() {
        add_font(&mut fonts, "mono", "consola.ttf", &mut mono);
    }
    add_font(&mut fonts, "cjk-mono", "msyh.ttc", &mut mono);
    add_font(&mut fonts, "emoji-mono", "seguiemj.ttf", &mut mono);

    for e in ["NotoEmoji-Regular", "emoji-icon-font"] {
        if fonts.font_data.contains_key(e) {
            ui.push(e.to_string());
            sb.push(e.to_string());
            mono.push(e.to_string());
        }
    }
    if !ui.is_empty() {
        fonts.families.insert(egui::FontFamily::Proportional, ui);
    }
    if !sb.is_empty() {
        fonts
            .families
            .insert(egui::FontFamily::Name("semibold".into()), sb);
    }
    if !mono.is_empty() {
        fonts.families.insert(egui::FontFamily::Monospace, mono);
    }
    ctx.set_fonts(fonts);
}

pub fn semibold() -> FontFamily {
    FontFamily::Name("semibold".into())
}

pub fn font_sb(size: f32) -> FontId {
    FontId::new(size, semibold())
}

pub fn apply_style(ctx: &egui::Context, dark: bool) -> Pal {
    let p = palette(dark);
    let mut style = (*ctx.style()).clone();

    use egui::TextStyle;
    style.text_styles = [
        (TextStyle::Small, FontId::new(12.0, FontFamily::Proportional)),
        (TextStyle::Body, FontId::new(16.0, FontFamily::Proportional)),
        (TextStyle::Button, FontId::new(14.0, FontFamily::Proportional)),
        (TextStyle::Heading, font_sb(24.0)),
        (TextStyle::Monospace, FontId::new(14.0, FontFamily::Monospace)),
    ]
    .into();

    let mut v = if dark {
        egui::Visuals::dark()
    } else {
        egui::Visuals::light()
    };
    v.panel_fill = p.page;
    v.window_fill = p.raised;
    v.extreme_bg_color = p.field;
    v.faint_bg_color = p.hover;
    v.window_stroke = Stroke::new(1.0_f32, p.edge);
    v.window_corner_radius = CornerRadius::same(10);
    v.menu_corner_radius = CornerRadius::same(10);
    v.window_shadow = soft_shadow(&p);
    v.popup_shadow = soft_shadow(&p);
    v.selection.bg_fill = p.selected;
    v.selection.stroke = Stroke::new(1.0_f32, p.line);
    v.hyperlink_color = p.text;
    v.slider_trailing_fill = true;
    v.striped = false;
    v.override_text_color = Some(p.text);

    let w = &mut v.widgets;
    w.noninteractive.bg_fill = p.surface;
    w.noninteractive.weak_bg_fill = p.surface;
    w.noninteractive.bg_stroke = Stroke::new(1.0_f32, p.edge);
    w.noninteractive.fg_stroke = Stroke::new(1.0_f32, p.text);
    w.noninteractive.corner_radius = CornerRadius::same(8);

    w.inactive.bg_fill = p.field;
    w.inactive.weak_bg_fill = p.field;
    w.inactive.bg_stroke = Stroke::new(1.0_f32, p.edge);
    w.inactive.fg_stroke = Stroke::new(1.0_f32, p.text);
    w.inactive.corner_radius = CornerRadius::same(8);

    w.hovered.bg_fill = p.selected;
    w.hovered.weak_bg_fill = p.selected;
    w.hovered.bg_stroke = Stroke::new(1.0_f32, p.line);
    w.hovered.fg_stroke = Stroke::new(1.0_f32, p.text);
    w.hovered.corner_radius = CornerRadius::same(8);

    w.active.bg_fill = p.selected;
    w.active.weak_bg_fill = p.selected;
    w.active.bg_stroke = Stroke::new(1.0_f32, p.line);
    w.active.fg_stroke = Stroke::new(1.0_f32, p.text);
    w.active.corner_radius = CornerRadius::same(8);

    v.text_cursor.stroke = Stroke::new(1.5_f32, p.text);

    style.visuals = v;
    style.spacing.item_spacing = egui::vec2(8.0, 8.0);
    style.spacing.button_padding = egui::vec2(12.0, 7.0);
    style.spacing.interact_size.y = 36.0;
    style.spacing.menu_margin = egui::Margin::same(6);
    style.spacing.window_margin = egui::Margin::same(16);
    style.spacing.scroll.bar_width = 6.0;
    style.spacing.scroll.floating = true;
    style.spacing.scroll.bar_inner_margin = 4.0;
    style.animation_time = 0.15;
    ctx.set_style(style);
    p
}

// ---------------------------------------------------------------------------
// 图标（16px Lucide 风格，1.5px 描边）
// ---------------------------------------------------------------------------

#[allow(dead_code)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Icon {
    Message,
    Search,
    Settings,
    PanelLeft,
    Plus,
    ArrowUp,
    ArrowDown,
    Stop,
    ChevronDown,
    ChevronRight,
    Copy,
    Check,
    Edit,
    Trash,
    Refresh,
    Image,
    Sun,
    Moon,
    Pin,
    Close,
    Warning,
    List,
    Mail,
    Spark,
    External,
    Sliders,
    Cpu,
    Folder,
    Download,
    Info,
    BookOpen,
    Layers,
}

pub fn icon(p: &egui::Painter, rect: Rect, kind: Icon, color: Color32) {
    let c = rect.center();
    let s = rect.width().min(rect.height()) * 0.5;
    let pt = |x: f32, y: f32| c + egui::vec2(x * s, y * s);
    let st = Stroke::new((s * 0.19).clamp(1.2, 1.8), color);
    let line = |a: (f32, f32), b: (f32, f32)| {
        p.line_segment([pt(a.0, a.1), pt(b.0, b.1)], st);
    };
    let poly = |pts: &[(f32, f32)]| {
        p.add(Shape::line(
            pts.iter().map(|(x, y)| pt(*x, *y)).collect::<Vec<_>>(),
            st,
        ));
    };
    let rounded = |a: (f32, f32), b: (f32, f32), r: u8| {
        p.rect_stroke(
            Rect::from_min_max(pt(a.0, a.1), pt(b.0, b.1)),
            CornerRadius::same(r),
            st,
            StrokeKind::Inside,
        );
    };
    match kind {
        Icon::Message => {
            rounded((-0.58, -0.52), (0.58, 0.36), 3);
            poly(&[(-0.22, 0.36), (-0.22, 0.62), (0.06, 0.36)]);
        }
        Icon::Search => {
            p.circle_stroke(pt(-0.1, -0.1), s * 0.42, st);
            line((0.22, 0.22), (0.6, 0.6));
        }
        Icon::Settings => {
            p.circle_stroke(c, s * 0.26, st);
            for i in 0..8 {
                let a = i as f32 * std::f32::consts::TAU / 8.0;
                let d = Vec2::new(a.cos(), a.sin());
                p.line_segment([c + d * s * 0.4, c + d * s * 0.58], st);
            }
        }
        Icon::PanelLeft => {
            rounded((-0.6, -0.5), (0.6, 0.5), 3);
            line((-0.22, -0.5), (-0.22, 0.5));
        }
        Icon::Plus => {
            line((0.0, -0.5), (0.0, 0.5));
            line((-0.5, 0.0), (0.5, 0.0));
        }
        Icon::ArrowUp => {
            line((0.0, 0.52), (0.0, -0.45));
            poly(&[(-0.34, -0.1), (0.0, -0.45), (0.34, -0.1)]);
        }
        Icon::ArrowDown => {
            line((0.0, -0.52), (0.0, 0.45));
            poly(&[(-0.34, 0.1), (0.0, 0.45), (0.34, 0.1)]);
        }
        Icon::Stop => {
            p.rect_filled(
                Rect::from_min_max(pt(-0.24, -0.24), pt(0.24, 0.24)),
                CornerRadius::same(2),
                color,
            );
        }
        Icon::ChevronDown => poly(&[(-0.36, -0.16), (0.0, 0.2), (0.36, -0.16)]),
        Icon::ChevronRight => poly(&[(-0.16, -0.36), (0.2, 0.0), (-0.16, 0.36)]),
        Icon::Copy => {
            line((-0.1, -0.48), (0.48, -0.48));
            line((0.48, -0.48), (0.48, 0.1));
            rounded((-0.48, -0.1), (0.1, 0.48), 2);
        }
        Icon::Check => poly(&[(-0.5, 0.0), (-0.12, 0.38), (0.52, -0.42)]),
        Icon::Edit => {
            line((-0.4, 0.4), (0.34, -0.34));
            line((-0.52, 0.52), (0.05, 0.52));
            line((0.2, -0.48), (0.46, -0.22));
        }
        Icon::Trash => {
            line((-0.5, -0.4), (0.5, -0.4));
            line((-0.16, -0.56), (0.16, -0.56));
            rounded((-0.36, -0.28), (0.36, 0.52), 2);
            line((-0.12, -0.08), (-0.12, 0.34));
            line((0.12, -0.08), (0.12, 0.34));
        }
        Icon::Refresh => {
            let mut pts = Vec::new();
            for i in 0..=22 {
                let a = -2.5 + 4.3 * i as f32 / 22.0;
                pts.push(c + Vec2::new(a.cos(), a.sin()) * s * 0.52);
            }
            p.add(Shape::line(pts, st));
            line((0.26, -0.52), (0.56, -0.3));
            line((0.56, -0.3), (0.46, -0.04));
        }
        Icon::Image => {
            rounded((-0.6, -0.48), (0.6, 0.48), 2);
            p.circle_filled(pt(-0.26, -0.16), s * 0.09, color);
            poly(&[(-0.48, 0.34), (-0.1, -0.02), (0.16, 0.22), (0.38, 0.0), (0.56, 0.16)]);
        }
        Icon::Sun => {
            p.circle_stroke(c, s * 0.26, st);
            for i in 0..8 {
                let a = i as f32 * std::f32::consts::TAU / 8.0;
                let d = Vec2::new(a.cos(), a.sin());
                p.line_segment([c + d * s * 0.44, c + d * s * 0.62], st);
            }
        }
        Icon::Moon => {
            let mut pts = Vec::new();
            for i in 0..=20 {
                let a = 0.85 + 4.6 * i as f32 / 20.0;
                pts.push(c + Vec2::new(a.cos(), a.sin()) * s * 0.48);
            }
            p.add(Shape::line(pts, st));
        }
        Icon::Pin => poly(&[
            (-0.34, -0.5),
            (0.34, -0.5),
            (0.34, 0.5),
            (0.0, 0.22),
            (-0.34, 0.5),
            (-0.34, -0.5),
        ]),
        Icon::Close => {
            line((-0.42, -0.42), (0.42, 0.42));
            line((0.42, -0.42), (-0.42, 0.42));
        }
        Icon::Warning => {
            poly(&[(0.0, -0.52), (0.56, 0.42), (-0.56, 0.42), (0.0, -0.52)]);
            line((0.0, -0.16), (0.0, 0.14));
            p.circle_filled(pt(0.0, 0.3), s * 0.065, color);
        }
        Icon::List => {
            for y in [-0.4, 0.0, 0.4] {
                p.circle_filled(pt(-0.48, y), s * 0.07, color);
                line((-0.26, y), (0.52, y));
            }
        }
        Icon::Mail => {
            rounded((-0.58, -0.4), (0.58, 0.4), 2);
            poly(&[(-0.54, -0.32), (0.0, 0.1), (0.54, -0.32)]);
        }
        Icon::Spark => {
            p.add(Shape::convex_polygon(
                vec![
                    pt(0.0, -0.56),
                    pt(0.13, -0.13),
                    pt(0.56, 0.0),
                    pt(0.13, 0.13),
                    pt(0.0, 0.56),
                    pt(-0.13, 0.13),
                    pt(-0.56, 0.0),
                    pt(-0.13, -0.13),
                ],
                color,
                Stroke::NONE,
            ));
        }
        Icon::External => {
            line((0.0, 0.0), (0.46, -0.46));
            poly(&[(0.16, -0.48), (0.48, -0.48), (0.48, -0.16)]);
            poly(&[(-0.2, -0.46), (-0.48, -0.46), (-0.48, 0.48), (0.48, 0.48), (0.48, 0.2)]);
        }
        Icon::Sliders => {
            for (y, x) in [(-0.38, -0.16), (0.0, 0.2), (0.38, -0.1)] {
                line((-0.54, y), (0.54, y));
                p.circle_filled(pt(x, y), s * 0.11, color);
            }
        }
        Icon::Cpu => {
            rounded((-0.4, -0.4), (0.4, 0.4), 2);
            rounded((-0.16, -0.16), (0.16, 0.16), 1);
            for d in [-0.52, 0.52] {
                line((d, -0.24), (d, -0.08));
                line((d, 0.08), (d, 0.24));
                line((-0.24, d), (-0.08, d));
                line((0.08, d), (0.24, d));
            }
        }
        Icon::Folder => poly(&[
            (-0.56, -0.38),
            (-0.1, -0.38),
            (0.04, -0.2),
            (0.56, -0.2),
            (0.56, 0.44),
            (-0.56, 0.44),
            (-0.56, -0.38),
        ]),
        Icon::Download => {
            line((0.0, -0.46), (0.0, 0.26));
            poly(&[(-0.3, -0.02), (0.0, 0.28), (0.3, -0.02)]);
            line((-0.5, 0.48), (0.5, 0.48));
        }
        Icon::Info => {
            p.circle_stroke(c, s * 0.48, st);
            line((0.0, 0.06), (0.0, 0.34));
            p.circle_filled(pt(0.0, -0.28), s * 0.07, color);
        }
        Icon::BookOpen => {
            poly(&[(-0.56, -0.42), (-0.06, -0.32), (-0.06, 0.44), (-0.56, 0.34), (-0.56, -0.42)]);
            poly(&[(0.06, -0.32), (0.56, -0.42), (0.56, 0.34), (0.06, 0.44), (0.06, -0.32)]);
        }
        Icon::Layers => {
            poly(&[(-0.5, -0.1), (0.0, -0.36), (0.5, -0.1), (0.0, 0.16), (-0.5, -0.1)]);
            poly(&[(-0.5, 0.18), (0.0, 0.44), (0.5, 0.18)]);
        }
    }
}

/// llama.cpp 的斜切 L 标。
pub fn mark(p: &egui::Painter, rect: Rect, color: Color32) {
    let pt = |x: f32, y: f32| rect.min + egui::vec2(x * rect.width(), y * rect.height());
    p.add(Shape::convex_polygon(
        vec![pt(0.18, 0.12), pt(0.58, 0.12), pt(0.36, 0.52), pt(0.0, 0.52)],
        color,
        Stroke::NONE,
    ));
    p.add(Shape::convex_polygon(
        vec![pt(0.08, 0.6), pt(0.64, 0.6), pt(0.52, 0.8), pt(0.0, 0.8)],
        color,
        Stroke::NONE,
    ));
}

#[allow(dead_code)]
pub fn ring(
    p: &egui::Painter,
    center: Pos2,
    radius: f32,
    width: f32,
    frac: f32,
    bg: Color32,
    fg: Color32,
) {
    p.circle_stroke(center, radius, Stroke::new(width, bg));
    let frac = frac.clamp(0.0, 1.0);
    if frac > 0.001 {
        let start = -std::f32::consts::FRAC_PI_2;
        let end = start + frac * std::f32::consts::TAU;
        let mut pts = Vec::new();
        for i in 0..=32 {
            let a = start + (end - start) * i as f32 / 32.0;
            pts.push(center + Vec2::new(a.cos(), a.sin()) * radius);
        }
        p.add(Shape::line(pts, Stroke::new(width, fg)));
    }
}

pub fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let t: String = s.chars().take(max.saturating_sub(1)).collect();
        format!("{t}…")
    }
}

pub fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[allow(dead_code)]
pub fn ago(ms: u64) -> String {
    let now = now_ms();
    if ms == 0 || ms > now {
        return "刚刚".to_string();
    }
    let secs = (now - ms) / 1000;
    if secs < 60 {
        "刚刚".to_string()
    } else if secs < 3600 {
        format!("{} 分钟前", secs / 60)
    } else if secs < 86400 {
        format!("{} 小时前", secs / 3600)
    } else {
        let days = secs / 86400;
        if days == 1 {
            "昨天".to_string()
        } else if days < 30 {
            format!("{days} 天前")
        } else {
            format!("{} 个月前", (days / 30).max(1))
        }
    }
}

// ---------------------------------------------------------------------------
// Windows 窗口外观
// ---------------------------------------------------------------------------

#[cfg(windows)]
#[link(name = "user32")]
extern "system" {
    fn FindWindowW(class: *const u16, title: *const u16) -> isize;
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryW(name: *const u16) -> isize;
    fn GetProcAddress(module: isize, name: *const u8) -> *const core::ffi::c_void;
}

#[cfg(windows)]
pub fn native_caption(dark: bool, p: &Pal) -> bool {
    use std::os::windows::ffi::OsStrExt;
    let wide = |s: &str| -> Vec<u16> {
        std::ffi::OsStr::new(s)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect()
    };
    unsafe {
        let title = wide("llmS");
        let hwnd = FindWindowW(std::ptr::null(), title.as_ptr());
        if hwnd == 0 {
            return false;
        }
        let lib = LoadLibraryW(wide("dwmapi.dll").as_ptr());
        if lib == 0 {
            return false;
        }
        let proc = GetProcAddress(lib, b"DwmSetWindowAttribute\0".as_ptr());
        if proc.is_null() {
            return false;
        }
        let set_attr: unsafe extern "system" fn(
            isize,
            u32,
            *const core::ffi::c_void,
            u32,
        ) -> i32 = std::mem::transmute(proc);
        let cref = |col: Color32| -> u32 {
            (col.b() as u32) << 16 | (col.g() as u32) << 8 | col.r() as u32
        };
        let on: i32 = if dark { 1 } else { 0 };
        let set = |attr: u32, value: &u32| {
            set_attr(hwnd, attr, value as *const u32 as *const core::ffi::c_void, 4);
        };
        set_attr(hwnd, 20, &on as *const i32 as *const core::ffi::c_void, 4);
        set_attr(hwnd, 19, &on as *const i32 as *const core::ffi::c_void, 4);
        set(35, &cref(p.page));
        set(36, &cref(p.text));
        set(34, &cref(p.page));
        set(33, &2u32);
        true
    }
}

#[cfg(not(windows))]
pub fn native_caption(_dark: bool, _p: &Pal) -> bool {
    true
}

pub fn app_icon() -> egui::viewport::IconData {
    let n = 64usize;
    let mut rgba = vec![0u8; n * n * 4];
    for y in 0..n {
        for x in 0..n {
            let mut acc = [0f32; 3];
            let mut cov = 0f32;
            for sy in 0..2 {
                for sx in 0..2 {
                    let px = x as f32 + (sx as f32 + 0.5) * 0.5;
                    let py = y as f32 + (sy as f32 + 0.5) * 0.5;
                    if rounded_rect_contains(px, py, 2.0, 2.0, 62.0, 62.0, 14.0) {
                        cov += 1.0;
                        let in_top = point_in_quad(
                            px, py,
                            (0.18 * 60.0 + 2.0, 0.12 * 60.0 + 2.0),
                            (0.58 * 60.0 + 2.0, 0.12 * 60.0 + 2.0),
                            (0.36 * 60.0 + 2.0, 0.52 * 60.0 + 2.0),
                            (0.0 * 60.0 + 2.0, 0.52 * 60.0 + 2.0),
                        );
                        let in_bottom = point_in_quad(
                            px, py,
                            (0.08 * 60.0 + 2.0, 0.6 * 60.0 + 2.0),
                            (0.64 * 60.0 + 2.0, 0.6 * 60.0 + 2.0),
                            (0.52 * 60.0 + 2.0, 0.8 * 60.0 + 2.0),
                            (0.0 * 60.0 + 2.0, 0.8 * 60.0 + 2.0),
                        );
                        if in_top || in_bottom {
                            acc[0] += 250.0;
                            acc[1] += 250.0;
                            acc[2] += 250.0;
                        } else {
                            acc[0] += 17.0;
                            acc[1] += 17.0;
                            acc[2] += 17.0;
                        }
                    }
                }
            }
            let a = (cov / 4.0 * 255.0) as u8;
            if cov > 0.0 {
                acc[0] /= cov;
                acc[1] /= cov;
                acc[2] /= cov;
            }
            let i = (y * n + x) * 4;
            rgba[i] = acc[0] as u8;
            rgba[i + 1] = acc[1] as u8;
            rgba[i + 2] = acc[2] as u8;
            rgba[i + 3] = a;
        }
    }
    egui::viewport::IconData {
        rgba,
        width: n as u32,
        height: n as u32,
    }
}

fn point_in_quad(px: f32, py: f32, a: (f32, f32), b: (f32, f32), c: (f32, f32), d: (f32, f32)) -> bool {
    let cross = |p: (f32, f32), q: (f32, f32), r: (f32, f32)| {
        (q.0 - p.0) * (r.1 - p.1) - (q.1 - p.1) * (r.0 - p.0)
    };
    let p = (px, py);
    let c1 = cross(a, b, p);
    let c2 = cross(b, c, p);
    let c3 = cross(c, d, p);
    let c4 = cross(d, a, p);
    (c1 >= 0.0 && c2 >= 0.0 && c3 >= 0.0 && c4 >= 0.0)
        || (c1 <= 0.0 && c2 <= 0.0 && c3 <= 0.0 && c4 <= 0.0)
}

fn rounded_rect_contains(px: f32, py: f32, x0: f32, y0: f32, x1: f32, y1: f32, r: f32) -> bool {
    if px < x0 || px > x1 || py < y0 || py > y1 {
        return false;
    }
    let cx = px.clamp(x0 + r, x1 - r);
    let cy = py.clamp(y0 + r, y1 - r);
    let dx = px - cx;
    let dy = py - cy;
    dx * dx + dy * dy <= r * r
}
