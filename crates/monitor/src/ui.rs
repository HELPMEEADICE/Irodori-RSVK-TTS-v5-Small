use super::*;
use ratatui::layout::Constraint::Percentage;
use ratatui::{
    prelude::*,
    widgets::{Block, BorderType, Paragraph, Sparkline},
};
const BG: Color = Color::Rgb(16, 20, 28);
const DIM: Color = Color::Rgb(133, 153, 185);
const MINT: Color = Color::Rgb(45, 212, 191);
const BLUE: Color = Color::Rgb(96, 165, 250);
const LILAC: Color = Color::Rgb(192, 132, 252);
const WARN: Color = Color::Rgb(251, 191, 36);
fn panel(frame: &mut Frame, rect: Rect, title: &str, color: Color) -> Rect {
    let block = Block::bordered()
        .border_type(BorderType::Rounded)
        .border_style(Style::new().fg(Color::Rgb(58, 75, 100)))
        .title(format!(" {title} ").fg(color).bold());
    let inner = block.inner(rect);
    frame.render_widget(block, rect);
    inner
}
fn label(v: &Value) -> String {
    v.as_str()
        .unwrap_or("—")
        .chars()
        .filter(|c| !c.is_control())
        .take(36)
        .collect::<String>()
        .to_uppercase()
}
fn mib(v: &Value) -> String {
    if v.is_number() {
        format!("{:.1} MiB", f(v) / 1048576.)
    } else {
        "—".into()
    }
}
fn time(ms: u64) -> String {
    format!(
        "{:02}:{:02}:{:02}",
        ms / 3600000,
        ms / 60000 % 60,
        ms / 1000 % 60
    )
}
fn bar(ratio: f64, width: usize) -> String {
    let fill = (ratio.clamp(0., 1.) * width as f64).round() as usize;
    format!("{}{}", "━".repeat(fill), "·".repeat(width - fill))
}
fn metric(key: &str, value: String, c: Color) -> Line<'static> {
    Line::from(vec![format!("  {key:<17}").fg(DIM), value.fg(c).bold()])
}
fn rtf(row: &Value) -> f64 {
    f(&row["total_ms"]) * 48. / f(&row["samples"]).max(1.)
}
impl App {
    fn tr<'a>(&self, en: &'a str, zh: &'a str) -> &'a str {
        if self.zh { zh } else { en }
    }
}
pub(super) fn draw(frame: &mut Frame, a: &App, o: &Options) {
    let area = frame.area();
    frame.render_widget(Block::new().bg(BG).fg(Color::Rgb(216, 226, 240)), area);
    if area.width < 76 || area.height < 22 {
        frame.render_widget(
            Paragraph::new(a.tr(
                " Resize to 76 × 22  ·  Q quit",
                " 请调整至 76 × 22  ·  Q 退出",
            ))
            .fg(WARN),
            area,
        );
        return;
    }
    let d = &a.data;
    let [head, meta, main, foot] = Layout::vertical([1, 1, area.height - 3, 1]).areas(area);
    let (status, color) = if a.paused {
        (a.tr("PAUSED", "暂停"), WARN)
    } else if !a.error.is_empty() {
        (a.tr("OFFLINE", "离线"), Color::LightRed)
    } else if d.is_null() {
        (a.tr("CONNECTING", "连接中"), DIM)
    } else if d["inference_busy"] == true {
        (a.tr("RUNNING", "推理中"), MINT)
    } else {
        (a.tr("IDLE", "空闲"), MINT)
    };
    frame.render_widget(
        Line::from(vec![
            "  ◈ IRODORI ".fg(MINT).bold(),
            " /  TTS MONITOR     ".fg(DIM),
            format!("● {status}    ").fg(color).bold(),
            if o.launch {
                format!("IPC  {}", d["listen"].as_str().unwrap_or("…")).fg(DIM)
            } else {
                o.url.clone().fg(DIM)
            },
        ]),
        head,
    );
    frame.render_widget(
        Line::from(a.tr(
            "  1 Overview    2 History    3 Device     P Pause   R Retry   ? Help   Q Quit",
            "  1 总览    2 历史    3 设备     P 暂停    R 刷新    ? 帮助    Q 退出",
        ))
        .fg(DIM),
        foot,
    );
    if a.help || d.is_null() || !a.error.is_empty() {
        let inside = panel(frame, main, "IRODORI", MINT);
        let msg = if a.help {
            a.tr("1–3   Switch view\n↑ ↓   Browse history   ·   Home   Latest\nP     Pause polling    ·   R      Refresh\nEsc   Close help       ·   Q      Quit\n\nSpeed = audio duration / inference time\nHistory time is relative to service start.\nQueue chart shows the last 60 polls.","1–3   切换页面\n↑ ↓   浏览历史    Home 返回最新\nP     暂停轮询    R    刷新\nEsc   关闭帮助    Q    退出\n\n倍率 = 音频时长 / 推理时间\n历史时间从服务启动起算。队列图显示最近 60 次采样。").to_string()
        } else if o.launch && a.error.is_empty() {
            a.tr(
                "Starting local service…   Q stops both processes",
                "正在启动本地服务…   Q 同时退出服务和监控",
            )
            .to_owned()
        } else {
            format!(
                "{}\n\n{}",
                a.tr(
                    "Waiting for /monitor · automatic retry",
                    "等待 /monitor 接口 · 自动重连"
                ),
                a.error
            )
        };
        frame.render_widget(Paragraph::new(format!("\n\n{msg}")).centered(), inside);
        return;
    }
    frame.render_widget(
        Line::from(format!(
            "  {} #{}   {}   {} · {}   {} Hz    ↑ {}",
            label(&d["backend"]),
            n(&d["device"]),
            label(&d["dtype"]),
            label(&d["codec_math"]),
            label(&d["decoder_tf32_scope"]),
            n(&d["sample_rate"]),
            time(n(&d["uptime_ms"]))
        ))
        .fg(DIM),
        meta,
    );
    match a.page {
        1 => history(frame, main, a),
        2 => device(frame, main, a),
        _ => overview(frame, main, a),
    }
}
fn overview(frame: &mut Frame, area: Rect, a: &App) {
    let d = &a.data;
    let l = &d["last"];
    let m = &d["memory"];
    let [top, mid, bottom] = Layout::vertical([
        Constraint::Length(6),
        Constraint::Min(6),
        Constraint::Length(7),
    ])
    .areas(area);
    let [left, right] = Layout::horizontal([Percentage(50), Percentage(50)]).areas(top);
    let inside = panel(frame, left, a.tr("01  INFERENCE", "01  最近成功推理"), MINT);
    let rate = rtf(l);
    if rate > 0. {
        frame.render_widget(
            Paragraph::new(vec![
                format!("  {:.2}×     RTF {:.4}", 1. / rate, rate)
                    .fg(MINT)
                    .bold()
                    .into(),
                Line::raw(""),
                Line::raw(format!(
                    "  {:.1} ms    {:.2} s  ·  {} steps",
                    f(&l["total_ms"]),
                    f(&l["samples"]) / 48000.,
                    n(&l["steps"])
                )),
            ]),
            inside,
        );
    } else {
        frame.render_widget(
            Paragraph::new(a.tr("  Awaiting first result", "  等待首次推理结果")).fg(DIM),
            inside,
        );
    }
    let inside = panel(frame, right, a.tr("02  SERVICE", "02  服务"), BLUE);
    let failed = n(&d["failed"]);
    frame.render_widget(
        Paragraph::new(vec![
            metric(a.tr("Waiting", "等待"), a.waiting().to_string(), BLUE),
            metric(
                a.tr("Finished", "结束"),
                n(&d["jobs_finished"]).to_string(),
                MINT,
            ),
            metric(
                a.tr("Failed", "失败"),
                failed.to_string(),
                if failed > 0 { WARN } else { DIM },
            ),
        ]),
        inside,
    );
    let [left, right] = Layout::horizontal([Percentage(50), Percentage(50)]).areas(mid);
    let inside = panel(
        frame,
        left,
        a.tr("03  SPEED ×  /  LAST JOBS", "03  近期任务倍率"),
        MINT,
    );
    let [chart, queue] =
        Layout::vertical([Constraint::Min(2), Constraint::Length(2)]).areas(inside);
    let mut values: Vec<_> = a
        .rows
        .iter()
        .rev()
        .take(chart.width as usize)
        .map(|r| {
            if rtf(r) > 0. {
                (100. / rtf(r)) as u64
            } else {
                0
            }
        })
        .collect();
    values.resize(chart.width as usize, 0);
    values.reverse();
    frame.render_widget(Sparkline::default().data(&values).fg(MINT), chart);
    let [name, plot] = Layout::horizontal([10, queue.width - 10]).areas(queue);
    frame.render_widget(Paragraph::new(a.tr("  Queue", "  队列")).fg(DIM), name);
    let mut q: Vec<_> = a
        .queue
        .iter()
        .rev()
        .take(plot.width as usize)
        .copied()
        .collect();
    q.resize(plot.width as usize, 0);
    q.reverse();
    frame.render_widget(Sparkline::default().data(&q).fg(BLUE), plot);
    let inside = panel(frame, right, a.tr("04  MEMORY", "04  显存与内存"), LILAC);
    let ratio = f(&m["active"]) / f(&m["reserved"]).max(1.);
    frame.render_widget(
        Paragraph::new(vec![
            Line::raw(format!(
                "  Pool  {:.0} / {:.0} MiB",
                f(&m["active"]) / 1048576.,
                f(&m["reserved"]) / 1048576.
            )),
            Line::from(format!(
                "  {}  {:.1}%",
                bar(ratio, inside.width as usize - 12),
                ratio * 100.
            ))
            .fg(LILAC),
            metric("Driver", mib(&d["usage_budget"][0]), BLUE),
            metric("Host RSS", mib(&d["host"]["rss"]), DIM),
        ]),
        inside,
    );
    let inside = panel(
        frame,
        bottom,
        a.tr("05  LAST SUCCESS  /  STAGES", "05  最近成功推理分段耗时"),
        BLUE,
    );
    if l.is_null() {
        return;
    }
    let mut lines = vec![];
    for (name, key, c) in [
        ("Prepare", "prepare_ms", DIM),
        ("RF / Flow", "sample_ms", BLUE),
        ("DACVAE", "decode_ms", LILAC),
    ] {
        let ms = f(&l[key]);
        let share = ms / f(&l["total_ms"]).max(0.001);
        lines.push(Line::from(vec![
            format!("  {name:<12}").fg(DIM),
            bar(share, inside.width as usize - 40).fg(c),
            format!(" {ms:>10.2} ms  {:>6.2}%", share * 100.).fg(c),
        ]));
    }
    lines.push(Line::raw(""));
    lines.push(
        Line::from(format!(
            "  Frames {}   Seed {}   Tile {}   Ref {}   Samples {}",
            n(&l["frames"]),
            n(&l["seed"]),
            n(&l["tile"]),
            if l["reference_hit"] == true {
                "HIT"
            } else {
                "—"
            },
            n(&l["samples"])
        ))
        .fg(DIM),
    );
    frame.render_widget(Paragraph::new(lines), inside);
}

fn history(frame: &mut Frame, area: Rect, a: &App) {
    let inside = panel(
        frame,
        area,
        a.tr(
            "02  HISTORY    ↑ ↓  /  HOME",
            "02  历史记录    ↑ ↓  /  HOME",
        ),
        MINT,
    );
    let mut rates: Vec<_> = a.rows.iter().map(rtf).filter(|r| *r > 0.).collect();
    rates.sort_by(f64::total_cmp);
    let mut lines = vec![];
    if !rates.is_empty() {
        lines.push(
            Line::from(format!(
                "  {} / 256    RTF  P50 {:.4}    P95 {:.4}    Best {:.2}×",
                rates.len(),
                rates[(rates.len() - 1) / 2],
                rates[(rates.len() * 95).div_ceil(100) - 1],
                1. / rates[0]
            ))
            .fg(MINT),
        );
    }
    lines.push(Line::raw(""));
    lines.push(
        Line::from("  UPTIME        ID    AUDIO    TOTAL    SPEED     RTF    FLOW  DECODE  REF")
            .fg(DIM),
    );
    for r in a
        .rows
        .iter()
        .rev()
        .skip(a.offset)
        .take(inside.height as usize - lines.len())
    {
        let id = format!("  {} {:>7}", time(n(&r["at_ms"])), n(&r["id"]));
        if r["ok"] != true || rtf(r) == 0. {
            lines.push(Line::from(format!("{id}    FAILED")).fg(WARN));
            continue;
        }
        lines.push(Line::raw(format!(
            "{id} {:>7.2}s {:>6.0}ms {:>7.2}× {:>7.4} {:>6.0} {:>7.0}  {}",
            f(&r["samples"]) / 48000.,
            f(&r["total_ms"]),
            1. / rtf(r),
            rtf(r),
            f(&r["sample_ms"]),
            f(&r["decode_ms"]),
            if r["reference_hit"] == true {
                "HIT"
            } else {
                "—"
            }
        )));
    }
    frame.render_widget(Paragraph::new(lines), inside);
}
fn device(frame: &mut Frame, area: Rect, a: &App) {
    let d = &a.data;
    let m = &d["memory"];
    let l = &d["last"];
    let [left, right] = Layout::horizontal([Percentage(50), Percentage(50)]).areas(area);
    let inside = panel(frame, left, a.tr("03  DEVICE", "03  设备"), BLUE);
    frame.render_widget(
        Paragraph::new(vec![
            metric("Backend", label(&d["backend"]), MINT),
            metric("Model", label(&d["dtype"]), BLUE),
            metric("Codec storage", label(&d["codec"]), BLUE),
            metric("Decoder math", label(&d["codec_math"]), LILAC),
            metric("TF32 scope", label(&d["decoder_tf32_scope"]), LILAC),
            metric("Setup", format!("{:.1} ms", f(&d["setup_ms"])), DIM),
            Line::raw(""),
            metric("Last H2D", mib(&l["h2d"]), BLUE),
            metric("Last D2H", mib(&l["d2h"]), BLUE),
            metric(
                "New allocations",
                l["allocations"]
                    .as_u64()
                    .map_or("—".into(), |v| v.to_string()),
                MINT,
            ),
        ]),
        inside,
    );
    let inside = panel(frame, right, a.tr("MEMORY ACCOUNTING", "内存统计"), LILAC);
    frame.render_widget(
        Paragraph::new(vec![
            metric("Pool active", mib(&m["active"]), MINT),
            metric("Pool reserved", mib(&m["reserved"]), LILAC),
            metric("Active peak", mib(&m["peak"]), BLUE),
            metric("Reserved peak", mib(&m["reserved_peak"]), BLUE),
            metric("Scratch peak", mib(&m["decode_scratch_peak"]), DIM),
            Line::raw(""),
            metric("Driver usage", mib(&d["usage_budget"][0]), BLUE),
            metric("Driver budget", mib(&d["usage_budget"][1]), BLUE),
            metric("Host RSS", mib(&d["host"]["rss"]), DIM),
            metric("Host peak", mib(&d["host"]["peak_rss"]), DIM),
        ]),
        inside,
    );
}
