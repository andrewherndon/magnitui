//! Rendering: the chart, the run table, and the status line.

use crate::app::{App, Mode};
use crate::events::Point;
use crate::store::ema;
use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::symbols::Marker;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Axis, Block, Chart, Dataset, GraphType, Paragraph, Row, Table};

/// Colours are assigned by a run's position in the full (unfiltered) run list so
/// a run keeps its colour when the filter changes. Indexed rather than RGB —
/// 256-colour is what actually survives an SSH session inside tmux.
const PALETTE: [Color; 10] = [
    Color::Indexed(51),  // cyan
    Color::Indexed(46),  // green
    Color::Indexed(213), // pink
    Color::Indexed(208), // orange
    Color::Indexed(141), // purple
    Color::Indexed(226), // yellow
    Color::Indexed(39),  // blue
    Color::Indexed(203), // red
    Color::Indexed(120), // light green
    Color::Indexed(180), // tan
];

struct RunView {
    name: String,
    color: Color,
    visible: bool,
    /// Smoothed, zoom-windowed, decimated points ready for the chart.
    data: Vec<(f64, f64)>,
    latest: Option<Point>,
    smoothed_latest: Option<f64>,
    elapsed_hours: f64,
}

pub fn draw(frame: &mut Frame, app: &App) {
    let area = frame.area();
    let runs = app.filtered_runs();

    // Table gets one row per run plus header and borders, but never more than
    // half the screen — the chart is the point.
    let table_height = (runs.len() as u16 + 3).min(area.height / 2).max(3);
    let [chart_area, table_area, status_area] = Layout::vertical([
        Constraint::Min(6),
        Constraint::Length(table_height),
        Constraint::Length(1),
    ])
    .areas(area);

    let Some(tag) = app.tag.clone() else {
        draw_empty(frame, area, app);
        return;
    };

    let views = build_views(app, &runs, &tag, chart_area.width);
    draw_chart(frame, chart_area, app, &tag, &views);
    draw_table(frame, table_area, app, &views);
    draw_status(frame, status_area, app);
}

fn build_views(app: &App, runs: &[String], tag: &str, width: u16) -> Vec<RunView> {
    let weight = app.smoothing_weight();
    let all_runs: Vec<&String> = app.store.runs.keys().collect();

    // The zoom window is shared across runs so the x axis stays comparable.
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for name in runs {
        if !app.is_visible(name) {
            continue;
        }
        if let Some(run) = app.store.runs.get(name) {
            let points = run.points(tag);
            if let (Some(first), Some(last)) = (points.first(), points.last()) {
                lo = lo.min(first.step as f64);
                hi = hi.max(last.step as f64);
            }
        }
    }
    let window_start = if lo.is_finite() && hi.is_finite() {
        hi - (hi - lo) * app.zoom
    } else {
        f64::NEG_INFINITY
    };

    // Two chart cells per braille column is plenty of resolution; beyond that
    // we're just making the renderer walk points it can't draw.
    let budget = (width as usize).saturating_mul(2).max(64);

    runs.iter()
        .map(|name| {
            let color = all_runs
                .iter()
                .position(|r| *r == name)
                .map_or(PALETTE[0], |i| PALETTE[i % PALETTE.len()]);
            let run = app.store.runs.get(name);
            let points: &[Point] = run.map_or(&[], |r| r.points(tag));
            let smoothed = ema(points, weight);

            let data: Vec<(f64, f64)> = points
                .iter()
                .zip(&smoothed)
                .filter(|(p, _)| p.step as f64 >= window_start)
                .map(|(p, &v)| (p.step as f64, v))
                .collect();

            RunView {
                name: name.clone(),
                color,
                visible: app.is_visible(name),
                data: decimate(data, budget),
                latest: points.last().copied(),
                smoothed_latest: smoothed.last().copied(),
                elapsed_hours: match (points.first(), points.last()) {
                    (Some(a), Some(b)) => (b.wall_time - a.wall_time) / 3600.0,
                    _ => 0.0,
                },
            }
        })
        .collect()
}

/// Stride-sample down to `max` points, always keeping the newest one — the
/// latest value is the thing you're squinting at.
fn decimate(data: Vec<(f64, f64)>, max: usize) -> Vec<(f64, f64)> {
    if data.len() <= max || max == 0 {
        return data;
    }
    let stride = data.len().div_ceil(max);
    let mut out: Vec<(f64, f64)> = data.iter().step_by(stride).copied().collect();
    let last = data[data.len() - 1];
    if out.last() != Some(&last) {
        out.push(last);
    }
    out
}

fn draw_chart(frame: &mut Frame, area: Rect, app: &App, tag: &str, views: &[RunView]) {
    let plotted: Vec<&RunView> = views.iter().filter(|v| v.visible && !v.data.is_empty()).collect();

    if plotted.is_empty() {
        let msg = if app.store.runs.is_empty() {
            format!("no runs found under {}", app.store.logdir.display())
        } else {
            format!("no points for tag '{tag}' — press t to cycle tags")
        };
        frame.render_widget(
            Paragraph::new(msg)
                .style(Style::default().fg(Color::DarkGray))
                .block(Block::bordered().title(format!(" {tag} "))),
            area,
        );
        return;
    }

    let (mut x0, mut x1) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY);
    for v in &plotted {
        for &(x, y) in &v.data {
            x0 = x0.min(x);
            x1 = x1.max(x);
            y0 = y0.min(y);
            y1 = y1.max(y);
        }
    }
    // A flat series would give a zero-height axis and divide by zero downstream.
    if (y1 - y0).abs() < f64::EPSILON {
        let pad = if y0.abs() > 1.0 { y0.abs() * 0.1 } else { 1.0 };
        y0 -= pad;
        y1 += pad;
    } else {
        let pad = (y1 - y0) * 0.05;
        y0 -= pad;
        y1 += pad;
    }
    if (x1 - x0).abs() < f64::EPSILON {
        x1 = x0 + 1.0;
    }

    let datasets: Vec<Dataset> = plotted
        .iter()
        .map(|v| {
            Dataset::default()
                .marker(Marker::Braille)
                .graph_type(GraphType::Line)
                .style(Style::default().fg(v.color))
                .data(&v.data)
        })
        .collect();

    let zoom_note = if app.zoom < 1.0 {
        format!(" · zoom {:.0}%", app.zoom * 100.0)
    } else {
        String::new()
    };
    let title = format!(
        " {tag} · smoothing {}{} ",
        app.smoothing_label(),
        zoom_note
    );

    let chart = Chart::new(datasets)
        .block(Block::bordered().title(title))
        .legend_position(None)
        .x_axis(
            Axis::default()
                .style(Style::default().fg(Color::DarkGray))
                .bounds([x0, x1])
                .labels(axis_labels(x0, x1, fmt_step)),
        )
        .y_axis(
            Axis::default()
                .style(Style::default().fg(Color::DarkGray))
                .bounds([y0, y1])
                .labels(axis_labels(y0, y1, fmt_value)),
        );
    frame.render_widget(chart, area);
}

fn axis_labels(lo: f64, hi: f64, fmt: fn(f64) -> String) -> Vec<Line<'static>> {
    (0..5)
        .map(|i| {
            let v = lo + (hi - lo) * f64::from(i) / 4.0;
            Line::from(fmt(v))
        })
        .collect()
}

fn draw_table(frame: &mut Frame, area: Rect, app: &App, views: &[RunView]) {
    let header = Row::new(vec!["Run", "Smoothed", "Value", "Step", "Relative"])
        .style(Style::default().fg(Color::DarkGray).add_modifier(Modifier::BOLD));

    // Sorted by latest value, best first — the ranking is usually the question.
    let mut order: Vec<usize> = (0..views.len()).collect();
    order.sort_by(|&a, &b| {
        let key = |i: usize| views[i].latest.map(|p| p.value);
        match (key(a), key(b)) {
            (Some(x), Some(y)) => y.partial_cmp(&x).unwrap_or(std::cmp::Ordering::Equal),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => views[a].name.cmp(&views[b].name),
        }
    });

    let rows: Vec<Row> = order
        .iter()
        .map(|&i| {
            let v = &views[i];
            let selected = app
                .filtered_runs()
                .get(app.selected)
                .is_some_and(|s| *s == v.name);

            let mut name_style = Style::default().fg(v.color);
            let mut cell_style = Style::default();
            if !v.visible {
                name_style = name_style.add_modifier(Modifier::DIM);
                cell_style = cell_style.add_modifier(Modifier::DIM);
            }
            if selected {
                name_style = name_style.add_modifier(Modifier::BOLD);
                cell_style = cell_style.add_modifier(Modifier::BOLD);
            }

            let marker = if selected { "▸" } else { " " };
            let dot = if v.visible { "●" } else { "○" };
            let name = Span::styled(format!("{marker}{dot} {}", v.name), name_style);

            let (value, step, smoothed, relative) = match v.latest {
                Some(p) => (
                    fmt_value(f64::from(p.value)),
                    fmt_step(p.step as f64),
                    v.smoothed_latest.map(fmt_value).unwrap_or_default(),
                    fmt_elapsed(v.elapsed_hours),
                ),
                None => ("–".into(), "–".into(), "–".into(), "–".into()),
            };

            Row::new(vec![
                Line::from(name),
                Line::from(smoothed).style(cell_style),
                Line::from(value).style(cell_style),
                Line::from(step).style(cell_style),
                Line::from(relative).style(cell_style),
            ])
        })
        .collect();

    let widths = [
        Constraint::Min(16),
        Constraint::Length(11),
        Constraint::Length(10),
        Constraint::Length(9),
        Constraint::Length(9),
    ];
    let hidden = views.iter().filter(|v| !v.visible).count();
    let points = app.store.total_points();
    let title = if hidden > 0 {
        format!(" {} runs · {hidden} hidden · {points} points ", views.len())
    } else {
        format!(" {} runs · {points} points ", views.len())
    };

    frame.render_widget(
        Table::new(rows, widths)
            .header(header)
            .block(Block::bordered().title(title)),
        area,
    );
}

fn draw_status(frame: &mut Frame, area: Rect, app: &App) {
    if app.mode == Mode::Filter {
        let line = Line::from(vec![
            Span::styled("filter ", Style::default().fg(Color::Yellow)),
            Span::raw(&app.filter_text),
            Span::styled("█", Style::default().fg(Color::Yellow)),
            Span::styled("  enter apply · esc cancel", Style::default().fg(Color::DarkGray)),
        ]);
        frame.render_widget(Paragraph::new(line), area);
        return;
    }

    if !app.status.is_empty() {
        frame.render_widget(
            Paragraph::new(app.status.as_str()).style(Style::default().fg(Color::Red)),
            area,
        );
        return;
    }

    let dim = Style::default().fg(Color::DarkGray);
    let key = Style::default().fg(Color::Gray).add_modifier(Modifier::BOLD);
    let mut spans = vec![
        Span::styled("q", key),
        Span::styled(" quit  ", dim),
        Span::styled("↑↓", key),
        Span::styled(" select  ", dim),
        Span::styled("spc", key),
        Span::styled(" hide  ", dim),
        Span::styled("o", key),
        Span::styled(" solo  ", dim),
        Span::styled("s", key),
        Span::styled(" smooth  ", dim),
        Span::styled("t", key),
        Span::styled(" tag  ", dim),
        Span::styled("/", key),
        Span::styled(" filter  ", dim),
        Span::styled("+-", key),
        Span::styled(" zoom  ", dim),
        Span::styled("r", key),
        Span::styled(" reset", dim),
    ];
    if let Some(f) = &app.filter {
        spans.push(Span::styled(
            format!("   filter: {}", f.as_str()),
            Style::default().fg(Color::Yellow),
        ));
    }
    frame.render_widget(Paragraph::new(Line::from(spans)), area);
}

fn draw_empty(frame: &mut Frame, area: Rect, app: &App) {
    let text = vec![
        Line::from(format!("No scalar data under {}", app.store.logdir.display())),
        Line::from(""),
        Line::styled(
            "Looking for directories containing *.tfevents.* files.",
            Style::default().fg(Color::DarkGray),
        ),
        Line::styled(
            "Waiting — the view updates as soon as the first summary is flushed.",
            Style::default().fg(Color::DarkGray),
        ),
        Line::from(""),
        Line::styled("q to quit", Style::default().fg(Color::DarkGray)),
    ];
    frame.render_widget(
        Paragraph::new(text).block(Block::bordered().title(" magnitui ")),
        area,
    );
}

/// Render one frame into a detached buffer and return it as plain text.
///
/// Used by `--snapshot` and by the render tests, so what the tests assert on is
/// exactly what the terminal draws.
pub fn snapshot(app: &App, width: u16, height: u16) -> anyhow::Result<String> {
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    let mut terminal = Terminal::new(TestBackend::new(width, height))?;
    terminal.draw(|frame| draw(frame, app))?;

    let buf = terminal.backend().buffer();
    let mut out = String::new();
    for y in 0..buf.area.height {
        for x in 0..buf.area.width {
            out.push_str(buf[(x, y)].symbol());
        }
        // Trailing spaces are noise in a pasted screenshot.
        while out.ends_with(' ') {
            out.pop();
        }
        out.push('\n');
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// formatting
// ---------------------------------------------------------------------------

pub fn fmt_value(v: f64) -> String {
    let a = v.abs();
    if a == 0.0 {
        "0".to_owned()
    } else if !(1e-4..1e6).contains(&a) {
        format!("{v:.3e}")
    } else if a >= 1e4 {
        format!("{v:.0}")
    } else if a >= 100.0 {
        format!("{v:.2}")
    } else if a >= 1.0 {
        format!("{v:.3}")
    } else {
        format!("{v:.4}")
    }
}

pub fn fmt_step(s: f64) -> String {
    let a = s.abs();
    if a >= 1e6 {
        format!("{:.2}M", s / 1e6)
    } else if a >= 1e3 {
        format!("{:.0}k", s / 1e3)
    } else {
        format!("{s:.0}")
    }
}

pub fn fmt_elapsed(hours: f64) -> String {
    if hours >= 1.0 {
        format!("{hours:.2}h")
    } else if hours * 60.0 >= 1.0 {
        format!("{:.0}m", hours * 60.0)
    } else {
        format!("{:.0}s", hours * 3600.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps_are_abbreviated_like_tensorboard() {
        assert_eq!(fmt_step(700_000.0), "700k");
        assert_eq!(fmt_step(1_507_328.0), "1.51M");
        assert_eq!(fmt_step(512.0), "512");
    }

    #[test]
    fn values_keep_useful_precision_across_magnitudes() {
        assert_eq!(fmt_value(234.6346), "234.63");
        assert_eq!(fmt_value(0.0003), "0.0003");
        assert_eq!(fmt_value(0.0), "0");
    }

    #[test]
    fn decimate_keeps_the_newest_point() {
        let data: Vec<(f64, f64)> = (0..1000).map(|i| (f64::from(i), f64::from(i))).collect();
        let out = decimate(data.clone(), 100);
        assert!(out.len() <= 101);
        assert_eq!(out.last(), data.last(), "latest value must survive");
        assert_eq!(out.first(), data.first());
    }

    #[test]
    fn decimate_leaves_small_series_alone() {
        let data: Vec<(f64, f64)> = (0..10).map(|i| (f64::from(i), 0.0)).collect();
        assert_eq!(decimate(data.clone(), 100), data);
    }
}

#[cfg(test)]
mod render_tests {
    use super::*;
    use crate::app::App;
    use crate::store::{Run, Store};
    use std::path::PathBuf;
    use std::time::Duration;

    const RUNS: [&str; 6] = [
        "fp_chain_1",
        "fp_control_1",
        "fp_gamma9995_1",
        "fp_milestone10_1",
        "fp_milestone50_1",
        "fp_scratch_1",
    ];

    /// Six concurrent runs reporting `eval/mean_reward` every 50k steps, which
    /// is the shape of a real sweep.
    fn demo_app() -> App {
        let mut store = Store::new(PathBuf::from("/nonexistent"));
        for (i, name) in RUNS.iter().enumerate() {
            let mut run = Run::default();
            let points = (0..15i64)
                .map(|s| Point {
                    step: s * 50_000,
                    wall_time: s as f64 * 500.0,
                    value: 20.0 + i as f32 * 4.0 + (s as f64 * 0.7).sin() as f32 * 3.0,
                })
                .collect();
            run.series.insert("eval/mean_reward".to_owned(), points);
            store.runs.insert((*name).to_owned(), run);
        }
        App::new(
            store,
            Some("eval/mean_reward".to_owned()),
            None,
            Duration::from_secs(2),
        )
        .unwrap()
    }

    fn render(app: &App, width: u16, height: u16) -> String {
        snapshot(app, width, height).unwrap()
    }

    #[test]
    fn renders_chart_table_and_status() {
        let text = render(&demo_app(), 100, 28);
        println!("{text}");

        assert!(text.contains("eval/mean_reward"), "chart title names the tag");
        assert!(text.contains("smoothing 0.6"), "smoothing level is visible");
        assert!(text.contains("6 runs"), "run count in the table title");
        for name in RUNS {
            assert!(text.contains(name), "{name} must appear in the table");
        }
        assert!(text.contains("Smoothed"), "TensorBoard-style columns");
        assert!(text.contains("Relative"));
        assert!(text.contains("quit"), "help line is present");
        assert!(text.contains('⠀') || text.contains('⣿') || text.chars().any(|c| ('\u{2800}'..='\u{28FF}').contains(&c)),
            "braille plot glyphs are drawn");
    }

    #[test]
    fn hidden_runs_stay_in_the_table_but_leave_the_chart() {
        let mut app = demo_app();
        app.hidden.insert("fp_scratch_1".to_owned());
        let text = render(&app, 100, 28);
        assert!(text.contains("fp_scratch_1"), "hidden run still listed");
        assert!(text.contains("1 hidden"), "hidden count shown in title");
        assert!(text.contains('○'), "hidden runs get a hollow marker");
    }

    #[test]
    fn filter_narrows_the_table() {
        let mut app = demo_app();
        app.filter = Some(regex::Regex::new("milestone").unwrap());
        let text = render(&app, 100, 28);
        assert!(text.contains("fp_milestone10_1"));
        assert!(!text.contains("fp_chain_1"), "non-matching runs are dropped");
        assert!(text.contains("2 runs"));
    }

    #[test]
    fn empty_logdir_explains_itself_instead_of_rendering_a_blank_chart() {
        let app = App::new(
            Store::new(PathBuf::from("/nonexistent")),
            None,
            None,
            Duration::from_secs(2),
        )
        .unwrap();
        let text = render(&app, 80, 20);
        assert!(text.contains("No scalar data"));
        assert!(text.contains("tfevents"), "tells the user what it looks for");
    }

    #[test]
    fn survives_a_terminal_too_small_to_be_useful() {
        // Panicking on a resized pane would be a bad look over SSH.
        render(&demo_app(), 20, 6);
        render(&demo_app(), 8, 4);
    }
}
