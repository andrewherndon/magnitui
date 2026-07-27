//! magnitui — a terminal TensorBoard for training metrics.

mod app;
mod events;
mod store;
mod ui;
mod watch;

use anyhow::{Context, Result, bail};
use app::App;
use clap::Parser;
use regex::Regex;
use std::path::PathBuf;
use std::time::Duration;
use store::Store;

#[derive(Parser)]
#[command(
    name = "magnitui",
    version,
    about = "A terminal TensorBoard for training metrics",
    long_about = "Reads TensorBoard event files and plots scalar curves in the terminal.\n\
                  Built for watching runs over SSH, with no browser and no port forwarding."
)]
struct Cli {
    /// Directory to scan; each subdirectory holding *.tfevents.* files is one run
    #[arg(long, short, default_value = ".")]
    logdir: PathBuf,

    /// Scalar tag to plot (defaults to a reward or loss tag when present)
    #[arg(long, short)]
    tag: Option<String>,

    /// Show only runs whose name matches this regex
    #[arg(long, short)]
    filter: Option<String>,

    /// Seconds between polls of the log directory
    #[arg(long, default_value_t = 2.0)]
    interval: f64,

    /// Print the latest value per run and exit
    #[arg(long)]
    once: bool,

    /// List every scalar tag found and exit
    #[arg(long)]
    list_tags: bool,

    /// Draw one frame at the given size to stdout and exit, e.g. --snapshot 120x30
    #[arg(long, value_name = "WxH")]
    snapshot: Option<String>,
}

/// Parse a `WIDTHxHEIGHT` argument.
fn parse_size(s: &str) -> Result<(u16, u16)> {
    let (w, h) = s
        .split_once(['x', 'X'])
        .with_context(|| format!("expected WIDTHxHEIGHT, got '{s}'"))?;
    Ok((w.trim().parse()?, h.trim().parse()?))
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    if !cli.logdir.is_dir() {
        bail!("{} is not a directory", cli.logdir.display());
    }
    let filter = cli
        .filter
        .as_deref()
        .map(Regex::new)
        .transpose()
        .context("invalid --filter regex")?;

    let store = Store::new(cli.logdir.clone());
    let interval = Duration::from_secs_f64(cli.interval.clamp(0.1, 3600.0));
    let mut app = App::new(store, cli.tag, filter, interval)?;

    if cli.list_tags {
        if app.tags.is_empty() {
            bail!("no scalar tags found under {}", cli.logdir.display());
        }
        for tag in &app.tags {
            println!("{tag}");
        }
        return Ok(());
    }

    if let Some(size) = cli.snapshot.as_deref() {
        let (w, h) = parse_size(size).context("invalid --snapshot size")?;
        print!("{}", ui::snapshot(&app, w, h)?);
        return Ok(());
    }

    if cli.once {
        return print_once(&app);
    }

    let mut terminal = ratatui::init();
    let result = app.run(&mut terminal);
    ratatui::restore();
    result
}

/// Non-interactive summary for scripts and CI.
fn print_once(app: &App) -> Result<()> {
    let Some(tag) = app.tag.as_deref() else {
        bail!("no scalar tags found under {}", app.store.logdir.display());
    };

    let mut rows: Vec<_> = app
        .filtered_runs()
        .into_iter()
        .filter_map(|name| {
            let run = app.store.runs.get(&name)?;
            let latest = run.latest(tag)?;
            let first = run.earliest(tag)?;
            Some((name, latest, (latest.wall_time - first.wall_time) / 3600.0))
        })
        .collect();

    if rows.is_empty() {
        bail!("no runs have data for tag '{tag}'");
    }
    rows.sort_by(|a, b| {
        b.1.value
            .partial_cmp(&a.1.value)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let width = rows.iter().map(|(n, ..)| n.len()).max().unwrap_or(3).max(3);
    println!("{tag}");
    println!(
        "{:<width$}  {:>12}  {:>10}  {:>9}",
        "run", "value", "step", "relative"
    );
    for (name, point, hours) in rows {
        println!(
            "{:<width$}  {:>12}  {:>10}  {:>9}",
            name,
            ui::fmt_value(f64::from(point.value)),
            ui::fmt_step(point.step as f64),
            ui::fmt_elapsed(hours),
        );
    }
    Ok(())
}
