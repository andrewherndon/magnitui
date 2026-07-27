//! Application state and the input/tick loop.

use crate::store::Store;
use crate::ui;
use anyhow::Result;
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use ratatui::DefaultTerminal;
use regex::Regex;
use std::collections::HashSet;
use std::time::{Duration, Instant};

/// Smoothing levels cycled by `s`. 0.6 is TensorBoard's default slider position.
pub const SMOOTHING: [(f64, &str); 5] = [
    (0.0, "off"),
    (0.3, "0.3"),
    (0.6, "0.6"),
    (0.9, "0.9"),
    (0.99, "0.99"),
];
const DEFAULT_SMOOTHING: usize = 2;

/// Tags worth defaulting to when the user doesn't name one, most interesting
/// first. Everything else falls back to whatever sorts first.
const PREFERRED_TAGS: [&str; 5] = [
    "eval/mean_reward",
    "rollout/ep_rew_mean",
    "eval/mean_ep_length",
    "rollout/ep_len_mean",
    "train/loss",
];

#[derive(PartialEq, Eq)]
pub enum Mode {
    Normal,
    /// Typing a run filter after `/`.
    Filter,
}

pub struct App {
    pub store: Store,
    pub tags: Vec<String>,
    pub tag: Option<String>,
    /// A `--tag` from the command line is kept even before it shows up in the
    /// data, so starting the viewer before the first flush isn't confusing.
    explicit_tag: bool,
    pub selected: usize,
    pub hidden: HashSet<String>,
    pub smoothing: usize,
    /// Fraction of the step range shown, anchored at the most recent step.
    pub zoom: f64,
    pub filter: Option<Regex>,
    pub filter_text: String,
    pub mode: Mode,
    pub interval: Duration,
    last_tick: Instant,
    pub status: String,
    pub quit: bool,
}

impl App {
    pub fn new(mut store: Store, tag: Option<String>, filter: Option<Regex>, interval: Duration) -> Result<Self> {
        let filter_text = filter.as_ref().map(|r| r.as_str().to_owned()).unwrap_or_default();
        store.refresh()?;
        let mut app = Self {
            store,
            tags: Vec::new(),
            explicit_tag: tag.is_some(),
            tag,
            selected: 0,
            hidden: HashSet::new(),
            smoothing: DEFAULT_SMOOTHING,
            zoom: 1.0,
            filter,
            filter_text,
            mode: Mode::Normal,
            interval,
            last_tick: Instant::now(),
            status: String::new(),
            quit: false,
        };
        app.sync_tags();
        Ok(app)
    }

    pub fn smoothing_weight(&self) -> f64 {
        SMOOTHING[self.smoothing].0
    }

    pub fn smoothing_label(&self) -> &'static str {
        SMOOTHING[self.smoothing].1
    }

    /// Run names matching the current filter, in sorted order.
    pub fn filtered_runs(&self) -> Vec<String> {
        self.store
            .runs
            .keys()
            .filter(|n| self.filter.as_ref().is_none_or(|re| re.is_match(n)))
            .cloned()
            .collect()
    }

    pub fn is_visible(&self, run: &str) -> bool {
        !self.hidden.contains(run)
    }

    fn sync_tags(&mut self) {
        self.tags = self.store.tags();
        let need_default = match &self.tag {
            None => true,
            Some(t) => !self.explicit_tag && !self.tags.contains(t),
        };
        if need_default {
            self.tag = PREFERRED_TAGS
                .iter()
                .find(|p| self.tags.iter().any(|t| t == *p))
                .map(|p| (*p).to_owned())
                .or_else(|| self.tags.first().cloned());
        }
    }

    fn tick(&mut self) {
        self.last_tick = Instant::now();
        match self.store.refresh() {
            Ok(_) => {
                self.sync_tags();
                self.status.clear();
            }
            Err(e) => self.status = format!("refresh failed: {e}"),
        }
        if !self.store.warnings.is_empty() {
            self.status = self.store.warnings.join(" · ");
        } else {
            let dead = self.store.unreadable_files();
            if dead > 0 {
                self.status = format!("{dead} unreadable event file(s) skipped");
            }
        }
        let n = self.filtered_runs().len();
        self.selected = self.selected.min(n.saturating_sub(1));
    }

    fn cycle_tag(&mut self, forward: bool) {
        if self.tags.is_empty() {
            return;
        }
        // Cycling is a deliberate choice, so stop pinning the CLI tag.
        self.explicit_tag = false;
        let cur = self
            .tag
            .as_ref()
            .and_then(|t| self.tags.iter().position(|x| x == t))
            .unwrap_or(0);
        let n = self.tags.len();
        let next = if forward {
            (cur + 1) % n
        } else {
            (cur + n - 1) % n
        };
        self.tag = Some(self.tags[next].clone());
    }

    /// Show only the selected run, or restore everything if it's already solo.
    fn solo(&mut self) {
        let runs = self.filtered_runs();
        let Some(sel) = runs.get(self.selected).cloned() else {
            return;
        };
        let already_solo =
            runs.iter().filter(|r| self.is_visible(r)).count() == 1 && self.is_visible(&sel);
        if already_solo {
            self.hidden.clear();
        } else {
            self.hidden = runs.into_iter().filter(|r| *r != sel).collect();
        }
    }

    fn apply_filter(&mut self) {
        if self.filter_text.is_empty() {
            self.filter = None;
            self.status.clear();
            self.mode = Mode::Normal;
            return;
        }
        match Regex::new(&self.filter_text) {
            Ok(re) => {
                self.filter = Some(re);
                self.status.clear();
                self.mode = Mode::Normal;
                self.selected = 0;
            }
            Err(e) => {
                let msg = e.to_string();
                self.status = format!("bad regex: {}", msg.lines().last().unwrap_or(&msg));
            }
        }
    }

    fn on_key(&mut self, key: KeyEvent) {
        if self.mode == Mode::Filter {
            match key.code {
                KeyCode::Esc => {
                    self.mode = Mode::Normal;
                    self.filter_text = self
                        .filter
                        .as_ref()
                        .map(|r| r.as_str().to_owned())
                        .unwrap_or_default();
                    self.status.clear();
                }
                KeyCode::Enter => self.apply_filter(),
                KeyCode::Backspace => {
                    self.filter_text.pop();
                }
                KeyCode::Char(c) => self.filter_text.push(c),
                _ => {}
            }
            return;
        }

        let runs = self.filtered_runs();
        match key.code {
            KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => self.quit = true,
            KeyCode::Char('q') | KeyCode::Esc => self.quit = true,
            KeyCode::Up | KeyCode::Char('k') => self.selected = self.selected.saturating_sub(1),
            KeyCode::Down | KeyCode::Char('j') => {
                if self.selected + 1 < runs.len() {
                    self.selected += 1;
                }
            }
            KeyCode::Char(' ') => {
                if let Some(run) = runs.get(self.selected)
                    && !self.hidden.remove(run)
                {
                    self.hidden.insert(run.clone());
                }
            }
            KeyCode::Char('o') => self.solo(),
            KeyCode::Char('a') => self.hidden.clear(),
            KeyCode::Char('s') => self.smoothing = (self.smoothing + 1) % SMOOTHING.len(),
            KeyCode::Char('t') => self.cycle_tag(true),
            KeyCode::Char('T') => self.cycle_tag(false),
            KeyCode::Char('/') => {
                self.mode = Mode::Filter;
                self.status.clear();
            }
            KeyCode::Char('+' | '=') => self.zoom = (self.zoom * 0.7).max(0.01),
            KeyCode::Char('-' | '_') => self.zoom = (self.zoom / 0.7).min(1.0),
            KeyCode::Char('r') => self.zoom = 1.0,
            _ => {}
        }
    }

    pub fn run(&mut self, terminal: &mut DefaultTerminal) -> Result<()> {
        loop {
            terminal.draw(|frame| ui::draw(frame, self))?;

            let timeout = self.interval.saturating_sub(self.last_tick.elapsed());
            if event::poll(timeout)?
                && let Event::Key(key) = event::read()?
                && key.kind == KeyEventKind::Press
            {
                self.on_key(key);
            }
            if self.last_tick.elapsed() >= self.interval {
                self.tick();
            }
            if self.quit {
                return Ok(());
            }
        }
    }
}
