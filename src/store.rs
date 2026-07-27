//! In-memory view of every run under the log directory.

use crate::events::{EventFile, Point};
use crate::watch;
use anyhow::Result;
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

#[derive(Debug, Default)]
pub struct Run {
    pub series: BTreeMap<String, Vec<Point>>,
    files: Vec<EventFile>,
}

impl Run {
    pub fn latest(&self, tag: &str) -> Option<Point> {
        self.series.get(tag)?.last().copied()
    }

    pub fn earliest(&self, tag: &str) -> Option<Point> {
        self.series.get(tag)?.first().copied()
    }

    pub fn points(&self, tag: &str) -> &[Point] {
        self.series.get(tag).map_or(&[], Vec::as_slice)
    }
}

pub struct Store {
    pub logdir: PathBuf,
    pub runs: BTreeMap<String, Run>,
    /// Per-file read errors from the last refresh, surfaced in the status line
    /// rather than killing the process.
    pub warnings: Vec<String>,
}

impl Store {
    pub fn new(logdir: PathBuf) -> Self {
        Self {
            logdir,
            runs: BTreeMap::new(),
            warnings: Vec::new(),
        }
    }

    /// Rescan the log directory and read any newly-appended records.
    /// Returns the number of new points.
    pub fn refresh(&mut self) -> Result<usize> {
        let discovered = watch::discover(&self.logdir)?;
        let mut added = 0;
        self.warnings.clear();

        for (name, paths) in discovered {
            let run = self.runs.entry(name).or_default();

            for path in paths {
                if !run.files.iter().any(|f| f.path == path) {
                    run.files.push(EventFile::new(path));
                }
            }
            run.files.sort_by(|a, b| a.path.cmp(&b.path));

            let mut batch = Vec::new();
            for file in &mut run.files {
                if let Err(e) = file.read_new(&mut batch) {
                    self.warnings
                        .push(format!("{}: {e}", file.path.display()));
                }
            }
            added += batch.len();

            let mut touched = BTreeSet::new();
            for (tag, point) in batch {
                run.series.entry(tag.clone()).or_default().push(point);
                touched.insert(tag);
            }

            // A restart rewinds the step counter, so appending in file order can
            // leave a series unsorted. Only pay for the sort when it's needed.
            for tag in touched {
                if let Some(series) = run.series.get_mut(&tag)
                    && series.windows(2).any(|w| w[0].step > w[1].step)
                {
                    series.sort_by_key(|p| p.step);
                }
            }
        }
        Ok(added)
    }

    /// Every tag present in any run, sorted.
    pub fn tags(&self) -> Vec<String> {
        let mut tags = BTreeSet::new();
        for run in self.runs.values() {
            tags.extend(run.series.keys().cloned());
        }
        tags.into_iter().collect()
    }

    /// Files we've given up on. Worth surfacing: a run that silently stops
    /// updating because its file went bad is exactly the kind of thing you'd
    /// otherwise stare at for ten minutes.
    pub fn unreadable_files(&self) -> usize {
        self.runs
            .values()
            .flat_map(|r| r.files.iter())
            .filter(|f| f.is_failed())
            .count()
    }

    pub fn total_points(&self) -> usize {
        self.runs
            .values()
            .flat_map(|r| r.series.values())
            .map(Vec::len)
            .sum()
    }
}

/// TensorBoard's debiased exponential moving average — the same curve its
/// smoothing slider draws, so a screenshot here matches a screenshot there.
///
/// Without the debias term the first points are dragged toward zero, which is
/// very visible on reward curves that start well above it.
pub fn ema(points: &[Point], weight: f64) -> Vec<f64> {
    if weight <= 0.0 {
        return points.iter().map(|p| f64::from(p.value)).collect();
    }
    let mut last = 0.0;
    let mut debias = 0.0;
    points
        .iter()
        .map(|p| {
            let v = f64::from(p.value);
            last = last * weight + (1.0 - weight) * v;
            debias = debias * weight + (1.0 - weight);
            last / debias.max(f64::EPSILON)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pts(values: &[f32]) -> Vec<Point> {
        values
            .iter()
            .enumerate()
            .map(|(i, &value)| Point {
                step: i as i64,
                wall_time: i as f64,
                value,
            })
            .collect()
    }

    #[test]
    fn ema_with_zero_weight_is_the_raw_series() {
        let p = pts(&[1.0, 5.0, 3.0]);
        assert_eq!(ema(&p, 0.0), vec![1.0, 5.0, 3.0]);
    }

    #[test]
    fn ema_first_point_is_not_dragged_toward_zero() {
        // The debias correction is what makes this hold; without it the first
        // smoothed value would be 100 * (1 - w) instead of 100.
        let p = pts(&[100.0, 100.0, 100.0]);
        let s = ema(&p, 0.9);
        for v in s {
            assert!((v - 100.0).abs() < 1e-9, "constant series must stay flat");
        }
    }

    #[test]
    fn ema_lags_a_step_change() {
        let p = pts(&[0.0, 0.0, 10.0]);
        let s = ema(&p, 0.6);
        assert!(s[2] > 0.0 && s[2] < 10.0, "smoothed value trails the jump");
    }
}
