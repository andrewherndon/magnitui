//! Finding runs under a log directory.

use anyhow::Result;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use walkdir::WalkDir;

/// Map every directory containing event files to its sorted list of them.
///
/// Follows the TensorBoard convention: a run is a directory holding at least one
/// `*.tfevents.*` file, and its name is that directory's path relative to the
/// log directory. Files within a run are sorted by name — they embed a
/// timestamp, so that puts restarts in chronological order.
pub fn discover(logdir: &Path) -> Result<BTreeMap<String, Vec<PathBuf>>> {
    let mut runs: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();

    for entry in WalkDir::new(logdir)
        .follow_links(true)
        .into_iter()
        .filter_map(Result::ok)
    {
        if !entry.file_type().is_file() {
            continue;
        }
        if !entry.file_name().to_string_lossy().contains(".tfevents.") {
            continue;
        }
        let path = entry.path().to_path_buf();
        let dir = path.parent().unwrap_or(logdir).to_path_buf();
        runs.entry(run_name(logdir, &dir)).or_default().push(path);
    }

    for files in runs.values_mut() {
        files.sort();
    }
    Ok(runs)
}

fn run_name(logdir: &Path, dir: &Path) -> String {
    match dir.strip_prefix(logdir) {
        // Event files sitting directly in the log directory: name the run after
        // the directory itself rather than showing an empty string.
        Ok(rel) if rel.as_os_str().is_empty() => logdir
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| ".".to_owned()),
        Ok(rel) => rel.to_string_lossy().replace('\\', "/"),
        Err(_) => dir.to_string_lossy().into_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_runs_by_path_relative_to_logdir() {
        let logdir = Path::new("/runs/tb_freeplay");
        assert_eq!(
            run_name(logdir, Path::new("/runs/tb_freeplay/fp_chain_1")),
            "fp_chain_1"
        );
        assert_eq!(
            run_name(logdir, Path::new("/runs/tb_freeplay/a/b")),
            "a/b",
            "nested runs keep their full relative path"
        );
        assert_eq!(
            run_name(logdir, logdir),
            "tb_freeplay",
            "events in the logdir root are named after it"
        );
    }
}
