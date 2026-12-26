#![allow(clippy::unwrap_used)]
//! Случайные истории не зависят от числа потоков; неперенесённый вариант не считается молча.

use std::path::Path;

use fx_cli::{Job, parse_specs, run_jobs};
use fx_io::read_cbr_panel;
use fx_null::{Kind, real_panel};

const SPECS: &str = r#"[
    {"name": "level", "model": "level_only", "target_fpw": 1.0},
    {"name": "cal", "model": "calendar"}
]"#;

#[test]
fn thread_count_does_not_change_rows() {
    let csv = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../data/raw/cbr_daily.csv");
    let panel = real_panel(&read_cbr_panel(&csv).unwrap()).unwrap();
    let mut specs = Vec::new();
    parse_specs(SPECS, &mut specs, None).unwrap();
    let jobs: Vec<Job> = (0..3)
        .map(|seed| Job {
            kind: Some(Kind::Day),
            seed,
            label: "day",
        })
        .collect();
    let one = run_jobs(&panel, &specs, &jobs, 1).unwrap();
    let four = run_jobs(&panel, &specs, &jobs, 4).unwrap();
    assert_eq!(one, four);
    assert_ne!(one[0], one[1]);
}

#[test]
fn unported_variant_is_refused_or_listed() {
    let trees = r#"[{"name": "t", "model": "hgb"}]"#;
    let mut specs = Vec::new();
    assert!(parse_specs(trees, &mut specs, None).is_err());
    let mut skipped = Vec::new();
    parse_specs(trees, &mut specs, Some(&mut skipped)).unwrap();
    assert!(specs.is_empty());
    assert_eq!(skipped.len(), 1);
}
