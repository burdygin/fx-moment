#![allow(clippy::unwrap_used)]
//! Из частей по валютам и по полугодиям складываются прежние объединённые числа; на настоящем
//! ряде они опубликованные.

use std::path::Path;

use fx_cli::parse_specs;
use fx_io::read_cbr_panel;
use fx_null::{Part, Pooled, Slice, history, real_panel};

/// Имя, опубликованный lift и точность, с которой он опубликован.
const PUBLISHED: [(&str, f64, f64); 2] = [
    ("FINAL_lr_exAll_gate0.3_fpw2", 1.274, 0.0005),
    ("best_gate0.15_pol_cd2cap3", 1.43, 0.005),
];

fn sum<'a>(parts: impl Iterator<Item = &'a Part>, value: impl Fn(&Pooled) -> Option<f64>) -> f64 {
    parts
        .map(|p| value(&p.pooled).unwrap_or(0.0) * p.pooled.events as f64)
        .sum()
}

#[test]
fn parts_add_up_to_the_pooled_row() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let panel = real_panel(&read_cbr_panel(&root.join("data/raw/cbr_daily.csv")).unwrap()).unwrap();
    let mut specs = Vec::new();
    for file in ["specs_final.json", "specs_grid4.json"] {
        let path = root.join("experiments/logreg-v1/specs").join(file);
        let text = std::fs::read_to_string(path).unwrap();
        parse_specs(&text, &mut specs, Some(&mut Vec::new())).unwrap();
    }
    specs.retain(|s| PUBLISHED.iter().any(|(name, ..)| *name == s.name));
    assert_eq!(specs.len(), 2);

    let done = history(&panel, &specs).unwrap();
    for (name, lift, tolerance) in PUBLISHED {
        let rule = format!("stand:{name}");
        let row = done.rows.iter().find(|r| r.rule == rule).unwrap();
        assert!(
            (row.lift.unwrap() - lift).abs() < tolerance,
            "{name}: {row:?}"
        );
        let mine = || done.parts.iter().filter(|p| p.pooled.rule == rule);
        let corridors = || mine().filter(|p| matches!(p.slice, Slice::Corridor(_)));
        let windows = || mine().filter(|p| matches!(p.slice, Slice::Window(_)));
        assert_eq!((corridors().count(), windows().count()), (5, 11));
        for parts in [corridors().collect::<Vec<_>>(), windows().collect()] {
            let events: usize = parts.iter().map(|p| p.pooled.events).sum();
            assert_eq!(events, row.events);
            let each = || parts.iter().copied();
            let whole = sum(each(), |p| p.hit) / sum(each(), |p| p.base);
            assert!((whole - row.lift.unwrap()).abs() < 1e-12, "{name}: {whole}");
            let excess = sum(each(), |p| p.excess_bps) / events as f64;
            assert!(
                (excess - row.excess_bps.unwrap()).abs() < 1e-9,
                "{name}: {excess}"
            );
        }
    }
}
