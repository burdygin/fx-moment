//! `fxm check-null`: сверка стенда и правил с выгрузкой Python
//! (`experiments/null-calibration/export_oracle.py`) и с готовыми случайными историями.

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;

use fx_domain::{Corridor, PubDate};
use fx_eval::{WindowError, walk_forward};
use fx_io::{IoError, Row, Table, read_panel_csv, read_text};
use fx_null::{HistoryError, history};
use fx_stand::{Model, PerWeek, Spec, Stand, StandError, StandRun, Summary, quantile, summarize};
use serde_json::Value;

use crate::compare::{Cell, FileReport, Record, compare};
use crate::{ParityError, SpecsError, parse_specs};

/// Допустимое расхождение вероятности со sklearn при `tol=1e-12`.
const PROBABILITY_TOLERANCE: f64 = 1e-6;
const RELATIVE_TOLERANCE: f64 = 1e-9;
/// Зёрна историй, чьи панели выгружены из Python.
const SEEDS: u64 = 10;
/// Варианты стенда из `run.py`.
const STAND: [&str; 3] = [
    "FINAL_lr_exAll_gate0.3_fpw2",
    "ref_level_only_fpw0.35",
    "ref_level_only_fpw1",
];
const STAND_LABELS: [&str; 3] = ["stand:FINAL", "stand:level0.35", "stand:level1.0"];

#[derive(Debug, thiserror::Error)]
pub enum CheckError {
    #[error(transparent)]
    Io(#[from] IoError),
    #[error(transparent)]
    Specs(#[from] SpecsError),
    #[error(transparent)]
    Window(#[from] WindowError),
    #[error(transparent)]
    Stand(#[from] StandError),
    #[error(transparent)]
    History(#[from] HistoryError),
    #[error(transparent)]
    Compare(#[from] ParityError),
    #[error("выгрузка {0}: не тот вид JSON")]
    Shape(String),
}

#[derive(Debug)]
pub struct SpecCheck {
    pub name: String,
    pub cells: usize,
    /// Дней, где событие есть только у одной стороны: против `tol=1e-12`.
    pub events_tight: usize,
    /// То же против newton-cholesky с `tol=1e-12`.
    pub events_exact: usize,
    /// То же против sklearn по умолчанию.
    pub events_default: usize,
    /// Наибольшее расхождение вероятностей: с lbfgs и с newton-cholesky, оба `tol=1e-12`.
    pub gap_tight: Option<f64>,
    pub gap_exact: Option<f64>,
    pub summary_mismatches: usize,
    pub details: Vec<String>,
}

#[derive(Debug)]
pub struct CheckReport {
    pub stand: Vec<SpecCheck>,
    /// Строки, не зависящие от решателя регрессии, — против готовых историй.
    pub null: FileReport,
    /// Стенд с регрессией — против сошедшегося sklearn на тех же панелях.
    pub null_logreg: FileReport,
    /// Он же против готовых историй (sklearn по умолчанию): для сведения.
    pub null_default: FileReport,
}

impl CheckReport {
    /// Расхождения с точным решением и с готовыми историями. Отличия от недосчитанного sklearn
    /// перечисляются, но расхождением не считаются.
    pub fn mismatches(&self) -> usize {
        let stand: usize = self
            .stand
            .iter()
            .map(|s| {
                // вероятности судит решатель, доведённый до конца: lbfgs останавливается раньше
                s.events_tight
                    + s.events_exact
                    + s.summary_mismatches
                    + usize::from(s.gap_exact.is_some_and(|g| g > PROBABILITY_TOLERANCE))
            })
            .sum();
        stand + self.null.mismatches + self.null_logreg.mismatches
    }
}

impl fmt::Display for CheckReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let gap = |g: Option<f64>| g.map_or("—".to_owned(), |g| format!("{g:.1e}"));
        for s in &self.stand {
            writeln!(
                f,
                "{:<32} ячеек {}  событий иных: lbfgs {}, newton {}, по умолчанию {}  вероятность: lbfgs {}, newton {}  сводка {}",
                s.name,
                s.cells,
                s.events_tight,
                s.events_exact,
                s.events_default,
                gap(s.gap_tight),
                gap(s.gap_exact),
                s.summary_mismatches,
            )?;
            for line in &s.details {
                writeln!(f, "    {line}")?;
            }
        }
        writeln!(f, "{}", self.null)?;
        writeln!(f, "{}", self.null_logreg)?;
        writeln!(
            f,
            "для сведения: против sklearn по умолчанию отличаются {} чисел стенда с регрессией",
            self.null_default.mismatches
        )?;
        write!(f, "расхождений всего {}", self.mismatches())
    }
}

fn shape(name: &str) -> CheckError {
    CheckError::Shape(name.to_owned())
}

fn json(dir: &Path, name: &str) -> Result<Value, CheckError> {
    serde_json::from_str(&read_text(&dir.join(name))?).map_err(|_| shape(name))
}

/// События Python: коридор → даты.
fn events(value: &Value, name: &str) -> Result<BTreeMap<Corridor, Vec<PubDate>>, CheckError> {
    let map = value["events"].as_object().ok_or_else(|| shape(name))?;
    map.iter()
        .map(|(code, dates)| {
            let corridor = Corridor::ALL
                .iter()
                .copied()
                .find(|c| c.to_string() == *code)
                .ok_or_else(|| shape(name))?;
            let dates = dates
                .as_array()
                .ok_or_else(|| shape(name))?
                .iter()
                .map(|d| {
                    d.as_str()
                        .and_then(|d| PubDate::parse(d).ok())
                        .ok_or_else(|| shape(name))
                })
                .collect::<Result<_, _>>()?;
            Ok((corridor, dates))
        })
        .collect()
}

/// Дни, отмеченные только у одной стороны.
fn differing(
    ours: &BTreeMap<Corridor, Vec<PubDate>>,
    theirs: &BTreeMap<Corridor, Vec<PubDate>>,
) -> Vec<(Corridor, PubDate, bool)> {
    let mut out = Vec::new();
    for &c in Corridor::ALL {
        let a = ours.get(&c).map_or(&[][..], Vec::as_slice);
        let b = theirs.get(&c).map_or(&[][..], Vec::as_slice);
        out.extend(a.iter().filter(|d| !b.contains(d)).map(|&d| (c, d, true)));
        out.extend(b.iter().filter(|d| !a.contains(d)).map(|&d| (c, d, false)));
    }
    out
}

/// Вероятности по окнам: окно порога и тест.
type Probabilities = Vec<(Vec<f64>, Vec<f64>)>;

fn probabilities(value: &Value, name: &str) -> Result<Probabilities, CheckError> {
    let list = |v: &Value| -> Result<Vec<f64>, CheckError> {
        v.as_array()
            .ok_or_else(|| shape(name))?
            .iter()
            .map(|p| p.as_f64().ok_or_else(|| shape(name)))
            .collect()
    };
    value["probs"]
        .as_array()
        .ok_or_else(|| shape(name))?
        .iter()
        .map(|pair| Ok((list(&pair[0])?, list(&pair[1])?)))
        .collect()
}

fn summary_fields(s: &Summary) -> [(&'static str, Option<f64>); 18] {
    let int = |v: usize| Some(v as f64);
    [
        ("lift_med_corr_median", s.lift_med_corr_median),
        ("lift_med_corr_min", s.lift_med_corr_min),
        ("lift_pooled", s.lift_pooled),
        ("lift_win_median_all", s.lift_win_median_all),
        ("share_windows_lift_gt1", s.share_windows_lift_gt1),
        ("benefit_excess_med", s.benefit_excess_med),
        ("fpw", s.fpw),
        ("n_events", int(s.n_events)),
        ("clump_share", s.clump_share),
        ("empty_month_share", s.empty_month_share),
        ("longest_gap", s.longest_gap),
        ("share_weeks_any", Some(s.share_weeks_any)),
        ("share_2weeks_any", Some(s.share_2weeks_any)),
        ("share_4weeks_any", Some(s.share_4weeks_any)),
        ("longest_gap_any", Some(s.longest_gap_any as f64)),
        ("gaps_over_30", int(s.gaps_over_30)),
        ("gaps_over_60", int(s.gaps_over_60)),
        ("longest_gap_corr_max", Some(s.longest_gap_corr_max as f64)),
    ]
}

/// Наибольшее расхождение с вероятностями Python; `Err` — длины не совпали.
/// У вариантов без регрессии Python вероятностей не пишет.
fn largest_gap(
    spec: &Spec,
    run: &StandRun,
    theirs: &[(Vec<f64>, Vec<f64>)],
) -> Result<Option<f64>, ()> {
    if !matches!(spec.model, Model::Logreg(_)) {
        return Ok(None);
    }
    if run.probabilities.len() != theirs.len() {
        return Err(());
    }
    let mut gap: Option<f64> = None;
    for (ours, py) in run.probabilities.iter().zip(theirs) {
        for (a, b) in [(&ours.0, &py.0), (&ours.1, &py.1)] {
            if a.len() != b.len() {
                return Err(());
            }
            for (x, y) in a.iter().zip(b) {
                gap = Some(gap.unwrap_or(0.0).max((x - y).abs()));
            }
        }
    }
    Ok(gap)
}

/// Порог варианта по вероятностям окна порога — так же, как в стенде.
fn threshold(mut values: Vec<f64>, target: PerWeek) -> f64 {
    values.sort_by(f64::total_cmp);
    quantile(&values, 1.0 - (target.get() / 5.0).min(0.5))
}

fn check_spec(dir: &Path, spec: &Spec, run: &StandRun) -> Result<SpecCheck, CheckError> {
    let file = |kind: &str| format!("out/{}.{kind}.json", spec.name);
    let (tight_name, default_name) = (file("tight"), file("default"));
    let tight = json(dir, &tight_name)?;
    let default = json(dir, &default_name)?;
    let against_tight = differing(&run.events, &events(&tight, &tight_name)?);
    let against_default = differing(&run.events, &events(&default, &default_name)?);

    let exact_name = file("exact");
    let exact = json(dir, &exact_name)?;
    let against_exact = differing(&run.events, &events(&exact, &exact_name)?);
    let gap_tight = largest_gap(spec, run, &probabilities(&tight, &tight_name)?)
        .map_err(|()| shape(&tight_name))?;
    let gap_exact = largest_gap(spec, run, &probabilities(&exact, &exact_name)?)
        .map_err(|()| shape(&exact_name))?;
    let loose = probabilities(&default, &default_name)?;

    let mut details = Vec::new();
    for (corridor, date, ours) in &against_default {
        let at = run.tested.iter().enumerate().find_map(|(split, days)| {
            let position = days.iter().position(|d| *d == (*corridor, *date))?;
            Some((split, position))
        });
        let Some((split, position)) = at else {
            continue;
        };
        let mine = run.probabilities[split].1[position];
        let my_theta = run
            .rows
            .iter()
            .find(|r| r.split.id.0 == split && r.corridor == *corridor)
            .map_or(f64::NAN, |r| r.threshold);
        let python = loose.get(split).map(|(thr, test)| {
            (
                test.get(position).copied().unwrap_or(f64::NAN),
                threshold(thr.clone(), spec.target_fpw),
            )
        });
        let side = if *ours {
            "только у нас"
        } else {
            "только у sklearn"
        };
        details.push(match python {
            Some((p, theta)) => format!(
                "{corridor} {date} {side}: у нас p={mine:.6} порог {my_theta:.6}; sklearn по умолчанию p={p:.6} порог {theta:.6}"
            ),
            None => format!("{corridor} {date} {side}: p={mine:.6} порог {my_theta:.6}"),
        });
    }

    let mut summary_mismatches = 0;
    if let Some(summary) = summarize(run) {
        for (name, ours) in summary_fields(&summary) {
            let python = tight[name].as_f64();
            let same = match (ours, python) {
                (Some(a), Some(b)) => (a - b).abs() <= RELATIVE_TOLERANCE * a.abs().max(b.abs()),
                (None, None) => true,
                _ => false,
            };
            if !same {
                summary_mismatches += 1;
                details.push(format!("сводка {name}: у нас {ours:?}, Python {python:?}"));
            }
        }
    }
    Ok(SpecCheck {
        name: spec.name.clone(),
        cells: run.rows.len(),
        events_tight: against_tight.len(),
        events_exact: against_exact.len(),
        events_default: against_default.len(),
        gap_tight,
        gap_exact,
        summary_mismatches,
        details,
    })
}

fn wanted(row: Row<'_>) -> Result<bool, IoError> {
    let rule = row.text("rule")?;
    let seed = row.parse("seed", str::parse::<u64>)?;
    Ok(seed < SEEDS && rule != "ml_localmin" && rule != "stream")
}

/// `oracle` — каталог выгрузки, `reference` — CSV готовых случайных историй.
pub fn check_null(oracle: &Path, reference: &Path) -> Result<CheckReport, CheckError> {
    let mut specs = Vec::new();
    parse_specs(&read_text(&oracle.join("specs.json"))?, &mut specs, None)?;
    let real = read_panel_csv(&oracle.join("panels/real.csv"))?;
    let splits = walk_forward(real.dates())?;
    let mut stand = Stand::new(&real, &splits)?;
    let mut checks = Vec::new();
    for spec in &specs {
        let run = stand.run(spec)?;
        checks.push(check_spec(oracle, spec, &run)?);
    }

    let history_specs: Vec<Spec> = STAND
        .iter()
        .zip(STAND_LABELS)
        .filter_map(|(name, label)| {
            specs.iter().find(|s| s.name == *name).map(|s| Spec {
                name: label.to_owned(),
                ..s.clone()
            })
        })
        .collect();
    if history_specs.len() != STAND.len() {
        return Err(shape("specs.json"));
    }
    let mut records: Vec<Record> = Vec::new();
    let mut logreg: Vec<Record> = Vec::new();
    let mut histories = vec![("real", 0, "real".to_owned())];
    for kind in ["day", "block"] {
        histories.extend((0..SEEDS).map(|s| (kind, s, format!("{kind}-{s}"))));
    }
    for (kind, seed, file) in histories {
        let panel = read_panel_csv(&oracle.join(format!("panels/{file}.csv")))?;
        for row in history(&panel, &history_specs)?.rows {
            if row.rule.starts_with("stream") {
                continue;
            }
            let solved = row.rule == STAND_LABELS[0];
            let record = vec![
                ("kind", Cell::Text(kind.to_owned())),
                ("seed", Cell::Int(seed as usize)),
                ("rule", Cell::Text(row.rule)),
                ("events", Cell::Int(row.events)),
                ("hit", Cell::Num(row.hit)),
                ("base", Cell::Num(row.base)),
                ("lift", Cell::Num(row.lift)),
                ("excess_bps", Cell::Num(row.excess_bps)),
                ("fwd_bps", Cell::Num(row.fwd_bps)),
            ];
            if solved {
                logreg.push(record);
            } else {
                records.push(record);
            }
        }
    }
    let ready = Table::open(reference)?;
    let key = ["kind", "seed", "rule"];
    let null = compare(
        "null-400/out-0.csv",
        &ready,
        &key,
        &records,
        |row| Ok(wanted(row)? && row.text("rule")? != STAND_LABELS[0]),
        "зёрна 0–9: правила без регрессии",
    )?;
    let null_logreg = compare(
        "null_exact.csv",
        &Table::open(&oracle.join("null_exact.csv"))?,
        &key,
        &logreg,
        |row| Ok(row.text("rule")? == STAND_LABELS[0]),
        "стенд с регрессией, sklearn newton-cholesky",
    )?;
    let null_default = compare(
        "null-400/out-0.csv",
        &ready,
        &key,
        &logreg,
        |row| Ok(wanted(row)? && row.text("rule")? == STAND_LABELS[0]),
        "стенд с регрессией, для сведения",
    )?;
    Ok(CheckReport {
        stand: checks,
        null,
        null_logreg,
        null_default,
    })
}
