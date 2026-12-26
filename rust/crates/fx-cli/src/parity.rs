use std::fmt;
use std::path::Path;
use std::thread;
use std::time::{Duration, Instant};

use fx_backtest::{
    CalendarRow, CalibrationRow, CorridorRun, EngineError, Grid, MatrixRow, Payload, SignalRow,
    calendar_matrix, run_corridor,
};
use fx_domain::{Bps, Corridor, IndicatorId};
use fx_eval::{Clumpiness, Metrics, Split, WindowError, walk_forward};
use fx_io::{IoError, Row, Table, read_cbr_panel};
use fx_policy::{Decision, PolicyParams, ShapeRow, Stream, StreamRow, evaluate_stream};

use crate::compare::{Cell, FileReport, Record, Value, compare};
use crate::reference;

/// Индикатор, события которого берутся из эталона.
const EXTERNAL: IndicatorId = IndicatorId::MlLocalMin;

#[derive(Debug, thiserror::Error)]
pub enum ParityError {
    #[error(transparent)]
    Io(#[from] IoError),
    #[error(transparent)]
    Window(#[from] WindowError),
    #[error(transparent)]
    Engine(#[from] EngineError),
    #[error("поток расчёта коридора оборвался")]
    Worker,
}

#[derive(Debug)]
pub struct ParityReport {
    pub files: Vec<FileReport>,
    /// Расчёт без чтения файлов и сверки.
    pub compute: Duration,
}

impl ParityReport {
    pub fn mismatches(&self) -> usize {
        self.files.iter().map(|f| f.mismatches).sum()
    }
}

impl fmt::Display for ParityReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for file in &self.files {
            writeln!(f, "{file}")?;
        }
        let mut skipped: Vec<&str> = self
            .files
            .iter()
            .flat_map(|r| r.skipped_columns.iter().map(String::as_str))
            .collect();
        skipped.sort_unstable();
        skipped.dedup();
        writeln!(f, "не сверяются (бутстреп numpy): {}", skipped.join(", "))?;
        write!(
            f,
            "расчёт {:.3} с; расхождений всего {}",
            self.compute.as_secs_f64(),
            self.mismatches()
        )
    }
}

struct CorridorResult {
    run: CorridorRun,
    stream: Stream,
    calendar: Vec<CalendarRow>,
}

fn text(value: impl ToString) -> Cell {
    Cell::Text(value.to_string())
}

fn key_cells(corridor: Corridor, split: Split) -> Record {
    vec![
        ("corridor", text(corridor)),
        ("split", Cell::Int(split.id.0)),
        ("window", text(split.test)),
    ]
}

fn metric_cells(m: &Metrics, h: usize, tolerance: f64) -> Record {
    let mut out = vec![
        ("h", Cell::Int(h)),
        ("tol_bps", Cell::Num(Some(tolerance))),
        ("n_events", Cell::Int(m.n_events)),
        ("n_scored", Cell::Int(m.n_scored)),
    ];
    out.extend(
        [
            ("hit_rate", m.hit_rate),
            ("base_rate", m.base_rate),
            ("lift", m.lift),
            ("hit_mean", m.hit_mean),
            ("base_mean", m.base_mean),
            ("lift_mean", m.lift_mean),
            ("benefit_fwd_bps", m.benefit_fwd_bps.map(Bps::get)),
            (
                "benefit_random_day_bps",
                m.benefit_random_day_bps.map(Bps::get),
            ),
            ("benefit_excess_bps", m.benefit_excess_bps.map(Bps::get)),
            ("benefit_sym_bps", m.benefit_sym_bps.map(Bps::get)),
            ("vs_wait5_bps", m.vs_wait5_bps.map(Bps::get)),
            ("freq_per_week", m.freq_per_week),
        ]
        .map(|(name, v)| (name, Cell::Num(v))),
    );
    out.extend(clump_cells(m.clumpiness));
    out
}

fn clump_cells(c: Clumpiness) -> Record {
    [
        ("clump_share_series", c.share_series),
        ("clump_cv_gaps", c.cv_gaps),
        ("longest_gap_days", c.longest_gap_days),
        ("empty_month_share", c.empty_month_share),
    ]
    .map(|(name, v)| (name, Cell::Num(v)))
    .to_vec()
}

fn matrix_record(row: &MatrixRow) -> Record {
    let mut out = key_cells(row.corridor, row.split);
    out.extend([
        ("indicator", text(row.indicator)),
        ("scenario", text(row.scenario)),
        ("speed", text(row.speed)),
    ]);
    out.extend(metric_cells(
        &row.metrics,
        row.h.days(),
        row.tolerance.bps(),
    ));
    let t = row.trunc;
    out.extend(
        [
            ("hit_mean_trunc", t.and_then(|t| t.hit_mean)),
            ("base_mean_trunc", t.and_then(|t| t.base_mean)),
            ("n_scored_trunc", t.map(|t| t.n_scored as f64)),
            ("lift_mean_trunc", t.and_then(|t| t.lift_mean)),
            (
                "benefit_excess_trunc",
                t.and_then(|t| t.benefit_excess).map(Bps::get),
            ),
            ("base_mean_month_trunc", t.and_then(|t| t.base_mean_month)),
            (
                "benefit_excess_month_trunc",
                t.and_then(|t| t.benefit_excess_month).map(Bps::get),
            ),
        ]
        .map(|(name, v)| (name, Cell::Num(v))),
    );
    out
}

fn calibrated_object(params: &fx_backtest::Calibrated) -> Cell {
    let mut fields: Vec<(&'static str, Value)> = params
        .params
        .iter()
        .map(|&(name, v)| (name, Value::Scalar(v)))
        .collect();
    fields.push(("_feasible", Value::Bool(params.feasible)));
    fields.push((
        "_n_feasible",
        Value::Scalar(fx_indicators::Scalar::Int(params.n_feasible as i64)),
    ));
    fields.push((
        "_score",
        params.score.map_or(Value::Null, |s| {
            Value::Scalar(fx_indicators::Scalar::Float(s))
        }),
    ));
    Cell::Object(fields)
}

fn signal_record(s: &SignalRow) -> Record {
    let (params, facts) = match &s.payload {
        Payload::Computed { params, facts } => (
            calibrated_object(params),
            Cell::Object(facts.iter().map(|&(n, v)| (n, Value::Scalar(v))).collect()),
        ),
        Payload::Imported { params, facts } => (text(params), text(facts)),
    };
    vec![
        ("date", text(s.date)),
        ("corridor", text(s.corridor)),
        ("indicator", text(s.indicator)),
        ("indicator_label", text(&s.label)),
        ("scenario", text(s.scenario)),
        ("direction", text(s.direction)),
        ("strength", Cell::Num(Some(s.strength.get()))),
        ("speed", text(s.speed)),
        ("split", Cell::Int(s.split.0)),
        ("rate", Cell::Num(Some(s.rate.get()))),
        ("params", params),
        ("facts", facts),
    ]
}

fn decision_record(s: &SignalRow, decision: Decision) -> Record {
    let mut out = signal_record(s);
    let push = match decision {
        Decision::Sent(scenario) => scenario.as_str(),
        _ => "",
    };
    out.push(("decision", text(decision.as_str())));
    out.push(("push_scenario", text(push)));
    out
}

fn calibration_record(row: &CalibrationRow) -> Record {
    let mut out = key_cells(row.corridor, row.split);
    out.extend([
        ("indicator", text(row.indicator)),
        ("params", calibrated_object(&row.chosen)),
        ("feasible", Cell::Bool(row.chosen.feasible)),
        ("n_feasible", Cell::Num(Some(row.chosen.n_feasible as f64))),
        ("fitted", Cell::Num(None)),
    ]);
    out
}

fn stream_record(row: &StreamRow) -> Record {
    let mut out = key_cells(row.corridor, row.split);
    out.extend([
        ("scenario", text(row.scenario)),
        ("sent_total", Cell::Int(row.sent_total)),
    ]);
    out.extend(metric_cells(
        &row.metrics,
        row.h.days(),
        row.tolerance.bps(),
    ));
    out
}

fn shape_record(row: &ShapeRow) -> Record {
    let mut out = key_cells(row.corridor, row.split);
    out.extend([
        ("pushes", Cell::Int(row.pushes)),
        ("storm_days", Cell::Int(row.storm_days)),
        ("storm_blocked", Cell::Int(row.storm_blocked)),
        ("freq_per_week", Cell::Num(row.freq_per_week)),
    ]);
    out.extend(clump_cells(row.clumpiness));
    out
}

fn calendar_record(row: &CalendarRow) -> Record {
    let mut out = key_cells(row.corridor, row.split);
    out.extend([
        ("indicator", text(row.rule.label())),
        ("rule", text(row.rule.name)),
        ("mode", text(row.rule.mode.as_str())),
        ("scenario", text(fx_domain::Scenario::BuyNow)),
    ]);
    out.extend(metric_cells(
        &row.metrics,
        row.h.days(),
        row.tolerance.bps(),
    ));
    out
}

fn external(row: Row<'_>) -> Result<bool, IoError> {
    Ok(row.text("indicator")? == EXTERNAL.as_str())
}

/// Полный прогон по снимку в `root` и сверка с `root/reports/latest`.
pub fn parity(root: &Path) -> Result<ParityReport, ParityError> {
    let latest = root.join("reports/latest");
    let open = |name: &str| Table::open(&latest.join(name));
    let panel = read_cbr_panel(&root.join("data/raw/cbr_daily.csv"))?;
    let signals = open("signals.csv")?;
    let imported = reference::imported(&signals, EXTERNAL)?;

    let started = Instant::now();
    let splits = walk_forward(panel.dates())?;
    let results: Vec<CorridorResult> = thread::scope(|scope| {
        let workers: Vec<_> = Corridor::ALL
            .iter()
            .map(|&corridor| {
                let (panel, splits, imported) = (&panel, &splits, &imported);
                scope.spawn(move || -> Result<CorridorResult, EngineError> {
                    let series = panel.series(corridor.currency());
                    let run = run_corridor(corridor, series, splits, imported, Grid::Full)?;
                    let stream = evaluate_stream(
                        corridor,
                        panel,
                        splits,
                        &run.signals,
                        &run.matrix,
                        PolicyParams::default(),
                        Grid::Full,
                    );
                    let calendar = calendar_matrix(corridor, series, splits);
                    Ok(CorridorResult {
                        run,
                        stream,
                        calendar,
                    })
                })
            })
            .collect();
        workers
            .into_iter()
            .map(|w| {
                w.join()
                    .map_err(|_| ParityError::Worker)?
                    .map_err(Into::into)
            })
            .collect::<Result<_, ParityError>>()
    })?;
    let compute = started.elapsed();

    let collect = |f: &dyn Fn(&CorridorResult) -> Vec<Record>| -> Vec<Record> {
        results.iter().flat_map(f).collect()
    };
    let all = |_: Row<'_>| Ok(true);
    let base_only = |row: Row<'_>| external(row).map(|e| !e);
    let signal_key = ["date", "corridor", "indicator"];
    let metric_key = ["corridor", "split", "h", "tol_bps"];

    let files = vec![
        compare(
            "analysis/calendar_rule_windows.csv",
            &open("analysis/calendar_rule_windows.csv")?,
            &["indicator", "corridor", "split"],
            &collect(&|r| r.calendar.iter().map(calendar_record).collect()),
            all,
            "",
        )?,
        compare(
            "matrix.csv",
            &open("matrix.csv")?,
            &[&["indicator"], &metric_key[..]].concat(),
            &collect(&|r| r.run.matrix.iter().map(matrix_record).collect()),
            all,
            "строки ml_localmin — по готовым событиям",
        )?,
        compare(
            "calibration.csv",
            &open("calibration.csv")?,
            &["corridor", "indicator", "split"],
            &collect(&|r| r.run.calibration.iter().map(calibration_record).collect()),
            base_only,
            "без ml_localmin: обучаемый не перенесён",
        )?,
        compare(
            "signals.csv",
            &signals,
            &signal_key,
            &collect(&|r| {
                r.run
                    .signals
                    .iter()
                    .filter(|s| s.indicator != EXTERNAL)
                    .map(signal_record)
                    .collect()
            }),
            base_only,
            "без ml_localmin: это вход",
        )?,
        compare(
            "stream_decisions.csv",
            &open("stream_decisions.csv")?,
            &signal_key,
            &collect(&|r| {
                r.stream
                    .decisions
                    .iter()
                    .map(|&(i, d)| decision_record(&r.run.signals[i], d))
                    .collect()
            }),
            all,
            "",
        )?,
        compare(
            "stream_matrix.csv",
            &open("stream_matrix.csv")?,
            &[&["scenario"], &metric_key[..]].concat(),
            &collect(&|r| r.stream.matrix.iter().map(stream_record).collect()),
            all,
            "",
        )?,
        compare(
            "stream_shape.csv",
            &open("stream_shape.csv")?,
            &["corridor", "split"],
            &collect(&|r| r.stream.shape.iter().map(shape_record).collect()),
            all,
            "",
        )?,
    ];
    Ok(ParityReport { files, compute })
}
