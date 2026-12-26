//! Прогон одного коридора. Признаки считаются один раз по дням до конца последнего тестового окна:
//! они каузальны, поэтому обучающие значения — начало того же ряда.

use fx_domain::{Corridor, Horizon, IndicatorId, PubDate, RateSeries, Scenario, Speed, Tolerance};
use fx_eval::{Base, Split, Trunc, evaluate};
use fx_indicators::dip::Dip;
use fx_indicators::level::Level;
use fx_indicators::momentum::Momentum;
use fx_indicators::reversal::Reversal;
use fx_indicators::seasonality::Seasonality;
use fx_indicators::{Rule, label, observe, scan};

use crate::{CalibrationRow, Imported, MatrixRow, Payload, SignalRow, calibrate};

/// Начало обучения, калибровки и оценки (ADR-0002 п. 6).
const ANALYSIS_START: (i16, u8, u8) = (2018, 1, 1);

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum EngineError {
    #[error("нет ни одного тестового окна")]
    NoSplits,
    #[error("калибровке {0} нечего выбирать")]
    Calibration(IndicatorId),
    #[error("готовое событие {corridor} {date} не ложится на ряд или окно")]
    Imported { corridor: Corridor, date: PubDate },
    #[error("дата начала анализа вне календаря")]
    Calendar,
}

#[derive(Debug, Default)]
pub struct CorridorRun {
    pub signals: Vec<SignalRow>,
    pub matrix: Vec<MatrixRow>,
    pub calibration: Vec<CalibrationRow>,
}

struct Kind {
    indicator: IndicatorId,
    scenario: Scenario,
    speed: Speed,
}

/// Какие горизонты и допуски считать.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Grid {
    /// Все — как в `matrix.csv`.
    #[default]
    Full,
    /// Только горизонт калибровки и рабочий допуск: по ним сводка и ранг потока.
    Primary,
}

impl Grid {
    pub fn horizons(self) -> &'static [Horizon] {
        match self {
            Self::Full => &Horizon::ALL,
            Self::Primary => &[Horizon::CALIBRATION],
        }
    }

    pub fn tolerances(self) -> &'static [Tolerance] {
        match self {
            Self::Full => &Tolerance::MATRIX,
            Self::Primary => &[Tolerance::PRIMARY],
        }
    }
}

/// Горизонты и допуски сетки для событий одного окна.
fn matrix_rows(
    out: &mut Vec<MatrixRow>,
    series: &RateSeries,
    corridor: Corridor,
    split: Split,
    kind: &Kind,
    events: &[usize],
    grid: Grid,
) {
    for &h in grid.horizons() {
        for &tolerance in grid.tolerances() {
            let metrics = evaluate(
                series,
                events,
                kind.scenario,
                h,
                split.test,
                tolerance,
                Base::Window,
            );
            let trunc = (h == Horizon::CALIBRATION && tolerance == Tolerance::PRIMARY)
                .then(|| Trunc::evaluate(series, events, kind.scenario, h, split.test, tolerance));
            out.push(MatrixRow {
                indicator: kind.indicator,
                corridor,
                split,
                scenario: kind.scenario,
                speed: kind.speed,
                h,
                tolerance,
                metrics,
                trunc,
            });
        }
    }
}

fn run_rule<R: Rule>(
    out: &mut CorridorRun,
    corridor: Corridor,
    series: &RateSeries,
    splits: &[Split],
    grid: Grid,
) -> Result<(), EngineError> {
    let (y, m, d) = ANALYSIS_START;
    let eval_start = PubDate::new(y, m, d).map_err(|_| EngineError::Calendar)?;
    let last = splits.last().ok_or(EngineError::NoSplits)?.test.last;
    let len = series.count_until(last);
    let mut features: Vec<(R::Key, Vec<R::Feature>)> = Vec::new();
    for rule in R::grid() {
        let key = rule.key();
        if !features.iter().any(|(k, _)| *k == key) {
            features.push((key, observe(R::extractor(key), series, len)));
        }
    }
    let kind = Kind {
        indicator: R::ID,
        scenario: R::SCENARIO,
        speed: R::SPEED,
    };
    for &split in splits {
        let train = series.truncated(series.count_until(split.train_end));
        let (rule, chosen) =
            calibrate::<R>(&train, &features, eval_start).ok_or(EngineError::Calibration(R::ID))?;
        out.calibration.push(CalibrationRow {
            corridor,
            indicator: R::ID,
            split,
            chosen: chosen.clone(),
        });
        let (_, all) = features
            .iter()
            .find(|(k, _)| *k == rule.key())
            .ok_or(EngineError::Calibration(R::ID))?;
        let days = split.test.positions(series);
        // события с начала ряда: охлаждение правила переходит через границу окна
        let hits = scan(rule, &all[..days.end]);
        let inside: Vec<_> = hits.iter().filter(|h| days.contains(&h.at)).collect();
        for hit in &inside {
            out.signals.push(SignalRow {
                date: series.dates()[hit.at],
                corridor,
                indicator: R::ID,
                label: label(rule),
                scenario: R::SCENARIO,
                direction: R::DIRECTION,
                strength: hit.strength,
                speed: R::SPEED,
                split: split.id,
                rate: series.rates()[hit.at],
                payload: Payload::Computed {
                    params: chosen.clone(),
                    facts: rule.facts(&all[hit.at]),
                },
            });
        }
        let events: Vec<usize> = inside.iter().map(|h| h.at).collect();
        matrix_rows(
            &mut out.matrix,
            series,
            corridor,
            split,
            &kind,
            &events,
            grid,
        );
    }
    Ok(())
}

/// События готового индикатора: те же строки матрицы, что у посчитанных здесь.
fn run_imported(
    out: &mut CorridorRun,
    corridor: Corridor,
    series: &RateSeries,
    splits: &[Split],
    imported: &[Imported],
    grid: Grid,
) -> Result<(), EngineError> {
    let mine: Vec<&Imported> = imported.iter().filter(|s| s.corridor == corridor).collect();
    let mut positions = Vec::with_capacity(mine.len());
    for signal in &mine {
        let refused = EngineError::Imported {
            corridor,
            date: signal.date,
        };
        let at = series.position(signal.date).ok_or(refused)?;
        let split = splits
            .iter()
            .find(|s| s.id == signal.split)
            .ok_or(refused)?;
        if !split.test.positions(series).contains(&at) {
            return Err(refused);
        }
        positions.push(at);
        out.signals.push(SignalRow {
            date: signal.date,
            corridor,
            indicator: signal.indicator,
            label: signal.label.clone(),
            scenario: signal.scenario,
            direction: signal.direction,
            strength: signal.strength,
            speed: signal.speed,
            split: signal.split,
            rate: series.rates()[at],
            payload: Payload::Imported {
                params: signal.params.clone(),
                facts: signal.facts.clone(),
            },
        });
    }
    let Some(first) = mine.first() else {
        return Ok(());
    };
    let kind = Kind {
        indicator: first.indicator,
        scenario: first.scenario,
        speed: first.speed,
    };
    for &split in splits {
        let mut events: Vec<usize> = mine
            .iter()
            .zip(&positions)
            .filter(|(s, _)| s.split == split.id)
            .map(|(_, &at)| at)
            .collect();
        events.sort_unstable();
        matrix_rows(
            &mut out.matrix,
            series,
            corridor,
            split,
            &kind,
            &events,
            grid,
        );
    }
    Ok(())
}

/// Пять базовых индикаторов и готовые события (`imported` одного индикатора) на одном коридоре.
/// `series` — весь ряд коридора: годы до окна анализа служат разогревом.
pub fn run_corridor(
    corridor: Corridor,
    series: &RateSeries,
    splits: &[Split],
    imported: &[Imported],
    grid: Grid,
) -> Result<CorridorRun, EngineError> {
    let mut out = CorridorRun::default();
    run_rule::<Momentum>(&mut out, corridor, series, splits, grid)?;
    run_rule::<Level>(&mut out, corridor, series, splits, grid)?;
    run_rule::<Reversal>(&mut out, corridor, series, splits, grid)?;
    run_rule::<Seasonality>(&mut out, corridor, series, splits, grid)?;
    run_rule::<Dip>(&mut out, corridor, series, splits, grid)?;
    run_imported(&mut out, corridor, series, splits, imported, grid)?;
    out.signals.sort_by_key(|s| (s.date, s.indicator.as_str()));
    Ok(out)
}
