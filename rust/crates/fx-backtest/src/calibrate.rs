//! Выбор точки сетки по данным обучения (ADR-0004).

use std::cmp::Ordering;
use std::collections::BTreeMap;

use fx_domain::{Bps, Horizon, PubDate, RateSeries, Tolerance};
use fx_eval::labels::{self, Reading};
use fx_eval::{frequency_per_week, stats};
use fx_indicators::{Fields, Rule, scan};

/// Событий в году меньше — год в целевую функцию не входит.
const MIN_YEAR_EVENTS: usize = 5;

/// Выбранные параметры с флагами калибровки.
#[derive(Debug, Clone, PartialEq)]
pub struct Calibrated {
    pub params: Fields,
    pub feasible: bool,
    pub n_feasible: usize,
    /// Медиана годовых lift «по среднему», округлённая до 4 знаков.
    pub score: Option<f64>,
}

struct Point<R> {
    rule: R,
    n_scored: usize,
    per_week: Option<f64>,
    excess: Option<f64>,
    score: Option<f64>,
    feasible: bool,
}

/// Больше — раньше, пропуски в конце.
fn descending(a: Option<f64>, b: Option<f64>) -> Ordering {
    match (a, b) {
        (Some(a), Some(b)) => b.partial_cmp(&a).unwrap_or(Ordering::Equal),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

/// `train` — ряд, обрезанный концом обучения; `features` — признаки по его дням для ключа правила.
/// Всё, что здесь читает «будущее», не выходит за конец `train`. `None` — пустые сетка или ряд.
pub fn calibrate<R: Rule>(
    train: &RateSeries,
    features: &[(R::Key, Vec<R::Feature>)],
    eval_start: PubDate,
) -> Option<(R, Calibrated)> {
    let (dates, rates) = (train.dates(), train.rates());
    let last = train.last_date()?;
    let h = Horizon::CALIBRATION;
    let hit: Vec<Option<f64>> = (0..train.len())
        .map(|i| {
            labels::hit(rates, i, R::SCENARIO, h, Tolerance::PRIMARY, Reading::Mean)
                .map(|b| f64::from(u8::from(b)))
        })
        .collect();
    let benefit: Vec<Option<f64>> = (0..train.len())
        .map(|i| labels::benefit_forward(rates, i, h).map(Bps::get))
        .collect();
    let (low, high) = R::BOUNDS.per_week;

    let mut points = Vec::new();
    for rule in R::grid() {
        let (_, series) = features.iter().find(|(key, _)| *key == rule.key())?;
        let events = scan(rule, series.get(..train.len())?);
        let first = dates[rule.warmup(dates).min(train.len() - 1)];
        let start = first.max(eval_start);
        let days = train.count_before(start)..train.len();
        let inside: Vec<usize> = events
            .iter()
            .map(|e| e.at)
            .filter(|i| days.contains(i))
            .collect();
        let hits: Vec<(usize, f64)> = inside
            .iter()
            .filter_map(|&i| hit[i].map(|v| (i, v)))
            .collect();
        let base: Vec<(usize, f64)> = days
            .clone()
            .filter_map(|i| hit[i].map(|v| (i, v)))
            .collect();
        let per_week = frequency_per_week(inside.len(), start, last);
        let excess = (!hits.is_empty())
            .then(|| {
                let of = |at: &mut dyn Iterator<Item = usize>| {
                    stats::mean(&at.filter_map(|i| benefit[i]).collect::<Vec<_>>())
                };
                Some(of(&mut inside.iter().copied())? - of(&mut days.clone())?)
            })
            .flatten();
        let by_year = |items: &[(usize, f64)]| {
            let mut years: BTreeMap<i16, Vec<f64>> = BTreeMap::new();
            for &(i, v) in items {
                years.entry(dates[i].year()).or_default().push(v);
            }
            years
        };
        let base_years = by_year(&base);
        let yearly: Vec<f64> = by_year(&hits)
            .into_iter()
            .filter(|(_, hy)| hy.len() >= MIN_YEAR_EVENTS)
            .filter_map(|(year, hy)| {
                let by = stats::mean(base_years.get(&year)?)?;
                (by > 0.0).then(|| stats::mean(&hy).map(|m| m / by))?
            })
            .collect();
        let score = stats::median(&yearly);
        let feasible = hits.len() >= R::BOUNDS.min_events
            && per_week.is_some_and(|f| low <= f && f <= high)
            && score.is_some();
        points.push(Point {
            rule,
            n_scored: hits.len(),
            per_week,
            excess,
            score,
            feasible,
        });
    }

    let by_quality = |a: &Point<R>, b: &Point<R>| {
        descending(a.score, b.score).then_with(|| descending(a.excess, b.excess))
    };
    let n_feasible = points.iter().filter(|p| p.feasible).count();
    // `min_by` берёт первую из равных — порядок сетки решает равенства, как в pandas
    let best = if n_feasible > 0 {
        points
            .iter()
            .filter(|p| p.feasible)
            .min_by(|a, b| by_quality(a, b))
    } else {
        let distance = |p: &Point<R>| p.per_week.map(|f| (f.clamp(low, high) - f).abs());
        let nearest = points
            .iter()
            .filter_map(distance)
            .fold(f64::INFINITY, f64::min);
        points
            .iter()
            .filter(|p| distance(p).is_some_and(|d| d <= nearest + 1e-9))
            .min_by(|a, b| by_quality(a, b).then_with(|| b.n_scored.cmp(&a.n_scored)))
    }?;
    let score = best
        .score
        .and_then(|s| format!("{s:.4}").parse::<f64>().ok());
    Some((
        best.rule,
        Calibrated {
            params: best.rule.params(),
            feasible: best.feasible,
            n_feasible,
            score,
        },
    ))
}
