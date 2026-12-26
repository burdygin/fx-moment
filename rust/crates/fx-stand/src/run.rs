//! Прогон варианта по окнам: обучение → зазор → окно порога → зазор → тест (`run` стенда).

use std::collections::BTreeMap;

use fx_domain::{Corridor, Horizon, MonthId, Panel, PubDate, Scenario, Tolerance};
use fx_eval::{Base, Metrics, Split, evaluate};
use fx_indicators::features::{Group, RANK120};

use crate::logistic::quantile;
use crate::table::Block;
use crate::{
    ClassWeight, FitError, LogisticModel, LogregSpec, Model, RobustScaler, Spec, Target, fit,
};

/// Окно порога, месяцев, и зазор перед ним, дней публикации.
const THRESHOLD_MONTHS: i32 = 12;
const PURGE: usize = Horizon::CALIBRATION.days();
/// Сигналов в неделю, если срабатывать каждый день публикации.
const DAYS_PER_WEEK: f64 = 5.0;
/// Период высокой волатильности, который вариант `drop_shock` выкидывает из обучения.
const SHOCK: ((i16, u8, u8), (i16, u8, u8)) = ((2022, 2, 24), (2022, 7, 31));

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum StandError {
    #[error("обучение: {0}")]
    Fit(#[from] FitError),
    #[error("дата окна вне календаря или раньше начала ряда")]
    Calendar,
    #[error("пустое окно порога")]
    NoThreshold,
}

#[derive(Debug, Clone)]
pub struct SplitRun {
    pub split: Split,
    pub corridor: Corridor,
    pub threshold: f64,
    /// Позиции отправленных сигналов в ряду коридора.
    pub events: Vec<usize>,
    pub metrics: Metrics,
}

#[derive(Debug, Clone)]
pub struct StandRun {
    pub rows: Vec<SplitRun>,
    /// Вероятности по окнам: окно порога и тест, коридоры подряд, даты по возрастанию.
    pub probabilities: Vec<(Vec<f64>, Vec<f64>)>,
    /// Дни тестового окна по окнам — в том же порядке, что вторые вероятности.
    pub tested: Vec<Vec<(Corridor, PubDate)>>,
    /// Даты сигналов по коридорам за все окна.
    pub events: BTreeMap<Corridor, Vec<PubDate>>,
}

/// Дни, по которым модель предсказывает: (коридор по номеру блока, позиция в ряду).
type Rows = Vec<(usize, usize)>;
type Predictions = Vec<(Vec<f64>, Vec<f64>)>;
type FitKey = (Vec<Group>, Target, u64, ClassWeight, u64, Option<u8>, bool);

fn fit_key(spec: &LogregSpec) -> FitKey {
    (
        spec.groups.iter().copied().collect(),
        spec.target,
        spec.c.get().to_bits(),
        spec.weights,
        spec.decay.map_or(0, |d| d.years().to_bits()),
        spec.recent_years,
        spec.drop_shock,
    )
}

/// Общие данные всех вариантов на одной панели: признаки, разметка и уже обученные модели.
#[derive(Debug)]
pub struct Stand<'a> {
    axis: &'a [PubDate],
    splits: &'a [Split],
    blocks: Vec<Block>,
    labels: BTreeMap<Target, Vec<Vec<Option<bool>>>>,
    cache: BTreeMap<FitKey, Predictions>,
}

impl<'a> Stand<'a> {
    pub fn new(panel: &'a Panel, splits: &'a [Split]) -> Result<Self, StandError> {
        let last = splits.last().ok_or(StandError::Calendar)?.test.last;
        Ok(Self {
            axis: panel.dates(),
            splits,
            blocks: Corridor::ALL
                .iter()
                .map(|&c| Block::new(c, panel, last))
                .collect(),
            labels: BTreeMap::new(),
            cache: BTreeMap::new(),
        })
    }

    /// Дни с датой в отрезке, у которых определены все признаки `columns`.
    fn rows(&self, columns: &[usize], keep: impl Fn(PubDate) -> bool) -> Rows {
        let mut out = Vec::new();
        for (b, block) in self.blocks.iter().enumerate() {
            let dates = block.series.dates();
            for (i, row) in block.features.iter().enumerate() {
                if keep(dates[i]) && columns.iter().all(|&c| !row[c].is_nan()) {
                    out.push((b, i));
                }
            }
        }
        out
    }

    fn date(&self, (block, at): (usize, usize)) -> PubDate {
        self.blocks[block].series.dates()[at]
    }

    fn rank(&self, (block, at): (usize, usize)) -> f64 {
        self.blocks[block].features[at][RANK120]
    }

    /// Начало окна порога и конец обучения перед зазором.
    fn bounds(&self, split: Split) -> Result<(PubDate, PubDate), StandError> {
        let start = split.test.start;
        let month: MonthId = start.month_id().shift(-THRESHOLD_MONTHS);
        let year = i16::try_from(month.year()).map_err(|_| StandError::Calendar)?;
        let from =
            PubDate::new(year, month.month(), start.day()).map_err(|_| StandError::Calendar)?;
        let train = self
            .axis
            .partition_point(|d| *d < from)
            .checked_sub(PURGE + 1)
            .ok_or(StandError::Calendar)?;
        Ok((from, self.axis[train]))
    }

    fn matrix(&self, rows: &[(usize, usize)], columns: &[usize]) -> Vec<f64> {
        let width = columns.len() + Corridor::ALL.len();
        let mut out = Vec::with_capacity(rows.len() * width);
        for &(b, i) in rows {
            let features = &self.blocks[b].features[i];
            out.extend(columns.iter().map(|&c| features[c]));
            out.extend((0..self.blocks.len()).map(|other| f64::from(u8::from(other == b))));
        }
        out
    }

    fn train(&mut self, spec: &LogregSpec, columns: &[usize]) -> Result<Predictions, StandError> {
        let labels = self
            .labels
            .entry(spec.target)
            .or_insert_with(|| self.blocks.iter().map(|b| b.labels(spec.target)).collect())
            .clone();
        let width = columns.len() + Corridor::ALL.len();
        let date = |y, m, d| PubDate::new(y, m, d).map_err(|_| StandError::Calendar);
        let shock = (
            date(SHOCK.0.0, SHOCK.0.1, SHOCK.0.2)?,
            date(SHOCK.1.0, SHOCK.1.1, SHOCK.1.2)?,
        );
        let mut model: Option<LogisticModel> = None;
        let mut out = Vec::with_capacity(self.splits.len());
        for &split in self.splits {
            let (from, train_end) = self.bounds(split)?;
            let since = spec
                .recent_years
                .map(|y| train_end.years_earlier(y))
                .transpose()
                .map_err(|_| StandError::Calendar)?;
            let train: Rows = self
                .rows(columns, |d| {
                    d <= train_end
                        && since.is_none_or(|s| d >= s)
                        && !(spec.drop_shock && d >= shock.0 && d <= shock.1)
                })
                .into_iter()
                .filter(|&(b, i)| labels[b][i].is_some())
                .collect();
            let y: Vec<bool> = train.iter().filter_map(|&(b, i)| labels[b][i]).collect();
            let mut costs: Vec<f64> = train
                .iter()
                .map(|&row| match spec.decay {
                    Some(half) => {
                        let age = self.date(row).days_until(train_end) as f64 / 365.25;
                        0.5_f64.powf(age / half.years())
                    }
                    None => 1.0,
                })
                .collect();
            if spec.weights == ClassWeight::Balanced {
                let total: f64 = costs.iter().sum();
                let positive: f64 = costs
                    .iter()
                    .zip(&y)
                    .filter(|(_, y)| **y)
                    .map(|(w, _)| w)
                    .sum();
                let negative = total - positive;
                for (cost, &label) in costs.iter_mut().zip(&y) {
                    *cost *= total / (2.0 * if label { positive } else { negative });
                }
            }
            for cost in &mut costs {
                *cost *= spec.c.get();
            }
            let mut x = self.matrix(&train, columns);
            let scaler = RobustScaler::fit(&x, width);
            scaler.apply(&mut x);
            let fitted = fit(&x, &y, &costs, width, model.as_ref())?;
            let (threshold, test) = self.windows(columns, split, from);
            let predict = |rows: &Rows| {
                let mut x = self.matrix(rows, columns);
                scaler.apply(&mut x);
                fitted.predict(&x)
            };
            out.push((predict(&threshold), predict(&test)));
            model = Some(fitted);
        }
        Ok(out)
    }

    /// Дни окна порога и тестового окна.
    fn windows(&self, columns: &[usize], split: Split, from: PubDate) -> (Rows, Rows) {
        (
            self.rows(columns, |d| d > from && d <= split.train_end),
            self.rows(columns, |d| d >= split.test.start && d <= split.test.last),
        )
    }

    /// Первый день с 25-го в каждом месяце коридора среди переданных дней.
    fn calendar(&self, rows: &Rows) -> Vec<f64> {
        let mut previous = None;
        rows.iter()
            .map(|&(b, i)| {
                let date = self.date((b, i));
                let key = (b, date.month_id());
                let first = date.day() >= 25 && previous != Some(key);
                if first {
                    previous = Some(key);
                }
                f64::from(u8::from(first))
            })
            .collect()
    }

    pub fn run(&mut self, spec: &Spec) -> Result<StandRun, StandError> {
        let groups: Vec<Group> = match &spec.model {
            Model::Logreg(model) => model.groups.iter().copied().collect(),
            _ => Vec::new(),
        };
        let columns: Vec<usize> = Group::ALL
            .iter()
            .filter(|g| **g == Group::Base || groups.contains(g))
            .flat_map(|g| g.columns())
            .collect();
        let probabilities = match &spec.model {
            Model::Logreg(model) => {
                let key = fit_key(model);
                match self.cache.get(&key) {
                    Some(found) => found.clone(),
                    None => {
                        let fitted = self.train(model, &columns)?;
                        self.cache.insert(key, fitted.clone());
                        fitted
                    }
                }
            }
            model => {
                let mut out = Vec::with_capacity(self.splits.len());
                for &split in self.splits {
                    let (from, _) = self.bounds(split)?;
                    let (threshold, test) = self.windows(&columns, split, from);
                    let p = |rows: &Rows| match model {
                        Model::Calendar => self.calendar(rows),
                        _ => rows.iter().map(|&r| 1.0 - self.rank(r)).collect(),
                    };
                    out.push((p(&threshold), p(&test)));
                }
                out
            }
        };

        let mut run = StandRun {
            rows: Vec::new(),
            events: Corridor::ALL.iter().map(|&c| (c, Vec::new())).collect(),
            probabilities,
            tested: Vec::new(),
        };
        for (&split, (p_threshold, p_test)) in self.splits.iter().zip(&run.probabilities) {
            let (from, _) = self.bounds(split)?;
            let (_, test) = self.windows(&columns, split, from);
            run.tested.push(
                test.iter()
                    .map(|&(b, i)| (self.blocks[b].corridor, self.date((b, i))))
                    .collect(),
            );
            let theta = if spec.model == Model::Calendar {
                0.5
            } else {
                let share = (spec.target_fpw.get() / DAYS_PER_WEEK).min(0.5);
                let mut sorted = p_threshold.clone();
                sorted.sort_by(f64::total_cmp);
                if sorted.is_empty() {
                    return Err(StandError::NoThreshold);
                }
                quantile(&sorted, 1.0 - share)
            };
            for (b, block) in self.blocks.iter().enumerate() {
                let mut events: Vec<usize> = Vec::new();
                for (&(owner, i), &p) in test.iter().zip(p_test) {
                    if owner != b
                        || p < theta
                        || spec.gate.is_some_and(|g| self.rank((b, i)) > g.get())
                    {
                        continue;
                    }
                    let date = self.date((b, i));
                    let age = |&at: &usize| self.date((b, at)).days_until(date);
                    let cooling = events
                        .last()
                        .is_some_and(|at| age(at) < i64::from(spec.cadence.cooldown));
                    let recent = events
                        .iter()
                        .filter(|at| age(at) < i64::from(spec.cadence.span))
                        .count();
                    if !cooling && recent < spec.cadence.cap as usize {
                        events.push(i);
                    }
                }
                let metrics = evaluate(
                    &block.series,
                    &events,
                    Scenario::BuyNow,
                    Horizon::CALIBRATION,
                    split.test,
                    Tolerance::PRIMARY,
                    Base::Window,
                );
                if let Some(dates) = run.events.get_mut(&block.corridor) {
                    dates.extend(events.iter().map(|&i| block.series.dates()[i]));
                }
                run.rows.push(SplitRun {
                    split,
                    corridor: block.corridor,
                    threshold: theta,
                    events,
                    metrics,
                });
            }
        }
        Ok(run)
    }
}
