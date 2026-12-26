//! Индикатор из двух частей: каузальный признак (видит только `Past`) и правило срабатывания
//! (видит только признак дня T).

use std::fmt::{Debug, Write as _};

use fx_domain::{Direction, IndicatorId, Past, PubDate, RateSeries, Scenario, Speed, Strength};

/// Вычислитель, которому дни подают по одному, начиная с первого: на дне T он видит `Past` до T.
pub trait Causal {
    type Out: Copy;

    fn step(&mut self, past: Past<'_>) -> Self::Out;
}

/// Значения признака по первым `len` дням ряда.
pub fn observe<C: Causal>(mut causal: C, series: &RateSeries, len: usize) -> Vec<C::Out> {
    series.history(len).map(|past| causal.step(past)).collect()
}

/// Значение параметра или факта.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Scalar {
    Int(i64),
    Float(f64),
}

pub type Field = (&'static str, Scalar);
pub type Fields = Vec<Field>;

/// Границы допустимой точки сетки при калибровке (ADR-0004).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bounds {
    /// Частота, сигналов в неделю.
    pub per_week: (f64, f64),
    pub min_events: usize,
}

impl Bounds {
    pub const DEFAULT: Self = Self {
        per_week: (0.3, 2.5),
        min_events: 30,
    };
    /// Медленный сигнал: не чаще раза в месяц.
    pub const SLOW: Self = Self {
        per_week: (0.05, 0.3),
        min_events: 12,
    };
}

/// Индикатор с конкретными параметрами.
pub trait Rule: Copy + Debug + Send + Sync {
    /// Параметры, от которых зависит признак: точки сетки с общим ключом делят расчёт.
    type Key: Copy + PartialEq;
    type Feature: Copy;
    type Extractor: Causal<Out = Self::Feature>;

    const ID: IndicatorId;
    const SCENARIO: Scenario;
    const DIRECTION: Direction;
    const SPEED: Speed;
    const BOUNDS: Bounds = Bounds::DEFAULT;

    /// Сетка калибровки; порядок решает равенства.
    fn grid() -> Vec<Self>;
    fn key(self) -> Self::Key;
    fn extractor(key: Self::Key) -> Self::Extractor;
    fn fires(self, feature: &Self::Feature) -> bool;
    fn strength(self, feature: &Self::Feature) -> Option<Strength>;
    /// Не чаще раза в `rearm` дней публикации.
    fn rearm(self) -> usize;
    /// Позиция первого дня, где выход определён; `calendar` — дни ряда обучения.
    fn warmup(self, calendar: &[PubDate]) -> usize;
    fn params(self) -> Fields;
    fn facts(self, feature: &Self::Feature) -> Fields;
}

/// Событие индикатора: позиция дня в ряду.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    pub at: usize,
    pub strength: Strength,
}

/// События правила по признакам с начала ряда: первый день условия и затем не чаще `rearm`.
pub fn scan<R: Rule>(rule: R, features: &[R::Feature]) -> Vec<Hit> {
    let gap = rule.rearm().max(1);
    let mut hits: Vec<Hit> = Vec::new();
    for (at, feature) in features.iter().enumerate() {
        if rule.fires(feature)
            && hits.last().is_none_or(|last| at - last.at >= gap)
            && let Some(strength) = rule.strength(feature)
        {
            hits.push(Hit { at, strength });
        }
    }
    hits
}

/// Метка индикатора: `name(k=v,…)` с параметрами по алфавиту.
pub fn label<R: Rule>(rule: R) -> String {
    let mut params = rule.params();
    params.sort_by_key(|(name, _)| *name);
    let mut out = format!("{}(", R::ID);
    for (i, (name, value)) in params.iter().enumerate() {
        let comma = if i == 0 { "" } else { "," };
        // запись в String не отказывает
        let _ = match value {
            Scalar::Int(v) => write!(out, "{comma}{name}={v}"),
            Scalar::Float(v) => write!(out, "{comma}{name}={v:?}"),
        };
    }
    out.push(')');
    out
}
