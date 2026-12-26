//! Описание варианта: те же поля, что в `experiments/logreg-v1/specs`, проверенные на входе.

use std::collections::BTreeSet;

use fx_indicators::features::Group;

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum SpecError {
    #[error("{0} должно быть положительным конечным числом: {1}")]
    NotPositive(&'static str, f64),
    #[error("gate_rank120 вне [0, 1]: {0}")]
    Gate(f64),
}

fn positive(name: &'static str, value: f64) -> Result<f64, SpecError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(SpecError::NotPositive(name, value))
    }
}

/// `C` sklearn: обратная сила штрафа L2.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Regularization(f64);

impl Regularization {
    pub fn new(value: f64) -> Result<Self, SpecError> {
        positive("C", value).map(Self)
    }

    pub fn get(self) -> f64 {
        self.0
    }
}

impl Default for Regularization {
    fn default() -> Self {
        Self(0.1)
    }
}

/// Полураспад веса наблюдения, лет.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HalfLife(f64);

impl HalfLife {
    pub fn new(years: f64) -> Result<Self, SpecError> {
        positive("decay", years).map(Self)
    }

    pub fn years(self) -> f64 {
        self.0
    }
}

/// Целевая частота сигналов в неделю до политики.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PerWeek(f64);

impl PerWeek {
    pub fn new(value: f64) -> Result<Self, SpecError> {
        positive("target_fpw", value).map(Self)
    }

    pub fn get(self) -> f64 {
        self.0
    }
}

impl Default for PerWeek {
    fn default() -> Self {
        Self(1.0)
    }
}

/// Наибольший допустимый `rank120` дня сигнала.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GateRank(f64);

impl GateRank {
    pub fn new(value: f64) -> Result<Self, SpecError> {
        if (0.0..=1.0).contains(&value) {
            Ok(Self(value))
        } else {
            Err(SpecError::Gate(value))
        }
    }

    pub fn get(self) -> f64 {
        self.0
    }
}

/// Политика внутри окна, календарные дни.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cadence {
    pub cooldown: u32,
    pub cap: u32,
    pub span: u32,
}

impl Default for Cadence {
    fn default() -> Self {
        Self {
            cooldown: 3,
            cap: 2,
            span: 7,
        }
    }
}

/// Что модель учится предсказывать (`target` стенда).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum Target {
    #[default]
    HitMean20,
    HitMean10,
    HitMin20,
    LocalMin20,
    BenefitPositive,
    BenefitTop,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum ClassWeight {
    #[default]
    Uniform,
    /// `class_weight="balanced"`.
    Balanced,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct LogregSpec {
    /// Группы сверх базовой.
    pub groups: BTreeSet<Group>,
    pub target: Target,
    pub c: Regularization,
    pub weights: ClassWeight,
    pub decay: Option<HalfLife>,
    pub recent_years: Option<u8>,
    pub drop_shock: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Model {
    Logreg(LogregSpec),
    /// Вероятность — `1 − rank120`.
    LevelOnly,
    /// Первый день с 25-го числа каждого месяца.
    Calendar,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Spec {
    pub name: String,
    pub model: Model,
    pub target_fpw: PerWeek,
    pub gate: Option<GateRank>,
    pub cadence: Cadence,
}
