//! Стенд `experiments/logreg-v1/harness.py`: признаки → модель → порог на целевую частоту →
//! фильтр → политика → метрики. Деревья не перенесены. Без ввода-вывода.

mod logistic;
mod run;
mod spec;
mod summary;
mod table;

pub use logistic::{FitError, LogisticModel, RobustScaler, fit, quantile};
pub use run::{SplitRun, Stand, StandError, StandRun};
pub use spec::{
    Cadence, ClassWeight, GateRank, HalfLife, LogregSpec, Model, PerWeek, Regularization, Spec,
    SpecError, Target,
};
pub use summary::{Summary, summarize};
