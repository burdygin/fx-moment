use fx_domain::{
    Corridor, Direction, Horizon, IndicatorId, PubDate, Rate, Scenario, Speed, Strength, Tolerance,
};
use fx_eval::{Metrics, Split, SplitId, Trunc};
use fx_indicators::Fields;

use crate::Calibrated;

/// Откуда у события параметры и факты.
#[derive(Debug, Clone, PartialEq)]
pub enum Payload {
    Computed {
        params: Calibrated,
        facts: Fields,
    },
    /// Индикатор считается снаружи (пока `ml_localmin`): строки переносятся как есть.
    Imported {
        params: String,
        facts: String,
    },
}

/// Событие индикатора на тестовом окне.
#[derive(Debug, Clone, PartialEq)]
pub struct SignalRow {
    pub date: PubDate,
    pub corridor: Corridor,
    pub indicator: IndicatorId,
    pub label: String,
    pub scenario: Scenario,
    pub direction: Direction,
    pub strength: Strength,
    pub speed: Speed,
    pub split: SplitId,
    pub rate: Rate,
    pub payload: Payload,
}

/// Событие готового индикатора, проверенное на входе.
#[derive(Debug, Clone, PartialEq)]
pub struct Imported {
    pub date: PubDate,
    pub corridor: Corridor,
    pub indicator: IndicatorId,
    pub label: String,
    pub scenario: Scenario,
    pub direction: Direction,
    pub strength: Strength,
    pub speed: Speed,
    pub split: SplitId,
    pub params: String,
    pub facts: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MatrixRow {
    pub indicator: IndicatorId,
    pub corridor: Corridor,
    pub split: Split,
    pub scenario: Scenario,
    pub speed: Speed,
    pub h: Horizon,
    pub tolerance: Tolerance,
    pub metrics: Metrics,
    /// Только на горизонте калибровки и рабочем допуске.
    pub trunc: Option<Trunc>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationRow {
    pub corridor: Corridor,
    pub indicator: IndicatorId,
    pub split: Split,
    pub chosen: Calibrated,
}
