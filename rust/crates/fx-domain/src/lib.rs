//! Типы предметной области: даты публикации, курсы, коридоры, ряды и «прошлое» ряда.
//! Без ввода-вывода: крейт собирается и в WebAssembly.

mod date;
mod ids;
mod quantity;
mod series;

pub use date::{DateError, MonthId, PubDate};
pub use ids::{Corridor, Currency, Direction, IndicatorId, Scenario, Speed, UnknownName};
pub use quantity::{Bps, Horizon, QuantityError, Rate, Strength, Tolerance};
pub use series::{Panel, PanelBuilder, PanelError, Past, RateSeries};
