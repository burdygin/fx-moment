//! Индикаторы: каждый получает только [`Past`](fx_domain::Past) — ряд до дня T включительно.
//!
//! Заглянуть вперёд не даёт компилятор. Разметка будущих курсов лежит в `fx-eval`, а этот крейт
//! от него не зависит:
//!
//! ```compile_fail,E0433
//! use fx_eval::labels::future_mean;
//! ```
//!
//! У `Past` нет пути обратно к полному ряду:
//!
//! ```compile_fail,E0599
//! fn peek(past: fx_domain::Past<'_>) {
//!     let _full = past.series();
//! }
//! ```
//!
//! Ряд и срез не взаимозаменяемы — вместо прошлого весь ряд не передать:
//!
//! ```compile_fail,E0308
//! use fx_domain::RateSeries;
//! use fx_indicators::{Causal, momentum::Extractor};
//! fn cheat(mut extractor: Extractor, series: &RateSeries) {
//!     extractor.step(series);
//! }
//! ```
//!
//! Тот же путь с прошлым собирается:
//!
//! ```
//! use fx_domain::Past;
//! use fx_indicators::{Causal, momentum::Extractor};
//! fn honest(mut extractor: Extractor, past: Past<'_>) {
//!     extractor.step(past);
//! }
//! ```

pub mod calendar;
pub mod dip;
pub mod features;
pub mod level;
pub mod momentum;
pub mod reversal;
mod rolling;
mod rule;
pub mod seasonality;
pub mod storm;

pub use rolling::{RollingMean, RollingStd, RollingWindow, pct_rank};
pub use rule::{Bounds, Causal, Field, Fields, Hit, Rule, Scalar, label, observe, scan};
