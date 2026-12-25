use std::io::Read;
use std::path::Path;

use fx_domain::{Currency, Panel, PanelBuilder, PubDate, Rate};

use crate::{IoError, Table};

/// Допустимое расхождение `value / nominal` с полем `unit_rate` ЦБ (ADR-0002 п. 1).
const NOMINAL_CHECK: f64 = 1e-6;

/// Снимок `data/raw/cbr_daily.csv`: `currency,eff_date,nominal,value,unit_rate`.
pub fn read_cbr_csv(reader: impl Read) -> Result<Panel, IoError> {
    panel(&Table::read(reader)?)
}

pub fn read_cbr_panel(path: &Path) -> Result<Panel, IoError> {
    panel(&Table::open(path)?)
}

fn positive(text: &str) -> Result<f64, String> {
    let value: f64 = text.parse().map_err(|_| format!("не число: {text:?}"))?;
    Rate::new(value).map(Rate::get).map_err(|e| e.to_string())
}

fn panel(table: &Table) -> Result<Panel, IoError> {
    let mut builder = PanelBuilder::default();
    for row in table.rows() {
        let currency: Currency = row.parse("currency", str::parse)?;
        let date = row.parse("eff_date", PubDate::from_effective)?;
        let nominal = row.parse("nominal", positive)?;
        let value = row.parse("value", positive)?;
        let rate = row.parse("unit_rate", |text| {
            let unit = positive(text)?;
            if (value / nominal - unit).abs() > NOMINAL_CHECK * unit {
                return Err(format!("{unit} не равно {value} / {nominal}"));
            }
            Rate::new(unit).map_err(|e| e.to_string())
        })?;
        builder.push(currency, date, rate)?;
    }
    Ok(builder.build()?)
}
