//! Эталонные события готового индикатора как внешний вход.

use fx_backtest::Imported;
use fx_domain::{IndicatorId, PubDate, Strength};
use fx_eval::SplitId;
use fx_io::{IoError, Table};

pub(crate) fn imported(table: &Table, indicator: IndicatorId) -> Result<Vec<Imported>, IoError> {
    let mut out = Vec::new();
    for row in table.rows() {
        if row.parse("indicator", str::parse::<IndicatorId>)? != indicator {
            continue;
        }
        out.push(Imported {
            date: row.parse("date", PubDate::parse)?,
            corridor: row.parse("corridor", str::parse)?,
            indicator,
            label: row.text("indicator_label")?.to_owned(),
            scenario: row.parse("scenario", str::parse)?,
            direction: row.parse("direction", str::parse)?,
            strength: row.parse("strength", |t| {
                let value = t.parse::<f64>().map_err(|e| e.to_string())?;
                Strength::new(value).map_err(|e| e.to_string())
            })?,
            speed: row.parse("speed", str::parse)?,
            split: SplitId(row.parse("split", str::parse)?),
            params: row.text("params")?.to_owned(),
            facts: row.text("facts")?.to_owned(),
        });
    }
    Ok(out)
}
