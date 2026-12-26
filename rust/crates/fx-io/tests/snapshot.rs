// вспомогательные функции тестов тоже вправе падать на unwrap
#![allow(clippy::unwrap_used)]

use std::path::Path;

use fx_domain::{Corridor, Currency, PubDate};
use fx_io::{IoError, read_cbr_csv, read_cbr_panel};

const HEADER: &str = "currency,eff_date,nominal,value,unit_rate\n";

fn all_currencies(date: &str) -> String {
    Currency::ALL
        .iter()
        .map(|c| format!("{c},{date},10,5.0,0.5\n"))
        .collect()
}

#[test]
fn publication_axis_and_forward_fill() {
    let csv = format!(
        "{HEADER}{}USD,2021-01-06,1,70.0,70.0\n",
        all_currencies("2021-01-01")
    );
    let panel = read_cbr_csv(csv.as_bytes()).unwrap();
    let day = |d| PubDate::new(2021, 1, d).unwrap();
    assert_eq!(panel.dates(), [PubDate::new(2020, 12, 31).unwrap(), day(5)]);
    let usd = panel.series(Currency::Usd);
    assert_eq!(usd.rates()[1].get(), 70.0);
    // у остальных валют на 05.01 записи нет — переносится последний курс
    assert_eq!(panel.series(Currency::Tjs).rates()[1].get(), 0.5);
}

#[test]
fn bad_values_are_rejected_at_the_border() {
    for row in [
        "USD,2021-01-01,1,0,0\n",
        "USD,2021-01-01,1,nan,nan\n",
        "USD,2021-01-01,10,5.0,5.0\n",
        "XXX,2021-01-01,1,1,1\n",
        "USD,2021-13-01,1,1,1\n",
    ] {
        let csv = format!("{HEADER}{row}");
        assert!(matches!(
            read_cbr_csv(csv.as_bytes()),
            Err(IoError::Cell { line: 2, .. })
        ));
    }
    let twice = format!("{HEADER}USD,2021-01-01,1,1,1\nUSD,2021-01-01,1,1,1\n");
    assert!(matches!(
        read_cbr_csv(twice.as_bytes()),
        Err(IoError::Panel(_))
    ));
}

#[test]
fn project_snapshot_loads() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../data/raw/cbr_daily.csv");
    let panel = read_cbr_panel(&path).unwrap();
    for &corridor in Corridor::ALL {
        let series = panel.series(corridor.currency());
        assert_eq!(series.len(), panel.dates().len());
    }
    // дата действия 2015-01-01 опубликована 2014-12-31
    assert_eq!(panel.dates()[0], PubDate::new(2014, 12, 31).unwrap());
}
