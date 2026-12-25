"""Свежая выгрузка курсов ЦБ в отдельный файл и сверка со снимком `data/raw/cbr_daily.csv` (ADR-0013).

    uv run python experiments/forward-check/fetch.py

Снимок не меняется. Расхождение хотя бы в одной строке — код возврата 2, файл не записывается."""

from __future__ import annotations

import json
import sys
from datetime import UTC, date, datetime
from pathlib import Path

from fxmoment.config import RAW_START
from fxmoment.data.cbr import DYNAMIC_URL, fetch_all
from fxmoment.data.store import load_raw

HERE = Path(__file__).resolve().parent
KEY = ["currency", "eff_date"]


def main() -> int:
    old = load_raw()
    new = fetch_all(date.fromisoformat(RAW_START), date.today())
    both = old.merge(new, on=KEY, how="outer", suffixes=("_old", "_new"), indicator=True)
    both = both[both["eff_date"] <= old["eff_date"].max()]
    same = (both["_merge"] == "both") & (both["nominal_old"] == both["nominal_new"])
    same &= (both["value_old"] == both["value_new"]) & (both["unit_rate_old"] == both["unit_rate_new"])
    if not same.all():
        print(both[~same].to_string())
        return 2
    new.to_csv(HERE / "cbr_daily.csv", index=False, date_format="%Y-%m-%d")
    meta = {
        "fetched_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": DYNAMIC_URL,
        "rows": len(new),
        "last_eff_date": str(new["eff_date"].max().date()),
        "rows_equal_to_snapshot": int(same.sum()),
        "rows_after_snapshot": int((new["eff_date"] > old["eff_date"].max()).sum()),
    }
    (HERE / "cbr_daily.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(meta, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
