"""Выгрузка оракула для `fxm check-null`: панели, прогоны стенда и строки стенда на тех же историях.

    uv run python experiments/null-calibration/export_oracle.py <репозиторий> <пустой каталог>

В каталоге появятся panels/, specs.json, out/<вариант>.{default,tight,exact}.json и null_exact.csv.
default — sklearn как в проекте; tight — тот же lbfgs с tol=1e-12; exact — newton-cholesky с
tol=1e-12: lbfgs останавливается по убыли функции раньше, чем веса сходятся до 1e-6."""
import json
import sys
from pathlib import Path

import pandas as pd

R, O = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
sys.path[:0] = [str(R / "src"), str(R / "experiments/null-calibration"), str(R / "experiments/logreg-v1")]
import harness  # noqa: E402
import run as null  # noqa: E402

SEEDS = 10
WANT = [
    "FINAL_lr_exAll_gate0.3_fpw2", "ref_level_only_fpw0.35", "ref_level_only_fpw1", "lr_hit_mean10",
    "lr_hit_min20", "lr_localmin20", "lr_benefit_pos", "lr_benefit_top", "lr_balanced", "lr_decay1",
    "lr_recent3", "lr_dropshock", "best_pol_cd5cap1", "R_calendar25",
]
SOLVERS = {
    "default": {},
    "tight": {"tol": 1e-12, "max_iter": 100_000},
    "exact": {"solver": "newton-cholesky", "tol": 1e-12, "max_iter": 1000},
}
original_model, original_fit, original_eval = harness.make_model, harness.fit_predict, harness.evaluate_events


def use_solver(params):
    def make(name, C=0.1, cw=None):
        model = original_model(name, C, cw)
        model[-1].set_params(**params)
        return model

    harness.make_model = make


def use_panel(panel):
    harness.panel, harness.idx = panel, panel.index
    harness.splits = harness.make_splits(panel.index)


(O / "panels").mkdir(parents=True, exist_ok=True)
(O / "out").mkdir(exist_ok=True)
panels = [("real", 0, null.REAL)]
panels += [(kind, seed, null.synthetic(kind, seed)) for kind in ("day", "block") for seed in range(SEEDS)]
for kind, seed, panel in panels:
    name = "real" if kind == "real" else f"{kind}-{seed}"
    panel.to_csv(O / f"panels/{name}.csv", index_label="date", float_format="%.17g")

specs = {}
for path in sorted((R / "experiments/logreg-v1/specs").glob("*.json")):
    for spec in json.loads(path.read_text()):
        if spec["name"] in WANT:
            specs.setdefault(spec["name"], spec)
(O / "specs.json").write_text(json.dumps([specs[n] for n in WANT]))

harness.OUT = O / "out"
use_panel(null.REAL)
for variant, params in SOLVERS.items():
    use_solver(params)
    for name in WANT:
        probs = []

        def keep(*args, _probs=probs):
            result = original_fit(*args)
            _probs.append([result[0].tolist(), result[1].tolist()])
            return result

        harness.fit_predict = keep
        summary = harness.run({**specs[name], "dump_events": True})
        summary["events"] = json.loads((O / f"out/events_{name}.json").read_text())
        summary["probs"] = probs
        (O / f"out/{name}.{variant}.json").write_text(json.dumps(summary))
        print(variant, name, flush=True)

# строки стенда на тех же историях, что в эталоне run.py, но с сошедшейся регрессией
harness.fit_predict = original_fit
use_solver(SOLVERS["exact"])
rows = []
for kind, seed, panel in panels:
    use_panel(panel)
    for spec in null.STAND:
        windows = []

        def spy(*args, _windows=windows, **kwargs):
            _windows.append(original_eval(*args, **kwargs))
            return _windows[-1]

        harness.evaluate_events = spy
        harness.run(spec)
        rows.append({"kind": kind, "seed": seed, "rule": spec["name"], **null.pooled(pd.DataFrame(windows))})
    print(kind, seed, flush=True)
pd.DataFrame(rows).to_csv(O / "null_exact.csv", index=False)
