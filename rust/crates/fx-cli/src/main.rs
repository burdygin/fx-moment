//! `fxm parity` — сверка с эталоном Python; `fxm null` — правила на случайных историях;
//! `fxm stand` — варианты стенда; `fxm check-null` — сверка стенда и историй.
//! Коды: 0 — сделано и сошлось, 2 — расхождения, 1 — сделать не удалось.

use std::error::Error;
use std::fs;
use std::io::Write;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::thread::available_parallelism;
use std::time::Instant;

use fx_cli::{
    HEADER, Job, PARTS_HEADER, check_null, csv_line, parity, parse_specs, parts_line, run_jobs,
};
use fx_domain::Panel;
use fx_eval::walk_forward;
use fx_io::{read_cbr_panel, read_panel_csv, read_text};
use fx_null::{Kind, real_panel};
use fx_stand::{Spec, Stand, summarize};

const USAGE: &str = "использование:
  fxm parity [--root КАТАЛОГ]
  fxm null [--kind day|block|both|real] [--seeds A..B] [--specs ФАЙЛ…] [--skip-unsupported]
           [--threads N] [--panel CSV] [--root КАТАЛОГ] [--parts ФАЙЛ]
  fxm stand --specs ФАЙЛ… [--skip-unsupported] [--panel CSV] [--root КАТАЛОГ] [--events]
  fxm check-null --oracle КАТАЛОГ --reference CSV";

#[derive(Debug, Default)]
struct Args {
    root: Option<PathBuf>,
    panel: Option<PathBuf>,
    kind: Option<String>,
    seeds: Option<Range<u64>>,
    specs: Vec<PathBuf>,
    threads: Option<usize>,
    oracle: Option<PathBuf>,
    reference: Option<PathBuf>,
    skip_unsupported: bool,
    events: bool,
    parts: Option<PathBuf>,
}

/// `A..B` (конец не входит) или `A..=B`.
fn seeds(text: &str) -> Option<Range<u64>> {
    let (from, to) = text.split_once("..")?;
    let from = from.parse().ok()?;
    let to: u64 = match to.strip_prefix('=') {
        Some(last) => last.parse::<u64>().ok()?.checked_add(1)?,
        None => to.parse().ok()?,
    };
    Some(from..to)
}

fn arguments(list: &[String]) -> Option<Args> {
    let mut out = Args::default();
    let mut rest = list.iter().peekable();
    while let Some(flag) = rest.next() {
        match flag.as_str() {
            "--skip-unsupported" => out.skip_unsupported = true,
            "--events" => out.events = true,
            "--specs" => {
                while let Some(file) = rest.next_if(|a| !a.starts_with("--")) {
                    out.specs.push(file.into());
                }
            }
            _ => {
                let value = rest.next()?;
                match flag.as_str() {
                    "--root" => out.root = Some(value.into()),
                    "--panel" => out.panel = Some(value.into()),
                    "--parts" => out.parts = Some(value.into()),
                    "--kind" => out.kind = Some(value.clone()),
                    "--seeds" => out.seeds = Some(seeds(value)?),
                    "--threads" => out.threads = Some(value.parse().ok().filter(|n| *n > 0)?),
                    "--oracle" => out.oracle = Some(value.into()),
                    "--reference" => out.reference = Some(value.into()),
                    _ => return None,
                }
            }
        }
    }
    Some(out)
}

fn root(args: &Args) -> PathBuf {
    args.root
        .clone()
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.."))
}

fn panel(args: &Args) -> Result<Panel, Box<dyn Error>> {
    Ok(match &args.panel {
        Some(path) => read_panel_csv(path)?,
        None => real_panel(&read_cbr_panel(&root(args).join("data/raw/cbr_daily.csv"))?)?,
    })
}

fn specs(args: &Args) -> Result<Vec<Spec>, Box<dyn Error>> {
    let mut out = Vec::new();
    let mut skipped = Vec::new();
    for path in &args.specs {
        let list = args.skip_unsupported.then_some(&mut skipped);
        parse_specs(&read_text(path)?, &mut out, list)?;
    }
    for line in &skipped {
        eprintln!("пропущен {line}");
    }
    Ok(out)
}

fn null(args: &Args) -> Result<(), Box<dyn Error>> {
    let panel = panel(args)?;
    let specs = specs(args)?;
    let kinds: &[Option<Kind>] = match args.kind.as_deref() {
        None if args.panel.is_some() && args.seeds.is_none() => &[None],
        Some("real") => &[None],
        Some("day") => &[Some(Kind::Day)],
        Some("block") => &[Some(Kind::Block)],
        None | Some("both") => &[Some(Kind::Day), Some(Kind::Block)],
        Some(other) => return Err(format!("нет вида ряда {other}").into()),
    };
    let range = args.seeds.clone().unwrap_or(0..1);
    let own = if args.panel.is_some() {
        "panel"
    } else {
        "real"
    };
    let jobs: Vec<Job> = if kinds == [None] {
        vec![Job {
            kind: None,
            seed: 0,
            label: own,
        }]
    } else {
        range
            .flat_map(|seed| {
                kinds.iter().flatten().map(move |&kind| Job {
                    kind: Some(kind),
                    seed,
                    label: kind.as_str(),
                })
            })
            .collect()
    };
    let threads = args
        .threads
        .unwrap_or_else(|| available_parallelism().map_or(1, usize::from));
    let started = Instant::now();
    let done = run_jobs(&panel, &specs, &jobs, threads)?;
    let spent = started.elapsed().as_secs_f64();
    let mut out = std::io::stdout().lock();
    writeln!(out, "{HEADER}")?;
    for (&job, history) in jobs.iter().zip(&done) {
        for row in &history.rows {
            writeln!(out, "{}", csv_line(job, row))?;
        }
    }
    if let Some(path) = &args.parts {
        let mut text = format!("{PARTS_HEADER}\n");
        for (&job, history) in jobs.iter().zip(&done) {
            for part in &history.parts {
                text.push_str(&parts_line(job, part));
                text.push('\n');
            }
        }
        fs::write(path, text)?;
    }
    eprintln!(
        "историй {}, вариантов стенда {}, потоков {threads}: {spent:.3} с",
        jobs.len(),
        specs.len()
    );
    Ok(())
}

/// Сводка каждого варианта; с `--events` — даты сигналов.
fn stand(args: &Args) -> Result<(), Box<dyn Error>> {
    let panel = panel(args)?;
    let specs = specs(args)?;
    let splits = walk_forward(panel.dates())?;
    let mut stand = Stand::new(&panel, &splits)?;
    let mut out = std::io::stdout().lock();
    writeln!(
        out,
        "{}",
        if args.events {
            "name,corridor,date"
        } else {
            "name,lift_pooled,benefit_excess_med,fpw,n_events"
        }
    )?;
    let number = |v: Option<f64>| v.map_or(String::new(), |v| v.to_string());
    for spec in &specs {
        let run = stand.run(spec)?;
        if args.events {
            for (corridor, dates) in &run.events {
                for date in dates {
                    writeln!(out, "{},{corridor},{date}", spec.name)?;
                }
            }
        } else if let Some(s) = summarize(&run) {
            writeln!(
                out,
                "{},{},{},{},{}",
                spec.name,
                number(s.lift_pooled),
                number(s.benefit_excess_med),
                number(s.fpw),
                s.n_events
            )?;
        }
    }
    Ok(())
}

fn run(command: &str, args: &Args) -> Result<usize, Box<dyn Error>> {
    Ok(match command {
        "parity" => {
            let report = parity(&root(args))?;
            println!("{report}");
            report.mismatches()
        }
        "check-null" => {
            let (Some(oracle), Some(reference)) = (&args.oracle, &args.reference) else {
                return Err(USAGE.into());
            };
            let report = check_null(oracle, reference)?;
            println!("{report}");
            report.mismatches()
        }
        "null" => {
            null(args)?;
            0
        }
        "stand" => {
            stand(args)?;
            0
        }
        _ => return Err(USAGE.into()),
    })
}

fn main() -> ExitCode {
    let list: Vec<String> = std::env::args().skip(1).collect();
    let parsed = list
        .split_first()
        .and_then(|(command, rest)| Some((command, arguments(rest)?)));
    let Some((command, args)) = parsed else {
        eprintln!("{USAGE}");
        return ExitCode::from(1);
    };
    match run(command, &args) {
        Ok(0) => ExitCode::SUCCESS,
        Ok(_) => ExitCode::from(2),
        Err(e) => {
            eprintln!("не удалось: {e}");
            ExitCode::from(1)
        }
    }
}
