//! `fxm null`: случайные истории на нескольких потоках. Порядок строк задан заданиями, а не
//! потоками.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use fx_domain::Panel;
use fx_null::{HistoryError, Kind, Pooled, Sampler, SyntheticError, history};
use fx_stand::Spec;

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum NullError {
    #[error(transparent)]
    Synthetic(#[from] SyntheticError),
    #[error(transparent)]
    History(#[from] HistoryError),
    #[error("поток расчёта аварийно завершился")]
    Worker,
}

/// Одна история: случайная или сама переданная панель (`kind` = `None`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Job {
    pub kind: Option<Kind>,
    pub seed: u64,
    pub label: &'static str,
}

/// Место под строки одной истории.
type Slot = Mutex<Option<Result<Vec<Pooled>, NullError>>>;

/// Считает задания на `threads` потоках и отдаёт их строки в порядке заданий.
pub fn run_jobs(
    panel: &Panel,
    specs: &[Spec],
    jobs: &[Job],
    threads: usize,
) -> Result<Vec<Vec<Pooled>>, NullError> {
    let sampler = jobs
        .iter()
        .any(|j| j.kind.is_some())
        .then(|| Sampler::new(panel))
        .transpose()?;
    let next = AtomicUsize::new(0);
    let done: Vec<Slot> = jobs.iter().map(|_| Mutex::new(None)).collect();
    thread::scope(|scope| {
        for _ in 0..threads.clamp(1, jobs.len().max(1)) {
            scope.spawn(|| {
                loop {
                    let at = next.fetch_add(1, Ordering::Relaxed);
                    let Some(job) = jobs.get(at) else { break };
                    let rows = match (job.kind, &sampler) {
                        (Some(kind), Some(sampler)) => sampler
                            .sample(kind, job.seed)
                            .map_err(NullError::from)
                            .and_then(|p| history(&p, specs).map_err(Into::into)),
                        _ => history(panel, specs).map_err(Into::into),
                    };
                    if let Ok(mut slot) = done[at].lock() {
                        *slot = Some(rows);
                    }
                }
            });
        }
    });
    done.into_iter()
        .map(|slot| {
            slot.into_inner()
                .ok()
                .flatten()
                .unwrap_or(Err(NullError::Worker))
        })
        .collect()
}

pub const HEADER: &str = "kind,seed,rule,events,hit,base,lift,excess_bps,fwd_bps";

/// Строка CSV; имя правила с запятой берётся в кавычки, пропуск — пустая ячейка.
pub fn csv_line(job: Job, row: &Pooled) -> String {
    let number = |v: Option<f64>| v.map_or(String::new(), |v| v.to_string());
    let rule = if row.rule.contains([',', '"', '\n']) {
        format!("\"{}\"", row.rule.replace('"', "\"\""))
    } else {
        row.rule.clone()
    };
    format!(
        "{},{},{rule},{},{},{},{},{},{}",
        job.label,
        job.seed,
        row.events,
        number(row.hit),
        number(row.base),
        number(row.lift),
        number(row.excess_bps),
        number(row.fwd_bps),
    )
}
