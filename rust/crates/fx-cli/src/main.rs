//! `fxm parity [--root КАТАЛОГ]` — прогон и сверка с эталоном Python.
//! Коды: 0 — сошлось, 2 — расхождения, 1 — сверить не удалось.

use std::path::PathBuf;
use std::process::ExitCode;

use fx_cli::parity;

const USAGE: &str = "использование: fxm parity [--root КАТАЛОГ_РЕПОЗИТОРИЯ]";

fn root_from(args: &[String]) -> Option<PathBuf> {
    match args {
        [command] if command == "parity" => {
            Some(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.."))
        }
        [command, flag, root] if command == "parity" && flag == "--root" => Some(root.into()),
        _ => None,
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(root) = root_from(&args) else {
        eprintln!("{USAGE}");
        return ExitCode::from(1);
    };
    match parity(&root) {
        Ok(report) => {
            println!("{report}");
            if report.mismatches() == 0 {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(2)
            }
        }
        Err(e) => {
            eprintln!("сверить не удалось: {e}");
            ExitCode::from(1)
        }
    }
}
