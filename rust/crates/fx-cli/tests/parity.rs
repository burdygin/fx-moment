// вспомогательные функции тестов тоже вправе падать на unwrap
#![allow(clippy::unwrap_used)]

use std::path::Path;

use fx_cli::parity;

/// Полная сверка с эталоном: ни одного расхождения и ни одного пустого сравнения.
#[test]
fn matches_the_python_reference() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let report = parity(&root).unwrap();
    assert!(report.files.iter().all(|f| f.rows > 0));
    assert_eq!(report.mismatches(), 0, "{report}");
}
