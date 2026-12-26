//! Логистическая регрессия с L2: минимум `C·Σ wᵢ·logloss + ‖β‖²/2`, свободный член без штрафа.
//! Тот же функционал, что у sklearn; задача строго выпуклая, решаем Ньютоном до конца.

/// Наибольшее изменение любого веса, при котором решение считается найденным.
const STEP_TOLERANCE: f64 = 1e-9;
const MAX_ITERATIONS: usize = 100;
const MAX_HALVINGS: usize = 40;

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum FitError {
    #[error("в обучении нет обоих классов")]
    OneClass,
    #[error("матрица вторых производных вырождена")]
    Singular,
    #[error("Ньютон не сошёлся")]
    NoConvergence,
}

/// `RobustScaler`: вычесть медиану, поделить на межквартильный размах.
#[derive(Debug, Clone)]
pub struct RobustScaler {
    center: Vec<f64>,
    scale: Vec<f64>,
}

/// `numpy.percentile` с линейной интерполяцией по отсортированным значениям.
pub fn quantile(sorted: &[f64], q: f64) -> f64 {
    let position = q * (sorted.len() - 1) as f64;
    let low = position.floor() as usize;
    let high = (low + 1).min(sorted.len() - 1);
    let t = position - low as f64;
    let (a, b) = (sorted[low], sorted[high]);
    if t >= 0.5 {
        b - (b - a) * (1.0 - t)
    } else {
        a + (b - a) * t
    }
}

impl RobustScaler {
    /// `rows` — строки подряд по `width` значений.
    pub fn fit(rows: &[f64], width: usize) -> Self {
        let mut center = Vec::with_capacity(width);
        let mut scale = Vec::with_capacity(width);
        for column in 0..width {
            let mut values: Vec<f64> = rows.iter().skip(column).step_by(width).copied().collect();
            values.sort_by(f64::total_cmp);
            center.push(quantile(&values, 0.5));
            let range = quantile(&values, 0.75) - quantile(&values, 0.25);
            scale.push(if range < 10.0 * f64::EPSILON {
                1.0
            } else {
                range
            });
        }
        Self { center, scale }
    }

    pub fn apply(&self, rows: &mut [f64]) {
        for row in rows.chunks_exact_mut(self.center.len()) {
            for ((v, c), s) in row.iter_mut().zip(&self.center).zip(&self.scale) {
                *v = (*v - c) / s;
            }
        }
    }
}

/// Веса признаков и свободный член (последним).
#[derive(Debug, Clone)]
pub struct LogisticModel {
    weights: Vec<f64>,
}

fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

impl LogisticModel {
    fn score(weights: &[f64], row: &[f64]) -> f64 {
        row.iter().zip(weights).map(|(x, w)| x * w).sum::<f64>() + weights[row.len()]
    }

    /// Вероятность положительного класса для каждой строки.
    pub fn predict(&self, rows: &[f64]) -> Vec<f64> {
        rows.chunks_exact(self.weights.len() - 1)
            .map(|row| sigmoid(Self::score(&self.weights, row)))
            .collect()
    }

    pub fn weights(&self) -> &[f64] {
        &self.weights
    }
}

struct Problem<'a> {
    rows: &'a [f64],
    labels: &'a [bool],
    /// `C · wᵢ`.
    costs: &'a [f64],
    width: usize,
}

impl Problem<'_> {
    fn loss(&self, weights: &[f64]) -> f64 {
        let data: f64 = self
            .rows
            .chunks_exact(self.width)
            .zip(self.labels)
            .zip(self.costs)
            .map(|((row, &y), &cost)| {
                let z = LogisticModel::score(weights, row);
                let margin = if y { z } else { -z };
                // log(1 + e^{-margin}) без переполнения
                let tail = (-margin.abs()).exp().ln_1p();
                cost * (tail + (-margin).max(0.0))
            })
            .sum();
        data + 0.5 * weights[..self.width].iter().map(|w| w * w).sum::<f64>()
    }

    /// Градиент и нижний треугольник матрицы вторых производных.
    fn derivatives(&self, weights: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let size = self.width + 1;
        let mut gradient = vec![0.0; size];
        let mut hessian = vec![0.0; size * size];
        let mut full = vec![1.0; size];
        for ((row, &y), &cost) in self
            .rows
            .chunks_exact(self.width)
            .zip(self.labels)
            .zip(self.costs)
        {
            let p = sigmoid(LogisticModel::score(weights, row));
            let residual = cost * (p - f64::from(u8::from(y)));
            let curvature = cost * p * (1.0 - p);
            full[..self.width].copy_from_slice(row);
            for (i, &x) in full.iter().enumerate() {
                gradient[i] += residual * x;
                let v = curvature * x;
                for (h, &other) in hessian[i * size..=i * size + i].iter_mut().zip(&full) {
                    *h += v * other;
                }
            }
        }
        for i in 0..self.width {
            gradient[i] += weights[i];
            hessian[i * size + i] += 1.0;
        }
        (gradient, hessian)
    }
}

/// Решить `A·x = b` разложением Холецкого по нижнему треугольнику `a`.
fn solve(mut a: Vec<f64>, mut b: Vec<f64>) -> Result<Vec<f64>, FitError> {
    let n = b.len();
    for j in 0..n {
        let diagonal = a[j * n + j] - (0..j).map(|k| a[j * n + k] * a[j * n + k]).sum::<f64>();
        if diagonal <= 0.0 || diagonal.is_nan() {
            return Err(FitError::Singular);
        }
        let root = diagonal.sqrt();
        a[j * n + j] = root;
        for i in j + 1..n {
            let dot: f64 = (0..j).map(|k| a[i * n + k] * a[j * n + k]).sum();
            a[i * n + j] = (a[i * n + j] - dot) / root;
        }
    }
    for i in 0..n {
        let dot: f64 = (0..i).map(|k| a[i * n + k] * b[k]).sum();
        b[i] = (b[i] - dot) / a[i * n + i];
    }
    for i in (0..n).rev() {
        let dot: f64 = (i + 1..n).map(|k| a[k * n + i] * b[k]).sum();
        b[i] = (b[i] - dot) / a[i * n + i];
    }
    Ok(b)
}

/// Обучить по строкам `rows` (подряд по `width`), веса наблюдений уже умножены на `C`.
/// `start` — решение соседней задачи, чтобы сойтись быстрее.
pub fn fit(
    rows: &[f64],
    labels: &[bool],
    costs: &[f64],
    width: usize,
    start: Option<&LogisticModel>,
) -> Result<LogisticModel, FitError> {
    if labels.iter().all(|&y| y) || !labels.iter().any(|&y| y) {
        return Err(FitError::OneClass);
    }
    let problem = Problem {
        rows,
        labels,
        costs,
        width,
    };
    let mut weights = start
        .filter(|m| m.weights.len() == width + 1)
        .map_or_else(|| vec![0.0; width + 1], |m| m.weights.clone());
    let mut loss = problem.loss(&weights);
    for _ in 0..MAX_ITERATIONS {
        let (gradient, hessian) = problem.derivatives(&weights);
        let step = solve(hessian, gradient.clone())?;
        let largest = step.iter().fold(0.0_f64, |acc, s| acc.max(s.abs()));
        let slope: f64 = gradient.iter().zip(&step).map(|(g, s)| g * s).sum();
        let mut scale = 1.0;
        let mut accepted = false;
        for _ in 0..MAX_HALVINGS {
            let next: Vec<f64> = weights
                .iter()
                .zip(&step)
                .map(|(w, s)| w - scale * s)
                .collect();
            let value = problem.loss(&next);
            // у самого минимума убыль меньше точности суммы: берём полный шаг
            if value <= loss - 1e-4 * scale * slope || slope <= 1e-12 * loss.abs() {
                (weights, loss, accepted) = (next, value, true);
                break;
            }
            scale *= 0.5;
        }
        if largest < STEP_TOLERANCE {
            return Ok(LogisticModel { weights });
        }
        if !accepted {
            break;
        }
    }
    Err(FitError::NoConvergence)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    #[test]
    fn solution_has_zero_gradient() {
        let rows = [-2.0, -1.0, 0.0, 0.5, 1.0, 2.0];
        let labels = [false, false, true, false, true, true];
        let costs = [0.1; 6];
        let model = fit(&rows, &labels, &costs, 1, None).unwrap();
        let problem = Problem {
            rows: &rows,
            labels: &labels,
            costs: &costs,
            width: 1,
        };
        let (gradient, _) = problem.derivatives(model.weights());
        assert!(gradient.iter().all(|g| g.abs() < 1e-9), "{gradient:?}");
    }

    #[test]
    fn one_class_is_refused() {
        let error = fit(&[1.0, 2.0], &[true, true], &[1.0, 1.0], 1, None).unwrap_err();
        assert_eq!(error, FitError::OneClass);
    }

    #[test]
    fn quantile_matches_numpy_linear() {
        assert!((quantile(&[1.0, 2.0, 4.0, 8.0], 0.75) - 5.0).abs() < 1e-12);
    }
}
