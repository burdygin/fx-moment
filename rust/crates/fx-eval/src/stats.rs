//! Средние и медиана с тем же порядком сложения, что в numpy и pandas.

use std::collections::BTreeMap;

/// Попарное суммирование numpy (блоки по 8 внутри 128).
pub fn sum(values: &[f64]) -> f64 {
    let n = values.len();
    if n < 8 {
        values.iter().fold(0.0, |acc, v| acc + v)
    } else if n <= 128 {
        let mut lanes = [0.0; 8];
        lanes.copy_from_slice(&values[..8]);
        let (chunks, rest) = values[8..].as_chunks::<8>();
        for chunk in chunks {
            for (lane, v) in lanes.iter_mut().zip(chunk) {
                *lane += v;
            }
        }
        let [a, b, c, d, e, f, g, h] = lanes;
        rest.iter()
            .fold(((a + b) + (c + d)) + ((e + f) + (g + h)), |acc, v| acc + v)
    } else {
        let half = n / 2 - (n / 2) % 8;
        sum(&values[..half]) + sum(&values[half..])
    }
}

pub fn mean(values: &[f64]) -> Option<f64> {
    (!values.is_empty()).then(|| sum(values) / values.len() as f64)
}

pub fn median(values: &[f64]) -> Option<f64> {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    (n > 0).then(|| (sorted[(n - 1) / 2] + sorted[n / 2]) / 2.0)
}

/// Средние по группам с суммой по Кахану (`groupby(...).mean()`), вместе с размером группы.
pub fn group_means<K: Ord>(items: impl IntoIterator<Item = (K, f64)>) -> BTreeMap<K, (f64, usize)> {
    let mut groups: BTreeMap<K, (f64, f64, usize)> = BTreeMap::new();
    for (key, value) in items {
        let (sum, compensation, count) = groups.entry(key).or_default();
        let y = value - *compensation;
        let t = *sum + y;
        *compensation = t - *sum - y;
        *sum = t;
        *count += 1;
    }
    groups
        .into_iter()
        .map(|(k, (sum, _, count))| (k, (sum / count as f64, count)))
        .collect()
}

/// Среднее `value`, взвешенное по `weight`; пары с пропуском или нулевым весом не участвуют.
pub fn weighted(pairs: impl IntoIterator<Item = (Option<f64>, f64)>) -> Option<f64> {
    let (mut products, mut weights) = (Vec::new(), Vec::new());
    for (value, weight) in pairs {
        if let Some(v) = value
            && weight > 0.0
        {
            products.push(v * weight);
            weights.push(weight);
        }
    }
    let total = sum(&weights);
    (total > 0.0).then(|| sum(&products) / total)
}
