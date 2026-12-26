//! SplitMix64: маленький воспроизводимый генератор. С numpy не совпадает и не должен.

#[derive(Debug, Clone)]
pub struct Rng(u64);

const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

impl Rng {
    /// Поток по паре «вид ряда, зерно»: соседние зёрна не дают сдвинутых копий друг друга.
    pub fn new(stream: u64, seed: u64) -> Self {
        let mut mixer = Self(seed);
        let mixed = mixer.next_u64() ^ stream;
        Self(Self(mixed).next_u64())
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(GOLDEN);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Равномерно из `0..bound` (отбраковка убирает смещение).
    pub fn below(&mut self, bound: u64) -> u64 {
        let bound = bound.max(1);
        let limit = u64::MAX - u64::MAX % bound;
        loop {
            let value = self.next_u64();
            if value < limit {
                return value % bound;
            }
        }
    }

    pub fn sign(&mut self) -> f64 {
        if self.next_u64() >> 63 == 0 {
            1.0
        } else {
            -1.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_same_stream_and_kinds_differ() {
        let take = |stream, seed| {
            let mut rng = Rng::new(stream, seed);
            (0..8).map(|_| rng.next_u64()).collect::<Vec<_>>()
        };
        assert_eq!(take(1, 7), take(1, 7));
        assert_ne!(take(1, 7), take(2, 7));
        assert_ne!(take(1, 7)[1..], take(1, 8)[..7]);
    }

    #[test]
    fn below_stays_in_range() {
        let mut rng = Rng::new(1, 1);
        assert!((0..1000).all(|_| rng.below(20) < 20));
    }
}
