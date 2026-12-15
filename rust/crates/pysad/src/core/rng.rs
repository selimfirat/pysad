use crate::core::error::{KernelError, KernelResult};
use crate::core::snapshot::{SnapshotReader, SnapshotWriter};

/// Exact NumPy RandomState-compatible MT19937 PRNG + cached polar normal state.
#[derive(Debug, Clone)]
pub struct Mt19937 {
    key: [u32; 624],
    pos: usize,
    has_gauss: i32,
    gauss: f64,
}

impl Default for Mt19937 {
    fn default() -> Self {
        Self::from_seed(0)
    }
}

impl Mt19937 {
    const N: usize = 624;
    const M: usize = 397;
    const MATRIX_A: u32 = 0x9908_b0df;
    const UPPER_MASK: u32 = 0x8000_0000;
    const LOWER_MASK: u32 = 0x7fff_ffff;

    pub fn from_seed(seed: u32) -> Self {
        let mut key = [0u32; Self::N];
        key[0] = seed;
        for i in 1..Self::N {
            let prev = key[i - 1];
            key[i] = 1_812_433_253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(i as u32);
        }
        Self {
            key,
            pos: Self::N,
            has_gauss: 0,
            gauss: 0.0,
        }
    }

    pub fn from_raw_state(key: [u32; 624], pos: usize, has_gauss: i32, gauss: f64) -> KernelResult<Self> {
        if pos > Self::N {
            return Err(KernelError::CorruptSnapshot("MT19937 pos > 624".into()));
        }
        Ok(Self {
            key,
            pos,
            has_gauss,
            gauss,
        })
    }

    pub fn from_state_slice(
        keys: &[u32],
        pos: usize,
        has_gauss: i32,
        gauss: f64,
    ) -> KernelResult<Self> {
        if keys.len() != Self::N {
            return Err(KernelError::InvalidArgument(format!(
                "MT19937 requires 624 state words, got {}",
                keys.len()
            )));
        }
        let mut arr = [0u32; Self::N];
        arr.copy_from_slice(keys);
        Self::from_raw_state(arr, pos, has_gauss, gauss)
    }

    pub fn write_snapshot(&self, w: &mut SnapshotWriter) {
        w.write_usize(self.pos);
        w.write_i32(self.has_gauss);
        w.write_f64(self.gauss);
        for &word in &self.key {
            w.write_u32(word);
        }
    }

    pub fn read_snapshot(r: &mut SnapshotReader<'_>) -> KernelResult<Self> {
        let pos = r.read_usize()?;
        let has_gauss = r.read_i32()?;
        let gauss = r.read_f64()?;
        let mut key = [0u32; 624];
        for slot in &mut key {
            *slot = r.read_u32()?;
        }
        Self::from_raw_state(key, pos, has_gauss, gauss)
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        if self.pos >= Self::N {
            self.twist();
        }
        let mut y = self.key[self.pos];
        self.pos += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    fn twist(&mut self) {
        const MAG01: [u32; 2] = [0x0, Mt19937::MATRIX_A];
        for kk in 0..(Self::N - Self::M) {
            let y = (self.key[kk] & Self::UPPER_MASK) | (self.key[kk + 1] & Self::LOWER_MASK);
            self.key[kk] = self.key[kk + Self::M] ^ (y >> 1) ^ MAG01[(y & 0x1) as usize];
        }
        for kk in (Self::N - Self::M)..(Self::N - 1) {
            let y = (self.key[kk] & Self::UPPER_MASK) | (self.key[kk + 1] & Self::LOWER_MASK);
            self.key[kk] =
                self.key[kk + Self::M - Self::N] ^ (y >> 1) ^ MAG01[(y & 0x1) as usize];
        }
        let y = (self.key[Self::N - 1] & Self::UPPER_MASK) | (self.key[0] & Self::LOWER_MASK);
        self.key[Self::N - 1] = self.key[Self::M - 1] ^ (y >> 1) ^ MAG01[(y & 0x1) as usize];
        self.pos = 0;
    }

    /// Matches NumPy `rk_double`: 53-bit float in `[0, 1)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        let a = (self.next_u32() >> 5) as f64;
        let b = (self.next_u32() >> 6) as f64;
        (a * 67_108_864.0 + b) / 9_007_199_254_740_992.0
    }

    /// Matches NumPy `rk_interval`: uniform integer in `[0, max]` inclusive.
    #[inline]
    pub fn interval(&mut self, max: u32) -> u32 {
        if max == 0 {
            return 0;
        }
        let mut mask = max;
        mask |= mask >> 1;
        mask |= mask >> 2;
        mask |= mask >> 4;
        mask |= mask >> 8;
        mask |= mask >> 16;

        let mut value;
        loop {
            value = self.next_u32() & mask;
            if value <= max {
                break;
            }
        }
        value
    }

    /// Matches NumPy `randint(low, high)` for `0 <= low < high <= u32::MAX`.
    #[inline]
    pub fn randint_usize(&mut self, low: usize, high: usize) -> usize {
        if high <= low + 1 {
            return low;
        }
        let span = (high - low - 1) as u32;
        low + self.interval(span) as usize
    }

    /// Matches NumPy `uniform(low, high)`.
    #[inline]
    pub fn uniform(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.next_f64()
    }

    /// Matches NumPy `RandomState.choice(n, size=k, replace=False)` (`permutation(n)[:k]`).
    pub fn choice_without_replacement(&mut self, n: usize, k: usize) -> Vec<usize> {
        let take = k.min(n);
        let mut perm: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = self.interval(i as u32) as usize;
            perm.swap(i, j);
        }
        perm.truncate(take);
        perm
    }

    /// Matches NumPy `rk_gauss`: polar Box-Muller standard normal.
    pub fn standard_normal(&mut self) -> f64 {
        if self.has_gauss != 0 {
            let tmp = self.gauss;
            self.has_gauss = 0;
            self.gauss = 0.0;
            return tmp;
        }
        loop {
            let x1 = 2.0 * self.next_f64() - 1.0;
            let x2 = 2.0 * self.next_f64() - 1.0;
            let r2 = x1 * x1 + x2 * x2;
            if r2 < 1.0 && r2 != 0.0 {
                let f = (-2.0 * r2.ln() / r2).sqrt();
                self.gauss = f * x1;
                self.has_gauss = 1;
                return f * x2;
            }
        }
    }

    /// Matches NumPy `gumbel(0, 1)`.
    pub fn gumbel(&mut self) -> f64 {
        loop {
            let u = 1.0 - self.next_f64();
            if u < 1.0 && u > 0.0 {
                return -(-u.ln()).ln();
            } else if u == 1.0 {
                return f64::INFINITY;
            }
        }
    }
}

/// Fast deterministic SplitMix64 generator for seed expansion or standalone C API.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)
    }
}

#[cfg(test)]
mod tests {
    use super::Mt19937;

    #[test]
    fn mt19937_matches_numpy_random_state_42() {
        let mut rng = Mt19937::from_seed(42);
        let r0 = rng.next_f64();
        let r1 = rng.next_f64();
        let r2 = rng.next_f64();
        assert!((r0 - 0.3745401188473625).abs() < 1e-16);
        assert!((r1 - 0.9507143064099162).abs() < 1e-16);
        assert!((r2 - 0.7319939418114051).abs() < 1e-16);

        let mut rng_norm = Mt19937::from_seed(42);
        let n0 = rng_norm.standard_normal();
        let n1 = rng_norm.standard_normal();
        let n2 = rng_norm.standard_normal();
        assert!((n0 - 0.4967141530112327).abs() < 1e-15);
        assert!((n1 - (-0.13826430117118466)).abs() < 1e-15);
        assert!((n2 - 0.6476885381006925).abs() < 1e-15);

        let mut rng_g = Mt19937::from_seed(42);
        let g0 = rng_g.gumbel();
        let g1 = rng_g.gumbel();
        assert!((g0 - 0.7565810534288353).abs() < 1e-15);
        assert!((g1 - (-1.101980420444563)).abs() < 1e-15);

        let mut rng_int = Mt19937::from_seed(42);
        let ints: Vec<usize> = (0..5).map(|_| rng_int.randint_usize(0, 10)).collect();
        assert_eq!(ints, vec![6, 3, 7, 4, 6]);

        let mut rng_choice = Mt19937::from_seed(42);
        assert_eq!(rng_choice.choice_without_replacement(10, 4), vec![8, 1, 5, 0]);
        let mut rng_choice2 = Mt19937::from_seed(7);
        assert_eq!(
            rng_choice2.choice_without_replacement(15, 6),
            vec![8, 5, 10, 2, 12, 0]
        );
    }
}
