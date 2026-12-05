//! Zero-dependency fast hashers for hot-path integer/string maps in Rust engines.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

const FX_K: u64 = 0x517c_c1b7_2722_0a95;

/// Fast non-cryptographic hasher following FxHash.
#[derive(Default, Clone)]
pub struct FxHasher {
    hash: u64,
}

impl FxHasher {
    #[inline]
    fn add(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(FX_K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let w = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
            self.add(w);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let w = u32::from_ne_bytes(bytes[..4].try_into().unwrap()) as u64;
            self.add(w);
            bytes = &bytes[4..];
        }
        if bytes.len() >= 2 {
            let w = u16::from_ne_bytes(bytes[..2].try_into().unwrap()) as u64;
            self.add(w);
            bytes = &bytes[2..];
        }
        if !bytes.is_empty() {
            self.add(bytes[0] as u64);
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add(i as u64);
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add(i as u64);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }
}

pub type FxBuildHasher = BuildHasherDefault<FxHasher>;
pub type FxHashMap<K, V> = HashMap<K, V, FxBuildHasher>;

/// Fast mixer for pre-hashed `u128` keys (e.g., xStream bin signatures).
#[derive(Default, Clone)]
pub struct IdentityU128Hasher {
    hash: u64,
}

impl Hasher for IdentityU128Hasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        if bytes.len() == 16 {
            let lo = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
            let hi = u64::from_ne_bytes(bytes[8..16].try_into().unwrap());
            self.hash = lo ^ hi;
        } else {
            let mut h = FxHasher::default();
            h.write(bytes);
            self.hash = h.finish();
        }
    }

    #[inline]
    fn write_u128(&mut self, i: u128) {
        self.hash = (i as u64) ^ ((i >> 64) as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.hash = i;
    }
}

pub type IdentityU128BuildHasher = BuildHasherDefault<IdentityU128Hasher>;
pub type IdentityU128Map<V> = HashMap<u128, V, IdentityU128BuildHasher>;
