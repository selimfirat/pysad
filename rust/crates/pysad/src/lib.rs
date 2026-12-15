//! Pure-Rust streaming anomaly detection (zero Python dependency).
//!
//! This crate powers [PySAD](https://github.com/selimfirat/pysad) and provides
//! stateful, point-by-point and batch-accelerated online anomaly detectors,
//! drift detectors, preprocessors, postprocessors, streaming evaluation metrics,
//! fused pipelines, and portable `"PSAD"` binary state snapshots.
//!
//! # Quickstart
//!
//! ```rust
//! use pysad::models::half_space_trees::HalfSpaceTreesEngine;
//! use pysad::StreamingDetector;
//!
//! let mut det = HalfSpaceTreesEngine::new(
//!     &[-1.0, -1.0],
//!     &[1.0, 1.0],
//!     25,
//!     15,
//!     100,
//!     42,
//!     None,
//! ).unwrap();
//! det.fit_partial(&[0.0, 0.0]).unwrap();
//! let score = det.score_partial(&[10.0, -10.0]).unwrap();
//! assert!(score.is_finite());
//!
//! let snapshot = det.to_bytes();
//! let restored = HalfSpaceTreesEngine::from_bytes(&snapshot).unwrap();
//! assert!((restored.score_partial(&[10.0, -10.0]).unwrap() - score).abs() < 1e-12);
//! ```

pub mod core;
pub mod models;
pub mod pipeline;
pub mod statistics;
pub mod transforms;

#[cfg(feature = "python")]
#[doc(hidden)]
pub mod legacy;

pub use crate::core::error::{KernelError, KernelResult};
pub use crate::models::StreamingDetector;
