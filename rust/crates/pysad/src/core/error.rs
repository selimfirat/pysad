use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KernelError {
    InvalidArgument(String),
    ShapeMismatch(String),
    CorruptSnapshot(String),
    UnsupportedVersion(u32),
    NonFiniteInput,
    NanInput(&'static str),
    NotFitted(String),
    AllocationOverflow,
}

impl fmt::Display for KernelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            KernelError::InvalidArgument(msg) => write!(f, "Invalid argument: {msg}"),
            KernelError::ShapeMismatch(msg) => write!(f, "Shape mismatch: {msg}"),
            KernelError::CorruptSnapshot(msg) => write!(f, "Corrupt snapshot: {msg}"),
            KernelError::UnsupportedVersion(v) => write!(f, "Unsupported snapshot version: {v}"),
            KernelError::NonFiniteInput => write!(f, "Input contains NaN or Inf values"),
            KernelError::NanInput(name) => write!(f, "{name} does not accept NaN values."),
            KernelError::NotFitted(msg) => write!(f, "Model not fitted: {msg}"),
            KernelError::AllocationOverflow => write!(f, "Allocation size overflow"),
        }
    }
}

impl std::error::Error for KernelError {}

#[cfg(feature = "python")]
impl From<KernelError> for pyo3::PyErr {
    fn from(err: KernelError) -> Self {
        pyo3::exceptions::PyValueError::new_err(err.to_string())
    }
}

pub type KernelResult<T> = Result<T, KernelError>;
