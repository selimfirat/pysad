use crate::core::error::{KernelError, KernelResult};

pub const SNAPSHOT_MAGIC: [u8; 4] = *b"PSAD";
pub const SNAPSHOT_VERSION: u32 = 1;
const HEADER_LEN: usize = 26;

/// Model type identifiers stored inside validated `"PSAD"` snapshots.
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelTag {
    Loda = 1,
    HalfSpaceTrees = 2,
    Rrcf = 3,
    StreamKmPlusPlus = 4,
    ExactStorm = 5,
    Pewma = 6,
    Mad = 7,
    Sad = 8,
    KnnCad = 9,
    Conformal = 10,
    Drain = 11,
    OneShotStl = 12,
    RsHash = 13,
    XStream = 14,
    OnlineIsolationForest = 15,
    Damp = 16,
    Sand = 17,
    Expose = 18,
    StandardScaler = 19,
    SdoStream = 20,
    Loop = 21,
    Teda = 22,
    MStream = 23,
    IncrementalLof = 24,
    OnlineOcsvm = 25,
    Midas = 26,
    Adwin = 27,
    Ddm = 28,
    Eddm = 29,
    PageHinkley = 30,
    AveragePost = 31,
    MaxPost = 32,
    ZScorePost = 33,
    TimeDecayedAuroc = 34,
    WindowedAuroc = 35,
    FluxEv = 36,
    DenStream = 37,
    KitNet = 38,
    Absad = 39,
    Dilof = 40,
    Milof = 41,
    ThreshLeap = 42,
    Nets = 43,
    Mcod = 44,
    Cpod = 45,
    Kelos = 46,
    Stare = 47,
    AnyOut = 48,
    ApproxStorm = 49,
    D3 = 50,
    OnlineKMeans = 51,
    StreamingRhf = 52,
    RsForest = 53,
    MemStream = 54,
    SmartSifter = 55,
    SeasonalEsd = 56,
    Htm = 57,
    Inqmad = 58,
    FeedbackHst = 59,
    Gnga = 60,
    Idks = 61,
    MatrixProfile = 62,
    PcbIsolationForest = 63,
    OesnnUad = 64,
    SedanSpot = 65,
    ChangeFinder = 66,
    StreamingAutoregressive = 67,
    SpectralResidual = 68,
    LocalPolynomial = 69,
    Adems = 70,
    Frahst = 71,
    RelativeEntropy = 72,
    HoltWinters = 73,
    CostSensitiveStream = 74,
    ZeroShotEmbedding = 75,
    MinMaxScaler = 76,
    InstanceStandardScaler = 77,
    InstanceUnitNormScaler = 78,
    ShingleTransformer = 79,
    SeasonalTrendDecomposer = 80,
    StreamhashProjector = 81,
    MedianPost = 82,
    ThresholdFilter = 83,
    QuantileFilter = 84,
    NonparametricDynamicThreshold = 85,
    GaussianTailCalibrator = 86,
    AnomalyLikelihoodCalibrator = 87,
    SpotCalibrator = 88,
    ConformalTsfmCalibrator = 89,
    FusedPipeline = 100,
}

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

pub struct SnapshotWriter {
    payload: Vec<u8>,
}

impl Default for SnapshotWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl SnapshotWriter {
    pub fn new() -> Self {
        Self {
            payload: Vec::with_capacity(256),
        }
    }

    #[inline]
    pub fn write_u8(&mut self, v: u8) {
        self.payload.push(v);
    }

    #[inline]
    pub fn write_bool(&mut self, v: bool) {
        self.payload.push(u8::from(v));
    }

    #[inline]
    pub fn write_u16(&mut self, v: u16) {
        self.payload.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_u32(&mut self, v: u32) {
        self.payload.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_i32(&mut self, v: i32) {
        self.payload.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_u64(&mut self, v: u64) {
        self.payload.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_i64(&mut self, v: i64) {
        self.payload.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }

    #[inline]
    pub fn write_f64(&mut self, v: f64) {
        self.payload.extend_from_slice(&v.to_le_bytes());
    }

    pub fn write_bytes(&mut self, bytes: &[u8]) {
        self.write_u64(bytes.len() as u64);
        self.payload.extend_from_slice(bytes);
    }

    pub fn write_str(&mut self, s: &str) {
        self.write_bytes(s.as_bytes());
    }

    pub fn write_vec_f64(&mut self, xs: &[f64]) {
        self.write_u64(xs.len() as u64);
        self.payload.reserve(xs.len() * 8);
        for &v in xs {
            self.payload.extend_from_slice(&v.to_le_bytes());
        }
    }

    pub fn write_vec_i32(&mut self, xs: &[i32]) {
        self.write_u64(xs.len() as u64);
        self.payload.reserve(xs.len() * 4);
        for &v in xs {
            self.payload.extend_from_slice(&v.to_le_bytes());
        }
    }

    pub fn write_vec_u32(&mut self, xs: &[u32]) {
        self.write_u64(xs.len() as u64);
        self.payload.reserve(xs.len() * 4);
        for &v in xs {
            self.payload.extend_from_slice(&v.to_le_bytes());
        }
    }

    pub fn write_vec_i64(&mut self, xs: &[i64]) {
        self.write_u64(xs.len() as u64);
        self.payload.reserve(xs.len() * 8);
        for &v in xs {
            self.payload.extend_from_slice(&v.to_le_bytes());
        }
    }

    pub fn write_vec_usize(&mut self, xs: &[usize]) {
        self.write_u64(xs.len() as u64);
        self.payload.reserve(xs.len() * 8);
        for &v in xs {
            self.write_usize(v);
        }
    }

    pub fn write_vec_u8(&mut self, xs: &[u8]) {
        self.write_bytes(xs);
    }

    pub fn write_option_f64(&mut self, opt: Option<f64>) {
        match opt {
            Some(v) => {
                self.write_bool(true);
                self.write_f64(v);
            }
            None => self.write_bool(false),
        }
    }

    pub fn write_option_usize(&mut self, opt: Option<usize>) {
        match opt {
            Some(v) => {
                self.write_bool(true);
                self.write_usize(v);
            }
            None => self.write_bool(false),
        }
    }

    pub fn finish(self, tag: ModelTag) -> Vec<u8> {
        let payload_len = self.payload.len() as u64;
        let mut out = Vec::with_capacity(HEADER_LEN + self.payload.len());
        out.extend_from_slice(&SNAPSHOT_MAGIC);
        out.extend_from_slice(&SNAPSHOT_VERSION.to_le_bytes());
        out.extend_from_slice(&(tag as u16).to_le_bytes());
        out.extend_from_slice(&payload_len.to_le_bytes());
        // Checksum placeholder, then compute over header[0..18] + payload.
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in &out {
            hash ^= b as u64;
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        for &b in &self.payload {
            hash ^= b as u64;
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        out.extend_from_slice(&hash.to_le_bytes());
        out.extend_from_slice(&self.payload);
        out
    }
}

pub struct SnapshotReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> SnapshotReader<'a> {
    pub fn open(bytes: &'a [u8], expected_tag: ModelTag) -> KernelResult<Self> {
        if bytes.len() < HEADER_LEN {
            return Err(KernelError::CorruptSnapshot("Snapshot header too short".into()));
        }
        if bytes[0..4] != SNAPSHOT_MAGIC {
            return Err(KernelError::CorruptSnapshot("Invalid magic header".into()));
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if version != SNAPSHOT_VERSION {
            return Err(KernelError::UnsupportedVersion(version));
        }
        let tag = u16::from_le_bytes(bytes[8..10].try_into().unwrap());
        if tag != expected_tag as u16 {
            return Err(KernelError::CorruptSnapshot(format!(
                "Snapshot model tag mismatch: expected {}, got {tag}",
                expected_tag as u16
            )));
        }
        let payload_len = u64::from_le_bytes(bytes[10..18].try_into().unwrap());
        let expected_end = (HEADER_LEN as u64)
            .checked_add(payload_len)
            .ok_or(KernelError::CorruptSnapshot("Payload length overflow".into()))?;
        if expected_end != bytes.len() as u64 {
            return Err(KernelError::CorruptSnapshot(
                "Snapshot payload length mismatch".into(),
            ));
        }
        let stored_hash = u64::from_le_bytes(bytes[18..26].try_into().unwrap());
        let mut calc: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in &bytes[0..18] {
            calc ^= b as u64;
            calc = calc.wrapping_mul(0x0100_0000_01b3);
        }
        for &b in &bytes[HEADER_LEN..] {
            calc ^= b as u64;
            calc = calc.wrapping_mul(0x0100_0000_01b3);
        }
        if calc != stored_hash {
            return Err(KernelError::CorruptSnapshot("Snapshot checksum mismatch".into()));
        }
        // Validate unused fnv1a helper usage check cleanly
        let _ = fnv1a_64;
        Ok(Self {
            data: &bytes[HEADER_LEN..],
            pos: 0,
        })
    }

    #[inline]
    pub fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> KernelResult<&'a [u8]> {
        if self.remaining() < n {
            return Err(KernelError::CorruptSnapshot("Unexpected end of snapshot".into()));
        }
        let slice = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    pub fn read_u8(&mut self) -> KernelResult<u8> {
        Ok(self.take(1)?[0])
    }

    pub fn read_bool(&mut self) -> KernelResult<bool> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            v => Err(KernelError::CorruptSnapshot(format!("Invalid bool byte {v}"))),
        }
    }

    pub fn read_u16(&mut self) -> KernelResult<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    pub fn read_u32(&mut self) -> KernelResult<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    pub fn read_i32(&mut self) -> KernelResult<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    pub fn read_u64(&mut self) -> KernelResult<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    pub fn read_i64(&mut self) -> KernelResult<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    pub fn read_usize(&mut self) -> KernelResult<usize> {
        let v = self.read_u64()?;
        usize::try_from(v).map_err(|_| KernelError::CorruptSnapshot("usize overflow".into()))
    }

    pub fn read_f64(&mut self) -> KernelResult<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn read_checked_len(&mut self, elem_bytes: usize, max_elems: usize) -> KernelResult<usize> {
        let len = self.read_usize()?;
        if len > max_elems {
            return Err(KernelError::CorruptSnapshot(
                "Vector length exceeds sanity bound".into(),
            ));
        }
        let needed = len
            .checked_mul(elem_bytes)
            .ok_or(KernelError::CorruptSnapshot("Byte size overflow".into()))?;
        if needed > self.remaining() {
            return Err(KernelError::CorruptSnapshot(
                "Vector length exceeds remaining payload".into(),
            ));
        }
        Ok(len)
    }

    pub fn read_bytes(&mut self, max_len: usize) -> KernelResult<Vec<u8>> {
        let len = self.read_checked_len(1, max_len)?;
        Ok(self.take(len)?.to_vec())
    }

    pub fn read_str(&mut self, max_len: usize) -> KernelResult<String> {
        let raw = self.read_bytes(max_len)?;
        String::from_utf8(raw)
            .map_err(|_| KernelError::CorruptSnapshot("Invalid UTF-8 string".into()))
    }

    pub fn read_vec_f64(&mut self, max_elems: usize) -> KernelResult<Vec<f64>> {
        let len = self.read_checked_len(8, max_elems)?;
        let raw = self.take(len * 8)?;
        let mut out = Vec::with_capacity(len);
        for chunk in raw.chunks_exact(8) {
            out.push(f64::from_le_bytes(chunk.try_into().unwrap()));
        }
        Ok(out)
    }

    pub fn read_vec_i32(&mut self, max_elems: usize) -> KernelResult<Vec<i32>> {
        let len = self.read_checked_len(4, max_elems)?;
        let raw = self.take(len * 4)?;
        let mut out = Vec::with_capacity(len);
        for chunk in raw.chunks_exact(4) {
            out.push(i32::from_le_bytes(chunk.try_into().unwrap()));
        }
        Ok(out)
    }

    pub fn read_vec_u32(&mut self, max_elems: usize) -> KernelResult<Vec<u32>> {
        let len = self.read_checked_len(4, max_elems)?;
        let raw = self.take(len * 4)?;
        let mut out = Vec::with_capacity(len);
        for chunk in raw.chunks_exact(4) {
            out.push(u32::from_le_bytes(chunk.try_into().unwrap()));
        }
        Ok(out)
    }

    pub fn read_vec_i64(&mut self, max_elems: usize) -> KernelResult<Vec<i64>> {
        let len = self.read_checked_len(8, max_elems)?;
        let raw = self.take(len * 8)?;
        let mut out = Vec::with_capacity(len);
        for chunk in raw.chunks_exact(8) {
            out.push(i64::from_le_bytes(chunk.try_into().unwrap()));
        }
        Ok(out)
    }

    pub fn read_option_f64(&mut self) -> KernelResult<Option<f64>> {
        if self.read_bool()? {
            Ok(Some(self.read_f64()?))
        } else {
            Ok(None)
        }
    }

    pub fn read_vec_usize(&mut self, max_elems: usize) -> KernelResult<Vec<usize>> {
        let len = self.read_checked_len(8, max_elems)?;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.read_usize()?);
        }
        Ok(out)
    }

    pub fn read_option_usize(&mut self) -> KernelResult<Option<usize>> {
        if self.read_bool()? {
            Ok(Some(self.read_usize()?))
        } else {
            Ok(None)
        }
    }

    pub fn finish(&self) -> KernelResult<()> {
        if self.pos != self.data.len() {
            return Err(KernelError::CorruptSnapshot("Trailing bytes in snapshot".into()));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_roundtrip_and_corruption() {
        let mut w = SnapshotWriter::new();
        w.write_usize(42);
        w.write_vec_f64(&[1.5, -2.25]);
        let bytes = w.finish(ModelTag::Pewma);

        let mut r = SnapshotReader::open(&bytes, ModelTag::Pewma).unwrap();
        assert_eq!(r.read_usize().unwrap(), 42);
        assert_eq!(r.read_vec_f64(16).unwrap(), vec![1.5, -2.25]);
        r.finish().unwrap();

        // Wrong tag
        assert!(SnapshotReader::open(&bytes, ModelTag::Mad).is_err());

        // Bit flip
        let mut bad = bytes.clone();
        let last = bad.len() - 1;
        bad[last] ^= 0x01;
        assert!(SnapshotReader::open(&bad, ModelTag::Pewma).is_err());

        // Truncated
        assert!(SnapshotReader::open(&bytes[..bytes.len() - 3], ModelTag::Pewma).is_err());
    }
}
