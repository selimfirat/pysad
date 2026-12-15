use crate::core::error::{KernelError, KernelResult};
use crate::core::hash::FxHashMap;
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};

#[cfg(feature = "python")]
use numpy::{IntoPyArray, PyArray1};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyAny, PyBytes, PyString, PyType};

#[derive(Debug, Clone)]
struct LogCluster {
    template: Vec<String>,
    event_id: usize,
    size: usize,
}

#[derive(Debug, Clone, Default)]
struct DrainNode {
    level: usize,
    len_children: FxHashMap<usize, usize>,
    tok_children: FxHashMap<String, usize>,
    none_child: Option<usize>,
    clusters: Vec<usize>, // indices into `DrainEngine::clusters`
}

#[derive(Debug, Clone)]
pub struct DrainEngine {
    pub depth: usize,
    pub st: f64,
    pub max_child: usize,
    nodes: Vec<DrainNode>,
    clusters: Vec<LogCluster>,
    next_id: usize,
    tokens_scratch: Vec<String>,
}

impl DrainEngine {
    pub fn new(depth: usize, st: f64, max_child: usize) -> KernelResult<Self> {
        if depth < 2 {
            return Err(KernelError::InvalidArgument("depth must be >= 2".into()));
        }
        if !(0.0..=1.0).contains(&st) {
            return Err(KernelError::InvalidArgument(
                "st must be in [0, 1]".into(),
            ));
        }
        if max_child < 1 {
            return Err(KernelError::InvalidArgument(
                "max_child must be >= 1".into(),
            ));
        }
        Ok(Self {
            depth,
            st,
            max_child,
            nodes: vec![DrainNode {
                level: 0,
                ..Default::default()
            }],
            clusters: Vec::new(),
            next_id: 1,
            tokens_scratch: Vec::with_capacity(32),
        })
    }

    #[inline]
    fn has_digit(s: &str) -> bool {
        if s.is_ascii() {
            s.bytes().any(|b| b.is_ascii_digit())
        } else {
            s.chars().any(|c| c.is_numeric())
        }
    }

    #[inline]
    fn token_key_str(token: Option<&str>) -> Option<&str> {
        let t = token?;
        if Self::has_digit(t) {
            Some("*")
        } else {
            Some(t)
        }
    }

    #[inline]
    fn similarity(template: &[String], tokens: &[&str]) -> f64 {
        let n = template.len().max(tokens.len());
        if n == 0 {
            return 1.0;
        }
        let min_len = template.len().min(tokens.len());
        let mut matches = 0usize;
        for i in 0..min_len {
            let t = &template[i];
            if t == "*" || t == tokens[i] {
                matches += 1;
            }
        }
        (matches as f64) / (n as f64)
    }

    #[inline]
    fn best_match(&self, cluster_ids: &[usize], tokens: &[&str]) -> Option<usize> {
        let mut best: Option<usize> = None;
        let mut best_sim = self.st;
        for &cid in cluster_ids {
            let sim = Self::similarity(&self.clusters[cid].template, tokens);
            if sim < self.st {
                continue;
            }
            if best.is_none() || sim > best_sim {
                best = Some(cid);
                best_sim = sim;
            }
        }
        best
    }

    #[inline]
    fn search(&self, tokens: &[&str]) -> Option<usize> {
        let mut curr = 0usize;
        if let Some(cid) = self.best_match(&self.nodes[curr].clusters, tokens) {
            return Some(cid);
        }
        let &len_child = self.nodes[curr].len_children.get(&tokens.len())?;
        curr = len_child;
        if let Some(cid) = self.best_match(&self.nodes[curr].clusters, tokens) {
            return Some(cid);
        }
        for level in 0..(self.depth - 2) {
            let tok = if level < tokens.len() {
                Some(tokens[level])
            } else {
                None
            };
            let next_opt = match Self::token_key_str(tok) {
                Some(key) => self.nodes[curr].tok_children.get(key).copied(),
                None => self.nodes[curr].none_child,
            };
            let next = next_opt?;
            curr = next;
            if let Some(cid) = self.best_match(&self.nodes[curr].clusters, tokens) {
                return Some(cid);
            }
        }
        None
    }

    #[inline]
    fn tok_child_count(node: &DrainNode) -> usize {
        node.tok_children.len() + usize::from(node.none_child.is_some())
    }

    fn insert_cluster(&mut self, cid: usize, tokens: &[&str]) {
        let length = tokens.len();
        let mut curr = 0usize;
        if let Some(&child) = self.nodes[curr].len_children.get(&length) {
            curr = child;
        } else {
            if self.nodes[curr].len_children.len() >= self.max_child {
                self.nodes[curr].clusters.push(cid);
                return;
            }
            let new_id = self.nodes.len();
            self.nodes.push(DrainNode {
                level: 1,
                ..Default::default()
            });
            self.nodes[curr].len_children.insert(length, new_id);
            curr = new_id;
        }

        for level in 0..(self.depth - 2) {
            let tok = if level < tokens.len() {
                Some(tokens[level])
            } else {
                None
            };
            let key_opt = Self::token_key_str(tok);
            let existing = match key_opt {
                Some(key) => self.nodes[curr].tok_children.get(key).copied(),
                None => self.nodes[curr].none_child,
            };
            if let Some(child) = existing {
                curr = child;
            } else {
                if Self::tok_child_count(&self.nodes[curr]) >= self.max_child {
                    self.nodes[curr].clusters.push(cid);
                    return;
                }
                let new_id = self.nodes.len();
                self.nodes.push(DrainNode {
                    level: level + 2,
                    ..Default::default()
                });
                match key_opt {
                    Some(key) => {
                        self.nodes[curr].tok_children.insert(key.to_string(), new_id);
                    }
                    None => {
                        self.nodes[curr].none_child = Some(new_id);
                    }
                }
                curr = new_id;
            }
        }
        self.nodes[curr].clusters.push(cid);
    }

    #[inline]
    fn merge_template_in_place(template: &mut Vec<String>, tokens: &[&str]) {
        let min_len = template.len().min(tokens.len());
        for (slot, &tok) in template[..min_len].iter_mut().zip(&tokens[..min_len]) {
            if slot != "*" && slot.as_str() != tok {
                slot.clear();
                slot.push('*');
            }
        }
        if tokens.len() > template.len() {
            template.extend(tokens[template.len()..].iter().map(|s| (*s).to_string()));
        }
    }

    #[inline]
    fn fit_transform_tokens(&mut self, tokens: &[&str]) -> f64 {
        if let Some(cid) = self.search(tokens) {
            Self::merge_template_in_place(&mut self.clusters[cid].template, tokens);
            self.clusters[cid].size += 1;
            self.clusters[cid].event_id as f64
        } else {
            let eid = self.next_id;
            self.next_id += 1;
            let cid = self.clusters.len();
            self.clusters.push(LogCluster {
                template: tokens.iter().map(|s| (*s).to_string()).collect(),
                event_id: eid,
                size: 1,
            });
            self.insert_cluster(cid, tokens);
            eid as f64
        }
    }

    pub fn fit_transform_line(&mut self, line: &str) -> f64 {
        let mut scratch: Vec<&str> = Vec::with_capacity(16);
        scratch.extend(line.split_whitespace());
        self.fit_transform_tokens(&scratch)
    }

    pub fn fit_transform_batch_strs(&mut self, lines: &[&str], out: &mut [f64]) {
        let mut scratch: Vec<&str> = Vec::with_capacity(32);
        for (i, line) in lines.iter().enumerate() {
            scratch.clear();
            scratch.extend(line.split_whitespace());
            out[i] = self.fit_transform_tokens(&scratch);
        }
    }

    pub fn transform_batch_strs(&self, lines: &[&str], out: &mut [f64]) {
        let mut scratch: Vec<&str> = Vec::with_capacity(32);
        for (i, line) in lines.iter().enumerate() {
            scratch.clear();
            scratch.extend(line.split_whitespace());
            out[i] = match self.search(&scratch) {
                Some(cid) => self.clusters[cid].event_id as f64,
                None => -1.0,
            };
        }
    }

    pub fn transform_line(&self, line: &str) -> f64 {
        let mut scratch: Vec<&str> = Vec::with_capacity(16);
        scratch.extend(line.split_whitespace());
        match self.search(&scratch) {
            Some(cid) => self.clusters[cid].event_id as f64,
            None => -1.0,
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let _ = &self.tokens_scratch;
        let mut w = SnapshotWriter::new();
        w.write_usize(self.depth);
        w.write_f64(self.st);
        w.write_usize(self.max_child);
        w.write_usize(self.next_id);
        w.write_usize(self.clusters.len());
        for c in &self.clusters {
            w.write_usize(c.event_id);
            w.write_usize(c.size);
            w.write_usize(c.template.len());
            for tok in &c.template {
                w.write_str(tok);
            }
        }
        w.write_usize(self.nodes.len());
        for n in &self.nodes {
            w.write_usize(n.level);
            w.write_usize(n.len_children.len());
            for (&k, &v) in &n.len_children {
                w.write_usize(k);
                w.write_usize(v);
            }
            let tc_len = n.tok_children.len() + usize::from(n.none_child.is_some());
            w.write_usize(tc_len);
            for (k, &v) in &n.tok_children {
                w.write_bool(true);
                w.write_str(k);
                w.write_usize(v);
            }
            if let Some(v) = n.none_child {
                w.write_bool(false);
                w.write_usize(v);
            }
            w.write_vec_usize(&n.clusters);
        }
        w.finish(ModelTag::Drain)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::Drain)?;
        let depth = r.read_usize()?;
        let st = r.read_f64()?;
        let max_child = r.read_usize()?;
        let next_id = r.read_usize()?;
        let n_clusters = r.read_usize()?;
        if n_clusters > 5_000_000 {
            return Err(KernelError::CorruptSnapshot("Too many clusters".into()));
        }
        let mut clusters = Vec::with_capacity(n_clusters);
        for _ in 0..n_clusters {
            let event_id = r.read_usize()?;
            let size = r.read_usize()?;
            let tlen = r.read_usize()?;
            if tlen > 100_000 {
                return Err(KernelError::CorruptSnapshot("Template too long".into()));
            }
            let mut template = Vec::with_capacity(tlen);
            for _ in 0..tlen {
                template.push(r.read_str(100_000)?);
            }
            clusters.push(LogCluster {
                template,
                event_id,
                size,
            });
        }
        let n_nodes = r.read_usize()?;
        if n_nodes > 5_000_000 {
            return Err(KernelError::CorruptSnapshot("Too many nodes".into()));
        }
        let mut nodes = Vec::with_capacity(n_nodes);
        for _ in 0..n_nodes {
            let level = r.read_usize()?;
            let n_lc = r.read_usize()?;
            let mut len_children: FxHashMap<usize, usize> =
                FxHashMap::with_capacity_and_hasher(n_lc.min(1024), Default::default());
            for _ in 0..n_lc {
                let k = r.read_usize()?;
                let v = r.read_usize()?;
                len_children.insert(k, v);
            }
            let n_tc = r.read_usize()?;
            let mut tok_children: FxHashMap<String, usize> =
                FxHashMap::with_capacity_and_hasher(n_tc.min(1024), Default::default());
            let mut none_child = None;
            for _ in 0..n_tc {
                if r.read_bool()? {
                    let k = r.read_str(100_000)?;
                    let v = r.read_usize()?;
                    tok_children.insert(k, v);
                } else {
                    let v = r.read_usize()?;
                    none_child = Some(v);
                }
            }
            let clusters_vec = r.read_vec_usize(5_000_000)?;
            nodes.push(DrainNode {
                level,
                len_children,
                tok_children,
                none_child,
                clusters: clusters_vec,
            });
        }
        r.finish()?;
        Ok(Self {
            depth,
            st,
            max_child,
            nodes,
            clusters,
            next_id,
            tokens_scratch: Vec::with_capacity(32),
        })
    }
}

#[cfg(feature = "python")]
#[inline]
fn with_line_tokens<R>(line: &str, mut f: impl FnMut(&[&str]) -> R) -> R {
    let mut stack = [""; 64];
    let mut n = 0usize;
    let mut overflow: Option<Vec<&str>> = None;
    for tok in line.split_whitespace() {
        if let Some(ref mut v) = overflow {
            v.push(tok);
        } else if n < 64 {
            stack[n] = tok;
            n += 1;
        } else {
            let mut v = Vec::with_capacity(96);
            v.extend_from_slice(&stack);
            v.push(tok);
            overflow = Some(v);
        }
    }
    match overflow {
        Some(ref v) => f(v.as_slice()),
        None => f(&stack[..n]),
    }
}

#[cfg(feature = "python")]
fn with_py_strs<F>(lines: &Bound<'_, PyAny>, mut f: F) -> PyResult<()>
where
    F: FnMut(usize, &str),
{
    if let Ok(iter) = lines.try_iter() {
        for (i, item) in iter.enumerate() {
            let obj = item?;
            let pystr = obj.cast::<PyString>()?;
            f(i, pystr.to_str()?);
        }
        Ok(())
    } else {
        Err(KernelError::InvalidArgument("Expected sequence/iterable of strings".into()).into())
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "DrainEngine", module = "pysad_kernels")]
pub struct PyDrainEngine {
    pub inner: DrainEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyDrainEngine {
    #[new]
    #[pyo3(signature = (depth=4, st=0.4, max_child=100))]
    fn new(depth: usize, st: f64, max_child: usize) -> PyResult<Self> {
        Ok(Self {
            inner: DrainEngine::new(depth, st, max_child)?,
        })
    }

    fn fit_partial(&mut self, line: &str) {
        let _ = self.inner.fit_transform_line(line);
    }

    fn transform_partial(&self, line: &str) -> f64 {
        self.inner.transform_line(line)
    }

    fn fit_transform_partial(&mut self, line: &str) -> f64 {
        self.inner.fit_transform_line(line)
    }

    fn fit_transform_lines<'py>(
        &mut self,
        py: Python<'py>,
        lines: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let n = lines.len().unwrap_or(0);
        let mut out = vec![0.0f64; n];
        with_py_strs(lines, |i, line| {
            let score = with_line_tokens(line, |toks| self.inner.fit_transform_tokens(toks));
            if i < out.len() {
                out[i] = score;
            } else {
                out.push(score);
            }
        })?;
        Ok(out.into_pyarray(py))
    }

    fn transform_lines<'py>(
        &self,
        py: Python<'py>,
        lines: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let n = lines.len().unwrap_or(0);
        let mut out = vec![0.0f64; n];
        with_py_strs(lines, |i, line| {
            let score = with_line_tokens(line, |toks| match self.inner.search(toks) {
                Some(cid) => self.inner.clusters[cid].event_id as f64,
                None => -1.0,
            });
            if i < out.len() {
                out[i] = score;
            } else {
                out.push(score);
            }
        })?;
        Ok(out.into_pyarray(py))
    }

    fn fit_lines(&mut self, lines: &Bound<'_, PyAny>) -> PyResult<()> {
        with_py_strs(lines, |_i, line| {
            let _ = with_line_tokens(line, |toks| self.inner.fit_transform_tokens(toks));
        })
    }

    #[getter]
    fn num_clusters(&self) -> usize {
        self.inner.clusters.len()
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: DrainEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = DrainEngine::from_bytes(state)?;
        Ok(())
    }
}
