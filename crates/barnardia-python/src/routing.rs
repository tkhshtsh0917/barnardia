use pyo3::prelude::*;

#[pyclass(module = "barnardia._rust")]
pub struct PairBudget(barnardia_core::routing::PairBudget);

#[pymethods]
impl PairBudget {
    #[new]
    fn new(allowance: u64) -> Self {
        Self(barnardia_core::routing::PairBudget::new(allowance))
    }

    fn admit(&mut self, requested: bool, pairs: u64) -> PyResult<bool> {
        let cost = pairs.try_into().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err("expected a positive pair count")
        })?;
        Ok(self.0.admit(requested, cost))
    }

    #[getter]
    fn credit(&self) -> u64 {
        self.0.credit()
    }
}

/// Rescore only the configured boundary of a preliminary ranking.
#[pyfunction]
pub fn boundary_order(
    scores: Vec<f64>,
    shortlist: usize,
    retrieval_weight: f64,
    protected: usize,
    depth: usize,
    weight: f64,
    bonus: f64,
) -> PyResult<Vec<usize>> {
    barnardia_core::boundary::Boundary {
        protected,
        depth,
        weight,
        bonus,
    }
    .order(&scores, shortlist, retrieval_weight)
    .map_err(pyo3::exceptions::PyValueError::new_err)
}
