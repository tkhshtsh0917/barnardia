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
