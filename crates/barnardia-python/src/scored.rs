//! Pass original candidate offsets to a probability callback.

use barnardia_core::{preference::ScoredBlitz, Candidate};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

#[pyfunction]
pub fn scored_blitz(
    size: usize,
    width: usize,
    k: usize,
    margin: f64,
    budget: usize,
    callback: &Bound<'_, PyAny>,
) -> PyResult<Vec<usize>> {
    if size > 256 || k > size {
        return Err(PyValueError::new_err("expected k <= size <= 256"));
    }
    let candidates = (0..size)
        .map(|i| Candidate {
            id: i.to_string(),
            text: String::new(),
        })
        .collect();
    let mut plan = ScoredBlitz::new(candidates, width, k, margin).map_err(PyValueError::new_err)?;

    while let Some(window) = plan.next_window() {
        if window.id >= budget {
            return Err(PyRuntimeError::new_err("Blitz comparison budget exhausted"));
        }
        let indices: Vec<usize> = window
            .candidates
            .iter()
            .map(|c| c.id.parse().unwrap())
            .collect();
        let scores: Vec<f64> = callback.call1((indices,))?.extract()?;
        plan.observe(&scores).map_err(PyValueError::new_err)?;
    }

    let result = plan.result();
    if !result.complete {
        return Err(PyRuntimeError::new_err(result.reason.unwrap_or_default()));
    }
    Ok(result.ids.iter().map(|id| id.parse().unwrap()).collect())
}
