use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyfunction]
fn ndcg_at_k(ranking: Vec<String>, qrels: Vec<(String, f64)>, k: usize) -> PyResult<Option<f64>> {
    barnardia_core::metrics::ndcg_at_k(&ranking, &qrels, k).map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (items, gamma=1.0 / 3.0))]
fn udcg_fixed(items: Vec<(f64, bool)>, gamma: f64) -> PyResult<f64> {
    barnardia_core::metrics::udcg_fixed(&items, gamma).map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (utilities, k, gamma=1.0 / 3.0))]
fn select_udcg_fixed(utilities: Vec<(String, f64)>, k: usize, gamma: f64) -> PyResult<Vec<String>> {
    barnardia_core::metrics::select_udcg_fixed(&utilities, k, gamma).map_err(PyValueError::new_err)
}

#[pyfunction]
fn select_mmr(
    candidates: Vec<(String, f64)>,
    similarities: Vec<Vec<f64>>,
    k: usize,
    lambda_: f64,
) -> PyResult<Vec<String>> {
    barnardia_core::selection::select_mmr(&candidates, &similarities, k, lambda_)
        .map_err(PyValueError::new_err)
}

/// Return alpha-DCG, ideal alpha-DCG, normalized score and ideal exactness.
#[pyfunction]
#[pyo3(signature = (ranking, qrels, k, alpha=0.5, exact_ideal=true))]
fn alpha_ndcg_at_k(
    ranking: Vec<String>,
    qrels: Vec<(String, Vec<bool>)>,
    k: usize,
    alpha: f64,
    exact_ideal: bool,
) -> PyResult<(f64, f64, Option<f64>, bool)> {
    let result = barnardia_core::metrics::alpha_ndcg_at_k(&ranking, &qrels, k, alpha, exact_ideal)
        .map_err(PyValueError::new_err)?;
    Ok((
        result.alpha_dcg,
        result.ideal_alpha_dcg,
        result.score,
        result.exact_ideal,
    ))
}

#[pyfunction]
fn select_facility_location(
    candidates: Vec<(String, f64)>,
    coverage: Vec<Vec<f64>>,
    reference_weights: Vec<f64>,
    k: usize,
    tradeoff: f64,
) -> PyResult<Vec<String>> {
    barnardia_core::selection::select_facility_location(
        &candidates,
        &coverage,
        &reference_weights,
        k,
        tradeoff,
    )
    .map_err(PyValueError::new_err)
}

#[pyfunction]
fn select_xquad(
    candidates: Vec<(String, f64)>,
    coverage: Vec<Vec<f64>>,
    intent_probabilities: Vec<f64>,
    k: usize,
    lambda_: f64,
) -> PyResult<Vec<String>> {
    barnardia_core::selection::select_xquad(
        &candidates,
        &coverage,
        &intent_probabilities,
        k,
        lambda_,
    )
    .map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (candidates, coverage, token_costs, max_tokens, k, pinned_ids=None))]
fn select_required_coverage(
    candidates: Vec<(String, f64)>,
    coverage: Vec<Vec<bool>>,
    token_costs: Vec<u64>,
    max_tokens: u64,
    k: usize,
    pinned_ids: Option<Vec<String>>,
) -> PyResult<Option<Vec<String>>> {
    barnardia_core::selection::complete_required_coverage(
        &candidates,
        &coverage,
        &token_costs,
        max_tokens,
        k,
        pinned_ids.as_deref().unwrap_or_default(),
    )
    .map_err(PyValueError::new_err)
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(ndcg_at_k, module)?)?;
    module.add_function(wrap_pyfunction!(alpha_ndcg_at_k, module)?)?;
    module.add_function(wrap_pyfunction!(udcg_fixed, module)?)?;
    module.add_function(wrap_pyfunction!(select_udcg_fixed, module)?)?;
    module.add_function(wrap_pyfunction!(select_mmr, module)?)?;
    module.add_function(wrap_pyfunction!(select_xquad, module)?)?;
    module.add_function(wrap_pyfunction!(select_required_coverage, module)?)?;
    module.add_function(wrap_pyfunction!(select_facility_location, module)?)?;
    Ok(())
}
