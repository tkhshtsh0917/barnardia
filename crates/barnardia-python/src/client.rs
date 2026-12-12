use barnardia_runtime::{CancellationToken, HttpClient};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::request::Request;

/// Run HTTP reranking from a JSON request, releasing the Python interpreter.
#[pyfunction]
#[pyo3(signature = (request_json, base_url, model, api_key=None))]
fn rerank_json(
    py: Python<'_>,
    request_json: &str,
    base_url: String,
    model: String,
    api_key: Option<String>,
) -> PyResult<String> {
    let client = HttpClient::new().map_err(PyValueError::new_err)?;
    execute_json(py, request_json, base_url, model, api_key, &client, None)
}

#[pyclass]
struct NativeCancellation {
    token: CancellationToken,
}

#[pymethods]
impl NativeCancellation {
    #[new]
    fn new() -> Self {
        Self {
            token: CancellationToken::default(),
        }
    }

    fn cancel(&self) {
        self.token.cancel();
    }
}

#[pyclass]
struct NativeClient {
    client: HttpClient,
}

#[pymethods]
impl NativeClient {
    #[new]
    #[pyo3(signature = (max_inflight=None))]
    fn new(max_inflight: Option<usize>) -> PyResult<Self> {
        Ok(Self {
            client: match max_inflight {
                Some(maximum) => HttpClient::with_max_inflight(maximum),
                None => HttpClient::new(),
            }
            .map_err(PyValueError::new_err)?,
        })
    }

    #[pyo3(signature = (request_json, base_url, model, api_key=None, cancellation=None))]
    fn rerank_json(
        &self,
        py: Python<'_>,
        request_json: &str,
        base_url: String,
        model: String,
        api_key: Option<String>,
        cancellation: Option<PyRef<'_, NativeCancellation>>,
    ) -> PyResult<String> {
        let token = cancellation.map(|value| value.token.clone());

        execute_json(
            py,
            request_json,
            base_url,
            model,
            api_key,
            &self.client,
            token,
        )
    }
}

fn execute_json(
    py: Python<'_>,
    request_json: &str,
    base_url: String,
    model: String,
    api_key: Option<String>,
    client: &HttpClient,
    cancellation: Option<CancellationToken>,
) -> PyResult<String> {
    let request = Request::parse(request_json).map_err(PyValueError::new_err)?;

    let ranker = request
        .ranker(base_url, model, api_key, client)
        .map_err(PyValueError::new_err)?;
    let limits = request.limits(cancellation);

    let execution = py
        .detach(|| request.execute(&ranker, &limits))
        .map_err(PyValueError::new_err)?;

    serde_json::to_string(&execution).map_err(|error| PyValueError::new_err(error.to_string()))
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(rerank_json, module)?)?;
    module.add_class::<NativeClient>()?;
    module.add_class::<NativeCancellation>()?;
    Ok(())
}
