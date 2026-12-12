//! Run fake or OpenAI-compatible ranking from a JSON request on standard input.

mod evidence;
mod plan;
mod replay;
mod request;
mod windows;

use barnardia_core::Observation;
use plan::SchedulePlan;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use request::Request;
use serde::Serialize;

type CliResult<T> = Result<T, Box<dyn std::error::Error>>;

#[pyfunction]
pub(super) fn run_json(py: Python<'_>, command: &str, input: &str) -> PyResult<String> {
    py.detach(|| run(command, input).map_err(|error| error.to_string()))
        .map_err(PyValueError::new_err)
}

fn run(command: &str, input: &str) -> CliResult<String> {
    match command {
        "select" => evidence::run(input),
        "fake" | "http" | "replay" => run_ranking(command, Request::parse(input)?),
        _ => Err("expected fake, http, replay or select".into()),
    }
}

fn run_ranking(command: &str, mut request: Request) -> CliResult<String> {
    if command == "replay" && request.verify_replay.unwrap_or(false) {
        replay::verify(&request)?;
    }

    let plan = SchedulePlan::new(&mut request)?;
    // Deal has historically serialized structs directly. The other paths
    // serialize a JSON value, which orders its object keys differently.
    let preserve_field_order = matches!(plan, SchedulePlan::Deal(_));

    match command {
        "fake" => serialize(
            &plan.run_windows(request.repair_window_size, |w| {
                Ok(Observation::Complete(
                    w.candidates.iter().map(|c| c.id.clone()).collect(),
                ))
            })?,
            preserve_field_order,
        ),
        "replay" => serialize(&plan.run_replay(&request)?, preserve_field_order),
        _ => {
            let execution = plan.run_http(&request)?;
            if std::env::var("BARNARDIA_TRACE").as_deref() == Ok("1") {
                serialize(&execution, preserve_field_order)
            } else {
                serialize(&execution.result, preserve_field_order)
            }
        }
    }
}

fn serialize(result: &impl Serialize, preserve_field_order: bool) -> CliResult<String> {
    if preserve_field_order {
        Ok(serde_json::to_string(result)?)
    } else {
        Ok(serde_json::to_string(&serde_json::to_value(result)?)?)
    }
}

/// Execute the Rust schedule against a caller-owned in-memory window ranker.
#[pyfunction]
pub(super) fn run_local_json(input: &str, rank: &Bound<'_, PyAny>) -> PyResult<String> {
    let execute = || -> CliResult<String> {
        let mut request = Request::parse(input)?;
        let plan = SchedulePlan::new(&mut request)?;
        let query = request.query("query is required")?;
        let result = plan.run_windows(request.repair_window_size, |window| {
            let candidates: Vec<_> = window
                .candidates
                .iter()
                .map(|doc| (doc.id.as_str(), doc.text.as_str()))
                .collect();
            let ids = rank.call1((query, candidates))?.extract::<Vec<String>>()?;
            Ok(Observation::Complete(ids))
        })?;
        Ok(serde_json::to_string(&result)?)
    };

    execute().map_err(|error| match error.downcast::<PyErr>() {
        Ok(callback_error) => *callback_error,
        Err(request_error) => PyValueError::new_err(request_error.to_string()),
    })
}
