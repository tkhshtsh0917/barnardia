//! Python boundary for the Barnardia runtime.

mod cli;
mod client;
mod evidence;
mod request;
mod routing;
mod schedule;
mod scored;

use mimalloc::MiMalloc;
use pyo3::prelude::*;

#[global_allocator]
static ALLOCATOR: MiMalloc = MiMalloc;

#[pymodule]
fn _rust(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(scored::scored_blitz, module)?)?;
    module.add_function(wrap_pyfunction!(cli::run_json, module)?)?;
    module.add_function(wrap_pyfunction!(cli::run_local_json, module)?)?;
    module.add_function(wrap_pyfunction!(routing::boundary_order, module)?)?;
    module.add_class::<routing::PairBudget>()?;
    client::register(module)?;
    evidence::register(module)
}
