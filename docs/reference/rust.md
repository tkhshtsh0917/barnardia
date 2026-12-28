# Rust crate API

The links below open the online Rust API reference. Source distributions
include the Markdown guides. To generate the API for a local checkout, run
`cargo doc --workspace --no-deps` and open `target/doc/barnardia_core/index.html`
or `target/doc/barnardia_runtime/index.html`.

| Crate | API |
| --- | --- |
| [barnardia-core](https://tkhshtsh0917.github.io/barnardia/reference/rust-api/barnardia_core/index.html) | Candidate and window types, deterministic scheduling, metrics, and evidence selection |
| [barnardia-runtime](https://tkhshtsh0917.github.io/barnardia/reference/rust-api/barnardia_runtime/index.html) | HTTP execution, budget and usage records, tokenization preflight, and replay |

Use the [HTTP runtime guide](../http-runtime.md) for provider configuration and
the [compatibility guide](../compatibility.md) for the replay contract.
