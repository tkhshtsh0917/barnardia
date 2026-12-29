# Contributing

[Documentation home](index.md)

## Where to make changes

| Area | Location |
| --- | --- |
| Deterministic scheduling, selection, and metrics | `crates/barnardia-core` |
| HTTP execution, usage budgets, and replay | `crates/barnardia-runtime` |
| Python library and CLI | `src/barnardia` |
| Training commands, objectives and distillation | `src/barnardia/train` |
| Candidate panels and feature preparation | `src/barnardia/train/features` |
| Embedding encoders, ranking heads and checkpoint formats | `src/barnardia/train/encoders/embedding` |
| Cross-encoder training, teacher scores and export | `src/barnardia/train/encoders/cross` |
| Model inference and client-facing transports | `src/barnardia/rerank`, `src/barnardia/serve` |
| Benchmarks, quality metrics and schedule search | `src/barnardia/bench` |
| Evidence selection and source spans | `src/barnardia/evidence` |
| Rust extension and JSON runtime entry points | `crates/barnardia-python` |
| Encoder model recipes | `examples/encoder` |
| Decoder model recipes | `examples/decoder` |

Organize training code by how the model consumes candidates and produces
scores. Embedding rankers encode text and score candidate representations.
Cross-encoders score query–document pairs and can apply listwise loss across
the resulting scores. The candidate manifest and score-based objectives are
shared. Model-specific prefixes, pooling and input limits belong in recipes.
A generative decoder needs its own input rendering and token or sequence
objectives, with explicit mapping from candidate IDs to generated output.

Python sources live under `src/barnardia`. The PyO3 crate builds the private
`barnardia._rust` extension and uses mimalloc for Rust allocations. The core and runtime
Rust libraries leave the allocator choice to their caller.

## Run the checks

From the repository root, use Rust 1.97 or newer and a C compiler.

```sh
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
python scripts/check_public_history.py HEAD
```

Use an editable install for development. This builds the native extension next to
the Python sources. The dev dependency group supplies pytest and Ruff.

```sh
uv sync --group dev --extra training --extra grpc --extra mcp
uv run --no-sync ruff format .
uv run --no-sync ruff check .
uv run --no-sync pytest
```

CI checks formatting with `ruff format --check .`. To test a wheel in an isolated
environment, install the wheel with its extras and the test dependency group,
then run `python -I -m pytest tests` against the tests extracted from the sdist.

GitHub Actions checks the public history and installs both the direct wheel
and the wheel rebuilt from the sdist on Linux for CPython 3.11 through 3.15.
It verifies imports and `python -m barnardia` from the repository root using
the installed wheel, then adds the test extras and
runs unit tests and an offline prepare, train, evaluate, and rerank workflow.
Keep private candidate text, model weights, and experiment traces outside
the repository.

For a publication audit that also checks for GitHub noreply author and
committer addresses, run `python scripts/check_public_history.py --require-noreply`.
The report identifies commits and roles without printing email addresses.

## Build and audit distribution wheels

The local development build can embed compiler paths from the build
machine. Build a distribution wheel from the sdist using the same path
remapping and archive checks as CI. With maturin installed and the target
Python interpreter active, run this from the repository root:

```sh
build_dir="$(mktemp -d)"
mkdir "$build_dir/dist"
python scripts/build_runtime_sdist.py --source . \
  --maturin "$(command -v maturin)" --out "$build_dir/dist"
python -m pip wheel --no-build-isolation --no-deps --wheel-dir "$build_dir/dist" \
  "$build_dir"/dist/barnardia-*.tar.gz
python scripts/check_distribution.py "$build_dir"/dist/barnardia-*.tar.gz \
  "$build_dir"/dist/barnardia-*.whl
```

When rechecking an older release, run the audit from a trusted checkout
of its matching tag. Use absolute paths to the original downloads. A newer
audit can require files that were introduced after that release. Keep the
current audit intact for new release candidates.

The runtime sdist uses the release builder when installed with pip.
Both release build paths check the staged wheel for local paths before
moving it into the output directory. If stripping fails on macOS, check
that Cargo and rustc use the rustup proxies and that rust-objcopy can
load LLVM. Rebuild and audit the exact files being distributed. The runtime wheel build packages
the locked Cargo dependency licenses and the Rust standard library notices
and declares them in the wheel metadata. The audit checks that the declared
licenses are present and verifies every wheel file against its RECORD digest.
Build on the target platform with a Rust toolchain that includes
`share/doc/rust/COPYRIGHT-library.html`. Review any new dependency licenses
before updating the release build's supported expressions.

## Publish a release

Use the `distribution release` workflow on `main` with `publish=false` to
verify a release candidate before tagging. Its default run builds and installs
the Linux x86-64, Linux ARM64, and Apple Silicon wheels and rebuilds the sdist. It checks distribution
metadata and produces the verified packages and a checksum manifest. The
`publish=true` run requires the tag that matches the Python package version
and that tag's deployment permission in the GitHub `pypi` environment. It sends
the verified distributions to PyPI using Trusted Publishing. Attach the
distributions and checksums from that same run to the GitHub Release.

Pages deploys from `main` and may briefly lead the tag and PyPI. Once
Pages, the tag and the package are live, run the following from the matching
clean release checkout. This check contacts Pages, PyPI and GitHub. It checks
the guide's versioned targets, the PyPI download link and the tagged
example sources against the local files.

```sh
python scripts/check_release_links.py
```

If PyPI returns a Client Challenge, the script reports the archive status
from the versioned JSON API and exits with an error. Open the displayed
URL in a browser and confirm the clickable source download before recording
the page check as complete.

Download the matching source archive, verify it against the release checksum
manifest and run the [reader example](commands.md#compare-reader-evidence)
with that version installed. Confirm grounded rates of 0 and 1.

## Build the documentation

Zensical builds the site from the guides in `docs/`, the Python runtime reference from
docstrings and type stubs, and rustdoc for the public Rust crates. To build a
local preview with Python 3.12 and Rust 1.97 or newer:

```sh
python -m venv .venv
.venv/bin/python -m pip install --require-hashes -r scripts/docs-requirements.txt
.venv/bin/python scripts/build_docs.py --output site
.venv/bin/python scripts/check_docs.py site
.venv/bin/python -m http.server --bind 127.0.0.1 --directory site 8000
```

Use a new output directory for each build. The documentation job checks pull
requests and deploys from `main` when GitHub Pages uses GitHub Actions as its
publishing source.
