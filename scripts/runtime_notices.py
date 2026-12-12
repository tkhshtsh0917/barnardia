"""Collect notices from the locked runtime build and the Rust toolchain."""

import json
import re
import subprocess
from contextlib import contextmanager
from pathlib import Path

CRATE_NOTICES = "THIRD-PARTY-NOTICES.txt"
RUST_NOTICES = "THIRD-PARTY-RUST.html"
NOTICE_FILES = (CRATE_NOTICES, RUST_NOTICES)
LEGAL_NAME = re.compile(r"^(license|notice|copyright|copying|unlicense|third[-_ ]party)([._ -]|$)", re.I)

# Choose one permitted alternative for dual-licensed crates. Retain all upstream
# notices, including nested notices for native and vendored code.
LICENSE_CHOICES = {
    "Apache-2.0": "Apache-2.0",
    "Apache-2.0 AND ISC": "Apache-2.0 AND ISC",
    "Apache-2.0 OR ISC OR MIT": "Apache-2.0",
    "Apache-2.0 OR MIT": "Apache-2.0",
    "Apache-2.0 OR BSL-1.0": "Apache-2.0",
    "Apache-2.0 WITH LLVM-exception": "Apache-2.0 WITH LLVM-exception",
    "BSD-3-Clause": "BSD-3-Clause",
    "CDLA-Permissive-2.0": "CDLA-Permissive-2.0",
    "ISC": "ISC",
    "MIT": "MIT",
    "MIT OR Apache-2.0": "Apache-2.0",
    "MIT/Apache-2.0": "Apache-2.0",
    "Unicode-3.0": "Unicode-3.0",
    "(MIT OR Apache-2.0) AND Unicode-3.0": "Apache-2.0 AND Unicode-3.0",
    "Unlicense OR MIT": "MIT",
}


def command(source, *args):
    return subprocess.check_output(args, cwd=source, text=True).strip()


def runtime_dependencies(source, target):
    tree = command(
        source,
        "cargo",
        "tree",
        "--locked",
        "-p",
        "barnardia-python",
        "--target",
        target,
        "--edges",
        "normal,build",
        "--prefix",
        "none",
        "--format",
        "{p}",
    )
    identities = set()
    for line in tree.splitlines():
        match = re.match(r"^([\w-]+) v([^\s]+)(?:\s|$)", line)
        if not match:
            raise ValueError(f"unexpected Cargo tree entry for {target}")
        identities.add(match.groups())
    metadata = json.loads(
        command(source, "cargo", "metadata", "--locked", "--format-version", "1", "--filter-platform", target)
    )
    packages = [
        package for package in metadata["packages"] if (package["name"], package["version"]) in identities
    ]
    if identities != {(package["name"], package["version"]) for package in packages}:
        raise ValueError("Cargo metadata and the runtime dependency tree disagree")
    for package in packages:
        if package["id"] in metadata["workspace_members"]:
            continue
        if package["source"] != "registry+https://github.com/rust-lang/crates.io-index":
            raise ValueError(f"unreviewed dependency source for {package['name']}")
        yield package


def legal_files(root, license_file):
    files = {
        file.relative_to(root) for file in root.rglob("*") if file.is_file() and LEGAL_NAME.match(file.name)
    }
    if license_file:
        files.add(Path(license_file))
    if not files:
        raise ValueError(f"no upstream license files in {root.name}")
    for relative in sorted(files):
        file = root / relative
        if not file.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"license escapes source package {root.name}")
        yield relative, file.read_text(encoding="utf-8").strip()


def collect_notices(source, target, rust_doc):
    parts = [
        "Barnardia runtime — dependency license notices",
        f"Cargo target: {target}",
        "This inventory includes normal and build dependencies from Cargo.lock.",
        "The accompanying Rust standard library notice includes upstream platform variants.",
    ]
    # The project and toolchain components have their own notices. These terms
    # also cover the BSD-2-Clause and Zlib portions of the standard library.
    terms = {"Apache-2.0", "BSD-2-Clause", "MIT", "Zlib"}
    packages = sorted(
        runtime_dependencies(source, target), key=lambda package: (package["name"], package["version"])
    )
    if not packages:
        raise ValueError("runtime dependency inventory is empty")
    for package in packages:
        name, version, license_expression = package["name"], package["version"], package["license"]
        if license_expression not in LICENSE_CHOICES:
            raise ValueError(f"unreviewed license for {name} {version}: {license_expression}")
        selected = LICENSE_CHOICES[license_expression]
        terms.update(selected.split(" AND "))
        parts.append(
            f"--- {name} {version} ---\n"
            f"Source: https://crates.io/crates/{name}/{version}\n"
            f"Upstream license: {license_expression}\n"
            f"Selected terms: {selected}"
        )
        for relative, contents in legal_files(Path(package["manifest_path"]).parent, package["license_file"]):
            parts.append(f"[{relative.as_posix()}]\n{contents}")
    for name in ("Apache-2.0", "MIT"):
        parts.append(
            f"--- Rust project {name} ---\n"
            + (rust_doc / "licenses" / f"{name}.txt").read_text(encoding="utf-8").strip()
        )
    return (
        " AND ".join(sorted(terms)),
        {
            CRATE_NOTICES: ("\n\n".join(parts) + "\n").encode("utf-8"),
            RUST_NOTICES: (rust_doc / "COPYRIGHT-library.html").read_bytes(),
        },
    )


@contextmanager
def stage_notices(binding, expression, notices):
    manifest = binding / "pyproject.toml"
    original = manifest.read_text()
    license_line = 'license = "Apache-2.0"'
    files_line = 'license-files = ["LICENSE"]'
    if original.count(license_line) != 1 or original.count(files_line) != 1:
        raise ValueError("unexpected runtime license metadata")
    staged = [binding / name for name in NOTICE_FILES]
    if any(file.exists() for file in staged):
        raise ValueError("runtime notice paths must be clear before the build")
    updated = original.replace(license_line, f'license = "{expression}"').replace(
        files_line, "license-files = " + json.dumps(["LICENSE", *NOTICE_FILES])
    )
    try:
        for file in staged:
            file.write_bytes(notices[file.name])
        manifest.write_text(updated)
        yield
    finally:
        manifest.write_text(original)
        for file in staged:
            file.unlink(missing_ok=True)
