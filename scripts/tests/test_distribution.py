"""Exercise archive coverage using synthetic paths and build data."""

from base64 import urlsafe_b64encode
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from scripts import build_runtime_wheel, check_distribution


def test_detects_compiler_paths_and_allows_public_sbom():
    contents = b"native\x00" + b"/tmp/" + b"fixture/source/model.rs"

    assert check_distribution.member_issues("module.so", contents) == ["local build path"]
    assert check_distribution.member_issues("pkg.dist-info/sboms/pkg.cyclonedx.json", b"{}") == []
    assert check_distribution.member_issues("logs/trace.jsonl", b"{}")
    assert check_distribution.member_issues("../escape.py", b"")


def test_requires_license_in_the_built_archive():
    with TemporaryDirectory() as directory:
        path = Path(directory) / "pkg.whl"
        with ZipFile(path, "w") as wheel:
            wheel.writestr("pkg/__init__.py", "")
        assert ("(archive)", "missing license") in check_distribution.audit_archive(path)


def test_remap_flags_keep_spaces_in_source_prefix():
    environment = {"CARGO_HOME": "/test/cargo", "RUSTUP_HOME": "/test/rustup"}
    flags = build_runtime_wheel.remap_flags(Path("/test/source dir"), environment)

    assert "--remap-path-prefix=/test/source dir=/barnardia" in flags
    assert "--remap-path-prefix=/test/cargo=/cargo" in flags


def test_runtime_wheel_checks_notice_declarations_and_record_digests():
    info = "barnardia_runtime-0.1.0.dist-info"
    metadata_path = f"{info}/METADATA"
    record_path = f"{info}/RECORD"
    notice_path = f"{info}/licenses/THIRD-PARTY-NOTICES.txt"
    files = {
        metadata_path: (
            b"Metadata-Version: 2.4\nName: barnardia-runtime\n"
            b"License-Expression: Apache-2.0 AND MIT\nLicense-File: LICENSE\n"
            b"License-File: THIRD-PARTY-NOTICES.txt\nLicense-File: THIRD-PARTY-RUST.html\n"
        ),
        f"{info}/licenses/LICENSE": b"project license",
        notice_path: b"dependency license",
        f"{info}/licenses/THIRD-PARTY-RUST.html": b"Rust library license",
    }
    record = []
    for name, contents in files.items():
        digest = urlsafe_b64encode(sha256(contents).digest()).decode().rstrip("=")
        record.append(f"{name},sha256={digest},{len(contents)}")
    files[record_path] = ("\n".join([*record, f"{record_path},,"]) + "\n").encode()

    assert check_distribution.wheel_metadata_issues(files) == []
    files[notice_path] = b"changed notice"
    assert (notice_path, "invalid wheel RECORD digest or size") in check_distribution.wheel_metadata_issues(
        files
    )
    del files[notice_path]
    assert (
        metadata_path,
        "declared license is missing or empty: THIRD-PARTY-NOTICES.txt",
    ) in check_distribution.wheel_metadata_issues(files)


def test_sdist_marks_only_platform_dependent_license_fields():
    import io
    import tarfile
    from email import message_from_bytes

    from scripts import build_runtime_sdist

    with TemporaryDirectory() as directory:
        source, target = (Path(directory) / name for name in ("source.tar.gz", "target.tar.gz"))
        root = "barnardia_runtime-0.1.0"
        files = {
            f"{root}/PKG-INFO": (
                b"Metadata-Version: 2.4\nName: barnardia-runtime\nVersion: 0.1.0\n"
                b"License-Expression: Apache-2.0\nLicense-File: LICENSE\n\nDescription\n"
            ),
            f"{root}/LICENSE": b"license",
            f"{root}/pyproject.toml": b'[build-system]\nbuild-backend = "maturin"\n',
        }
        with tarfile.open(source, "w:gz") as archive:
            for name, contents in files.items():
                member = tarfile.TarInfo(name)
                member.size = len(contents)
                archive.addfile(member, io.BytesIO(contents))
        assert check_distribution.audit_archive(source)
        build_runtime_sdist.prepare_archive(source, target)
        assert check_distribution.audit_archive(target) == []
        with tarfile.open(target, "r:gz") as archive:
            metadata = message_from_bytes(archive.extractfile(f"{root}/PKG-INFO").read())
            assert metadata.get_all("Dynamic") == ["License-Expression", "License-File"]
            assert metadata.get_payload() == "Description\n"
            assert archive.extractfile(f"{root}/LICENSE").read() == b"license"
            backend = build_runtime_sdist.BACKEND_PACKAGE
            pyproject = archive.extractfile(f"{root}/pyproject.toml").read()
            assert f'build-backend = "{backend}.runtime_wheel_backend"'.encode() in pyproject
            assert b'backend-path = ["."]' in pyproject
            for filename in build_runtime_sdist.BACKEND_FILES:
                assert archive.extractfile(f"{root}/{backend}/{filename}").read()


def test_failed_strip_never_publishes_a_wheel(tmp_path, monkeypatch):
    from contextlib import nullcontext

    import pytest

    def fake_build(args, **kwargs):
        staging = args[args.index("--out") + 1]
        with ZipFile(staging / "barnardia-test.whl", "w") as archive:
            archive.writestr("barnardia/_rust.so", b"native\x00/Use" + b"rs/test user/.cargo/lib")

    monkeypatch.setattr(build_runtime_wheel, "command", lambda *_: "host: test")
    monkeypatch.setattr(build_runtime_wheel, "collect_notices", lambda *_: ("MIT", {}))
    monkeypatch.setattr(build_runtime_wheel, "stage_notices", lambda *_: nullcontext())
    monkeypatch.setattr(build_runtime_wheel.subprocess, "run", fake_build)

    output = tmp_path / "dist"
    output.mkdir()
    source_archive = output / "barnardia-test.tar.gz"
    source_archive.touch()

    with pytest.raises(ValueError, match="local build path"):
        build_runtime_wheel.build_wheel(tmp_path, "maturin", "python", output)

    assert list(output.iterdir()) == [source_archive]


def test_nested_build_roots_are_rejected_by_builder_and_archive_audit():
    from scripts.build_paths import has_build_path

    for root in (
        b"/private/var/folders/xy/random/T/build",
        b"/tmp//source",
        b"/private/tmp//crates/pkg",
        b"/tmp//registry/src",
        b"/tmp//bindings",
        b"/tmp/pip-wheel-abc/barnardia_xyz/crates/core",
        b"/tmp/pip-build-env-abc/overlay/lib/python3.12/site-packages",
        b"/tmp/pip-req-build-xyz/.rustup/toolchains/stable/lib",
        b"/tmp/pip-wheel-xyz/barnardia_x/target/release/build/x/out",
        b"/root/.rustup/toolchains/stable",
    ):
        contents = b"native\x00" + root + b"/file.rs"
        assert has_build_path(contents)
        assert check_distribution.member_issues("module.so", contents) == ["local build path"]

    assert not has_build_path(b"/tmp/example\x00/barnardia/crates/core/file.rs")


def test_sdist_must_include_external_ranking_guide_and_example():
    info = b"Name: barnardia\nDynamic: License-File\nDynamic: License-Expression\n"
    members = [
        ("pkg/PKG-INFO", info, "pkg"),
        ("pkg/docs/training.md", b"[Import rankings](commands.md)", "pkg"),
        ("pkg/examples/encoder/judgments.py", b"import barnardia", "pkg"),
        ("pkg/docs/index.md", b"Home", "pkg"),
        ("pkg/docs/reference/rust.md", b"Rust reference", "pkg"),
        ("pkg/assets/wordmark.svg", b"<svg/>", "pkg"),
        ("pkg/docs/commands.md", b"", "pkg"),
    ]

    assert check_distribution.source_metadata_issues(members) == [
        ("pkg/PKG-INFO", "missing or empty source guide or example: docs/commands.md"),
        ("pkg/PKG-INFO", "missing or empty source guide or example: examples/external_rankings.py"),
        ("pkg/PKG-INFO", "missing or empty source guide or example: examples/deal_membership.py"),
        ("pkg/PKG-INFO", "missing or empty source guide or example: examples/benchmark_table.py"),
        ("pkg/PKG-INFO", "missing or empty source guide or example: examples/evidence_compare.py"),
        ("pkg/PKG-INFO", "missing or empty source guide or example: examples/evidence.json"),
    ]
    members[-1] = ("pkg/docs/commands.md", b"Import rankings", "pkg")
    members.append(("pkg/examples/benchmark_table.py", b"import barnardia", "pkg"))
    members.append(("pkg/examples/evidence_compare.py", b"import barnardia", "pkg"))
    members.append(("pkg/examples/evidence.json", b"{}", "pkg"))
    members.append(("pkg/examples/external_rankings.py", b"import barnardia", "pkg"))
    members.append(("pkg/examples/deal_membership.py", b"import barnardia", "pkg"))
    assert check_distribution.source_metadata_issues(members) == []

    for member in members[2:6]:
        name, _, _ = member
        remaining = [item for item in members if item != member]
        assert check_distribution.source_metadata_issues(remaining) == [
            ("pkg/PKG-INFO", f"missing or empty source guide or example: {name.removeprefix('pkg/')}")
        ]


def test_only_reviewed_reader_demo_may_ship() -> None:
    path = "examples/evidence.json"
    demo = Path(path).read_bytes()
    assert check_distribution.member_issues("pkg/" + path, demo, "pkg") == []
    assert check_distribution.member_issues("pkg/" + path, b"{}", "pkg") == ["unreviewed evidence manifest"]
    assert check_distribution.member_issues(path.upper(), demo + b" ") == ["unreviewed evidence manifest"]
    assert check_distribution.member_issues("examples/answers.json", demo)
