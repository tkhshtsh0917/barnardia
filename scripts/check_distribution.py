"""Audit wheel and sdist members without printing their contents."""

import argparse
import base64
import csv
import io
import re
import stat
import tarfile
import zipfile
from email import message_from_bytes
from hashlib import sha256
from pathlib import Path, PurePosixPath

if __package__:
    from .build_paths import LOCAL_BUILD
    from .build_runtime_sdist import DYNAMIC_LICENSE_FIELDS
    from .check_public_history import content_issues, fixture_issues, path_issue
    from .runtime_notices import NOTICE_FILES
else:
    from build_paths import LOCAL_BUILD
    from build_runtime_sdist import DYNAMIC_LICENSE_FIELDS
    from check_public_history import content_issues, fixture_issues, path_issue
    from runtime_notices import NOTICE_FILES


def member_issues(name, contents, root=None):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name:
        return ["archive path escapes its package"]
    relative = path.relative_to(root) if root is not None else path
    issue = path_issue(str(relative))
    if issue == "JSON outside the public fixture allowlist" and (
        len(relative.parts) == 3
        and relative.parts[0].endswith(".dist-info")
        and relative.parts[1] == "sboms"
        and relative.name.endswith(".cyclonedx.json")
    ):
        issue = None
    issues = [issue] if issue else []
    issues.extend(content_issues(contents))
    issues.extend(fixture_issues({str(relative)}, contents))
    if re.search(LOCAL_BUILD, contents):
        issues.append("local build path")
    return issues


def wheel_record_issues(files, record_path):
    if record_path not in files:
        return [(record_path, "missing wheel RECORD")]
    rows = list(csv.reader(io.StringIO(files[record_path].decode("utf-8"))))
    if any(len(row) != 3 for row in rows):
        return [(record_path, "invalid wheel RECORD row")]
    record = {name: (digest, size) for name, digest, size in rows}
    if len(record) != len(rows) or record.keys() != files.keys():
        return [(record_path, "RECORD and archive files disagree")]
    issues = []
    for name, content in files.items():
        expected = ("", "")
        if name != record_path:
            digest = base64.urlsafe_b64encode(sha256(content).digest()).decode().rstrip("=")
            expected = ("sha256=" + digest, str(len(content)))
        if record[name] != expected:
            issues.append((name, "invalid wheel RECORD digest or size"))
    return issues


def wheel_metadata_issues(files):
    paths = [name for name in files if name.endswith(".dist-info/METADATA")]
    if len(paths) != 1:
        return [("(archive)", "expected one wheel METADATA")]
    (metadata_path,) = paths
    info = metadata_path.rsplit("/", 1)[0]
    metadata = message_from_bytes(files[metadata_path])
    declared = set(metadata.get_all("License-File", []))
    required = {"LICENSE"}
    issues = []
    if metadata["Name"] in {"barnardia", "barnardia-runtime"}:
        required.update(NOTICE_FILES)
        if metadata["License-Expression"] in (None, "Apache-2.0"):
            issues.append((metadata_path, "missing bundled-dependency license expression"))
    for name in sorted(required - declared):
        issues.append((metadata_path, f"missing License-File declaration: {name}"))
    for name in sorted(declared):
        if not files.get(f"{info}/licenses/{name}"):
            issues.append((metadata_path, f"declared license is missing or empty: {name}"))
    return issues + wheel_record_issues(files, f"{info}/RECORD")


def source_metadata_issues(members):
    for name, file, root in members:
        if name != f"{root}/PKG-INFO":
            continue
        metadata = message_from_bytes(file)
        issues = []
        for license_path in metadata.get_all("License-File", []):
            if not any(path == f"{root}/{license_path}" and data for path, data, _ in members):
                issues.append((name, f"declared license is missing or empty: {license_path}"))
        if metadata["Name"] == "barnardia":
            present = {path for path, data, _ in members if data}
            for guide in (
                "docs/training.md",
                "docs/commands.md",
                "examples/external_rankings.py",
                "examples/deal_membership.py",
                "examples/benchmark_table.py",
                "examples/evidence_compare.py",
                "examples/evidence.json",
                "examples/encoder/judgments.py",
                "docs/index.md",
                "docs/reference/rust.md",
                "assets/wordmark.svg",
            ):
                if f"{root}/{guide}" not in present:
                    issues.append((name, f"missing or empty source guide or example: {guide}"))

        if metadata["Name"] in {"barnardia", "barnardia-runtime"}:
            dynamic = {value.casefold() for value in metadata.get_all("Dynamic", [])}
            for field in DYNAMIC_LICENSE_FIELDS:
                if field.casefold() not in dynamic:
                    issues.append((name, f"source metadata must declare Dynamic: {field}"))
        return issues
    return [("(archive)", "missing source metadata")]


def audit_archive(archive):
    if archive.suffix == ".whl":
        with zipfile.ZipFile(archive) as wheel:
            findings = []
            members = []
            for info in wheel.infolist():
                if stat.S_ISLNK(info.external_attr >> 16):
                    findings.append((info.filename, "unexpected archive member type"))
                elif not info.is_dir():
                    members.append((info.filename, wheel.read(info), None))
            files = {name: data for name, data, _ in members}
            if len(files) != len(members):
                findings.append(("(archive)", "duplicate wheel member"))
            return findings + collect(members) + wheel_metadata_issues(files)
    with tarfile.open(archive, mode="r:gz") as source:
        findings = []
        members = []
        for member in source.getmembers():
            if member.isfile():
                path = PurePosixPath(member.name)
                members.append((member.name, source.extractfile(member).read(), path.parts[0]))
            elif not member.isdir():
                findings.append((member.name, "unexpected archive member type"))
        return findings + collect(members) + source_metadata_issues(members)


def collect(members):
    findings = []
    for name, data, package in members:
        findings.extend((name, issue) for issue in member_issues(name, data, package))
    if not any(name.endswith("/LICENSE") for name, _, _ in members):
        findings.append(("(archive)", "missing license"))
    return findings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="+")
    args = parser.parse_args()
    failed = False
    for archive in args.archives:
        issues = audit_archive(archive)
        for name, issue in issues:
            print(f"{archive.name} {ascii(name)}: {issue}")
        print(f"{archive.name}: {len(issues)} findings.")
        failed = failed or bool(issues)
    raise SystemExit(failed)


if __name__ == "__main__":
    main()
