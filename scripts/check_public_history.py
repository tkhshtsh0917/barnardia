"""Check publishable Git history without printing file contents."""

import argparse
import re
import subprocess
from collections import defaultdict
from hashlib import sha256
from pathlib import PurePosixPath

if __package__:
    from .build_paths import HOME_PATH
else:
    from build_paths import HOME_PATH

PRIVATE_DIRECTORIES = {
    "data",
    "datasets",
    "weights",
    "checkpoints",
    "logs",
    "runs",
    "artifacts",
    "outputs",
    "reports",
    "private",
    "kb",
    ".obsidian",
}
PRIVATE_EXTENSIONS = {
    ".csv",
    ".tsv",
    ".parquet",
    ".arrow",
    ".jsonl",
    ".log",
    ".pt",
    ".pth",
    ".pkl",
    ".safetensors",
    ".gguf",
    ".onnx",
    ".ckpt",
    ".npy",
    ".npz",
    ".bin",
    ".tar",
    ".gz",
    ".zip",
    ".whl",
    ".sqlite",
    ".db",
}
EVIDENCE_DEMO = "examples/evidence.json"
EVIDENCE_SHA256 = "5fe2069ca20124822ca96383e4eb937cb5704c72eb3d2bcc7e47a951f0de528a"
PUBLIC_JSON_FIXTURES = {
    EVIDENCE_DEMO,
    "examples/deal-request.json",
    "examples/fake-request.json",
    "examples/local-deal-request.json",
    "examples/local-score-request.json",
}
PUBLIC_PNG_DIGESTS = {
    "assets/logo.png": {
        "edd1a555564d388a1412586af2e58a3d8f594bb743435dc4b9aeb74f7e04cebf",
        "bebc56fe36eefa2e2fa2246d3b708f7257f159dfedc0c2dcb7b93f077364ac77",
        "3af6389070b27f7c8d02ca92d9c8c02ded260bc1613d40ff85ece9c00759647f",
    },
    "assets/social-preview.png": {
        "0c6269bf1006a9b15dc3a0a3a5a2f0bbe33bf7bb9d9204a3a9d32944a5bb481c",
        "15f2a04456ef6f89f9d30054d32db0f87f3dd4609a6b18a3f5e51ba3367d1345",
        "706b1350b6fa9b72632ebdcda4a3759e8f68e5f46453a2cde8d13cad260ab138",
    },
}
FILE_RULES = {
    "machine-specific home path": HOME_PATH,
    "credential signature": (
        rb"(?:sk-(?:proj-|ant-api\d+-)?[A-Za-z0-9_-]{25,}|"
        rb"gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|"
        rb"AKIA[A-Z0-9]{16}|hf_[A-Za-z0-9]{24,}|"
        rb"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----)"
    ),
    "provider credential assignment": (
        rb"(?im)\b(?:OPENAI_API_KEY|ANTHROPIC_API_KEY|RUNPOD_API_KEY|HF_TOKEN|BARNARDIA_API_KEY)"
        rb"\s*=\s*[\x22\x27]?[A-Za-z0-9_-]{18,}"
    ),
    "Git LFS pointer": rb"(?m)^version https://git-lfs.github.com/spec/v1$",
}
MAX_BLOB_BYTES = 512 * 1024


def git(*args):
    return subprocess.check_output(["git", *args])


def path_issue(path):
    file = PurePosixPath(path.casefold())
    if (
        set(file.parts[:-1]) & PRIVATE_DIRECTORIES
        or file.suffix in PRIVATE_EXTENSIONS
        or (file.name.startswith(".env") and file.name != ".env.example")
    ):
        return "data, weight, log, or private path"
    if file.suffix == ".json" and str(file) not in PUBLIC_JSON_FIXTURES:
        return "JSON outside the public fixture allowlist"
    return None


def fixture_issues(paths: set[str], contents: bytes) -> list[str]:
    """Only the synthetic citrus example may occupy the saved reader manifest path."""
    if (
        any(path.casefold() == EVIDENCE_DEMO for path in paths)
        and sha256(contents).hexdigest() != EVIDENCE_SHA256
    ):
        return ["unreviewed evidence manifest"]
    return []


def content_issues(contents):
    return [description for description, pattern in FILE_RULES.items() if re.search(pattern, contents)]


def approved_png(paths: set[str], contents: bytes) -> bool:
    if not contents.startswith(b"\x89PNG\r\n\x1a\n"):
        return False

    digest = sha256(contents).hexdigest()
    return bool(paths) and all(digest in PUBLIC_PNG_DIGESTS.get(path, ()) for path in paths)


def scan(revision, *, require_noreply=False):
    if git("rev-parse", "--is-shallow-repository").strip() != b"false":
        raise ValueError("a full clone is required to audit historical files")
    commits = git("rev-list", revision).decode().splitlines()
    locations = defaultdict(set)
    findings = set()
    for commit in commits:
        if require_noreply:
            author, committer = git("show", "-s", "--format=%ae%n%ce", commit).splitlines()
            for role, email in (("author", author), ("committer", committer)):
                if not re.fullmatch(rb"[^@\s]+@users\.noreply\.github\.com", email, re.I):
                    findings.add((commit, "(commit identity)", f"{role} email is not GitHub noreply"))
        for entry in git("ls-tree", "-rz", commit).split(b"\0")[:-1]:
            metadata, path_bytes = entry.split(b"\t", 1)
            mode, kind, oid = metadata.decode().split()
            path = path_bytes.decode(errors="surrogateescape")
            issue = path_issue(path)
            if issue:
                findings.add((oid, path, issue))
            if mode not in {"100644", "100755"} or kind != "blob":
                findings.add((oid, path, "non-regular Git tree entry"))
            else:
                locations[oid].add(path)
        for issue in content_issues(git("show", "-s", "--format=%B", commit)):
            findings.add((commit, "(commit message)", issue))
    for oid, paths in locations.items():
        size = int(git("cat-file", "-s", oid))
        if size > MAX_BLOB_BYTES:
            issues = ["file exceeds public source size limit"]
        else:
            content = git("cat-file", "blob", oid)
            issues = content_issues(content) + fixture_issues(paths, content)
            if b"\0" in content and not approved_png(paths, content):
                issues.append("binary content")
        for issue in issues:
            findings.update((oid, path, issue) for path in paths)
    return len(commits), len(locations), sorted(findings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("revision", nargs="?", default="HEAD", help="audit this revision and its ancestors")
    parser.add_argument(
        "--require-noreply",
        action="store_true",
        help="flag commit author and committer addresses outside GitHub noreply",
    )
    args = parser.parse_args()
    commits, blobs, findings = scan(args.revision, require_noreply=args.require_noreply)
    for oid, path, issue in findings:
        print(f"{oid[:12]} {ascii(path)}: {issue}")
    print(f"Checked {commits} commits, {blobs} unique file contents, {len(findings)} findings.")
    raise SystemExit(bool(findings))


if __name__ == "__main__":
    main()
