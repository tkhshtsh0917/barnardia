"""Detect build-machine paths in packaged files and public history."""

import re

HOME_PATH = rb"/(?:Users|home)/[^/\x00\r\n]+/"
LOCAL_BUILD = (
    rb"/(?:private/)?var/folders/[^/\x00\s]+/[^/\x00\s]+/|"
    rb"/(?:private/)?tmp/[^\x00\r\n]{1,1024}/(?:source|crates|bindings|registry)/|"
    rb"/(?:root|usr/local)/\.?(?:cargo|rustup)/"
)


def has_build_path(contents: bytes) -> bool:
    """Check for paths left behind when stripping or remapping fails."""
    return bool(re.search(HOME_PATH, contents) or re.search(LOCAL_BUILD, contents))
