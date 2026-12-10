"""The release surface agrees on one version.

v6.0.0 nearly shipped an installer whose default was still v5.0.0 (an unpublished draft), so
`releases/latest/download/install.sh` would have failed. These checks fail the fast lane whenever
the crate version, the installer default, the install guide, the release list, the CHANGELOG and
the release record disagree.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def _crate_version() -> str:
    data = tomllib.loads((REPO / "crates/isosyll/Cargo.toml").read_text(encoding="utf-8"))
    return data["package"]["version"]


def test_installer_defaults_to_the_crate_version():
    v = _crate_version()
    install = (REPO / "install.sh").read_text(encoding="utf-8")
    m = re.search(r'^VERSION="\$\{ISOSYLL_VERSION:-(v[0-9.]+)\}"$', install, re.M)
    assert m, "install.sh must set VERSION=\"${ISOSYLL_VERSION:-vX.Y.Z}\""
    assert m[1] == f"v{v}", f"install.sh defaults to {m[1]} but crates/isosyll is {v}"


def test_cargo_lock_matches_the_crate_version():
    v = _crate_version()
    lock = (REPO / "Cargo.lock").read_text(encoding="utf-8")
    m = re.search(r'\[\[package\]\]\nname = "isosyll"\nversion = "([^"]+)"', lock)
    assert m and m[1] == v, f"Cargo.lock isosyll version {m and m[1]} != {v}"


def test_install_guide_release_list_changelog_and_record_name_the_version():
    v = _crate_version()
    tag = f"v{v}"
    guide = (REPO / "docs/install.md").read_text(encoding="utf-8")
    assert f"releases/download/{tag}/install.sh" in guide and f"--version {tag}" in guide, (
        f"docs/install.md must install {tag}"
    )
    release_list = (REPO / "docs/release.md").read_text(encoding="utf-8")
    assert f"- **{tag}** is the Latest release" in release_list, f"docs/release.md must mark {tag} as Latest"
    changelog = (REPO / "CHANGELOG.md").read_text(encoding="utf-8")
    first = re.search(r"^## (v[0-9.]+) ", changelog, re.M)
    assert first and first[1] == tag, f"CHANGELOG's newest entry is {first and first[1]}, expected {tag}"
    assert (REPO / f"docs/ultra/releases/{tag}.md").is_file(), f"missing release record docs/ultra/releases/{tag}.md"
