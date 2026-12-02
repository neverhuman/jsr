#!/usr/bin/env python3
"""Synthetic native CLI for workflow subprocess fixtures; never captures audio."""
import json
import os
import pathlib
import shutil
import sys


def main() -> int:
    args = sys.argv[1:]
    with open(os.environ["MOCK_CALLS"], "a") as stream:
        stream.write(json.dumps(["native", *args]) + "\n")
    if args == ["build-info"]:
        print(json.dumps({"build": {"git_commit": "synthetic", "git_dirty": "false"}}))
        return 0
    if args[:2] == ["model", "verify"]:
        return 0
    if args[:2] == ["personal", "snapshot"]:
        out = pathlib.Path(args[args.index("--portable-out") + 1])
        out.mkdir(mode=0o700)
        name = args[args.index("--id") + 1]
        profile = args[args.index("--profile") + 1]
        (out / "ledger.jsonl").write_bytes(b"generic synthetic ledger\n")
        manifest = {"version": 1, "snapshot_id": name, "profile_id": profile,
                    "ledger_sha256": "a" * 64, "files": []}
        (out / "MANIFEST.json").write_text(json.dumps(manifest))
        print(json.dumps({"snapshot_id": name, "total_captures": 0}))
        return 0
    if args[:2] == ["personal", "snapshot-verify"]:
        json.loads((pathlib.Path(args[2]) / "MANIFEST.json").read_text())
        return 0
    if args[:2] == ["personal", "snapshot-import"]:
        source = pathlib.Path(args[2])
        out = pathlib.Path(args[args.index("--out") + 1])
        shutil.copytree(source, out)
        return 0
    if args[:1] == ["tui"]:
        print("SYNTHETIC TUI ONLY")
        return 0
    print("unexpected native invocation", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
