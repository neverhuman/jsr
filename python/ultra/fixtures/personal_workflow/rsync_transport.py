#!/usr/bin/env python3
"""Copy synthetic workflow files locally; enforce the transport's no-delete checks."""
import json
import os
import pathlib
import shutil
import sys


def main() -> int:
    assert not any(arg.startswith("--delete") for arg in sys.argv)
    assert all(key not in os.environ for key in ("RSYNC_RSH", "RSYNC_CONNECT_PROG", "RSYNC_PROXY"))
    with open(os.environ["MOCK_CALLS"], "a") as stream:
        stream.write(json.dumps(["rsync", *sys.argv[1:]]) + "\n")
    source = pathlib.Path(sys.argv[-2])
    target = sys.argv[-1].split(":", 1)[1]
    target = pathlib.Path(target.replace("/home/ubuntu/.local/share/isosyll/personal-training",
                                         os.environ["MOCK_REMOTE"]))
    for path in source.iterdir():
        if path.is_dir():
            shutil.copytree(path, target / path.name)
        else:
            shutil.copy2(path, target / path.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
