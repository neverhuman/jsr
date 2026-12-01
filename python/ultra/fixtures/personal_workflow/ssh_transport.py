#!/usr/bin/env python3
"""Execute workflow fixture commands locally instead of opening an SSH connection."""
import json
import os
import shlex
import subprocess
import sys


def main() -> int:
    command = sys.argv[-1]
    command = command.replace("/home/ubuntu/.local/share/isosyll/personal-training", os.environ["MOCK_REMOTE"])
    command = command.replace("/home/ubuntu/.local/bin/isosyll", os.environ["MOCK_NATIVE"])
    with open(os.environ["MOCK_CALLS"], "a") as stream:
        stream.write(json.dumps(["ssh", command]) + "\n")
    parts = shlex.split(command)
    if parts[:2] == ["python3", "-"]:
        result = subprocess.run([sys.executable, "-", *parts[2:]], input=sys.stdin.read(),
                                text=True, capture_output=True)
        print(result.stdout.replace(os.environ["MOCK_REMOTE"],
                                    "/home/ubuntu/.local/share/isosyll/personal-training"), end="")
        print(result.stderr, file=sys.stderr, end="")
        return result.returncode
    return subprocess.run(parts).returncode


if __name__ == "__main__":
    sys.exit(main())
