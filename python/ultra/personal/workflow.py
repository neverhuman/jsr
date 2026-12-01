"""Private transport preparation; native Isosyll remains snapshot authority.

Also executable over SSH stdin. No credential access, dataset deletion, model
activation, optimizer creation, or decoder/scoring policy lives here.
"""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile

MAX_BYTES = 8 * 2**30
MIN_FREE = 22 * 2**30
RUN_RESERVE = 4 * 2**30


def component(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value) or ".." in value:
        raise ValueError("identifier must be one safe name")
    return value


def local_path(value: str | Path) -> Path:
    """Accept filesystem paths only, before Path can normalize URI spelling."""
    raw = os.fspath(value)
    if "://" in raw or re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", raw):
        raise ValueError("personal data accepts local paths or the SSH helper only; cloud/object storage is forbidden")
    path = Path(value)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("an absolute path without parent traversal is required")
    return path


def ssh_host(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value):
        raise ValueError("personal transfer requires an SSH host alias; cloud/object-storage destinations are forbidden")
    return value


def absolute(value: str | Path) -> Path:
    path = local_path(value)
    for ancestor in (path, *path.parents):
        if ancestor.is_symlink():
            raise ValueError("symlink components are forbidden in data paths")
    return path


def data_root(value: str, repo: str | None = None) -> Path:
    root = absolute(value)
    if repo and root.is_relative_to(Path(repo).resolve()):
        raise ValueError("personal data must be outside the source checkout and target tree")
    if root.exists() and (not root.is_dir() or root.stat().st_uid != os.getuid()
                         or stat.S_IMODE(root.stat().st_mode) != 0o700):
        raise ValueError("personal root must be owned by this user and mode 0700")
    return root


def private_dir(path: Path) -> None:
    absolute(path)
    missing = []
    cursor = path
    while not cursor.exists():
        missing.append(cursor)
        cursor = cursor.parent
    for directory in reversed(missing):
        directory.mkdir(mode=0o700)
    if (not path.is_dir() or path.stat().st_uid != os.getuid()
            or stat.S_IMODE(path.stat().st_mode) != 0o700):
        raise ValueError("workflow directory must be owned and mode 0700")


def sync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json(path: Path, payload: dict, *, replace: bool = False) -> None:
    absolute(path)
    private_dir(path.parent)
    fd, name = tempfile.mkstemp(prefix=".receipt-", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
        sync_dir(path.parent)
    finally:
        if temporary.exists():
            temporary.unlink()
            sync_dir(path.parent)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def logical_bytes(path: Path) -> int:
    absolute(path)
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for child in path.iterdir():
        mode = child.lstat().st_mode
        if stat.S_ISLNK(mode) or not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
            raise ValueError("workflow contains a symlink or special file")
        total += logical_bytes(child)
    return total


def identity(value: str | Path, expected_id: str | None = None,
             expected_hash: str | None = None) -> dict:
    root = absolute(value)
    raw = absolute(root / "MANIFEST.json").read_bytes()
    meta = json.loads(raw)
    snapshot_id = component(meta["snapshot_id"])
    profile_id = component(meta["profile_id"])
    digest = hashlib.sha256(raw).hexdigest()
    if expected_id is not None and snapshot_id != component(expected_id):
        raise ValueError("requested dataset ID differs from the snapshot manifest")
    if expected_hash is not None and digest != expected_hash:
        raise ValueError("snapshot manifest identity changed")
    return {"snapshot_id": snapshot_id, "profile_id": profile_id,
            "snapshot_dir": str(root), "manifest_sha256": digest,
            "ledger_sha256": meta["ledger_sha256"], "version": meta["version"],
            "file_bytes": logical_bytes(root), "manifest_files": len(meta["files"])}


@contextmanager
def locked(root: Path):
    private_dir(root)
    lock = root / ".workflow.lock"
    absolute(lock)
    fd = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def pending_bytes(root: Path) -> int:
    total = 0
    for path in (root / ".reservations").glob("*.json"):
        reservation = json.loads(path.read_text())
        if reservation["state"] != "reserved":
            continue
        actual = 0
        for name in reservation["paths"]:
            target = absolute(name)
            if not target.is_relative_to(root):
                raise ValueError("reservation escapes the personal workspace")
            actual += logical_bytes(target)
        total += max(0, reservation["bytes"] - actual)
    return total


def budget(root: Path, extra: int = 0) -> dict:
    used = logical_bytes(root)
    reserved = pending_bytes(root)
    free = shutil.disk_usage(root).free
    if extra < 0 or used + reserved + extra > MAX_BYTES or free - reserved - extra < MIN_FREE:
        raise ValueError("private workspace exceeds 8 GiB or leaves less than 22 GiB free")
    return {"file_bytes": used, "reserved_bytes": reserved + extra, "root_free_bytes": free}


def paths(root: Path, profile: str, name: str, digest: str) -> tuple[Path, Path, Path]:
    component(profile)
    component(name)
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("invalid manifest digest")
    return (root / f".incoming-{digest}", root / "datasets" / profile / name,
            root / ".reservations" / f"dataset-{digest}.json")


def reserve_dataset(root: Path, profile: str, name: str, digest: str, size: int) -> dict:
    incoming, destination, reservation = paths(root, profile, name, digest)
    with locked(root):
        receipt = root / "receipts" / profile / f"{name}.json"
        if size <= 0 or any(p.exists() or p.is_symlink()
                            for p in (incoming, destination, reservation, receipt)):
            raise FileExistsError("dataset, incoming copy or reservation already exists; preserved")
        budget(root, 2 * size)
        private_dir(destination.parent)
        private_dir(incoming)
        write_json(reservation, {"state": "reserved", "bytes": 2 * size,
                                "paths": [str(incoming), str(destination)]})
    return {"incoming": str(incoming), "destination": str(destination)}


def finish_dataset(root: Path, profile: str, name: str, digest: str, executable: str) -> dict:
    incoming, destination, reservation = paths(root, profile, name, digest)
    with locked(root):
        exe = binary(executable)
        for copy in (incoming, destination):
            subprocess.run([str(exe), "personal", "snapshot-verify", str(copy)],
                           check=True, capture_output=True, text=True)
        before = identity(incoming, name, digest)
        after = identity(destination, name, digest)
        if before["profile_id"] != profile or after["profile_id"] != profile:
            raise ValueError("snapshot profile identity differs from its destination")
        budget(root)
        receipt = {"schema": "isosyll.personal-transfer/v1", **after,
                   "incoming_dir": str(incoming), "incoming_preserved": True,
                   "native_import_verified": True}
        write_json(root / "receipts" / profile / f"{name}.json", receipt)
        state = json.loads(reservation.read_text())
        state["state"] = "complete"
        write_json(reservation, state, replace=True)
    return receipt


def resolve_dataset(root: Path, name: str) -> Path:
    component(name)
    matches = [p for p in (root / "datasets").glob(f"*/{name}") if p.is_dir()]
    if (root / name).is_dir():
        matches.append(root / name)
    if len(matches) != 1:
        raise ValueError("dataset ID is missing or ambiguous across profiles/legacy locations")
    identity(matches[0], name)
    return absolute(matches[0])


def binary(value: str) -> Path:
    path = local_path(value)
    if not path.is_absolute() or not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError("an explicit absolute executable path is required")
    return path.resolve(strict=True)


def fresh_model_dir(value: str, repo: str) -> Path:
    out = data_root(value, repo)
    receipt = out.with_name(out.name + ".return.json")
    if any(p.exists() or p.is_symlink() for p in (out, receipt)):
        raise FileExistsError("model destination or return receipt already exists; preserved")
    if not out.parent.exists():
        private_dir(out.parent)
    elif not out.parent.is_dir() or out.parent.stat().st_uid != os.getuid():
        raise ValueError("return destination parent must be an owned directory")
    out.mkdir(mode=0o700)
    sync_dir(out.parent)
    return out


def returned_model(value: str, digest: str, executable: str) -> dict:
    out = data_root(value)
    exe = binary(executable)
    subprocess.run([str(exe), "model", "verify", "--model", str(out)],
                   check=True, capture_output=True, text=True)
    actual = sha256(absolute(out / "MANIFEST"))
    if actual != digest:
        raise ValueError("returned model manifest differs from the remote identity")
    payload = {"schema": "isosyll.personal-model-return/v1", "generation_dir": str(out),
               "manifest_sha256": actual, "file_bytes": logical_bytes(out),
               "binary_sha256": sha256(exe), "native_verified": True, "activated": False}
    write_json(out.with_name(out.name + ".return.json"), payload)
    return payload


def export(repo: str, executable: str, root_value: str, profile: str, name: str) -> dict:
    root = data_root(root_value, repo)
    executable_path = binary(executable)
    component(profile)
    component(name)
    out = root / "datasets" / profile / name
    receipt = root / "receipts" / profile / f"{name}.json"
    if any(p.exists() or p.is_symlink() for p in (out, receipt)):
        raise FileExistsError("dataset or receipt already exists; preserved")
    private_dir(out.parent)
    result = subprocess.run([str(executable_path), "personal", "snapshot", "--personal-dir", str(root),
                             "--profile", profile, "--id", name, "--portable-out", str(out), "--json"],
                            check=True, capture_output=True, text=True)
    subprocess.run([str(executable_path), "personal", "snapshot-verify", str(out)],
                   check=True, capture_output=True, text=True)
    facts = identity(out, name)
    if facts["profile_id"] != profile:
        raise ValueError("exported profile does not match requested microphone profile")
    build = subprocess.run([str(executable_path), "build-info"], check=True,
                           capture_output=True, text=True)
    payload = {"schema": "isosyll.personal-export/v1", **facts,
               "binary": str(executable_path), "binary_sha256": sha256(executable_path),
               "build_info": json.loads(build.stdout), "summary": json.loads(result.stdout),
               "source_preserved": True, "native_verified": True}
    write_json(receipt, payload)
    return {**payload, "receipt": str(receipt)}


def reserve_run(root: Path, name: str) -> dict:
    component(name)
    output = root / "generations" / name
    receipt_dir = root / "receipts" / "runs" / name
    reservation = root / ".reservations" / f"run-{name}.json"
    with locked(root):
        if any(p.exists() or p.is_symlink() for p in (output, receipt_dir, reservation)):
            raise FileExistsError("run/output/receipt already exists; preserved")
        budget(root, RUN_RESERVE)
        private_dir(output.parent)
        private_dir(receipt_dir)
        write_json(reservation, {"state": "reserved", "bytes": RUN_RESERVE,
                                "paths": [str(output)]})
    return {"output": str(output), "receipt_dir": str(receipt_dir)}


def training_identity(repo: str, executable: str, baseline: str, prepare: str) -> dict:
    exe = binary(executable)
    prepare_path = binary(prepare)
    build = json.loads(subprocess.check_output([str(exe), "build-info"], text=True))
    head = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    if build["build"]["git_commit"] != head or str(build["build"]["git_dirty"]).lower() != "false":
        raise ValueError("training executable must come from this exact clean committed source")
    model = absolute(baseline)
    return {"schema": "isosyll.personal-training-request/v1", "source_commit": head,
               "build_info": build, "binary_sha256": sha256(exe),
               "prepare_sha256": sha256(prepare_path),
               "baseline_manifest_sha256": sha256(model / "MANIFEST"),
               "activated": False, "evaluated": False}


def run_info(root: Path, name: str, repo: str, executable: str, dataset: str,
             baseline: str, prepare: str, steps: str, runtime: str, rate: str) -> dict:
    payload = {**training_identity(repo, executable, baseline, prepare),
               "dataset": identity(dataset), "steps": int(steps),
               "runtime_sec": int(runtime), "rate": rate}
    write_json(root / "receipts" / "runs" / component(name) / "REQUEST.json", payload)
    return payload


def finish_run(root: Path, name: str, status: str) -> dict:
    component(name)
    with locked(root):
        reservation = root / ".reservations" / f"run-{name}.json"
        state = json.loads(reservation.read_text())
        state["state"] = "finished"
        write_json(reservation, state, replace=True)
        payload = {"exit_code": int(status), "activated": False, "evaluated": False}
        write_json(root / "receipts" / "runs" / name / "STATUS.json", payload)
    return payload


def main(args: list[str]) -> None:
    command, *values = args
    result = None
    if command == "local-path":
        for value in values:
            local_path(value)
        return
    if command == "ssh-host":
        print(ssh_host(*values))
        return
    if command == "path":
        print(data_root(*values))
        return
    if command == "field":
        print(json.load(sys.stdin)[values[0]])
        return
    if command == "file-hash":
        print(sha256(absolute(values[0])))
        return
    if command == "fresh-model-dir":
        print(fresh_model_dir(*values))
        return
    if command == "identity":
        result = identity(*values)
    elif command == "export":
        result = export(*values)
    elif command == "check-build":
        result = training_identity(*values)
    elif command == "returned-model":
        result = returned_model(*values)
    else:
        root = data_root(values[0])
        rest = values[1:]
        if command == "guard":
            with locked(root):
                result = budget(root)
        elif command == "reserve":
            result = reserve_dataset(root, *rest[:-1], int(rest[-1]))
        elif command == "incoming":
            incoming, _, _ = paths(root, *rest)
            result = identity(incoming, rest[1], rest[2])
        elif command == "finish":
            result = finish_dataset(root, *rest)
        elif command == "resolve":
            print(resolve_dataset(root, *rest))
            return
        elif command == "reserve-run":
            result = reserve_run(root, *rest)
        elif command == "run-info":
            result = run_info(root, *rest)
        elif command == "finish-run":
            result = finish_run(root, *rest)
        else:
            raise ValueError("unknown workflow stage")
    print(json.dumps(result, indent=2, sort_keys=True))


def cli(args: list[str]) -> int:
    """Report declared input/I/O failures; unexpected bugs retain their traceback."""
    try:
        main(args)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError,
            subprocess.TimeoutExpired) as error:
        print(json.dumps({"schema": "isosyll.personal-workflow-error/v1",
                          "error": type(error).__name__, "message": str(error)}, sort_keys=True),
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(cli(sys.argv[1:]))
