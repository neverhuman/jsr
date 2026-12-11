"""Audit an H306 training parquet directory before any training step (PREREG Amendment 1).

Checks every row's (subset, speaker) and (subset, session) against the ids-only held-out export
(prepare_w3.py --export-heldout), and counts all-zero clips. Exit 1 on any overlap, or if more than 1% of
clips are silent.

usage: python check_leak.py HELDOUT_EXPORT.json PARQUET_DIR {ami|voxpopuli}
"""

import glob
import io
import json
import sys

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf


def main(export_path: str, directory: str, subset: str) -> int:
    export = json.load(open(export_path))
    spk = {b for v in export.values() for a, b, _ in v["pairs"] if a == subset}
    ses = {c for v in export.values() for a, _, c in v["pairs"] if a == subset}
    files = sorted(glob.glob(f"{directory}/*.parquet"))
    if not files:
        print(f"no parquet under {directory}")
        return 1
    rows, silent, seen_spk, seen_ses = 0, 0, set(), set()
    for f in files:
        t = pq.read_table(f, columns=["speaker", "session", "audio"])
        seen_spk |= set(map(str, t.column("speaker").to_pylist()))
        seen_ses |= set(map(str, t.column("session").to_pylist()))
        for a in t.column("audio").to_pylist():
            x, _ = sf.read(io.BytesIO(a["bytes"]), dtype="int16")
            silent += not x.size or int(np.abs(x).max()) == 0
        rows += t.num_rows
    leak_spk, leak_ses = sorted(seen_spk & spk), sorted(seen_ses & ses)
    print(json.dumps(dict(directory=directory, subset=subset, files=len(files), rows=rows,
                          speakers=len(seen_spk), sessions=len(seen_ses), held_out_speakers=len(spk),
                          held_out_sessions=len(ses), leaked_speakers=leak_spk, leaked_sessions=leak_ses,
                          silent_clips=silent, held_out_sha256={k: v["sha256"] for k, v in export.items()}), indent=1))
    ok = not leak_spk and not leak_ses and silent <= 0.01 * max(rows, 1)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[3] not in ("ami", "voxpopuli"):
        sys.exit(__doc__)
    sys.exit(main(*sys.argv[1:]))
