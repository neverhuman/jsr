"""Synthetic long-lived supervised child for real process-cancellation tests."""
from pathlib import Path
import os
import sys

from personal import mac_adapt as mac


def main() -> int:
    output = Path(sys.argv[1])
    # This cancellation fixture allocates no dataset or model; real budgets have separate tests.
    mac.MIN_FREE = 0
    try:
        with mac.cancellation_signals():
            mac.supervised([sys.executable, "-c", "import time; time.sleep(60)"], output,
                           "owned", seconds=60, rss_limit=2**30,
                           environment=os.environ.copy())
    except mac.Cancelled as error:
        return 128 + error.signum
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
