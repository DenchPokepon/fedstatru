"""Run once per scheduler attempt. Reuse the run key until publication succeeds."""

import argparse
import json
import math
import re
import sys
from pathlib import Path

import fedstatru


def publish(run_key: str) -> None:
    filters = json.loads(
        Path(__file__).with_name("cpi.json").read_text(encoding="utf-8")
    )
    root = Path("data/cpi")
    # Delegate longer outage waits to the scheduler with recovery_pauses=().
    # Reusing the same run_key resumes missing parts or reopens a completed
    # folder offline after a failed Parquet write.
    job = fedstatru.download(
        31074,
        filters,
        directory=root / run_key,
        progress=False,
        recovery_pauses=(),
    )
    # This CPI series should always have observations. Sparse indicators can
    # legitimately return 0 rows, so this guard stays in application code.
    if job.rows == 0:
        raise RuntimeError(
            f"Unexpected empty CPI dataset in {job.directory}. Check the saved run."
        )
    # Publication policy for this example, including completed offline retries.
    if job.update_date_changed is True:
        raise RuntimeError(
            "The Fedstat update date changed or disappeared. Parts may span revisions. "
            "Review this run. Use a new run_key for fresh data."
        )
    if job.update_date_changed is not False:
        raise RuntimeError(
            "Publication blocked because the initial update date or tracking is "
            "unavailable. Review the data and publication policy. A new run_key "
            "cannot supply a date that Fedstat does not show."
        )
    # Verified, lock-held, streaming, Windows-safe atomic replacement.
    # A failed write leaves any prior target file untouched.
    target = job.write_parquet(root / f"{run_key}.parquet")
    print(f"{target} rows={job.rows} reused={job.reused} updated={job.updated}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_key", help="Logical run key, e.g. 2026-12-18")
    parser.add_argument("--attempt", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_key):
        parser.error("Use letters, digits, hyphens or underscores for the run key.")

    try:
        publish(args.run_key)
        return 0
    except fedstatru.FedstatError as exc:
        print(exc, file=sys.stderr)
        delay = max(300, math.ceil(exc.retry_after or 0))
        if not exc.retryable:
            if exc.retry_after is not None:
                print(
                    f"Stop. Wait at least {delay}s before manual retry.",
                    file=sys.stderr,
                )
            return 1
        # Persist minimum_delay_seconds and the next attempt number across restarts.
        # Exit code 75 (EX_TEMPFAIL) is a convention of this example script.
        print(f"minimum_delay_seconds={delay}", file=sys.stderr)
        return 75 if args.attempt < 3 else 1


if __name__ == "__main__":
    sys.exit(main())
