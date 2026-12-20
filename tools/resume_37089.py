"""Manual two-process acceptance check. Each live phase exports only one year."""

import argparse
import json
import os
import time
from unittest.mock import patch

from compare_37089 import OUT, compare

import fedstatru
from fedstatru._checkpoint import Checkpoint

DIRECTORY = OUT / "resume"
FILTERS = json.loads((OUT / "filters.json").read_text(encoding="utf-8"))
MANIFEST = DIRECTORY / "manifest.json"


def interrupt_after_save():
    if DIRECTORY.exists():
        raise RuntimeError("Use the existing job for resume or offline verification.")
    save = Checkpoint.save_part

    def interrupt(job, key, frame):
        save(job, key, frame)
        raise KeyboardInterrupt

    with patch.object(Checkpoint, "save_part", interrupt):
        try:
            fedstatru.download(
                37089,
                FILTERS,
                directory=DIRECTORY,
                part_size=1,
                http=fedstatru.HttpOptions(timeout=90),
                time_limit=300,
            )
        except KeyboardInterrupt:
            state = json.loads(MANIFEST.read_text(encoding="utf-8"))
            assert state["status"] == "running"
            assert state["parts"]["1.1"]["status"] == "complete"
            assert state["parts"]["1.2"]["status"] == "pending"
            print(
                "Interrupted after first committed part",
                state["parts"]["1.1"]["sha256"],
            )
            return
    raise AssertionError("Expected an interruption")


def verify(phase):
    before = json.loads(MANIFEST.read_text(encoding="utf-8"))
    first = before["parts"]["1.1"]
    path = DIRECTORY / first["file"]
    timestamp = path.stat().st_mtime_ns
    if phase == "resume":
        assert before["status"] == "running"
        # The process-wide pacer cannot see the prior Python process.
        wait = max(0, 60 - (time.time() - MANIFEST.stat().st_mtime))
        print(f"Cross-process wait {wait:.1f}s", flush=True)
        time.sleep(wait)
        job = fedstatru.download(
            37089,
            FILTERS,
            directory=DIRECTORY,
            part_size=1,
            preview_first=True,
            http=fedstatru.HttpOptions(timeout=90),
            time_limit=300,
        )
    else:
        assert before["status"] == "complete"
        with patch(
            "fedstatru._http.client",
            side_effect=AssertionError("Unexpected HTTP client"),
        ):
            job = fedstatru.download(37089, FILTERS, directory=DIRECTORY)
            compare(job.collect(values="raw"), "raw")
            compare(job.collect(), "numeric")
    after = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert after["status"] == "complete" and after["parts"]["1.1"] == first
    assert path.stat().st_mtime_ns == timestamp
    print("First part unchanged", first["sha256"], timestamp)
    if phase == "resume":
        compare(job.collect(values="raw"), "raw")
        compare(job.collect(), "numeric")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("interrupt", "resume", "offline"))
    phase = parser.parse_args().phase
    if phase != "offline" and os.getenv("FEDSTAT_LIVE") != "1":
        parser.error("Set FEDSTAT_LIVE=1 to enable the live check.")
    if phase == "interrupt":
        interrupt_after_save()
    else:
        verify(phase)
