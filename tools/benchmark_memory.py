"""Compare offline validation with RC2 on the same 50,000-row Parquet parts.

Every phase uses a fresh process. Sample temporary files every 10 ms, excluding
the checkpoint, event log, atomic manifest replacement and final sink output.
RC2 supports raw scan only. Run with matching Python and Polars installations.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import polars as pl

import fedstatru
from fedstatru._checkpoint import Checkpoint, locked
from fedstatru._partition import split
from fedstatru.selection import Field


def peak_mib():
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        # PROCESS_MEMORY_COUNTERS starts with two DWORDs and eight SIZE_Ts.
        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("faults", wintypes.DWORD),
                ("sizes", ctypes.c_size_t * 8),
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not ctypes.windll.psapi.GetProcessMemoryInfo(
            wintypes.HANDLE(-1), ctypes.byref(counters), counters.cb
        ):
            raise ctypes.WinError()
        return counters.sizes[0] / 2**20
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )


def prepare(directory, rows, wide, *, extra=False):
    """Synthetic strings with the code/label pairs of 37089 or 31074."""
    field = "lineObjectIds"
    products = 4 if wide else 1
    areas = rows // (50 * products)
    root = fedstatru.Selection(
        "benchmark",
        (
            Field("0", "Indicator", field, (("benchmark", "Memory benchmark"),)),
            Field(
                "1",
                "Area",
                field,
                tuple((f"{i:011}", f"Территория {i}") for i in range(areas)),
            ),
            Field(
                "2",
                "Year",
                "columnObjectIds",
                tuple((str(i), str(i)) for i in range(1975, 2025)),
            ),
            Field(
                "3",
                "Product",
                field,
                tuple((str(i), f"Товар {i}") for i in range(products)),
            ),
        ),
    )
    job = Checkpoint.start(
        directory, {"selection": root._to_dict()}, root, None, 50_000
    )
    parts = split(root, 50_000)
    job.record_split("1", 50_000, len(parts))
    for i, part in enumerate(parts, 1):
        areas = pl.DataFrame(
            part.fields[1].values, schema=["s_OKATO_code", "s_OKATO"], orient="row"
        )
        years = pl.DataFrame({"Time": [v for _, v in part.fields[2].values]})
        frame = areas.join(years, how="cross").with_columns(
            PERIOD=pl.lit("январь" if wide else "значение показателя за год"),
            EI=pl.lit("процент" if wide else "миллион рублей"),
        )
        if wide:
            goods = pl.DataFrame(
                part.fields[3].values, schema=["s_grtov_code", "s_grtov"], orient="row"
            )
            frame = frame.join(goods, how="cross").with_columns(
                s_POK_code=pl.lit("44"), s_POK=pl.lit("К предыдущему месяцу")
            )
        frame = frame.with_columns(ObsValue=pl.int_range(0, pl.len()).cast(pl.String))
        assert frame.shape == (50_000, 10 if wide else 6)
        if extra:
            # Stress growing code maps independently of observation count.
            for name, size in (("industry", 100_000), ("district", 50_000)):
                code = (pl.int_range(0, pl.len()) + (i - 1) * 50_000) % size
                frame = frame.with_columns(
                    code.cast(pl.String).alias(f"{name}_code"),
                    pl.concat_str(pl.lit(name), code).alias(name),
                )
        job.save_part(f"1.{i}", frame)
    return job


def measure(directory, phase, rc2):
    if rc2:
        from fedstatru.fetch import _validate
    else:
        from fedstatru._validation import _validate

    start = perf_counter()
    job = Checkpoint.open(directory)
    rows = sum(entry.get("rows", 0) for entry in job.parts.values())
    if phase in ("finish", "duplicate"):
        with locked(directory):
            try:
                count = _validate(job.frames() if rc2 else job)
            except fedstatru.SDMXError as exc:
                if phase != "duplicate" or "Duplicate" not in str(exc):
                    raise
            else:
                assert phase == "finish" and count == rows
                job.data["status"] = "complete"
                job.commit()
    else:
        assert job.data["status"] == "complete"
        handle = (
            fedstatru.Download(directory, job.root.indicator_id, job.data["job_id"])
            if rc2
            else fedstatru.Download.open(directory)
        )
        root = job.root
        del job
        if phase.startswith("reopen"):
            handle = fedstatru.download(root, directory=directory)
            assert handle.reused
        if phase == "collect":
            frame = handle.collect()
            assert frame.height == rows
        elif phase != "reopen":
            mode = "numeric" if phase.endswith("numeric") else "raw"
            query = handle.scan() if rc2 else handle.scan(values=mode)
            if "sink" in phase:
                target = directory / "result.parquet"
                query.sink_parquet(target)
    elapsed, peak = perf_counter() - start, peak_mib()
    if "sink" in phase:
        saved = pl.scan_parquet(target)
        assert saved.select(pl.len()).collect().item() == rows
        assert saved.collect_schema()["ObsValue"] == (
            pl.Float64 if mode == "numeric" else pl.String
        )
        target.unlink()
    print(f"{phase}: {peak:.1f} MiB peak, {elapsed:.2f} s")


def run_phase(python, script, directory, phase, baseline):
    command = [python, "-I", script, "--worker", str(directory), phase, baseline]
    with TemporaryDirectory() as scratch:
        env = dict(
            os.environ,
            TEMP=scratch,
            TMP=scratch,
            TMPDIR=scratch,
            POLARS_TEMP_DIR=scratch,
        )
        peak = 0
        with subprocess.Popen(
            command, env=env, stdout=subprocess.PIPE, text=True
        ) as child:
            while child.poll() is None:
                size = 0
                for path in Path(scratch).rglob("*"):
                    try:
                        if path.is_file():
                            size += path.stat().st_size
                    except FileNotFoundError:
                        pass
                peak = max(peak, size)
                try:
                    child.wait(timeout=0.01)
                except subprocess.TimeoutExpired:
                    pass
            if child.returncode:
                raise subprocess.CalledProcessError(child.returncode, command)
            print(
                f"{baseline} {child.stdout.read().strip()}, {peak:,} scratch bytes",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--large",
        action="store_true",
        help="Include CPI, high cardinality and duplicate cases",
    )
    parser.add_argument(
        "--ten-million",
        action="store_true",
        help="Only candidate finish and reopen at 10M rows",
    )
    parser.add_argument(
        "--repeat", type=int, default=1, help="Trials for finish and reopen"
    )
    parser.add_argument("--baseline-python", help="Python with RC2 installed")
    parser.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        directory, phase, version = args.worker
        measure(Path(directory), phase, version == "rc2")
        return
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    cases = [(500_000, 6)]
    if args.large:
        cases += [(500_000, 10), (2_000_000, 10), (500_000, 14)]
    if args.ten_million:
        cases = [(10_000_000, 10)]
    print(f"Python {sys.version.split()[0]}, Polars {pl.__version__}", flush=True)
    for rows, width in cases:
        with TemporaryDirectory() as tmp:
            print(f"{rows:,} rows x {width} columns", flush=True)
            job = prepare(Path(tmp), rows, width >= 10, extra=width == 14)
            versions = [("current", sys.executable)]
            if args.baseline_python and not args.ten_million:
                versions.insert(0, ("rc2", args.baseline_python))
            for trial in range(args.repeat):
                for version, python in versions:
                    # Restore the pre-completion manifest. Parts remain identical.
                    job.commit()
                    for phase in ("finish", "reopen"):
                        run_phase(python, __file__, tmp, phase, version)
            if args.ten_million:
                continue
            for version, python in versions:
                phases = ["scan-raw", "sink-raw", "reopen-sink-raw", "collect"]
                if version == "current":
                    phases += ["scan-numeric", "sink-numeric", "reopen-sink-numeric"]
                for phase in phases:
                    run_phase(python, __file__, tmp, phase, version)
            if width == 10 and rows == 500_000:
                # Duplicate the entire first half in distant parts with changed values.
                for i in range(1, 6):
                    frame = pl.read_parquet(Path(tmp) / f"part-1.{i}.parquet")
                    job.save_part(
                        f"1.{i + 5}", frame.with_columns(ObsValue=pl.lit("999"))
                    )
                for version, python in versions:
                    run_phase(python, __file__, tmp, "duplicate", version)


if __name__ == "__main__":
    main()
