# Contributing

Thank you for helping. Keep changes small and focused; the package stays lean with only two direct runtime dependencies: HTTPX and Polars.

## Set up and run offline checks

```sh
uv sync --locked
uv run pytest -q
uv run ruff check .
uv run ruff format --check src tests tools examples
```

On pull requests and pushes to `main`, [CI](.github/workflows/offline.yml) builds the wheel and tests it on Ubuntu and Windows with the minimum direct dependencies on Python 3.11 (`httpx==0.28.0`, `polars==1.0.0`) and current dependencies on Python 3.15 (`polars>=2.0`). Verify Python 3.12–3.14, locked dependencies, and Python 3.15 with Polars 2.0.0 before cutting a release.

CI installs with `uv pip install --only-binary :all:` so users never need a C compiler. All tests run offline against [tests/fixtures](tests/fixtures/README.md) and never contact Fedstat.

See [docs/reliability.md](docs/reliability.md) for checkpoint replay, column order, validation, and diagnostic schemas. When comparing with R ([fedstatAPIr](https://github.com/DenchPokepon/fedstatAPIr)), compare the full column set aligned by name and sorted by observation key, and test public column order separately.

## Manual live checks against Fedstat

Live checks are manual and opt-in with `FEDSTAT_LIVE=1`. Keep requests tiny (a few combinations), run one process at a time, and never run live checks in CI or loops. Never paste cookies, CSRF tokens, proxy URLs, manifests, or raw HTTP traces in issues or pull requests.

The `tools/` directory contains R parity and resume scripts:

- `tools/baseline_37089.R` saves an R baseline for indicator 37089 in `.tmp/37089`.
- `tools/compare_37089.py` verifies Python parity offline (and runs one live fetch when `FEDSTAT_LIVE=1`).
- `tools/resume_37089.py` checks cross-process interruption, resume, and offline reopen.

## Memory benchmark

```sh
uv run python tools/benchmark_memory.py          # 500,000 rows
uv run python tools/benchmark_memory.py --large --repeat 3
uv run python tools/benchmark_memory.py --ten-million --repeat 3
```

Benchmarks run offline on generated Parquet parts in fresh worker processes and measure peak process memory, elapsed time, and temporary scratch bytes. These are review benchmarks, not CI gates.

## Refresh the bundled catalog

1. Write `fedstatru.catalog(refresh=True, include_hidden=True)` with Polars `write_parquet` to `src/fedstatru/data/catalog-YYYY-MM-DD.parquet`.
2. Spot-check counts against the public [organizations tree](https://www.fedstat.ru/organizations/).
3. Update `_SNAPSHOT` in `src/fedstatru/_catalog.py`, remove the previous snapshot, and update snapshot tests and dates in `README.md`, `README.ru.md`, and `docs/from-fedstatAPIr.md`.

## Release checklist

1. Set the version in `pyproject.toml`, verify `source-include`, and run `uv lock`.
2. Update `CHANGELOG.md` and add release notes under `releases/`.
3. Build with `uv build` and generate `dist/SHA256SUMS-<version>.txt`.
4. Install the wheel in a clean environment and run the offline catalog smoke check from the release notes.
5. Wait for CI to pass on the reviewed `main` push. Run [Publish fedstatru](.github/workflows/release.yml) on `main` with the full commit SHA and both reviewed SHA-256 hashes. It checks the CI result and rebuilds both files before publishing.
