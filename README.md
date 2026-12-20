# fedstatru

[По-русски](README.ru.md) · [Reliability & diagnostics](docs/reliability.md) · [Coming from fedstatAPIr](docs/from-fedstatAPIr.md)

Unofficial Python client for [Fedstat / ЕМИСС](https://www.fedstat.ru) returning [Polars](https://pola.rs) tables. It is a Python sibling of Denis Krylov's [fedstatAPIr](https://github.com/DenchPokepon/fedstatAPIr).

Fedstat itself may block or time out outside Russia and some CIS countries. If `www.fedstat.ru` does not open in your browser, this package cannot reach it either.

## Installation

Requires Python 3.11 or newer (Python 3.15 requires Polars 2.0 or newer).

```sh
python -m pip install fedstatru
```

## Quick start

Fetch the [consumer price index (31074)](https://www.fedstat.ru/indicator/31074) for all goods and services in Primorsky Krai, compared with the previous month, for January and February 2024. Filter names and values stay in Russian so they match the website.

```python
import fedstatru

filters = {
    "Год": 2024,
    "Период": ["январь", "февраль"],
    "Классификатор объектов административно-территориального деления (ОКАТО)": "Приморский край",
    "Виды показателя": "К предыдущему месяцу",
    "Виды товаров и услуг": "Все товары и услуги",
}

data = fedstatru.fetch(31074, filters)
if data.is_empty():
    print("No observations for these filters.")
else:
    print(data.select("Time", "PERIOD", "s_OKATO", "ObsValue"))
```

In the archived example, January (`январь`) is **100.72** and February (`февраль`) is **100.27**:

```text
shape: (2, 4)
┌──────┬─────────┬─────────────────┬──────────┐
│ Time ┆ PERIOD  ┆ s_OKATO         ┆ ObsValue │
│ ---  ┆ ---     ┆ ---             ┆ ---      │
│ str  ┆ str     ┆ str             ┆ f64      │
╞══════╪═════════╪═════════════════╪══════════╡
│ 2024 ┆ январь  ┆ Приморский край ┆ 100.72   │
│ 2024 ┆ февраль ┆ Приморский край ┆ 100.27   │
└──────┴─────────┴─────────────────┴──────────┘
```

Match rows by period rather than position, because Fedstat can revise values or reorder rows between exports. By default, `ObsValue` is parsed as numbers (`values="numeric"`): blanks become `null`, and text notes such as `"..."` raise `SDMXError` instead of turning into `NaN`. Pass `values="raw"` to keep the original strings, or call `data.to_pandas()` if you have `pandas` and `pyarrow` installed.

*(Later examples reuse `filters` from above unless stated otherwise.)*

## Finding indicators and filters

`fedstatru.catalog()` searches a bundled snapshot dated **2026-12-18** offline and hides un-downloadable placeholders (`"#1"`, …) by default. `"потребительских цен"` finds `31074` even though its title uses the plural *Индексы*. Pass `refresh=True` for the live list (one `GET`), or `include_hidden=True` to include placeholders.

```python
import fedstatru

matches = (
    fedstatru.catalog("потребительских цен")
    .select("id", "title")
    .unique(maintain_order=True)
)
print(matches)

ind = fedstatru.indicator(31074)
print(ind)
print(ind.values("Виды товаров и услуг", "бензин")["label"].to_list())
print(ind.plan(filters))
```

`indicator()` usually makes one `GET` and can retry once after a temporary failure. Everything else on `ind` runs offline. Printing `ind` gives you an editable `filters` dictionary filled with the website defaults.

Use `["label"].to_list()` to read long labels in full, and pass the Russian field names shown on the site (such as `Год` for year).

A few rules when editing filters:
- Include every filter with multiple choices; single-value filters are selected automatically.
- Multiple values accept a `list` or `tuple`; `"Год"` also accepts integers (`2024`, `[2023, 2024]`). Case and extra spaces are ignored, and `"*"` selects every value currently listed on the page.
- Repeated labels: on `58701`, «ОБРАЗОВАНИЕ» appears twice with different website IDs. Keep the `{value_id: label}` mapping from `ind.defaults` or pick the pair from `ind.values(...)` / `ind.filters` (for example `{"1692330": "ОБРАЗОВАНИЕ"}`). Bare ambiguous labels are rejected before any preview or export request (and offline in `ind.select()`).

## Choosing `fetch()` vs `download()`

| | `fedstatru.fetch()` | `fedstatru.download(..., directory=...)` |
| --- | --- | --- |
| Best for | Small, fresh tables in memory | Large, slow, or scheduled jobs |
| Progress on stderr | Off by default (`progress=True` to enable) | On by default (`progress=False` to silence) |
| Interruptions | Starts over | Verifies saved parts and resumes |
| Part limit | 20 total parts (including splits) | `max_parts=200` by default (including splits) |
| Completed folder | Temporary files deleted on success | Reopens offline (`job.reused=True`) |

```python
import fedstatru

job = fedstatru.download(31074, filters, directory="data/cpi-study")
print(job)
```

```text
==> Indicator 31074 · 1 part planned
==> [1/1] Requesting 2 combinations
    Saved 2 rows · 100% covered
==> Checking metadata for changes
==> Validating saved parts
==> Complete · 2 rows
Fedstat 31074: complete · 1 part · 2 rows · data/cpi-study
```

### Reading and saving a completed download

```python
import fedstatru

job = fedstatru.Download.open("data/cpi-study")
print(job.parts, job.rows, job.updated, job.update_date_changed)

if job.rows and job.update_date_changed is False:
    job.write_parquet("cpi-study.parquet")
table = job.collect()
if job.rows:
    subset = job.scan().select("Time", "PERIOD", "s_OKATO_code", "ObsValue").collect()
```

This snippet writes Parquet only when the result is nonempty and the page update date stayed known and unchanged; see [Update dates and fresh data](#update-dates-and-fresh-data) below to decide what fits your task.

## Resuming, smaller parts, and pinning selections

Repeat the same `download()` call with the same directory to verify saved parts and resume. Completed jobs reopen offline. If `job.write_parquet()` fails, reopen the folder and write again; the destination is replaced only after the new file finishes writing.

A saved `Selection` and a filter dictionary identify different jobs, so choose a new directory when switching between them.

- **Repeated export failures:** rerun in the same folder with a smaller `part_size` (for example `part_size=20_000`, or the size printed in the progress tip). Only remaining work is split, which can raise the total part count. If even small parts fail, try `preview_first=True` (adds one paced `POST` per attempt). On access refusals, stop and wait out the reported cooldown.
- **Large reviewed plans:** requests are paced **2–5 s** for metadata `GET`s and **30–60 s** between export/preview `POST`s (run one process at a time). Default `part_size` is **50,000 combinations** (max `100,000`). If `ind.plan()` shows more than 200 parts and the wait looks right — say 230 initial parts — keep the whole job in one folder and raise `max_parts` with headroom for splits (for example `max_parts=250`). See [long-running downloads](docs/reliability.md#long-running-downloads) for pacing tables and an outage-tolerant recipe.
- **Pin exact website IDs:** because `"*"` expands freshly on each new job, freeze a selection to JSON with `ind.select(filters).save("fixed-cpi.json")`, then pass `fedstatru.Selection.load("fixed-cpi.json")` in place of the indicator ID and `filters`.

## Update dates and fresh data

Use a new directory or call `fetch()` again when you want fresh data; completed folders never check Fedstat for updates.

- `job.updated` stores the date shown on the indicator page when the job began (`None` if unavailable).
- `job.update_date_changed` is `False` if that date stayed the same on later checks, `True` if it changed or disappeared, and `None` when the initial date was unknown.
- If a known date changes or disappears after the first successful part, `fetch()` raises `MetadataChanged` (a single successful export has no final check). `download()` warns and continues instead, so long jobs keep their progress.
- A date change can reflect another period, and a stable date cannot guarantee every part came from one server snapshot. Check `job.rows` and `job.update_date_changed` before publishing (including after a restart); [examples/scheduled_cpi.py](examples/scheduled_cpi.py) skips publishing empty results and changed or unknown dates.

## Columns and codes

Tables keep Fedstat's original SDMX column names: classification labels first, matching `_code` columns as strings (leading zeros preserved, e.g. `"05000000000"`), then `Time`, `PERIOD`, `EI` when present, remaining attributes alphabetically, and `ObsValue` last.

An empty response can omit classifications, and an entirely empty result has only `Time` and `ObsValue`. If any part contains rows, its full schema is retained.

For indicator **31074**:

| Column | Code column | Fedstat classification |
| --- | --- | --- |
| `s_POK` | `s_POK_code` | Виды показателя |
| `s_grtov` | `s_grtov_code` | Виды товаров и услуг |
| `s_OKATO` | `s_OKATO_code` | Классификатор объектов административно-территориального деления (ОКАТО) |

SDMX classification `code`s differ from website filter `value_id`s in `ind.filters`. To fetch an indicator's code list (one small sample request, up to 5,000 combinations), call `fedstatru.codes(31074).select("column", "title").unique(maintain_order=True)`.

## Progress, logging, and scheduled runs

`download()` shows progress on stderr by default; pass `progress=False` for quiet scripts, or `progress=True` on `fetch()`. Python logging (`fedstatru` logger) works independently of stderr progress.

For scheduled runs, give each logical run one path-safe `run_key` directory, reuse it across retries (including failed writes), and pass `recovery_pauses=()`. Retry `FedstatError` only when `exc.retryable` is `True`, carry `exc.retry_after` across restarts, and stop automatic retries on `exc.reason == "access_refused"`.

See [examples/scheduled_cpi.py](examples/scheduled_cpi.py) (with [examples/cpi.json](examples/cpi.json)) for a runnable script, and [docs/reliability.md](docs/reliability.md) for the retry matrix, memory notes, and how to find a failed download's log.

## Cleanup and other formats

- **Cleanup:** after verifying your output and finishing all lazy `scan()` queries and retries, run `fedstatru.cleanup("data/cpi-study")` to permanently delete saved part files (keeping the folder, manifest, `events.jsonl`, and unrelated files). A cleaned download cannot resume.
- **Excel (`.xls`):** `fedstatru.export_excel(31074, filters, path="cpi.xls")` saves one unsplit export (up to 100,000 combinations, or 250,000 with `allow_large_requests=True`).
- **Offline SDMX XML:** `fedstatru.read_sdmx("export.xml")` parses a saved XML file offline.
- **HTTP settings:** pass `http=fedstatru.HttpOptions(timeout=90, proxy="...")` to any network function; proxy URLs and headers are redacted in `repr()` and errors.

---

[Reliability, limits and diagnostics](docs/reliability.md) ·
[Coming from fedstatAPIr](docs/from-fedstatAPIr.md) ·
[Contributing](CONTRIBUTING.md) ·
[Support development](https://pay.cloudtips.ru/p/db468def) ·
[MIT](LICENSE)
