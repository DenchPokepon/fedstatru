# fedstatru

Unofficial Python client for [Fedstat / ЕМИСС](https://www.fedstat.ru) returning [Polars](https://pola.rs) tables. It is a Python sibling of Denis Krylov's [fedstatAPIr](https://github.com/DenchPokepon/fedstatAPIr).

Access to Fedstat may be restricted outside Russia and some CIS countries. Requires Python 3.11 or newer (Python 3.15 requires Polars 2.0 or newer).

```sh
python -m pip install fedstatru
```

## Quick example

Search the bundled catalog offline and fetch the [consumer price index (31074)](https://www.fedstat.ru/indicator/31074) for Primorsky Krai in January and February 2024:

```python
import fedstatru

print(
    fedstatru.catalog("потребительских цен")
    .select("id", "title")
    .unique(maintain_order=True)
)

filters = {
    "Год": 2024,
    "Период": ["январь", "февраль"],
    "Классификатор объектов административно-территориального деления (ОКАТО)": "Приморский край",
    "Виды показателя": "К предыдущему месяцу",
    "Виды товаров и услуг": "Все товары и услуги",
}

data = fedstatru.fetch(31074, filters)
if not data.is_empty():
    print(data.select("Time", "PERIOD", "s_OKATO", "ObsValue"))
```

Inspect filter choices (print `ind` for an editable `filters` dictionary) and estimate pacing waits offline before broadening a query:

```python
import fedstatru

ind = fedstatru.indicator(31074)
print(ind)
print(ind.values("Период"))
print(ind.plan(ind.defaults))
```

## Resumable downloads and Parquet output

For larger or scheduled jobs, use `download()` with a folder path. It prints progress to stderr by default (pass `progress=False` for quiet runs), resumes after interruptions, and reopens completed folders offline:

```python
import fedstatru

filters = {
    "Год": 2024,
    "Период": ["январь", "февраль"],
    "Классификатор объектов административно-территориального деления (ОКАТО)": "Приморский край",
    "Виды показателя": "К предыдущему месяцу",
    "Виды товаров и услуг": "Все товары и услуги",
}

job = fedstatru.download(31074, filters, directory="data/cpi-study")
print(job)
# Fedstat 31074: complete · 1 part · 2 rows · data/cpi-study

if job.rows and job.update_date_changed is False:
    job.write_parquet("cpi-study.parquet")
```

The example publishes only nonempty results with a known, unchanged update date. In `download()`, a changed date warns and continues; in `fetch()`, a date change detected after the first successful part raises `MetadataChanged` (a single export has no final check). Use a new folder for fresh data, and finish all lazy `scan()` queries and retries before calling `fedstatru.cleanup(job)`.

## Scheduled pipelines

Assign one path-safe `run_key` directory per logical run, reuse it across retries (including failed writes), and pass `recovery_pauses=()` so your scheduler handles longer waits. Retry a `fedstatru.FedstatError` only when `exc.retryable` is `True`, carry `exc.retry_after` across restarts, and stop automatic retries on access refusals. Run one worker process at a time.

Configure Python's `fedstatru` logger at `INFO` for progress lines or `DEBUG` for JSON events (event dicts are attached at `record.fedstatru`).

[English guide](https://github.com/DenchPokepon/fedstatru#readme) ·
[Руководство на русском](https://github.com/DenchPokepon/fedstatru/blob/main/README.ru.md) ·
[Reliability reference](https://github.com/DenchPokepon/fedstatru/blob/main/docs/reliability.md) ·
[Coming from fedstatAPIr](https://github.com/DenchPokepon/fedstatru/blob/main/docs/from-fedstatAPIr.md) ·
[Scheduled CPI example](https://github.com/DenchPokepon/fedstatru/blob/main/examples/scheduled_cpi.py) ·
[Issues](https://github.com/DenchPokepon/fedstatru/issues) · MIT
