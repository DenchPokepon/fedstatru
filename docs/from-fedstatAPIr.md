# Coming from fedstatAPIr (R → Python)

[English guide](../README.md) · [Руководство на русском](../README.ru.md) · [Reliability](reliability.md)

`fedstatru` is an unofficial Python sibling of Denis Krylov's [fedstatAPIr](https://github.com/DenchPokepon/fedstatAPIr) (2.1.0). Both clients preserve Fedstat's Russian filter labels, original SDMX column names, request pacing, and resumable partitioned downloads, while adapting the interface to Python and Polars.

## Function mapping

| `fedstatAPIr` 2.1.0 (R) | `fedstatru` (Python) | Notes |
| --- | --- | --- |
| `fedstat_indicator_info()` / `fedstat_indicators_names_database` | `fedstatru.catalog()` | Bundled offline snapshot (2026-12-18); hides placeholder rows by default. Supports `catalog("query")` and `refresh=True`. |
| `fedstat_get_data_ids("31074")` | `fedstatru.indicator(31074)` | Returns an `Indicator` with `.title`, `.updated`, `.filters`, `.defaults`, `.values()`, `.select()`, and `.plan()`. |
| `fedstat_data_ids_filter(ids, filters)` | `ind.select(filters)` | Freezes website IDs offline into a `Selection` you can save/load as JSON. |
| *(no standalone exported function)* | `ind.plan(filters)` / `sel.plan()` | Shows combinations, initial parts, minimum and typical pacing, and `fetch()`/`download()` cap verdicts. |
| `fedstat_data_load_with_filters(...)` | `fedstatru.fetch(31074, filters)` | Quiet, in-memory Polars `DataFrame`; up to 20 parts including splits; checks typical pacing against `time_limit`. |
| `fedstat_download(...)` | `fedstatru.download(31074, filters, directory=...)` | Explicit required `directory=`; progress on stderr by default; resumes and reopens offline. |
| `fedstat_collect(job)` | `job.collect()` / `job.scan()` / `job.write_parquet(path)` | Also reopen any finished folder offline with `fedstatru.Download.open(directory)`. |
| `fedstat_cleanup(job)` | `fedstatru.cleanup(job)` | Accepts a `Download` handle or folder path; permanently deletes part files. |
| `fedstat_dictionary("31074")` | `fedstatru.codes(31074)` | Returns `column`, `title`, `code`, `label` (all strings). |
| `fedstat_post_data_ids_filtered(..., data_format="excel")` + `writeBin()` | `fedstatru.export_excel(..., path="...")` | Unsplit native `.xls`; up to 100k combinations (`250k` with `allow_large_requests=True`). |
| `fedstat_parse_sdmx_to_table(...)` | `fedstatru.read_sdmx(source)` | Reads XML bytes or file path offline. |

## Deliberate differences

1. **Polars tables instead of R data frames.** Classification `_code` columns stay strings (preserving leading zeros). Call `.to_pandas()` if you need pandas (requires `pandas` and `pyarrow`).
2. **Metadata column names.**
   - Website filters (`ind.filters`): `field_id`, `field`, `value_id`, `label`, `default` (omits the internal indicator row `"0"` and Struts layout slot).
   - SDMX code dictionary (`codes()`): `column`, `title`, `code`, `label`, separating website `value_id` from SDMX `code`.
   - Data tables keep the original SDMX column names (`s_POK`, `s_grtov`, `s_OKATO`, `*_code`, `Time`, `PERIOD`, `EI`, `ObsValue`) in fixed column order: labels, matching `_code` columns, `Time`, `PERIOD`, `EI`, remaining attributes alphabetically, `ObsValue` last.
3. **Explicit directories, no auto-discovery.** `download()` always requires `directory=`. Completed folders reopen offline; fresh data always uses a new folder.
4. **Numeric `ObsValue` parsing.** Both clients error on failed numeric conversions (such as `"..."`) instead of silently turning them into `NA`/`null`; pass `values="raw"` in Python (or `try_to_parse_ObsValue = FALSE` in R) to keep the original text. Python is additionally stricter on some other numeric representations, including infinities (`Inf`, `-Inf`) and `NaN`.
5. **Typed `HttpOptions` and automatic token handling.** Pass `http=fedstatru.HttpOptions(timeout=90, proxy="...")` instead of curl/httr config objects. CSRF tokens are managed automatically and switch to per-part refresh if Fedstat rejects a reused token.
6. **Structured exceptions for schedulers.** Every `FedstatError` carries `retryable` and `retry_after`; `ServiceError` and `CheckpointError` add `reason` (and `http_status` on `ServiceError`).
7. **Built-in atomic Parquet streaming.** `job.write_parquet(path)` verifies and streams parts under lock into a sibling staging file before atomically replacing `path`, while refusing to overwrite checkpoint-owned files.
8. **Metadata changes.** Frozen IDs and labels must stay compatible. A mismatch marks a persistent job stale. For a change or loss of the known update date alone, `download()` warns and records `job.update_date_changed=True`. After a successful part, `fetch()` stops if it detects such a change. A single successful export has no final date check.
9. **Part caps.** `fetch()` caps total parts at **20** and `download()` defaults to **`max_parts=200`** (both include empty parts and adaptive splits); `fedstatAPIr` has no equivalent caps. Raise `max_parts` after reviewing `ind.plan()`.
10. **Splits are never rejoined.** Once a checkpoint records a split, raising `part_size` on resume does not merge those child parts back together.
11. **Process-wide pacing.** Request pacing (`2–5 s` for `GET`, `30–60 s` between heavy `POST`s, and refusal cooldowns) is shared across the whole Python process rather than per call. Separate processes do not share this gate, so run one worker at a time.
