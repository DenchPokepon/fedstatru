# Reliability, limits and diagnostics

[English guide](../README.md) · [Надёжность и диагностика](reliability.ru.md)

## 1. Settings, limits and pacing

| Setting | Default | When to change and cost |
| --- | --- | --- |
| `part_size` | `50_000` combinations | Lower to `20_000` or `10_000` if exports repeatedly fail or time out. Maximum `100_000` (warns above `50_000`). Lowering on resume subdivides only pending work and can increase total parts. |
| `fetch()` cap | `20` parts (fixed) | Includes adaptive splits and empty parts. Use `download()` for larger jobs. |
| `max_parts` (`download`) | `200` parts | Counts saved + pending parts, empty parts, and adaptive splits. Review `ind.plan(filters)` first; if the scope is justified, raise `max_parts` with headroom for splits (e.g. `max_parts=250` for a 230-part plan) in one folder. |
| `time_limit` | `3_600` s (1 h) | Per-call wall budget covering pacing, retries, recovery waits, and metadata checks. Once the final required HTTP response arrives, local validation finishes. |
| `max_attempts` | `2` (`5` for `codes`) | Short retry attempts per operation with jittered backoff (`1–2 s` doubling). |
| `recovery_pauses` | `(60, 120, 240)` s (`download` only) | Extra pauses after short retries exhaust; resets on any successful export. Values must be finite, nondecreasing, and `>= 60 s`. Pass `()` to let an external scheduler own outage waits. |
| `preview_first` | `False` | Reproduces Fedstat's **Apply** step before each export. May help stubborn indicators, but adds one paced heavy POST per attempt (~double pacing time). |
| `values` | `"numeric"` | Converts `ObsValue` to `Float64` (blanks -> `null`, notes raise `SDMXError`). Use `"raw"` to keep exact strings, decimal commas, and note markers. |
| `progress` | `False` (`fetch`), `True` (`download`) | Controls direct stderr progress independently of Python logging and `events.jsonl`. Set `False` when your logging handler already prints to console or in automated runs. |
| `http` | `None` | Pass `fedstatru.HttpOptions(timeout=..., proxy=..., headers=..., user_agent=..., verify=..., cert=..., trust_env=...)`. Credentials and headers are redacted in `repr()` and errors. |
| `allow_large_requests` | `False` (`export_excel` only) | Raises the single unsplit Excel export limit from `100_000` to `250_000` combinations. |

### Process-wide pacing and expected waits

A single synchronous gate spaces all requests inside a Python process: **2–5 s** (midpoint 3.5 s) for light `GET` requests, and **30–60 s** (midpoint 45 s) between heavy `POST` requests (previews and exports). Separate Python processes do **not** share pacing — run one worker at a time.

| Selection | Previews | Minimum pacing | Typical pacing (before responses & retries) |
| --- | --- | --- | --- |
| 1 part (`fetch`) | No | 2 s | ~4 s |
| 17 parts | No | 484 s (8 min 4 s) | 727 s (12 min 7 s) |
| 17 parts | Yes | 994 s (16 min 34 s) | 1,492 s (24 min 52 s) |
| 200 parts | No | 5,974 s (1 h 39 min 34 s) | 8,962 s (2 h 29 min 22 s) |
| 230 parts | No | 6,874 s (1 h 54 min 34 s) | 10,312 s (2 h 51 min 52 s) |

Before its first POST, a multipart `fetch()` checks that typical pacing fits the remaining `time_limit` and refuses with nonretryable `InvalidSelection` if not. Single-part `fetch()` and `download()` skip this pre-check.

`indicator()` normally makes one GET. It can retry a temporary failure once within a six-minute budget. Access refusals and invalid metadata stop discovery.

Generic HTML from Apply or export triggers a page refresh and a retry of the same part if attempts remain. The client verifies the frozen IDs and labels before sending it again. After this repair, another generic HTML response or a `302` with a nonempty preview can justify a smaller SDMX part. A redirect counts as empty only when the preview explicitly confirms zero observations. Access checks, refusals, rate limits, failed metadata reads and explicit token errors alone never justify subdivision.

Unexpected EOF in SDMX is a temporary transfer failure. The client retries the same part by default. Repeated cutoffs inside the dataset can trigger subdivision, as can repeated export errors (`500`, `502`, `503`), timeouts and interrupted transfers. An incomplete header alone cannot trigger a split. Invalid complete XML remains an error.

After six export failures or ambiguous responses without a successful export, the client stops splitting on that evidence. HTTP `413` and an explicit `Truncated=true` bypass this counter and can trigger an immediate split. The total part limits still apply. After two adaptive splits in one call, progress and `INFO` suggest a smaller `part_size` once.

With the default retry settings, a token rejection followed by a single `503` is insufficient evidence to split the part. If you choose `max_attempts=1`, one temporary export failure can trigger a split once recovery waits are exhausted.

Tokens are normally reused. Explicit rejection of a reused token switches the client to renewing the token before each remaining export in that invocation.

### Long-running downloads

Start with the defaults and one worker. If large exports keep timing out, try 20,000 or 10,000 combinations per part. Smaller parts can be easier for Fedstat to serve, but require more requests. Recalculate the plan. For example, after saving a selection with `ind.select(filters).save("history.json")`, inspect it offline.

```python
import fedstatru

selection = fedstatru.Selection.load("history.json")
print(selection.plan(part_size=20_000, preview_first=False))
```

Review the duration and part count before starting. The example cap of 500 is appropriate only if you accept that much work and have room for adaptive splits. Never raise the cap automatically.

```python
job = fedstatru.download(
    selection,
    directory="data/history",
    part_size=20_000,
    max_parts=500,
    preview_first=False,
    time_limit=24 * 3600,
    max_attempts=2,
    recovery_pauses=(60, 120, 240, 600, 900, 1800, 3600),
)
```

- The 24-hour budget covers one invocation, including requests, pacing and recovery. After a disconnect or timeout, repeat the call with the same selection and directory. Lowering `part_size` on resume affects only pending work. A fresh plan cannot predict previously saved splits.
- These pauses total 7,320 seconds (2 hours 2 minutes) per uninterrupted failure sequence, subject to the budget. A successful export resets the schedule. Prefer longer pauses to rapid retries. Two attempts per operation do not cap HTTP calls at two. One attempt can include a page refresh, Apply and export.
- Try `preview_first=True` only if small exports still fail. Plan again with that setting because Apply adds a paced POST per attempt. Stop on access refusals and respect the full cooldown across restarts.
- If an external scheduler handles outage waits, use `recovery_pauses=()`. The [CPI example](../examples/scheduled_cpi.py) reuses a run key after a failed write. It blocks publication for empty results and changed or unknown dates. Review the run before choosing a new key. A new key requests fresh data but cannot supply a missing website date.

## 2. Job identity, replay and freshness

A dictionary and a pinned Selection identify different jobs even if they resolve to the same IDs today. Use the original request to resume. Use a new directory when switching forms. For a fresh pinned selection the client can reject excessive size before the first GET. Labels and wildcards in a dictionary require discovery.

**Dates in fetch().** A single successful export needs no final page read. If a later metadata check detects a changed or missing date after the first successful part (even an empty one), `fetch()` raises `MetadataChanged`. Failed attempts do not anchor the comparison. The baseline is the date at the first success, provided the initial and baseline dates were both available. Otherwise there is no date assurance. No workflow guarantees a snapshot.


- **Directory identity:** `download()` uses the caller's `directory` as job identity under a single-writer OS lock (`.fedstat.lock`). Linked parent directories are allowed; the job folder itself must be a real directory.
- **Manifest v1:** Stores the request, frozen website IDs and labels, Fedstat update date when shown, split tree, part filenames, row counts, and SHA-256 checksums. All part and manifest writes use temporary files and atomic replacement (with bounded retries on Windows). Only committed leaves count as saved.
- **Offline reopen:** A matching completed folder reopens offline via `download(31074, filters, directory=...)` (`job.reused=True`) or without re-passing filters via `Download.open(directory)`. Both preserve data files, `manifest.json`, and `events.jsonl`, while still opening `.fedstat.lock` for write/lock access (creating it if missing). Existing compatible v1 folders reopen the same way.
- **Equivalence on resume:** Requests are compared after normalizing case, spaces, HTML entities, integer years, and value sets. Lists and tuples are treated equivalently. Explicit `{id: label}` pairs stay paired; saved `Selection` objects compare website IDs. Wildcards stay frozen to the IDs resolved when the job started.
- **Metadata and revisions.** Incomplete downloads check metadata on resume, token renewal and completion. Missing selected IDs or changed labels mark the folder `stale` and require a new directory. When only the initial page date changes or disappears, the download continues. Parts may come from different revisions. The package issues a `UserWarning` and records the change at `INFO` and as `update_date_changed` in `events.jsonl`. Progress output does not repeat the warning. The manifest keeps the initial `job.updated` date, which may be missing and cannot reveal same-day changes. The first observed change sets `job.update_date_changed` to `True` in the manifest even if the date later reverts. A known, unchanged date gives `False`. An unavailable initial date or a legacy checkpoint without tracking gives `None`. Check the flag before publication. A change may affect a different period, and a stable date cannot guarantee a snapshot.

## 3. Results, validation, memory and file lifetime

- **Column order:** Classification labels in the first nonempty export's label order, paired `_code` columns in matching order (strings, leading zeros preserved), then `Time`, `PERIOD`, `EI` when present, remaining attributes sorted alphabetically, and `ObsValue` last. Empty jobs have columns `["Time", "ObsValue"]`. Existing Parquet parts are projected into this order on read.
- **Schema checks.** Nonempty parts must have the same column names and types in any order. A mismatch raises a nonretryable error you can catch as `fedstatru.SDMXError`. The client stops before saving that part, marks the folder stale and preserves earlier parts for inspection. Report the indicator ID with a reviewed diagnostic log or narrow the selection to one export if practical. Repeating the same request in a fresh folder can fail again.
- **Integrity verification:** Completion, reopening, `collect()`, `scan()`, `write_parquet()`, and `cleanup()` verify file checksums, row counts, schemas, requested years, code-to-label consistency, and exact observation keys (all classification codes + `Time` + attributes, excluding labels and `ObsValue`). Matching 64-bit fingerprints are re-checked on exact tuples so hash collisions never drop or falsely reject rows.
- **Numeric scans:** `scan(values="numeric")` and `write_parquet(values="numeric")` validate every nonblank `ObsValue` before returning, even if a later filter would hide invalid rows.
- **Memory:** Validation retains row fingerprints, a sorted copy for duplicate detection, and distinct code-to-label mappings. Peak memory scales with total row count, largest part size, distinct codes, and candidate duplicates. `collect()` additionally holds the full table in memory; `scan()` and `write_parquet()` stream parts without assembling the full DataFrame.
- **File lifetime & cleanup:** `write_parquet()` holds the directory lock across verification and streaming to a temporary file next to the destination, then replaces the target atomically. It protects the manifest, log, lock and saved parts against overwrites. `scan()` releases the lock before you execute the returned `LazyFrame`, so keep all part files unchanged until every lazy query finishes. `cleanup()` verifies the job, then permanently deletes listed part files while preserving the manifest, `events.jsonl`, and unrelated files. Repeat `cleanup()` if it was interrupted.

## 4. Errors and retry policy

| Exception | `retryable` | `retry_after` | What to do |
| --- | --- | --- | --- |
| `ServiceError` (`temporary`, `rate_limited`) | `True` | Seconds or `None` | Safe for bounded automatic retry. Honor `retry_after` across process restarts. |
| `ServiceError` (`access_refused`) | `False` | `>= 300` s | **Stop automatic retries.** Check Fedstat access and wait at least `retry_after` before any manual retry. |
| `ServiceError` (`unexpected_response`) | `False` | Seconds or `None` | Inspect `events.jsonl`; Fedstat returned unexpected content or an unconfirmed empty result. |
| `TimeLimitExceeded` | `True` | Pending wait or `None` | Retry in the same directory (resumes saved parts) or increase `time_limit`. |
| `CheckpointError` (`busy`) | `True` | `None` | Another process holds the folder lock; retry later. |
| `CheckpointError` (`mismatch`, `damaged`, `cleaned`, `io`) | `False` | `None` | Check directory path, disk space, or start in a new directory. |
| `InvalidSelection` | `False` | Seconds or `None` | Fix filter labels, disambiguate repeated labels, narrow scope, or raise `max_parts` after reviewing `plan()`. |
| `MetadataChanged` | `False` | `None` | Review the changed definitions or conflicting data and start in a new directory. For a date change alone, retry `fetch()` from scratch after review. A persistent download warns and records the change. |
| `MetadataError` | `False` | `None` | Indicator page could not be parsed; check availability or report the indicator ID. |
| `SDMXError` / `TruncatedExport` | `False` | `None` | Check `values="raw"` for note markers, lower `part_size`, or inspect log for schema/duplicate errors. |

## 5. Logging and diagnostic fields

`indicator()`, `codes()`, `export_excel()` and `catalog(refresh=True)` also use the same logger. Their records include `api` and a per-call `run_id`. INFO identifies the operation and outcome. DEBUG includes requests and transfers. These calls create no log file. Offline catalog searches are silent.


Both `fetch()` and `download()` log to Python's `fedstatru` logger. `INFO` records concise `==>` progress lines without ANSI escape codes (splits, retries, tips, completion, failure); `DEBUG` logs all remaining events as JSON. Every `LogRecord` attaches the sanitized event dictionary at `record.fedstatru`. Setting both logger and handler to `DEBUG` emits every event once in the exact order written to `events.jsonl`.

Direct stderr progress (`progress=True`) adds subtle ANSI styling only when stderr is a color-capable TTY (`NO_COLOR` and `TERM=dumb` disable it).

| Fields | Meaning |
| --- | --- |
| `time`, `run_id`, `job_id`, `indicator_id` | UTC ISO timestamp, unique invocation ID, job ID once known, numeric indicator ID |
| `event`, `stage`, `elapsed_seconds`, `phase_seconds` | Event name, stage (`setup`, `resume`, `metadata`, `selection`, `export`, `final metadata`, `collection`), total and stage elapsed seconds |
| `part`, `number`, `total_parts`, `covered`, `combinations`, `saved_rows` | Split path (e.g. `1.2`), position, projected parts, covered combinations, saved row count |
| `operation`, `attempt`, `request_id`, `http_status` | Request context (`request_pending` precedes pacing; `request` marks dispatch) |
| `duration_seconds`, `bytes_read`, `finished` | Transfer duration, decoded bytes read, whether response body completed |
| `transport`, `transport_operation`, `transport_attempt` | Most recent transport error (may precede a different terminal failure) |
| `seconds`, `wait_seconds`, `blocked` | Planned/measured wait, required wait, whether wait exceeded budget |
| `minimum_wait_seconds`, `typical_wait_seconds`, `pacing` | Planned lower-bound and midpoint pacing on `plan` events |
| `error`, `reason`, `retryable`, `retry_after`, `parser` | Terminal failure class, structured reason, retry guidance, parser stage |

**Redaction and sharing:** `events.jsonl` and `record.fedstatru` never include cookies, download tokens, proxy URLs, custom headers, filter text, or raw HTTP bodies. Rejected folders leave their original logs untouched. Failed or interrupted `fetch()` calls retain only a temporary `fedstat-log-…/events.jsonl` (path noted on the exception). Always inspect logs before sharing, and avoid posting manifests, raw HTTP traces, or credentials.

## 6. Troubleshooting

- **Exports keep failing or timing out:** Rerun `download()` in the same directory with a smaller `part_size` (e.g. `20_000` or the value suggested in the progress tip). If even small parts fail, try `preview_first=True`.
- **Empty dataset (`job.rows == 0`):** Sparse slices on Fedstat can legitimately have zero observations. Confirm your filters on the website, and check `job.rows == 0` in pipelines before overwriting a populated output file.
- **`ObsValue` fails numeric parsing:** Rerun `collect(values="raw")`, `scan(values="raw")`, `write_parquet(..., values="raw")`, or `fetch(..., values="raw")` to inspect text markers such as `"..."`.
- **Windows encoding errors with redirected output:** If printing Russian text fails when stdout is redirected or run in Git Bash, enable UTF-8 before starting Python (`$env:PYTHONUTF8 = '1'` in PowerShell, or `export PYTHONUTF8=1` in Git Bash).
- **Need help or found a bug?** Check `events.jsonl`, redact any local paths you prefer not to share, and open an [issue](https://github.com/DenchPokepon/fedstatru/issues) with the indicator ID, Python/Polars/fedstatru versions, and sanitized log.
