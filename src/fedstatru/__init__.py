"""Download Russian official statistics from Fedstat (ЕМИСС) into Polars tables.

Quick workflow:
- ``fedstatru.catalog("потребительских цен")`` searches the bundled indicator list offline.
- ``ind = fedstatru.indicator(31074)`` loads an indicator's filters once (offline after).
- ``ind.plan(filters)`` estimates combinations, parts and pacing waits offline.
- ``fedstatru.fetch(31074, filters)`` returns a fresh in-memory Polars DataFrame (up to 20 parts).
- ``fedstatru.download(31074, filters, directory="data/cpi")`` saves verified parts with resume.
- ``job.write_parquet("cpi.parquet")`` publishes an atomic Parquet file without full collection.
- ``fedstatru.cleanup(job)`` permanently removes saved part files once outputs are verified.
"""

from importlib.metadata import version as _version

from ._catalog import catalog
from ._http import HttpOptions
from ._partition import Plan
from ._single import codes, export_excel
from .errors import (
    CheckpointError,
    FedstatError,
    InvalidSelection,
    MetadataChanged,
    MetadataError,
    ServiceError,
    TimeLimitExceeded,
)
from .fetch import Download, cleanup, download, fetch
from .indicator import Indicator, indicator
from .sdmx import SDMXError, TruncatedExport, read_sdmx
from .selection import Selection

__version__ = _version("fedstatru")

__all__ = [
    "CheckpointError",
    "Download",
    "FedstatError",
    "HttpOptions",
    "Indicator",
    "InvalidSelection",
    "MetadataChanged",
    "MetadataError",
    "Plan",
    "SDMXError",
    "Selection",
    "ServiceError",
    "TimeLimitExceeded",
    "TruncatedExport",
    "__version__",
    "catalog",
    "cleanup",
    "codes",
    "download",
    "export_excel",
    "fetch",
    "indicator",
    "read_sdmx",
]
