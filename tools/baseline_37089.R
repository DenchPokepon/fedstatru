# Manual, unsplit baseline from fedstatAPIr 2.1.0 tools/live.R.
stopifnot(Sys.getenv("FEDSTAT_LIVE") == "1")
library(fedstatAPIr)
stopifnot(packageVersion("fedstatAPIr") == "2.1.0")
out <- ".tmp/37089"
dir.create(out, showWarnings = FALSE, recursive = TRUE)
stopifnot(!file.exists(file.path(out, "baseline.xml")))
config <- httr::config(connecttimeout = 20, low_speed_limit = 1, low_speed_time = 60)
cat("GET indicator 37089\n")
ids <- fedstat_get_data_ids("37089", config, timeout_seconds = 90, retry_max_times = 1)
filters <- lapply(split(ids, ids$filter_field_title), function(x) x$filter_value_title[1L])
year <- unique(ids$filter_field_title[ids$filter_field_id == "3"])
primorye <- ids[ids$filter_value_title == "Приморский край", ]
stopifnot(length(year) == 1L, nrow(primorye) == 1L)
filters[[year]] <- c("2010", "2011")
filters[[primorye$filter_field_title]] <- primorye$filter_value_title
filters[[unique(ids$filter_field_title[ids$filter_field_id == "0"])]] <- NULL
selected <- withCallingHandlers(fedstat_data_ids_filter(ids, filters),
    warning = function(w) stop("Selection warning. No export sent."))
stopifnot(prod(as.numeric(table(selected$filter_field_id))) == 2L,
          setequal(selected$filter_value_title[selected$filter_field_id == "3"], filters[[year]]),
          !is.null(attr(selected, "fedstat_session")$token))
jsonlite::write_json(filters, file.path(out, "filters.json"), auto_unbox = TRUE)
cat("Two combinations. Waiting 30 seconds.\n")
Sys.sleep(30)
cat("POST SDMX export\n")
bytes <- fedstat_post_data_ids_filtered(selected, config, timeout_seconds = 90, retry_max_times = 1)
raw <- fedstat_parse_sdmx_to_table(bytes, try_to_parse_ObsValue = FALSE)
numeric_data <- fedstat_parse_sdmx_to_table(bytes)
stopifnot(nrow(raw) == 2L, setequal(raw$Time, filters[[year]]),
          all(raw$s_OKATO_code == "05000000000"))
writeBin(bytes, file.path(out, "baseline.xml"))
jsonlite::write_json(raw, file.path(out, "raw.json"), dataframe = "columns")
jsonlite::write_json(numeric_data, file.path(out, "numeric.json"), dataframe = "columns", digits = NA)
cat("Saved R baseline:", nrow(raw), "rows,", length(bytes), "bytes\n")
