# 01_prepare_data.R -- data preparation and historical features
#
# Step 1 of 3. Reads data/players.csv (Kaggle "CS:GO Professional Matches"),
# builds the player-map data set and all historical predictors, runs the
# leakage checks, and saves everything the report needs to results/prep.rds.
#   Rscript 01_prepare_data.R      (about 10 minutes)
# Skipped if results/prep.rds already exists (delete it to force a re-run).

suppressPackageStartupMessages(library(tidyverse))
set.seed(131)
dir.create("results", showWarnings = FALSE)
if (file.exists("results/prep.rds")) {
  message("results/prep.rds already exists; skipping data preparation.")
  quit(save = "no")
}

# ---- load-data ---------------------------------------------------
player_path <- file.path("data", "players.csv")
if (!file.exists(player_path)) {
  stop("File not found: data/players.csv. Run this script from the project folder that contains data/.")
}
players <- readr::read_csv(player_path, show_col_types = FALSE,
                          guess_max = 100000)
required <- c("date", "player_id", "match_id", "team", "opponent",
              "best_of", paste0("map_", 1:3),
              unlist(lapply(1:3, function(i)
                paste0("m", i, "_", c("adr", "kills", "deaths", "rating", "kast")))))
stopifnot(all(required %in% names(players)))
players <- players |> mutate(date = as.Date(date))
if (anyNA(players$date)) stop("Missing or invalid dates: inspect before continuing.")

# ---- reshape-maps ------------------------------------------------
map_data <- purrr::map_dfr(1:3, function(i) {
  players |>
    transmute(date, player_id, match_id, team, opponent, best_of,
              map_slot = i,
              map = .data[[paste0("map_", i)]],
              adr = .data[[paste0("m", i, "_adr")]],
              kills = .data[[paste0("m", i, "_kills")]],
              deaths = .data[[paste0("m", i, "_deaths")]],
              rating = .data[[paste0("m", i, "_rating")]],
              kast = .data[[paste0("m", i, "_kast")]])
}) |>
  filter(date >= as.Date("2019-01-01"), date < as.Date("2020-01-01")) |>
  mutate(map = stringr::str_trim(map)) |>
  filter(!is.na(map), !map %in% c("", "Default", "TBA", "-"))

# Empty map slots are removed; they do not automatically represent missing played maps.
# These are initial records, not the final modeling sample.

# ---- missingness -------------------------------------------------
missing_table <- map_data |>
  summarise(across(everything(), ~sum(is.na(.x)))) |>
  pivot_longer(everything(), names_to = "variable", values_to = "missing_n") |>
  mutate(missing_percent = 100 * missing_n / nrow(map_data))

# Do not impute the response.
# Primary scope: recorded maps from BO1, BO2, and BO3 only.
# BO5 has at most three map slots in this source; exclude it from both
# targets and historical records. Counts and all models are recomputed.
observed_maps <- map_data |> filter(!is.na(adr), best_of %in% c(1, 2, 3))
# Same-map kills, deaths, rating, and KAST are not valid pre-match predictors.
# Only their strictly earlier historical summaries may be used in modeling.

# ---- historical-adr ----------------------------------------------
# History currently uses 2019 only; early January is a warm-up period.
# For target day d, use [d - 30, d), excluding ALL same-day maps.
# Use player_id across teams so transfers do not reset player history.
add_adr_history <- function(df) {
  df <- arrange(df, date, match_id, map_slot)
  days <- as.integer(df$date)
  unique_days <- unique(days)
  history <- purrr::map_dfr(unique_days, function(d) {
    past <- which(days >= d - 30L & days < d)
    n <- length(past) # df contains only maps with observed ADR
    tibble(
      date = as.Date(d, origin = "1970-01-01"),
      prior_maps_30d = n,
      prior_adr_30d = if (n > 0L) mean(df$adr[past]) else NA_real_,
      history_first_date = if (n > 0L) min(df$date[past]) else as.Date(NA),
      history_last_date = if (n > 0L) max(df$date[past]) else as.Date(NA)
    )
  })
  left_join(df, history, by = "date", relationship = "many-to-one")
}

# These checks deliberately exercise the 30-day boundary and same-day exclusion.
# Jan 31 includes Jan 1 and Jan 30, but not either Jan 31 outcome.
toy <- tibble(date = as.Date(c("2019-01-01", "2019-01-30",
                               "2019-01-31", "2019-01-31", "2019-02-01")),
              match_id = 1:5, map_slot = 1L, adr = c(10, 30, 100, 200, 50))
toy_result <- add_adr_history(toy)
stopifnot(
  toy_result$prior_maps_30d[1] == 0L,
  all(toy_result$prior_maps_30d[3:4] == 2L),
  all(toy_result$prior_adr_30d[3:4] == 20),
  toy_result$prior_maps_30d[5] == 3L,
  isTRUE(all.equal(toy_result$prior_adr_30d[5], 110))
)

history_data <- observed_maps |>
  group_by(player_id) |>
  group_modify(~add_adr_history(.x)) |>
  ungroup()

# ---- history-checks ----------------------------------------------
with_history <- history_data |> filter(prior_maps_30d > 0)
stopifnot(
  nrow(history_data) == nrow(observed_maps),
  all(with_history$history_last_date < with_history$date),
  all(with_history$history_first_date >= with_history$date - 30),
  all(is.finite(with_history$prior_adr_30d))
)
# Verify the efficient per-day calculation against a direct lookup
# for 20 reproducibly sampled target rows.
set.seed(131)
check_rows <- sample.int(nrow(history_data), min(20L, nrow(history_data)))
for (j in check_rows) {
  target <- history_data[j, ]
  prior <- observed_maps |>
    filter(player_id == target$player_id,
           date >= target$date - 30, date < target$date)
  stopifnot(nrow(prior) == target$prior_maps_30d)
  if (nrow(prior) > 0) {
    stopifnot(isTRUE(all.equal(mean(prior$adr), target$prior_adr_30d)))
  }
}

# ---- history-sample ----------------------------------------------------
# Modeling sample: at least 5 earlier maps with observed ADR in the past 30 days.
model_data <- history_data |> filter(prior_maps_30d >= 5L)

# ---- map-history -------------------------------------------------
# Reuse the tested window function within player AND map groups.
# All history remains strictly earlier than the target date.
map_history <- observed_maps |>
  group_by(player_id, map) |>
  group_modify(~add_adr_history(.x)) |>
  ungroup() |>
  select(player_id, match_id, map_slot,
         prior_map_n_30d = prior_maps_30d,
         prior_map_adr_raw_30d = prior_adr_30d,
         map_history_first_date = history_first_date,
         map_history_last_date = history_last_date)

map_model_data <- model_data |>
  left_join(map_history, by = c("player_id", "match_id", "map_slot"),
            relationship = "one-to-one") |>
  mutate(
    no_map_history = as.integer(prior_map_n_30d == 0L),
    prior_map_adr_30d = coalesce(prior_map_adr_raw_30d, prior_adr_30d)
  )
# No extra rows are dropped for sparse map history: all ablation models
# can be evaluated on exactly the same target records.

# ---- map-history-checks ------------------------------------------
stopifnot(
  nrow(map_model_data) == nrow(model_data),
  !anyNA(map_model_data$prior_map_n_30d),
  all(map_model_data$prior_map_n_30d <= map_model_data$prior_maps_30d),
  all(is.finite(map_model_data$prior_map_adr_30d))
)
has_map_history <- map_model_data |> filter(prior_map_n_30d > 0L)
stopifnot(
  all(has_map_history$map_history_last_date < has_map_history$date),
  all(has_map_history$map_history_first_date >= has_map_history$date - 30)
)
# Direct lookups check player, target map, calendar window, and fallback.
set.seed(132)
map_check_rows <- sample.int(nrow(map_model_data), min(30L, nrow(map_model_data)))
for (j in map_check_rows) {
  target <- map_model_data[j, ]
  prior <- observed_maps |>
    filter(player_id == target$player_id, map == target$map,
           date >= target$date - 30, date < target$date)
  stopifnot(nrow(prior) == target$prior_map_n_30d)
  expected <- if (nrow(prior) > 0L) mean(prior$adr) else target$prior_adr_30d
  stopifnot(isTRUE(all.equal(expected, target$prior_map_adr_30d)))
}
# A controlled example verifies that another map is not included.
toy_maps <- toy |> mutate(player_id = 1L, map = c("A", "B", "A", "B", "A"))
toy_map_result <- toy_maps |>
  group_by(player_id, map) |> group_modify(~add_adr_history(.x)) |> ungroup()
stopifnot(
  toy_map_result$prior_adr_30d[toy_map_result$match_id == 3L] == 10,
  toy_map_result$prior_adr_30d[toy_map_result$match_id == 4L] == 30,
  toy_map_result$prior_adr_30d[toy_map_result$match_id == 5L] == 100
)

# ---- additional-history ------------------------------------------
# Feature histories contain only observed-ADR maps in the chosen scope.
safe_mean <- function(x) {
  x <- x[is.finite(x)]
  if (length(x)) mean(x) else NA_real_
}
extra_history <- observed_maps |> group_by(player_id) |>
  group_modify(function(.x, .y) {
    days <- as.integer(.x$date)
    purrr::map_dfr(unique(days), function(d) {
      past <- .x[days >= d - 30L & days < d, ]
      paired <- is.finite(past$kills) & is.finite(past$deaths)
      total_deaths <- sum(past$deaths[paired])
      tibble(date = as.Date(d, origin = "1970-01-01"),
             prior_adr_sd_30d = if (nrow(past) >= 2L) sd(past$adr) else NA_real_,
             prior_rating_30d = safe_mean(past$rating),
             prior_kast_30d = safe_mean(past$kast),
             prior_kd_30d = if (any(paired) && total_deaths > 0)
               sum(past$kills[paired]) / total_deaths else NA_real_)
    })
  }) |> ungroup()
map_model_data <- map_model_data |>
  left_join(extra_history, by = c("player_id", "date"), relationship = "many-to-one")
stopifnot(nrow(map_model_data) == nrow(model_data))
# Direct checks against raw histories for a reproducible sample.
set.seed(134)
for (j in sample.int(nrow(map_model_data), min(20L, nrow(map_model_data)))) {
  target <- map_model_data[j, ]
  past <- observed_maps |> filter(player_id == target$player_id,
      date >= target$date - 30, date < target$date)
  paired <- is.finite(past$kills) & is.finite(past$deaths)
  den <- sum(past$deaths[paired])
  expected_kd <- if (any(paired) && den > 0) sum(past$kills[paired]) / den else NA_real_
  stopifnot(isTRUE(all.equal(target$prior_adr_sd_30d, sd(past$adr))),
            isTRUE(all.equal(target$prior_rating_30d, safe_mean(past$rating))),
            isTRUE(all.equal(target$prior_kast_30d, safe_mean(past$kast))),
            isTRUE(all.equal(target$prior_kd_30d, expected_kd)))
}

# ---- save ----------------------------------------------------------------
map_model_data <- map_model_data |>
  mutate(days_since_last = as.numeric(date - history_last_date))
raw_summary <- tibble(raw_rows = nrow(players), raw_columns = ncol(players),
                      first_date = min(players$date), last_date = max(players$date),
                      duplicate_player_match_rows = nrow(players |> count(player_id, match_id) |> filter(n > 1)))
saveRDS(list(map_model_data = map_model_data, observed_maps = observed_maps,
             map_data = map_data, history_rows = nrow(history_data),
             raw_summary = raw_summary),
        "results/prep.rds")
message("Saved results/prep.rds: ", nrow(map_model_data), " modeling rows")
