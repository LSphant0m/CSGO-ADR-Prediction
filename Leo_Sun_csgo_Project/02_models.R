# 02_models.R -- model tuning and final fits for "Predicting CS:GO Player ADR"
#
# Step 2 of 3. Requires results/prep.rds from 01_prepare_data.R.
#   Rscript 02_models.R        # runs Part A, then Part B
#   Rscript 02_models.R A      # Part A only
#   Rscript 02_models.R B      # Part B only
# Each part is skipped if its results file already exists (delete the file to
# force a re-run; each part takes roughly 40 minutes on a 2-core machine).
#
# Part A (main analysis, results/partA.rds): match-grouped, outcome-stratified
#   (strata = match mean ADR)
#   80/20 split of all 2019 records; match-grouped, stratified 5-fold CV on the
#   training set; five model types tuned on the same folds; best two models
#   evaluated once on the testing set.
# Part B (chronological check, results/partB.rds): every choice (tuning, the
#   two model types, with/without map history) uses only January-October 2019,
#   including an April-October walk-forward that also serves as the
#   map-history ablation. November-December 2019 is used once, at the end, to
#   test the two final models.

suppressPackageStartupMessages({
  library(tidyverse); library(rsample); library(recipes)
  library(glmnet); library(rpart); library(ranger); library(gbm)
})
args <- commandArgs(trailingOnly = TRUE)
parts <- if (length(args)) toupper(args) else c("A", "B")
n_threads <- if (length(parts) == 1) 2L else 1L
dir.create("results", showWarnings = FALSE)
if (!file.exists("results/prep.rds")) stop("Run 01_prepare_data.R first.")

model_data <- readRDS("results/prep.rds")$map_model_data |>
  mutate(map = factor(map)) |>
  # Grouped splits need a stratification variable that is constant within a
  # match, so we stratify on each match's mean ADR (the outcome averaged over
  # the players and maps of that match).
  group_by(match_id) |> mutate(match_mean_adr = mean(adr)) |> ungroup()

common_features <- c("prior_adr_30d", "prior_maps_30d", "days_since_last",
                     "prior_adr_sd_30d", "prior_rating_30d", "prior_kast_30d",
                     "prior_kd_30d")
map_features <- c("prior_map_adr_30d", "prior_map_n_30d", "no_map_history")
predictors <- c(common_features, map_features, "map")

rmse <- function(y, p) sqrt(mean((y - p)^2))
mae  <- function(y, p) mean(abs(y - p))

make_recipe <- function(train, vars) {
  recipe(as.formula(paste("adr ~", paste(vars, collapse = " + "))), data = train) |>
    step_impute_median(all_numeric_predictors()) |>
    step_novel(all_nominal_predictors()) |>
    step_dummy(all_nominal_predictors()) |>
    step_zv(all_predictors()) |>
    step_normalize(all_numeric_predictors())
}
bake_xy <- function(rec, newdata) {
  b <- bake(rec, new_data = newdata)
  list(x = as.matrix(select(b, -adr)), y = b$adr)
}
prep_xy <- function(tr, te, vars) {
  rec <- prep(make_recipe(tr, vars), training = tr)
  xtr <- bake_xy(rec, tr); xte <- bake_xy(rec, te)
  dtr <- as.data.frame(xtr$x); dtr$adr <- xtr$y
  list(xtr = xtr, xte = xte, dtr = dtr, dte = as.data.frame(xte$x))
}

# Tuning grids (identical for Parts A and B)
en_alpha  <- c(0, 0.25, 0.5, 0.75, 1)
en_lambda <- 10^seq(-4, 1, length.out = 20)
tree_cp   <- 10^seq(-5, -1.5, length.out = 12)
rf_mtry   <- c(2, 5, 9, 14)
rf_min_n  <- c(20, 200)
rf_trees  <- c(100, 200, 300)          # evaluated within each 300-tree forest
gb_shrink <- c(0.02, 0.1)
gb_depth  <- c(1, 3, 5)
gb_trees  <- seq(100, 800, by = 100)   # evaluated within each 800-tree model
grids <- list(en_alpha = en_alpha, en_lambda = en_lambda, tree_cp = tree_cp,
              rf_mtry = rf_mtry, rf_min_n = rf_min_n, rf_trees = rf_trees,
              gb_shrink = gb_shrink, gb_depth = gb_depth, gb_trees = gb_trees)

# Tune all five model types on a set of folds; returns per-fold scores.
tune_all <- function(folds, seed_offset = 0) {
  res <- list()
  for (f in seq_len(nrow(folds))) {
    t0 <- Sys.time()
    tr <- analysis(folds$splits[[f]]); va <- assessment(folds$splits[[f]])
    d <- prep_xy(tr, va, predictors)
    out <- list()
    score <- function(model, setting, p) tibble(fold = f, model = model, setting = setting,
                                                rmse = rmse(d$xte$y, p), mae = mae(d$xte$y, p))
    out[[length(out) + 1]] <- score("Baseline", "recent 30-day ADR", va$prior_adr_30d)
    out[[length(out) + 1]] <- score("Linear regression", "none",
                                    predict(lm(adr ~ ., data = d$dtr), d$dte))
    for (a in en_alpha) {
      fit <- glmnet(d$xtr$x, d$xtr$y, alpha = a, lambda = en_lambda, standardize = FALSE)
      p <- predict(fit, newx = d$xte$x, s = en_lambda)
      for (k in seq_along(en_lambda))
        out[[length(out) + 1]] <- score("Elastic net",
          sprintf("mixture=%.2f; penalty=%.5f", a, en_lambda[k]), p[, k])
    }
    big <- rpart(adr ~ ., data = d$dtr, method = "anova",
                 control = rpart.control(cp = min(tree_cp), xval = 0, minsplit = 40))
    for (cp in tree_cp)
      out[[length(out) + 1]] <- score("Pruned decision tree", sprintf("cost_complexity=%.6f", cp),
                                      predict(prune(big, cp = cp), d$dte))
    for (m in rf_mtry[rf_mtry <= ncol(d$xtr$x)]) for (mn in rf_min_n) {
      fit <- ranger(x = d$xtr$x, y = d$xtr$y, num.trees = max(rf_trees), mtry = m,
                    min.node.size = mn, num.threads = n_threads, seed = 131 + f + seed_offset,
                    verbose = FALSE)
      for (nt in rf_trees)
        out[[length(out) + 1]] <- score("Random forest",
          sprintf("mtry=%d; min_n=%d; trees=%d", m, mn, nt),
          predict(fit, data = d$xte$x, num.trees = nt, num.threads = n_threads)$predictions)
    }
    for (s in gb_shrink) for (dp in gb_depth) {
      set.seed(131 + f + seed_offset)
      fit <- gbm(adr ~ ., data = d$dtr, distribution = "gaussian", n.trees = max(gb_trees),
                 shrinkage = s, interaction.depth = dp, n.minobsinnode = 50,
                 bag.fraction = 0.8, n.cores = 1, verbose = FALSE)
      p <- predict(fit, newdata = d$dte, n.trees = gb_trees)
      for (k in seq_along(gb_trees))
        out[[length(out) + 1]] <- score("Boosted trees",
          sprintf("learn_rate=%.2f; tree_depth=%d; trees=%d", s, dp, gb_trees[k]), p[, k])
    }
    res[[f]] <- bind_rows(out)
    message("  fold ", f, " done in ", format(Sys.time() - t0))
  }
  bind_rows(res)
}
summarise_cv <- function(cv) {
  cv_summary <- cv |> group_by(model, setting) |>
    summarise(n_folds = n(), mean_rmse = mean(rmse), std_err = sd(rmse) / sqrt(n()),
              mean_mae = mean(mae), .groups = "drop")
  best <- cv_summary |> group_by(model) |> slice_min(mean_rmse, n = 1, with_ties = FALSE) |>
    ungroup() |> arrange(mean_rmse)
  list(cv_summary = cv_summary, best_by_model = best)
}
parse_num <- function(setting, key) as.numeric(str_match(setting, paste0(key, "=([0-9.]+)"))[, 2])

# Fit one model type at a fixed setting on tr, predict te.
fit_predict <- function(model, setting, d) {
  if (model == "Linear regression") {
    fit <- lm(adr ~ ., data = d$dtr); pred <- predict(fit, d$dte)
  } else if (model == "Elastic net") {
    fit <- glmnet(d$xtr$x, d$xtr$y, alpha = parse_num(setting, "mixture"), lambda = en_lambda,
                  standardize = FALSE)
    pred <- as.numeric(predict(fit, newx = d$xte$x, s = parse_num(setting, "penalty")))
  } else if (model == "Pruned decision tree") {
    fit <- prune(rpart(adr ~ ., data = d$dtr, method = "anova",
                       control = rpart.control(cp = min(tree_cp), xval = 0, minsplit = 40)),
                 cp = parse_num(setting, "cost_complexity"))
    pred <- predict(fit, d$dte)
  } else if (model == "Random forest") {
    fit <- ranger(x = d$xtr$x, y = d$xtr$y, num.trees = parse_num(setting, "trees"),
                  mtry = parse_num(setting, "mtry"), min.node.size = parse_num(setting, "min_n"),
                  importance = "impurity", num.threads = n_threads, seed = 131, verbose = FALSE)
    pred <- predict(fit, data = d$xte$x, num.threads = n_threads)$predictions
  } else if (model == "Boosted trees") {
    set.seed(131)
    fit <- gbm(adr ~ ., data = d$dtr, distribution = "gaussian",
               n.trees = parse_num(setting, "trees"), shrinkage = parse_num(setting, "learn_rate"),
               interaction.depth = parse_num(setting, "tree_depth"), n.minobsinnode = 50,
               bag.fraction = 0.8, n.cores = 1, verbose = FALSE)
    pred <- predict(fit, newdata = d$dte, n.trees = parse_num(setting, "trees"))
  }
  list(fit = fit, pred = as.numeric(pred))
}
get_importance <- function(fits) {
  imp_all <- NULL
  for (nm in names(fits)) {
    f <- fits[[nm]]
    imp <- if (inherits(f, "ranger")) f$variable.importance else
           if (inherits(f, "gbm")) { s <- summary(f, plotit = FALSE); setNames(s$rel.inf, s$var) } else
           if (inherits(f, "rpart")) f$variable.importance else NULL
    if (!is.null(imp)) imp_all <- bind_rows(imp_all,
      tibble(model = nm, variable = names(imp), importance = as.numeric(imp)))
  }
  imp_all
}
id_cols <- c("date", "player_id", "match_id", "map_slot", "map", "adr",
             "prior_adr_30d", "prior_maps_30d")

# ======================================================================= Part A
if ("A" %in% parts && !file.exists("results/partA.rds")) {
  message("Part A: grouped, stratified random split")
  set.seed(131)
  split_A <- group_initial_split(model_data, group = match_id, prop = 0.8, strata = match_mean_adr)
  train_A <- training(split_A); test_A <- testing(split_A)
  set.seed(131)
  folds_A <- group_vfold_cv(train_A, group = match_id, v = 5, strata = match_mean_adr)
  cv_A <- tune_all(folds_A)
  s_A <- summarise_cv(cv_A)
  fitted_best <- s_A$best_by_model |> filter(model != "Baseline") |> slice_head(n = 2)
  d <- prep_xy(train_A, test_A, predictors)
  fits <- list(); test_pred <- test_A |> select(all_of(id_cols))
  for (i in seq_len(nrow(fitted_best))) {
    r <- fit_predict(fitted_best$model[i], fitted_best$setting[i], d)
    fits[[fitted_best$model[i]]] <- r$fit; test_pred[[fitted_best$model[i]]] <- r$pred
  }
  saveRDS(list(train_n = nrow(train_A), test_n = nrow(test_A),
               train_matches = n_distinct(train_A$match_id),
               test_matches = n_distinct(test_A$match_id),
               shared_matches = length(intersect(train_A$match_id, test_A$match_id)),
               fold_sizes = map_int(folds_A$splits, ~ nrow(analysis(.x))),
               strata_check = bind_rows(
                 train = train_A |> summarise(mean = mean(adr), sd = sd(adr)),
                 test  = test_A  |> summarise(mean = mean(adr), sd = sd(adr)), .id = "set"),
               test_keys = test_A |> select(player_id, match_id, map_slot, date),
               cv_results = cv_A, cv_summary = s_A$cv_summary,
               best_by_model = s_A$best_by_model, fitted_best = fitted_best,
               test_pred = test_pred, importance = get_importance(fits),
               grids = grids, n_encoded_predictors = ncol(d$xtr$x)),
          "results/partA.rds")
  message("Part A saved")
}

# ======================================================================= Part B
if ("B" %in% parts && !file.exists("results/partB.rds")) {
  message("Part B: chronological check (all choices made on Jan-Oct only)")
  dev_B  <- model_data |> filter(date <  as.Date("2019-11-01"))
  test_B <- model_data |> filter(date >= as.Date("2019-11-01"))
  stopifnot(max(dev_B$date) < min(test_B$date),
            length(intersect(dev_B$match_id, test_B$match_id)) == 0)
  # 1. Tune all five model types using January-October only. The tuning
  #    summary is saved separately so later steps can be re-run without it.
  if (file.exists("results/partB_cv.rds")) {
    s_B <- readRDS("results/partB_cv.rds")
  } else {
    set.seed(132)
    folds_B <- group_vfold_cv(dev_B, group = match_id, v = 5, strata = match_mean_adr)
    s_B <- summarise_cv(tune_all(folds_B, seed_offset = 100))
    saveRDS(s_B, "results/partB_cv.rds")
  }
  # 2. Carry forward only the best two fitted model types.
  chosen <- s_B$best_by_model |> filter(model != "Baseline") |> slice_head(n = 2)
  feature_sets <- list(`Without map history` = c(common_features, "map"),
                       `With map history` = predictors)
  # 3. Walk-forward on the development period (April-October): train on all
  #    earlier months, predict the next month. Used to describe month-to-month
  #    stability and for the map-history ablation (both feature sets), so the
  #    November-December test set is not needed for that comparison.
  fold_starts <- seq(as.Date("2019-04-01"), as.Date("2019-10-01"), by = "month")
  fold_ends   <- seq(as.Date("2019-05-01"), as.Date("2019-11-01"), by = "month")
  monthly <- list(); wf_preds <- list()
  for (i in seq_along(fold_starts)) {
    tr <- dev_B |> filter(date < fold_starts[i])
    va <- dev_B |> filter(date >= fold_starts[i], date < fold_ends[i])
    preds <- va |> select(all_of(id_cols)) |> mutate(month = format(fold_starts[i], "%Y-%m"))
    met <- list(tibble(model = "Baseline", features = "Recent 30-day ADR",
                       rmse = rmse(va$adr, va$prior_adr_30d), mae = mae(va$adr, va$prior_adr_30d)))
    for (fs in names(feature_sets)) {
      d <- prep_xy(tr, va, feature_sets[[fs]])
      for (j in seq_len(nrow(chosen))) {
        r <- fit_predict(chosen$model[j], chosen$setting[j], d)
        preds[[paste(chosen$model[j], fs, sep = " | ")]] <- r$pred
        met[[length(met) + 1]] <- tibble(model = chosen$model[j], features = fs,
                                         rmse = rmse(va$adr, r$pred), mae = mae(va$adr, r$pred))
      }
    }
    monthly[[i]] <- bind_rows(met) |> mutate(month = format(fold_starts[i], "%Y-%m"),
                                             n = nrow(va), train_n = nrow(tr))
    wf_preds[[i]] <- preds
    message("  walk-forward month ", i, " done")
  }
  wf_preds <- bind_rows(wf_preds)
  # 4. For each model, keep the feature set with the lower pooled walk-forward RMSE.
  final_spec <- chosen |>
    mutate(features = map_chr(model, function(m) {
      r <- sapply(names(feature_sets), function(fs)
        rmse(wf_preds$adr, wf_preds[[paste(m, fs, sep = " | ")]]))
      names(which.min(r))
    }))
  # 5. Final chronological test: fit each of the two final models on Jan-Oct,
  #    predict November-December once.
  test_preds <- test_B |> select(all_of(id_cols))
  test_met <- list(tibble(model = "Baseline", features = "Recent 30-day ADR",
                          rmse = rmse(test_B$adr, test_B$prior_adr_30d),
                          mae = mae(test_B$adr, test_B$prior_adr_30d), n = nrow(test_B)))
  for (j in seq_len(nrow(final_spec))) {
    d <- prep_xy(dev_B, test_B, feature_sets[[final_spec$features[j]]])
    r <- fit_predict(final_spec$model[j], final_spec$setting[j], d)
    test_preds[[final_spec$model[j]]] <- r$pred
    test_met[[length(test_met) + 1]] <- tibble(model = final_spec$model[j],
      features = final_spec$features[j], rmse = rmse(test_B$adr, r$pred),
      mae = mae(test_B$adr, r$pred), n = nrow(test_B))
  }
  saveRDS(list(dev_n = nrow(dev_B), test_n = nrow(test_B),
               cv_summary = s_B$cv_summary, best_by_model = s_B$best_by_model,
               chosen = chosen, final_spec = final_spec,
               monthly = bind_rows(monthly), walk_forward_preds = wf_preds,
               test = bind_rows(test_met), test_preds = test_preds, grids = grids),
          "results/partB.rds")
  message("Part B saved")
}
