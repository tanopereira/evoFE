test_that("subsample_for_discovery enforces no-op, temporal, group, rare-class, and drift rules", {
  set.seed(101)
  n <- 300L
  dt <- data.table::data.table(
    ts = seq_len(n),
    grp = rep(paste0("g", seq_len(30L)), each = 10L),
    x1 = stats::rnorm(n),
    x2 = stats::runif(n),
    y = as.integer(seq_len(n) %% 20L == 0L) # 15 positives (5% rare class)
  )

  # 1. No-op when nrow <= max_rows
  same_dt <- subsample_for_discovery(dt, target_col = "y", max_rows = 500L, seed = 1L)
  expect_equal(nrow(same_dt), n)
  expect_false(isTRUE(attr(same_dt, "subsampled")))

  # 2. Temporal contiguity: keeps most recent trailing window
  time_dt <- subsample_for_discovery(
    dt, target_col = "y", max_rows = 80L,
    cv_strategy = "time", time_col = "ts", seed = 1L
  )
  expect_equal(nrow(time_dt), 80L)
  expect_true(isTRUE(attr(time_dt, "subsampled")))
  expect_equal(time_dt$ts, seq.int(n - 80L + 1L, n))

  # 3. Group integrity: zero group overlap between kept and dropped rows
  grp_dt <- subsample_for_discovery(
    dt, target_col = "y", max_rows = 100L,
    cv_strategy = "stratified_group", group_col = "grp", seed = 2L
  )
  kept_idx <- attr(grp_dt, "selected_indices")
  dropped_grps <- unique(dt$grp[-kept_idx])
  expect_length(intersect(unique(grp_dt$grp), dropped_grps), 0L)

  # 4. Rare-event preservation + covariate-shift weighting
  test_shifted <- data.table::data.table(
    x1 = stats::rnorm(60L, mean = 2.5, sd = 0.5),
    x2 = stats::runif(60L)
  )
  rare_dt <- subsample_for_discovery(
    dt, target_col = "y", max_rows = 90L,
    task = "classification", test_data = test_shifted,
    min_minority_count = 12L, seed = 3L
  )
  expect_equal(nrow(rare_dt), 90L)
  expect_gte(sum(rare_dt$y == 1L), 12L)
  expect_gt(mean(rare_dt$x1), mean(dt$x1))
})

test_that("run_competition_pipeline executes full 2-phase strategy on classification and regression", {
  skip_if_not_installed("lightgbm")

  set.seed(2026)
  n_tr <- 140L
  n_te <- 30L
  make_df <- function(n, start_id) {
    x1 <- stats::rnorm(n)
    x2 <- stats::rnorm(n)
    x3 <- stats::runif(n, 0, 10)
    cat1 <- sample(c("A", "B", "C"), n, replace = TRUE)
    lin <- 1.2 * x1 - 0.9 * x2 + 0.3 * sin(x3) + ifelse(cat1 == "A", 0.6, -0.2)
    data.table::data.table(
      id = seq.int(start_id, length.out = n),
      x1 = x1,
      x2 = x2,
      x3 = x3,
      cat1 = cat1,
      lin = lin
    )
  }

  tr_raw <- make_df(n_tr, 1L)
  te_raw <- make_df(n_te, 1001L)

  # Binary classification with Phase-1 subsampling (90 discovery rows -> 140 Stage-4 rows)
  train_cls <- data.table::copy(tr_raw)
  train_cls[, target := as.integer(stats::rbinom(.N, 1L, stats::plogis(lin)))]
  train_cls[, lin := NULL]
  test_cls <- data.table::copy(te_raw)[, lin := NULL]

  res_cls <- run_competition_pipeline(
    train = train_cls,
    test = test_cls,
    target_col = "target",
    id_col = "id",
    task = "auto",
    preset = "fast",
    evaluators = c("lightgbm", "realmlp"),
    cv_folds = 3L,
    max_search_rows = 90L,
    bag_folds = TRUE,
    threads = 1L,
    seed = 42L,
    verbose = FALSE
  )

  expect_s3_class(res_cls, "evo_competition_run")
  expect_equal(res_cls$task, "classification")
  expect_equal(res_cls$discovery_rows, 90L)
  expect_equal(nrow(res_cls$train_mega), n_tr)
  expect_equal(nrow(res_cls$test_mega), n_te)
  expect_false("id" %in% names(res_cls$train_mega))
  expect_length(res_cls$predictions, n_te)
  expect_true(all(is.finite(res_cls$predictions)))
  expect_true(all(res_cls$predictions >= 0 & res_cls$predictions <= 1))
  expect_equal(names(res_cls$submission), c("id", "target"))
  expect_equal(res_cls$submission$id, test_cls$id)
  expect_false(anyNA(res_cls$weights))
  expect_equal(sum(res_cls$weights), 1.0, tolerance = 1e-6)

  out_print <- capture.output(print(res_cls))
  expect_true(any(grepl("Competition Pipeline", out_print)))
  out_sum <- capture.output(print(summary(res_cls)))
  expect_true(any(grepl("Stage 4", out_sum)))

  # Skewed positive regression -> auto log1p target transform + CSV export
  train_reg <- data.table::copy(tr_raw)
  train_reg[, price := exp(2.0 + 0.8 * lin + stats::rnorm(.N, sd = 0.25))]
  train_reg[, lin := NULL]
  test_reg <- data.table::copy(te_raw)[, lin := NULL]
  sub_path <- tempfile(fileext = ".csv")
  on.exit(unlink(sub_path), add = TRUE)

  res_reg <- run_competition_pipeline(
    train = train_reg,
    test = test_reg,
    target_col = "price",
    id_col = "id",
    task = "auto",
    preset = "fast",
    evaluators = "lightgbm",
    cv_folds = 3L,
    target_transform = "auto",
    submission_file = sub_path,
    threads = 1L,
    seed = 77L,
    verbose = FALSE
  )

  expect_equal(res_reg$task, "regression")
  expect_equal(res_reg$target_transform, "log1p")
  expect_true(file.exists(sub_path))
  sub_disk <- data.table::fread(sub_path)
  expect_equal(nrow(sub_disk), n_te)
  expect_equal(names(sub_disk), c("id", "price"))
  expect_true(all(is.finite(sub_disk$price) & sub_disk$price > 0))
})

test_that("run_competition_pipeline handles character/factor binary targets with xgboost and lazy ensemble refits", {
  skip_if_not_installed("lightgbm")
  skip_if_not_installed("xgboost")

  set.seed(808)
  n_tr <- 120L
  n_te <- 25L
  mk <- function(n) data.table::data.table(
    x1 = stats::rnorm(n), x2 = stats::rnorm(n),
    grp = sample(c("a", "b", "c"), n, replace = TRUE)
  )
  tr <- mk(n_tr)
  tr[, Will_Buy := ifelse(stats::rbinom(.N, 1L, stats::plogis(1.3 * x1 - x2)) == 1L, "Yes", "No")]
  te <- mk(n_te)

  res <- run_competition_pipeline(
    train = tr, test = te, target_col = "Will_Buy",
    preset = "fast", evaluators = c("lightgbm", "xgboost"),
    cv_folds = 3L, threads = 1L, seed = 5L, verbose = FALSE
  )
  expect_equal(res$task, "classification")
  expect_length(res$predictions, n_te)
  expect_true(all(is.finite(res$predictions) & res$predictions >= 0 & res$predictions <= 1))
})

test_that("seed_genes and decoupled supervised_stage4 search fast and refit 1-gen per fold leak-free", {
  skip_if_not_installed("lightgbm")

  set.seed(303)
  n_tr <- 140L
  n_te <- 30L
  cats <- paste0("lvl_", seq_len(8L))
  cat_eff <- stats::setNames(seq(-2.0, 2.0, length.out = 8L), cats)

  tr_cat <- sample(cats, n_tr, replace = TRUE)
  te_cat <- sample(cats, n_te, replace = TRUE)
  tr_x1 <- stats::rnorm(n_tr)
  te_x1 <- stats::rnorm(n_te)
  tr_x2 <- stats::rnorm(n_tr)
  te_x2 <- stats::rnorm(n_te)

  train_sup <- data.table::data.table(
    id = seq_len(n_tr),
    x1 = tr_x1,
    x2 = tr_x2,
    cohort = tr_cat,
    target = as.integer(stats::rbinom(n_tr, 1L, stats::plogis(cat_eff[tr_cat] + 0.7 * tr_x1 - 0.5 * tr_x2)))
  )
  test_sup <- data.table::data.table(
    id = 1000L + seq_len(n_te),
    x1 = te_x1,
    x2 = te_x2,
    cohort = te_cat
  )

  # Direct .split_individual_tainted_genes unit test
  g_unsup <- create_gene("pca", c("x1", "x2"))
  g_unsup$state <- list(center = c(0, 0))
  g_sup <- create_gene("pooled_target_encode", "cohort")
  g_sup$state <- list(fake_leaked_state = 999)
  g_down <- create_gene("log", g_sup$output_col)
  g_down$state <- list(offset = 1)
  ind_mixed <- create_individual(
    genes = list(g_unsup, g_sup, g_down),
    numeric_cols = c("x1", "x2"),
    categorical_cols = character(0),
    all_numeric_cols = c("x1", "x2"),
    all_categorical_cols = "cohort"
  )
  split_res <- .split_individual_tainted_genes(ind_mixed)
  expect_length(split_res$unsup_ind$genes, 1L)
  expect_equal(split_res$unsup_ind$genes[[1L]]$output_col, g_unsup$output_col)
  expect_equal(split_res$unsup_ind$genes[[1L]]$state, list(center = c(0, 0)))
  expect_true("cohort" %in% split_res$unsup_ind$categorical_cols)
  expect_true("cohort" %in% split_res$sup_input_cols)
  expect_length(split_res$sup_genes, 2L)
  expect_null(split_res$sup_genes[[1L]]$state)
  expect_null(split_res$sup_genes[[2L]]$state)

  # Direct seed_genes test: strip state and refit per-fold in 1-gen mode
  cleaned <- normalize_seed_genes(list(g_sup), c("x1", "x2", "cohort"))
  expect_length(cleaned, 1L)
  expect_null(cleaned[[1L]]$state)

  rec_seeded <- evolve_features(
    data = train_sup[, .(x1, x2, cohort, target)],
    target_col = "target",
    task = "classification",
    evaluator = "lightgbm",
    generations = 1L,
    pop_size = 1L,
    cv_folds = 3L,
    bag_folds = TRUE,
    seed_genes = list(g_sup),
    nrounds = 40L,
    early_stopping_rounds = 10L,
    threads = 1L,
    seed = 11L,
    verbose = FALSE
  )
  expect_length(rec_seeded$best_individual$genes, 1L)
  expect_null(rec_seeded$best_individual$genes[[1L]]$state$fake_leaked_state)
  expect_length(rec_seeded$fold_models, 3L)
  p_seeded <- predict_model(rec_seeded, test_sup[, .(x1, x2, cohort)], threads = 1L)
  expect_length(p_seeded, n_te)
  expect_true(all(is.finite(p_seeded)))

  # End-to-end decoupled supervised_stage4 in run_competition_pipeline
  res_sup <- run_competition_pipeline(
    train = train_sup,
    test = test_sup,
    target_col = "target",
    id_col = "id",
    preset = "fast",
    evaluators = "lightgbm",
    cv_folds = 3L,
    max_search_rows = 80L,
    supervised_stage4 = TRUE,
    bag_folds = TRUE,
    threads = 1L,
    seed = 55L,
    verbose = FALSE
  )

  expect_s3_class(res_sup, "evo_competition_run")
  expect_true(!is.null(res_sup$stage3_supervised_recipes))
  expect_equal(res_sup$discovery_rows, 80L)
  # Stage 4 itself ran strictly as a 1-gen, pop_size = 1 deep refit on all 140 rows
  expect_length(res_sup$stage4_recipes$lightgbm$history, 1L)
  expect_length(res_sup$stage4_recipes$lightgbm$oof_preds, n_tr)
  expect_length(res_sup$predictions, n_te)
  expect_true(all(is.finite(res_sup$predictions)))
})

test_that("preset_overrides and evaluator_args customize pipeline and enforce RealMLP cyclic early stopping", {
  # 1. Preset config defaults: RealMLP patience equals total epochs
  cfg_fast <- .competition_preset_config("fast")
  expect_equal(cfg_fast$s2_mlp_es, cfg_fast$s2_mlp_epochs)
  expect_equal(cfg_fast$s4_mlp_es, cfg_fast$s4_mlp_epochs)

  cfg_std <- .competition_preset_config("standard")
  expect_equal(cfg_std$s2_mlp_es, cfg_std$s2_mlp_epochs)
  expect_equal(cfg_std$s4_mlp_es, cfg_std$s4_mlp_epochs)

  cfg_max <- .competition_preset_config("max")
  expect_equal(cfg_max$s2_mlp_es, cfg_max$s2_mlp_epochs)
  expect_equal(cfg_max$s4_mlp_es, cfg_max$s4_mlp_epochs)

  # Overriding epochs automatically updates patience when patience is not explicitly provided
  cfg_ovr <- .competition_preset_config("fast", overrides = list(s4_mlp_epochs = 120L))
  expect_equal(cfg_ovr$s4_mlp_epochs, 120L)
  expect_equal(cfg_ovr$s4_mlp_es, 120L)

  # Overriding patience explicitly is respected
  cfg_ovr2 <- .competition_preset_config("fast", overrides = list(s4_mlp_epochs = 120L, s4_mlp_es = 40L))
  expect_equal(cfg_ovr2$s4_mlp_epochs, 120L)
  expect_equal(cfg_ovr2$s4_mlp_es, 40L)

  # Unknown keys raise informative error
  expect_error(.competition_preset_config("fast", overrides = list(unknown_param = 1)), "Unknown preset_overrides key")
  expect_error(.competition_preset_config("fast", overrides = "not_a_list"), "must be a named list")

  # 2. .evaluator_stage_args resolves RealMLP cyclic patience and merges custom evaluator_args
  # Stage 2 defaults
  s2_args <- .evaluator_stage_args("realmlp", stage = 2L, cfg = cfg_fast, n_rows = 100L)
  expect_equal(s2_args$realmlp_epochs, cfg_fast$s2_mlp_epochs)
  expect_equal(s2_args$early_stopping_rounds, cfg_fast$s2_mlp_epochs)

  # Stage 4 defaults
  s4_args <- .evaluator_stage_args("realmlp", stage = 4L, cfg = cfg_fast, n_rows = 100L)
  expect_equal(s4_args$epochs, cfg_fast$s4_mlp_epochs)
  expect_equal(s4_args$early_stopping_rounds, cfg_fast$s4_mlp_epochs)

  # Custom evaluator_args: top-level evaluator key
  custom_ev <- list(
    realmlp = list(n_cycles = 6L, stage4 = list(early_stopping_rounds = 45L))
  )
  s2_custom <- .evaluator_stage_args("realmlp", stage = 2L, cfg = cfg_fast, n_rows = 100L, custom_evaluator_args = custom_ev)
  expect_equal(s2_custom$n_cycles, 6L)
  expect_equal(s2_custom$early_stopping_rounds, cfg_fast$s2_mlp_epochs) # untouched in stage 2

  s4_custom <- .evaluator_stage_args("realmlp", stage = 4L, cfg = cfg_fast, n_rows = 100L, custom_evaluator_args = custom_ev)
  expect_equal(s4_custom$n_cycles, 6L)
  expect_equal(s4_custom$early_stopping_rounds, 45L) # overridden in stage 4

  # Custom evaluator_args: stage-level key
  custom_stage <- list(
    stage4 = list(lightgbm = list(num_leaves = 127L))
  )
  s4_lgb <- .evaluator_stage_args("lightgbm", stage = 4L, cfg = cfg_fast, n_rows = 100L, custom_evaluator_args = custom_stage)
  expect_equal(s4_lgb$num_leaves, 127L)

  # LM stage arguments
  s2_lm <- .evaluator_stage_args("lm", stage = 2L, cfg = cfg_fast, n_rows = 100L)
  expect_equal(s2_lm$alpha, 0.5)
  expect_equal(s2_lm$s, "lambda.min")

  s4_lm_untuned <- .evaluator_stage_args("lm", stage = 4L, cfg = cfg_fast, n_rows = 100L)
  expect_equal(s4_lm_untuned$alpha, 0.5)
  expect_equal(s4_lm_untuned$s, "lambda.min")

  s4_lm_tab <- .evaluator_stage_args("lm_tabarena", stage = 4L, cfg = cfg_fast, n_rows = 100L)
  expect_equal(s4_lm_tab$alpha, 0.5)
  expect_equal(s4_lm_tab$s, "lambda.min")
  expect_equal(s4_lm_tab$mbo_iters, cfg_fast$mbo_iters)
  expect_equal(s4_lm_tab$mbo_init_design, cfg_fast$mbo_init_design)

  # 3. End-to-end integration with run_competition_pipeline
  set.seed(999)
  n_tr <- 50L
  n_te <- 10L
  tr <- data.table::data.table(
    x1 = stats::rnorm(n_tr),
    x2 = stats::rnorm(n_tr),
    y = stats::rbinom(n_tr, 1L, 0.5)
  )
  te <- data.table::data.table(
    x1 = stats::rnorm(n_te),
    x2 = stats::rnorm(n_te)
  )

  res_cust <- run_competition_pipeline(
    train = tr,
    test = te,
    target_col = "y",
    preset = "fast",
    preset_overrides = list(s2_mlp_epochs = 4L, s4_mlp_epochs = 5L),
    evaluators = "realmlp",
    evaluator_args = list(realmlp = list(hidden_dim = 32L)),
    cv_folds = 2L,
    threads = 1L,
    seed = 42L,
    verbose = FALSE
  )

  expect_s3_class(res_cust, "evo_competition_run")
  expect_equal(res_cust$preset_config$s2_mlp_epochs, 4L)
  expect_equal(res_cust$preset_config$s2_mlp_es, 4L)
  expect_equal(res_cust$preset_config$s4_mlp_epochs, 5L)
  expect_equal(res_cust$preset_config$s4_mlp_es, 5L)
  expect_equal(res_cust$evaluator_args$realmlp$hidden_dim, 32L)
  expect_length(res_cust$predictions, n_te)
  expect_true(all(is.finite(res_cust$predictions)))
})

test_that("run_competition_pipeline handles train/test categorical type mismatch and supervised stage 4 without schema drift", {
  skip_if_not_installed("lightgbm")

  set.seed(4242)
  n_tr <- 60L
  n_te <- 15L

  # cat_col is integer in train, but character in test
  tr <- data.table::data.table(
    id = seq_len(n_tr),
    num1 = stats::rnorm(n_tr),
    num2 = stats::runif(n_tr, 1, 10),
    cat_code = rep(1:3, length.out = n_tr), # integer
    y = stats::rbinom(n_tr, 1L, 0.5)
  )

  te <- data.table::data.table(
    id = seq.int(101L, length.out = n_te),
    num1 = stats::rnorm(n_te),
    num2 = stats::runif(n_te, 1, 10),
    cat_code = as.character(rep(1:4, length.out = n_te)) # character, including novel category "4"
  )

  res <- run_competition_pipeline(
    train = tr,
    test = te,
    target_col = "y",
    id_col = "id",
    preset = "fast",
    evaluators = "lightgbm",
    supervised_stage4 = TRUE,
    cv_folds = 2L,
    threads = 1L,
    seed = 42L,
    verbose = FALSE
  )

  expect_s3_class(res, "evo_competition_run")
  expect_length(res$predictions, n_te)
  expect_true(all(is.finite(res$predictions)))
  expect_true(all(setdiff(names(res$train_mega), "y") %in% names(res$test_mega)))
  expect_equal(setdiff(names(res$train_mega), "y"), names(res$test_mega))
})

test_that("run_competition_pipeline correctly resolves and applies rank_average for ts_refinement vs auc", {
  skip_if_not_installed("lightgbm")

  set.seed(88)
  n_tr <- 60L
  n_te <- 12L
  tr <- data.table::data.table(
    x1 = stats::rnorm(n_tr),
    x2 = stats::rnorm(n_tr),
    y = rep(c(0L, 1L), length.out = n_tr)
  )
  te <- data.table::data.table(
    x1 = stats::rnorm(n_te),
    x2 = stats::rnorm(n_te)
  )

  # 1. Default ts_refinement (rank_average = NULL) resolves to FALSE
  res_def <- run_competition_pipeline(
    train = tr, test = te, target_col = "y",
    preset = "fast", evaluators = c("lightgbm", "realmlp"),
    cv_folds = 2L, threads = 1L, seed = 1L, verbose = FALSE
  )
  expect_false(res_def$rank_average)
  expect_false(res_def$final_model$rank_average)

  # 2. ts_refinement with explicit rank_average = TRUE overrides to TRUE and switches ensemble_metric to auc
  res_rank <- run_competition_pipeline(
    train = tr, test = te, target_col = "y",
    metric = "ts_refinement", rank_average = TRUE,
    preset = "fast", evaluators = c("lightgbm", "realmlp"),
    cv_folds = 2L, threads = 1L, seed = 1L, verbose = FALSE
  )
  expect_true(res_rank$rank_average)
  expect_true(res_rank$final_model$rank_average)
  expect_equal(res_rank$ensemble_metric, "auc")
  expect_equal(res_rank$final_model$metric, "auc")
  expect_true(all(res_rank$predictions >= 0 & res_rank$predictions <= 1))
  expect_gte(res_rank$final_cv_fitness, 0.0)

  # 3. Explicit ensemble_metric = "auc" with metric = "ts_refinement"
  res_ens_auc <- run_competition_pipeline(
    train = tr, test = te, target_col = "y",
    metric = "ts_refinement", ensemble_metric = "auc",
    preset = "fast", evaluators = c("lightgbm", "realmlp"),
    cv_folds = 2L, threads = 1L, seed = 1L, verbose = FALSE
  )
  expect_true(res_ens_auc$rank_average)
  expect_equal(res_ens_auc$ensemble_metric, "auc")
  expect_equal(res_ens_auc$metric, "ts_refinement")
  expect_gte(res_ens_auc$final_cv_fitness, 0.0)
})

test_that("run_competition_pipeline harmonizes logical vs string representations across train and test", {
  skip_if_not_installed("lightgbm")

  set.seed(123)
  n_tr <- 50L
  n_te <- 10L

  # Train read with fread (boolean parsed as logical)
  tr <- data.table::data.table(
    x_num = stats::rnorm(n_tr),
    flag_active = sample(c(TRUE, FALSE), n_tr, replace = TRUE), # logical
    y = stats::rbinom(n_tr, 1L, 0.5)
  )

  # Test read with read.csv (boolean parsed as strings: "True", "False")
  te <- data.frame(
    x_num = stats::rnorm(n_te),
    flag_active = sample(c("True", "False"), n_te, replace = TRUE), # character strings
    stringsAsFactors = FALSE
  )

  res <- run_competition_pipeline(
    train = tr,
    test = te,
    target_col = "y",
    preset = "fast",
    evaluators = "lightgbm",
    cv_folds = 2L,
    threads = 1L,
    seed = 42L,
    verbose = FALSE
  )

  expect_s3_class(res, "evo_competition_run")
  expect_length(res$predictions, n_te)
  expect_true(all(is.finite(res$predictions)))
  # Confirm harmonized type is logical
  expect_type(res$train_mega$flag_active, "logical")
  expect_type(res$test_mega$flag_active, "logical")
})

test_that("run_competition_pipeline supports Stage 4 TabArena Bayesian Optimization tuning", {
  testthat::skip_if_not_installed("lightgbm")
  testthat::skip_if_not_installed("mlr3mbo")
  testthat::skip_if_not_installed("paradox")
  testthat::skip_if_not_installed("bbotk")

  set.seed(42)
  n_tr <- 40L
  n_te <- 10L
  tr <- data.frame(
    x1 = stats::rnorm(n_tr),
    x2 = stats::rnorm(n_tr),
    x3 = stats::rnorm(n_tr),
    target = sample(c(0L, 1L), n_tr, replace = TRUE)
  )
  te <- data.frame(
    x1 = stats::rnorm(n_te),
    x2 = stats::rnorm(n_te),
    x3 = stats::rnorm(n_te)
  )

  res <- run_competition_pipeline(
    train = tr,
    test = te,
    target_col = "target",
    evaluators = "lightgbm",
    tune_stage4 = "tabarena",
    preset = "fast",
    preset_overrides = list(
      mbo_iters = 1L,
      mbo_init_design = 2L,
      s4_lgb_nrounds = 5L,
      s4_lgb_es = 5L
    ),
    cv_folds = 2L,
    threads = 1L,
    seed = 123L,
    verbose = FALSE
  )

  expect_s3_class(res, "evo_competition_run")
  expect_equal(res$tune_stage4, "tabarena")
  expect_equal(res$stage4_evaluators[["lightgbm"]], "lightgbm_tabarena")
  expect_true(!is.null(res$stage4_recipes[["lightgbm"]]$best_individual$best_params))
  expect_length(res$predictions, n_te)
  expect_true(all(is.finite(res$predictions)))

  # S3 presentation checks
  summ <- summary(res)
  expect_s3_class(summ, "summary_evo_competition_run")
  expect_equal(summ$tune_stage4, "tabarena")
  expect_equal(summ$stage4_table$Evaluator, "lightgbm_tabarena")

  out_p <- utils::capture.output(print(res))
  expect_true(any(grepl("Stage4 Tuning: tabarena", out_p)))

  out_s <- utils::capture.output(print(summ))
  expect_true(any(grepl("Tuning: tabarena", out_s)))
  expect_true(any(grepl("lightgbm_tabarena", out_s)))
})

test_that("run_competition_pipeline passes bagging_freq = 1L to LightGBM under Stage 4 tuning", {
  args <- evoFE:::.evaluator_stage_args(
    ev = "lightgbm_tabarena",
    stage = 4L,
    cfg = list(
      s4_lgb_lr = 0.05,
      s4_lgb_nrounds = 200L,
      s4_lgb_es = 25L,
      mbo_iters = 5L,
      mbo_init_design = 4L
    ),
    n_rows = 100L
  )
  expect_equal(args$bagging_freq, 1L)
  expect_equal(args$learning_rate, 0.05)
})

test_that("run_competition_pipeline supports tune_stage4 = 'mbo' and warns on missing tuner counterpart", {
  testthat::skip_if_not_installed("lightgbm")
  testthat::skip_if_not_installed("mlr3mbo")
  testthat::skip_if_not_installed("paradox")
  testthat::skip_if_not_installed("bbotk")

  set.seed(42)
  tr <- data.frame(
    x1 = stats::rnorm(30L),
    x2 = stats::rnorm(30L),
    target = sample(c(0L, 1L), 30L, replace = TRUE)
  )
  te <- data.frame(x1 = stats::rnorm(10L), x2 = stats::rnorm(10L))

  res_mbo <- run_competition_pipeline(
    train = tr,
    test = te,
    target_col = "target",
    evaluators = "lightgbm",
    tune_stage4 = "mbo",
    preset = "fast",
    preset_overrides = list(
      mbo_iters = 1L,
      mbo_init_design = 2L,
      s4_lgb_nrounds = 5L,
      s4_lgb_es = 5L
    ),
    cv_folds = 2L,
    threads = 1L,
    seed = 42L,
    verbose = FALSE
  )
  expect_equal(res_mbo$tune_stage4, "mbo")
  expect_equal(res_mbo$stage4_evaluators[["lightgbm"]], "lightgbm_mbo")

  # Test fallback warning for an evaluator without a registered _tabarena tuner
  register_evaluator(
    "dummy_untuned_model",
    train_func = function(x_train, y_train, ...) list(model = list()),
    predict_func = function(model, newdata, ...) rep(0.5, nrow(newdata))
  )
  on.exit(rm("dummy_untuned_model", envir = evo_evaluators), add = TRUE)

  expect_warning(
    evoFE:::.resolve_stage4_evaluator("dummy_untuned_model", tune_stage4 = "tabarena"),
    "TabArena tuner 'dummy_untuned_model_tabarena' not registered; falling back to 'dummy_untuned_model'"
  )
})

test_that("run_competition_pipeline runs end-to-end with catboost evaluator", {
  skip_if(system.file(package = "catboost") == "", "catboost package is not installed")
  set.seed(42)
  df <- iris
  df$Species <- as.integer(df$Species == "setosa")
  train <- df[1:60, ]
  test <- df[61:80, ]

  res <- run_competition_pipeline(
    train = train,
    test = test,
    target_col = "Species",
    evaluators = "catboost",
    preset = "fast",
    cv_folds = 2L,
    verbose = FALSE
  )

  expect_type(res, "list")
  expect_true(!is.null(res$predictions))
  expect_equal(length(res$predictions), nrow(test))
  expect_true(inherits(res$submission, "data.table"))
  expect_equal(nrow(res$submission), nrow(test))
})

test_that("run_competition_pipeline runs end-to-end with lm evaluator and tune_stage4 = 'tabarena'", {
  testthat::skip_if_not_installed("glmnet")
  testthat::skip_if_not_installed("mlr3mbo")
  testthat::skip_if_not_installed("paradox")
  testthat::skip_if_not_installed("bbotk")

  set.seed(42)
  n_tr <- 40L
  n_te <- 10L
  tr <- data.frame(
    x1 = stats::rnorm(n_tr),
    x2 = stats::rnorm(n_tr),
    target = stats::rnorm(n_tr)
  )
  te <- data.frame(
    x1 = stats::rnorm(n_te),
    x2 = stats::rnorm(n_te)
  )

  res <- run_competition_pipeline(
    train = tr,
    test = te,
    target_col = "target",
    evaluators = "lm",
    tune_stage4 = "tabarena",
    preset = "fast",
    preset_overrides = list(
      mbo_iters = 1L,
      mbo_init_design = 2L
    ),
    cv_folds = 2L,
    threads = 1L,
    seed = 123L,
    verbose = FALSE
  )

  expect_s3_class(res, "evo_competition_run")
  expect_equal(res$tune_stage4, "tabarena")
  expect_equal(res$stage4_evaluators[["lm"]], "lm_tabarena")
  expect_true(!is.null(res$stage4_recipes[["lm"]]$best_individual$best_params))
  expect_length(res$predictions, n_te)
  expect_true(all(is.finite(res$predictions)))

  # S3 presentation checks
  summ <- summary(res)
  expect_s3_class(summ, "summary_evo_competition_run")
  expect_equal(summ$tune_stage4, "tabarena")
  expect_equal(summ$stage4_table$Evaluator, "lm_tabarena")

  out_p <- utils::capture.output(print(res))
  expect_true(any(grepl("Stage4 Tuning: tabarena", out_p)))

  out_s <- utils::capture.output(print(summ))
  expect_true(any(grepl("Tuning: tabarena", out_s)))
  expect_true(any(grepl("lm_tabarena", out_s)))
})

test_that("run_competition_pipeline preserves _mbo in Stage 2, selects Stage 3 views, and upgrades to _tabarena in Stage 4", {
  skip_if_not_installed("mlr3mbo")
  skip_if_not_installed("paradox")
  skip_if_not_installed("bbotk")
  skip_if_not_installed("glmnet")

  set.seed(303)
  n_tr <- 80L
  n_te <- 25L
  mk_df <- function(n) {
    x1 <- rnorm(n)
    x2 <- rnorm(n)
    x3 <- rnorm(n)
    data.frame(
      x1 = x1,
      x2 = x2,
      x3 = x3,
      noise = rnorm(n),
      y = 2.5 * x1 - 1.5 * x2 + 0.4 * x1 * x2 + rnorm(n, sd = 0.2)
    )
  }
  tr <- mk_df(n_tr)
  te <- mk_df(n_te)
  te$y <- NULL

  res <- run_competition_pipeline(
    train = tr,
    test = te,
    target_col = "y",
    task = "regression",
    metric = "rmse",
    evaluators = c("lm_mbo", "realmlp"),
    tune_stage4 = "tabarena",
    preset = "fast",
    preset_overrides = list(
      s2_mbo_iters = 1L,
      s2_mbo_init_design = 2L,
      mbo_iters = 1L,
      mbo_init_design = 2L,
      s2_mlp_epochs = 8L,
      s4_mlp_epochs = 12L
    ),
    supervised_stage4 = FALSE,
    cv_folds = 2L,
    threads = 1L,
    seed = 303L,
    verbose = FALSE
  )

  expect_s3_class(res, "evo_competition_run")
  expect_equal(res$islands_per_evaluator, 1L)
  expect_equal(res$stage2_island_evaluators, c("lm_mbo", "realmlp"))
  expect_equal(res$stage2_recipes[["lm_mbo"]]$evaluator, "lm_mbo")
  expect_equal(res$stage2_recipes[["realmlp"]]$evaluator, "realmlp")
  expect_true(is.list(res$stage3_views))
  expect_equal(names(res$stage3_views), c("lm_mbo", "realmlp"))
  expect_equal(names(res$stage3_view_types), c("lm_mbo", "realmlp"))
  expect_true(all(res$stage3_view_types %in% c("raw", "own", "mega", "mega_pruned")))
  for (ev in c("lm_mbo", "realmlp")) {
    s4_feats <- extract_individual_features(res$stage4_recipes[[ev]]$best_individual, target_col = "y", unique = TRUE)
    expect_true(all(s4_feats %in% res$stage3_views[[ev]]$cols))
  }
  expect_equal(res$stage4_evaluators, c(lm_mbo = "lm_tabarena", realmlp = "realmlp_tabarena"))
  expect_s3_class(res$final_model, "evo_ensemble")
  expect_length(res$predictions, n_te)
  expect_true(all(is.finite(res$predictions)))
})

test_that("run_competition_pipeline supports islands_per_evaluator for intra- and inter-evaluator Stage 2 cross-pollination", {
  skip_if_not_installed("mlr3mbo")
  skip_if_not_installed("paradox")
  skip_if_not_installed("bbotk")
  skip_if_not_installed("glmnet")

  expect_equal(.competition_preset_config("fast")$islands_per_evaluator, 1L)
  expect_equal(.competition_preset_config("standard")$islands_per_evaluator, 2L)
  expect_equal(.competition_preset_config("max")$islands_per_evaluator, 3L)

  set.seed(404)
  n_tr <- 70L
  n_te <- 20L
  mk_df <- function(n) {
    x1 <- rnorm(n)
    x2 <- rnorm(n)
    x3 <- rnorm(n)
    data.frame(
      x1 = x1,
      x2 = x2,
      x3 = x3,
      y = 2.0 * x1 - 1.1 * x2 + 0.5 * x1 * x3 + rnorm(n, sd = 0.2)
    )
  }
  tr <- mk_df(n_tr)
  te <- mk_df(n_te)
  te$y <- NULL

  res <- run_competition_pipeline(
    train = tr,
    test = te,
    target_col = "y",
    task = "regression",
    metric = "rmse",
    evaluators = c("lm_mbo", "realmlp"),
    islands_per_evaluator = 2L,
    tune_stage4 = "tabarena",
    preset = "fast",
    preset_overrides = list(
      s2_gen = 2L,
      s2_pop = 3L,
      s2_mbo_iters = 1L,
      s2_mbo_init_design = 2L,
      mbo_iters = 1L,
      mbo_init_design = 2L,
      s2_mlp_epochs = 8L,
      s4_mlp_epochs = 10L
    ),
    supervised_stage4 = FALSE,
    cv_folds = 2L,
    threads = 1L,
    seed = 404L,
    verbose = FALSE
  )

  expect_s3_class(res, "evo_competition_run")
  expect_equal(res$islands_per_evaluator, 2L)
  expect_equal(res$stage2_island_evaluators, c("lm_mbo", "lm_mbo", "realmlp", "realmlp"))
  expect_length(res$stage2_recipes[["lm_mbo"]]$island_bests, 2L)
  expect_length(res$stage2_recipes[["realmlp"]]$island_bests, 2L)
  expect_true(all(vapply(res$stage2_recipes[["lm_mbo"]]$island_bests, function(ind) ind$evaluator == "lm_mbo", logical(1L))))
  expect_true(all(vapply(res$stage2_recipes[["realmlp"]]$island_bests, function(ind) ind$evaluator == "realmlp", logical(1L))))
  expect_s3_class(res$scout_ensemble, "evo_ensemble")
  expect_equal(res$stage4_evaluators, c(lm_mbo = "lm_tabarena", realmlp = "realmlp_tabarena"))
  expect_length(res$predictions, n_te)
  expect_true(all(is.finite(res$predictions)))
})

test_that("run_competition_pipeline uses MetaCV across multi-evaluator islands for n >= 1000 and keeps Stage 3 mega-matrix leak-free under supervised_stage4 = TRUE", {
  skip_if_not_installed("glmnet")
  skip_if_not_installed("lightgbm")

  set.seed(505)
  n_tr <- 1020L
  n_te <- 25L
  cats <- paste0("grp_", seq_len(6L))
  cat_eff <- stats::setNames(seq(-1.5, 1.5, length.out = 6L), cats)
  mk_df <- function(n) {
    c1 <- sample(cats, n, replace = TRUE)
    x1 <- stats::rnorm(n)
    x2 <- stats::rnorm(n)
    data.frame(
      x1 = x1,
      x2 = x2,
      grp = c1,
      y = as.integer(stats::rbinom(n, 1L, stats::plogis(cat_eff[c1] + 0.8 * x1 - 0.5 * x2)))
    )
  }
  tr <- mk_df(n_tr)
  te <- mk_df(n_te)
  te$y <- NULL

  res_mc <- run_competition_pipeline(
    train = tr,
    test = te,
    target_col = "y",
    task = "classification",
    metric = "auc",
    evaluators = c("lm", "lightgbm"),
    islands_per_evaluator = 1L,
    preset = "fast",
    preset_overrides = list(s2_gen = 1L, s2_pop = 3L),
    supervised_stage4 = TRUE,
    cv_folds = 3L,
    threads = 1L,
    seed = 505L,
    verbose = FALSE
  )

  expect_s3_class(res_mc, "evo_competition_run")
  expect_equal(res_mc$stage2_recipes[["lm"]]$evaluation_strategy, "metacv")
  expect_equal(res_mc$stage2_recipes[["lightgbm"]]$evaluation_strategy, "metacv")
  expect_true(is.list(res_mc$stage3_supervised_recipes))
  expect_equal(names(res_mc$stage3_supervised_recipes), c("lm", "lightgbm"))

  # Any discovered supervised genes must never be materialized statically in train_mega or test_mega
  all_sup_outs <- unlist(lapply(res_mc$stage3_supervised_recipes, function(gl) {
    vapply(gl, function(g) g$output_col, character(1L))
  }))
  if (length(all_sup_outs) > 0L) {
    expect_false(any(all_sup_outs %in% names(res_mc$train_mega)))
    expect_false(any(all_sup_outs %in% names(res_mc$test_mega)))
  }
  expect_length(res_mc$predictions, n_te)
  expect_true(all(is.finite(res_mc$predictions)))
})

test_that("Stage 3 View Tournament prunes redundant supervised seed genes cleanly and supports penalty='none'", {
  skip_if_not_installed("lightgbm")
  skip_if_not_installed("glmnet")

  set.seed(606)
  n_tr <- 160L
  n_te <- 30L
  cats <- paste0("lvl_", seq_len(6L))
  cat_eff <- stats::setNames(seq(-1.5, 1.5, length.out = 6L), cats)
  tr_cat <- sample(cats, n_tr, replace = TRUE)
  te_cat <- sample(cats, n_te, replace = TRUE)
  tr_x1 <- stats::rnorm(n_tr)
  te_x1 <- stats::rnorm(n_te)
  tr_x2 <- stats::rnorm(n_tr)
  te_x2 <- stats::rnorm(n_te)

  train_dt <- data.table::data.table(
    x1 = tr_x1,
    x2 = tr_x2,
    cat1 = tr_cat,
    y = as.integer(stats::rbinom(n_tr, 1L, stats::plogis(cat_eff[tr_cat] + 0.6 * tr_x1 - 0.4 * tr_x2)))
  )
  test_dt <- data.table::data.table(x1 = te_x1, x2 = te_x2, cat1 = te_cat)

  # Redundant supervised seed genes should be pruned per-fold in Stage 3 View Tournament instead of returning -Inf
  g_te1 <- create_gene("target_encode", "cat1")
  g_te1$params$smoothing <- 5
  g_te1$output_col <- "te_seed_1"
  g_te2 <- create_gene("target_encode", "cat1")
  g_te2$params$smoothing <- 10
  g_te2$output_col <- "te_seed_2"

  cfg_fast <- .competition_preset_config("fast")
  ind_base <- create_individual(
    genes = list(),
    numeric_cols = c("x1", "x2"),
    categorical_cols = "cat1",
    all_numeric_cols = c("x1", "x2"),
    all_categorical_cols = "cat1"
  )
  mock_rec <- list(best_individual = ind_base, island_bests = list(ind_base), target_col = "y")
  vt <- .select_stage3_views(
    train_mega = train_dt,
    stage2_recipes = list(lightgbm_rf = mock_rec),
    scout_ens = NULL,
    active_evaluators = "lightgbm_rf",
    target_col = "y",
    task = "classification",
    metric = "ts_refinement",
    cv_folds = 3L,
    cv_strategy = "random",
    group_col = NULL,
    time_col = NULL,
    max_search_rows = 200L,
    adv_weights = NULL,
    target_transform = "none",
    cfg = cfg_fast,
    evaluator_args = list(),
    threads = 1L,
    seed = 606L,
    verbose = FALSE,
    sup_seed_genes = list(lightgbm_rf = list(g_te1, g_te2)),
    sup_input_cols = list(lightgbm_rf = "cat1")
  )
  expect_true(is.finite(vt$views[["lightgbm_rf"]]$scores$own))
  expect_true(is.finite(vt$views[["lightgbm_rf"]]$scores$mega))

  # complexity_penalty = "none" and sd_penalty = "none" work in evolve_features and evaluate_fitness
  ind_pen <- evaluate_fitness(
    ind_base, train_dt, "y",
    task = "classification", evaluator = "lm",
    complexity_penalty = "none", sd_penalty = "none", threads = 1L
  )
  expect_equal(ind_pen$penalty, 0.0)
  expect_equal(ind_pen$sd_penalty_val, 0.0)
  expect_equal(ind_pen$fitness, ind_pen$raw_fitness)

  rec_none <- evolve_features(
    data = train_dt,
    target_col = "y",
    task = "classification",
    evaluator = "lm",
    generations = 1L,
    pop_size = 3L,
    cv_folds = 2L,
    complexity_penalty = "none",
    sd_penalty = "none",
    threads = 1L,
    seed = 606L,
    verbose = FALSE
  )
  expect_equal(rec_none$best_individual$penalty, 0.0)
  expect_equal(rec_none$best_individual$fitness, rec_none$best_individual$raw_fitness)

  # complexity_penalty = "none" and sd_penalty = "none" work in run_competition_pipeline
  pipe_none <- run_competition_pipeline(
    train = train_dt,
    test = test_dt,
    target_col = "y",
    task = "classification",
    evaluators = "lm",
    islands_per_evaluator = 1L,
    preset = "fast",
    preset_overrides = list(islands = 1L, s2_gen = 1L, s2_pop = 2L),
    complexity_penalty = "none",
    sd_penalty = "none",
    cv_folds = 2L,
    threads = 1L,
    seed = 606L,
    verbose = FALSE
  )
  expect_s3_class(pipe_none, "evo_competition_run")
  expect_equal(pipe_none$stage2_recipes[["lm"]]$best_individual$penalty, 0.0)
  expect_equal(
    pipe_none$stage2_recipes[["lm"]]$best_individual$fitness,
    pipe_none$stage2_recipes[["lm"]]$best_individual$raw_fitness
  )
  expect_length(pipe_none$predictions, n_te)
  expect_true(all(is.finite(pipe_none$predictions)))
})

test_that("train_final_model = FALSE and train_models = FALSE skip throwaway Stage 2 and Stage 3 model fits", {
  skip_if_not_installed("glmnet")
  skip_if_not_installed("lightgbm")

  set.seed(717)
  n_tr <- 120L
  n_te <- 25L
  mk_df <- function(n) {
    x1 <- stats::rnorm(n)
    x2 <- stats::rnorm(n)
    x3 <- stats::rnorm(n)
    data.table::data.table(
      x1 = x1,
      x2 = x2,
      x3 = x3,
      y = as.integer(stats::rbinom(n, 1L, stats::plogis(0.8 * x1 - 0.6 * x2 + 0.3 * x3)))
    )
  }
  train_dt <- mk_df(n_tr)
  test_dt <- mk_df(n_te)[, .(x1, x2, x3)]

  # 1. Standalone evolve_features(..., train_final_model = FALSE)
  rec_nomod <- evolve_features(
    data = train_dt,
    target_col = "y",
    task = "classification",
    evaluator = "lm",
    islands = 2L,
    generations = 1L,
    pop_size = 3L,
    cv_folds = 2L,
    holdout_frac = 0.1,
    bag_folds = TRUE,
    train_final_model = FALSE,
    threads = 1L,
    seed = 717L,
    verbose = FALSE
  )
  expect_null(rec_nomod$best_model)
  expect_null(rec_nomod$fold_models)
  feat_rec <- stats::predict(rec_nomod, newdata = test_dt)
  expect_equal(nrow(feat_rec), n_te)
  expect_error(predict_model(rec_nomod, newdata = test_dt), "No model was trained")

  # 2. Standalone ensemble_islands(..., train_models = FALSE)
  ens_nomod <- ensemble_islands(
    recipe = rec_nomod,
    data = train_dt,
    target_col = "y",
    method = "equal",
    train_models = FALSE,
    threads = 1L,
    verbose = FALSE
  )
  expect_length(ens_nomod$active_models, 0L)
  expect_null(ens_nomod$active_fold_models)
  feat_ens <- stats::predict(ens_nomod, newdata = test_dt)
  expect_equal(nrow(feat_ens), n_te)
  expect_error(predict_model(ens_nomod, newdata = test_dt), "No active models available")

  # 3. End-to-end run_competition_pipeline skips Stage 2 best_model and Stage 3 scout_ensemble active_models
  pipe <- run_competition_pipeline(
    train = train_dt,
    test = test_dt,
    target_col = "y",
    task = "classification",
    evaluators = c("lm", "lightgbm"),
    islands_per_evaluator = 1L,
    preset = "fast",
    preset_overrides = list(s2_gen = 1L, s2_pop = 2L),
    cv_folds = 2L,
    threads = 1L,
    seed = 717L,
    verbose = FALSE
  )
  expect_null(pipe$stage2_recipes[["lm"]]$best_model)
  expect_null(pipe$stage2_recipes[["lm"]]$fold_models)
  expect_null(pipe$stage2_recipes[["lightgbm"]]$best_model)
  expect_null(pipe$stage2_recipes[["lightgbm"]]$fold_models)
  expect_s3_class(pipe$scout_ensemble, "evo_ensemble")
  expect_length(pipe$scout_ensemble$active_models, 0L)
  expect_null(pipe$stage4_recipes[["lm"]]$best_model)
  expect_length(pipe$stage4_recipes[["lm"]]$fold_models, 2L)
  expect_null(pipe$stage4_recipes[["lightgbm"]]$best_model)
  expect_length(pipe$stage4_recipes[["lightgbm"]]$fold_models, 2L)
  pipe_full <- run_competition_pipeline(
    train = train_dt,
    test = test_dt,
    target_col = "y",
    task = "classification",
    evaluators = "lm",
    islands_per_evaluator = 1L,
    preset = "fast",
    preset_overrides = list(s2_gen = 1L, s2_pop = 2L),
    cv_folds = 2L,
    bag_folds = FALSE,
    threads = 1L,
    seed = 717L,
    verbose = FALSE
  )
  expect_false(is.null(pipe_full$stage4_recipes[["lm"]]$best_model))
  expect_length(pipe$predictions, n_te)
  expect_true(all(is.finite(pipe$predictions)))
})

test_that("multi-evaluator pooling runs per-island without redundant global cross-island pass", {
  skip_if_not_installed("glmnet")
  skip_if_not_installed("lightgbm")

  set.seed(818)
  n_tr <- 100L
  train_dt <- data.table::data.table(
    x1 = stats::rnorm(n_tr),
    x2 = stats::rnorm(n_tr),
    x3 = stats::rnorm(n_tr),
    y = as.integer(stats::rbinom(n_tr, 1L, 0.5))
  )

  msgs_multi <- testthat::capture_messages(
    rec_multi <- evolve_features(
      data = train_dt,
      target_col = "y",
      task = "classification",
      evaluator = c("lm", "lightgbm"),
      islands = 2L,
      generations = 1L,
      pop_size = 3L,
      cv_folds = 2L,
      model_all_final_genes = TRUE,
      train_final_model = FALSE,
      threads = 1L,
      seed = 818L,
      verbose = TRUE
    )
  )
  all_msg_multi <- paste(msgs_multi, collapse = "\n")
  expect_true(grepl("Pooling all genes across 2 islands", all_msg_multi, fixed = TRUE))
  expect_false(grepl("Evaluating pooled features (all final genes)", all_msg_multi, fixed = TRUE))
  expect_s3_class(rec_multi, "evo_recipe")

  # Single-evaluator run still runs global cross-island pooling
  msgs_single <- testthat::capture_messages(
    rec_single <- evolve_features(
      data = train_dt,
      target_col = "y",
      task = "classification",
      evaluator = "lm",
      islands = 2L,
      generations = 1L,
      pop_size = 3L,
      cv_folds = 2L,
      model_all_final_genes = TRUE,
      train_final_model = FALSE,
      threads = 1L,
      seed = 818L,
      verbose = TRUE
    )
  )
  all_msg_single <- paste(msgs_single, collapse = "\n")
  expect_true(grepl("Evaluating pooled features (all final genes)", all_msg_single, fixed = TRUE))
  expect_s3_class(rec_single, "evo_recipe")
})

test_that("TabWeave wiring isolates control params, stages presets, and skips transient serialization", {
  skip_if_not_installed("lightgbm")
  skip_if_not_installed("xgboost")

  # Snapshot and restore any TabWeave evaluator registrations across this test
  tw_keys <- grep("^tabweave", ls(evo_evaluators, all.names = TRUE), value = TRUE)
  saved_tw <- lapply(stats::setNames(tw_keys, tw_keys), function(k) get(k, envir = evo_evaluators))
  on.exit({
    cur_tw <- grep("^tabweave", ls(evo_evaluators, all.names = TRUE), value = TRUE)
    if (length(cur_tw) > 0L) rm(list = cur_tw, envir = evo_evaluators)
    for (k in names(saved_tw)) {
      assign(k, saved_tw[[k]], envir = evo_evaluators)
    }
  }, add = TRUE)

  # 1. Helper predicates and iteration target preservation
  expect_true(evoFE:::.is_tabweave_evaluator("tabweave"))
  expect_true(evoFE:::.is_tabweave_evaluator("tabweave_v0.3"))
  expect_false(evoFE:::.is_tabweave_evaluator("lightgbm"))
  expect_false(evoFE:::.is_tabweave_evaluator("tabm"))

  it_args <- list(n_rounds = -1L, nrounds = 100L)
  expect_identical(evoFE:::apply_iteration_target(it_args, 250L, "tabweave"), it_args)
  expect_identical(evoFE:::apply_iteration_target(it_args, 250L, "tabweave_v0.5"), it_args)

  # 2. Control-parameter isolation: TabWeave kwargs must never warn/leak in tree evaluators
  set.seed(11)
  x_ctl <- matrix(stats::rnorm(60L * 4L), nrow = 60L, ncol = 4L)
  colnames(x_ctl) <- paste0("f", 1:4)
  y_ctl <- as.integer(x_ctl[, 1L] > 0)
  for (tree_ev in c("lightgbm", "xgboost")) {
    expect_no_warning(
      fit_ctl <- train_model(
        x_ctl, y_ctl,
        task = "classification",
        evaluator = tree_ev,
        nrounds = 10L,
        threads = 1L,
        verbose = FALSE,
        tree_lr = 0.05,
        trunk_lr = 0.01,
        lambda_level = 2.0,
        colsample = 0.8,
        min_child_cnt = 10L,
        enable_regime_gain = 1L,
        regime_alpha = 0.4,
        tabweave_stage = 3L,
        stage = 3L,
        tabweave_seed = 99L,
        tabweave_verbose = 0L,
        use_ts_refinement = 1L,
        serializable = FALSE
      )
    )
    expect_true(!is.null(fit_ctl$model))
  }

  # 3. Mock TabWeave + mock tuned wrapper for .evaluator_stage_args() and full pipeline dispatch
  calls_log <- new.env(parent = emptyenv())
  calls_log$records <- list()

  tw_mock_train <- function(x_train, y_train, x_val = NULL, task = "classification",
                            threads = 1L, num_class = NULL, nrounds = 50L, ...) {
    extra <- list(...)
    calls_log$records[[length(calls_log$records) + 1L]] <- list(
      n_tr = nrow(x_train),
      has_val = !is.null(x_val),
      tabweave_stage = extra$tabweave_stage,
      stage = extra$stage,
      preset = extra$preset,
      n_rounds = extra$n_rounds,
      serializable = extra$serializable
    )
    val_p <- if (!is.null(x_val)) {
      stats::plogis(0.3 * x_val[, 1L])
    } else {
      NULL
    }
    list(
      model = list(coef = mean(y_train), serialized = !isFALSE(extra$serializable)),
      predictions = val_p,
      importances = stats::setNames(rep(1.0, ncol(x_train)), colnames(x_train))
    )
  }
  tw_mock_pred <- function(model, x_new, task = "classification", ...) {
    rep(stats::plogis(model$coef), nrow(x_new))
  }
  tw_traits <- list(is_tree = FALSE, iteration_param = NULL, scale_iterations_with_data = FALSE)
  register_evaluator("tabweave", train_func = tw_mock_train, predict_func = tw_mock_pred, traits = tw_traits)
  register_evaluator("tabweave_v0.4", train_func = tw_mock_train, predict_func = tw_mock_pred, traits = tw_traits)
  register_evaluator(
    "tabweave_tabarena",
    train_func = tw_mock_train,
    predict_func = tw_mock_pred,
    base_evaluator = "tabweave",
    traits = tw_traits
  )

  expect_true(evoFE:::.is_tabweave_evaluator("tabweave_tabarena"))
  expect_false(evoFE:::.evaluator_scales_iterations("tabweave"))
  expect_false(evoFE:::.evaluator_scales_iterations("tabweave_tabarena"))

  cfg_fast <- .competition_preset_config("fast")
  cfg_std <- .competition_preset_config("standard")
  cfg_max <- .competition_preset_config("max")

  s2_fast <- .evaluator_stage_args("tabweave", stage = 2L, cfg = cfg_fast, n_rows = 200L)
  expect_equal(s2_fast$tabweave_stage, 5L)
  expect_equal(s2_fast$preset, "balanced")
  expect_null(s2_fast$n_rounds)
  expect_false(s2_fast$serializable)

  s2_std <- .evaluator_stage_args("tabweave", stage = 2L, cfg = cfg_std, n_rows = 200L)
  expect_equal(s2_std$tabweave_stage, 5L)
  expect_equal(s2_std$preset, "balanced")
  expect_null(s2_std$n_rounds)
  expect_false(s2_std$serializable)

  s2_max <- .evaluator_stage_args("tabweave", stage = 2L, cfg = cfg_max, n_rows = 200L)
  expect_equal(s2_max$tabweave_stage, 5L)
  expect_equal(s2_max$preset, "balanced")
  expect_null(s2_max$n_rounds)
  expect_false(s2_max$serializable)

  s4_untuned <- .evaluator_stage_args("tabweave", stage = 4L, cfg = cfg_std, n_rows = 200L)
  expect_equal(s4_untuned$tabweave_stage, 5L)
  expect_equal(s4_untuned$preset, "balanced")
  expect_null(s4_untuned$nrounds)
  expect_null(s4_untuned$n_rounds)
  expect_null(s4_untuned$learning_rate)
  expect_null(s4_untuned$early_stopping_rounds)

  s4_fast <- .evaluator_stage_args("tabweave", stage = 4L, cfg = cfg_fast, n_rows = 200L)
  expect_equal(s4_fast$tabweave_stage, 5L)
  expect_equal(s4_fast$preset, "balanced")
  expect_null(s4_fast$n_rounds)

  s4_max <- .evaluator_stage_args("tabweave", stage = 4L, cfg = cfg_max, n_rows = 200L)
  expect_equal(s4_max$tabweave_stage, 5L)
  expect_equal(s4_max$preset, "best")

  s4_fixed <- .evaluator_stage_args("tabweave_v0.4", stage = 4L, cfg = cfg_std, n_rows = 200L)
  expect_null(s4_fixed$tabweave_stage)
  expect_equal(s4_fixed$preset, "balanced")

  s4_ta <- .evaluator_stage_args("tabweave_tabarena", stage = 4L, cfg = cfg_std, n_rows = 200L)
  expect_equal(s4_ta$tabweave_stage, 5L)
  expect_equal(s4_ta$preset, "balanced")
  expect_equal(s4_ta$mbo_iters, cfg_std$mbo_iters)
  expect_equal(s4_ta$mbo_init_design, cfg_std$mbo_init_design)

  # Standalone GLT stage predicate & Stage 2/4 args
  glt_keys <- grep("^glt", ls(evo_evaluators, all.names = TRUE), value = TRUE)
  snap_glt <- mget(glt_keys, envir = evo_evaluators)
  on.exit({
    cur_glt <- grep("^glt", ls(evo_evaluators, all.names = TRUE), value = TRUE)
    if (length(cur_glt) > 0L) rm(list = cur_glt, envir = evo_evaluators)
    for (nm in names(snap_glt)) assign(nm, snap_glt[[nm]], envir = evo_evaluators)
  }, add = TRUE)
  register_evaluator("glt", train_func = tw_mock_train, predict_func = tw_mock_pred, traits = tw_traits)
  expect_true(evoFE:::.is_glt_evaluator("glt"))
  expect_false(evoFE:::.is_glt_evaluator("tabweave"))
  expect_identical(evoFE:::apply_iteration_target(it_args, 250L, "glt"), it_args)
  glt_s2 <- .evaluator_stage_args("glt", stage = 2L, cfg = cfg_fast, n_rows = 200L)
  expect_equal(glt_s2$preset, "balanced")
  expect_false(glt_s2$serializable)
  expect_null(glt_s2$nrounds)
  expect_null(glt_s2$learning_rate)
  glt_s4 <- .evaluator_stage_args("glt", stage = 4L, cfg = cfg_max, n_rows = 200L)
  expect_equal(glt_s4$preset, "best")
  expect_null(glt_s4$nrounds)
  expect_null(glt_s4$learning_rate)

  s4_cust <- .evaluator_stage_args(
    "tabweave", stage = 4L, cfg = cfg_std, n_rows = 200L,
    custom_evaluator_args = list(tabweave = list(stage = 4L))
  )
  expect_equal(s4_cust$stage, 4L)
  expect_null(s4_cust$tabweave_stage)

  # Full mock pipeline run checking transient serializable=FALSE in Stage 2/3 vs retained Stage 4
  set.seed(404)
  n_tr <- 90L
  n_te <- 24L
  mk_df <- function(n) {
    x1 <- stats::rnorm(n)
    x2 <- stats::rnorm(n)
    data.table::data.table(x1 = x1, x2 = x2)
  }
  tr_mock <- mk_df(n_tr)
  tr_mock[, target := as.integer(stats::rbinom(.N, 1L, stats::plogis(1.1 * x1 - 0.7 * x2)))]
  te_mock <- mk_df(n_te)

  expect_no_warning(
    res_mock <- run_competition_pipeline(
      train = tr_mock,
      test = te_mock,
      target_col = "target",
      task = "classification",
      preset = "fast",
      preset_overrides = list(s2_gen = 1L, s2_pop = 2L),
      evaluators = c("lightgbm", "tabweave"),
      cv_folds = 3L,
      bag_folds = TRUE,
      threads = 1L,
      seed = 77L,
      verbose = FALSE
    )
  )
  expect_s3_class(res_mock, "evo_competition_run")
  expect_length(res_mock$predictions, n_te)

  s23_calls <- Filter(function(r) isFALSE(r$serializable), calls_log$records)
  s4_calls <- Filter(function(r) !isFALSE(r$serializable), calls_log$records)
  expect_gt(length(s23_calls), 0L)
  expect_gt(length(s4_calls), 0L)
  expect_true(all(vapply(s23_calls, function(r) identical(r$tabweave_stage, 5L) && identical(r$preset, "balanced") && is.null(r$n_rounds), logical(1L))))
  expect_true(all(vapply(s4_calls, function(r) identical(r$tabweave_stage, 5L) && identical(r$preset, "balanced") && is.null(r$n_rounds), logical(1L))))

  # 4. Conditional live integration with sibling ../XGMLP TabWeave repo
  tw_root <- Sys.getenv(
    "TABWEAVE_ROOT",
    unset = normalizePath(file.path(testthat::test_path(), "..", "..", "..", "XGMLP"), mustWork = FALSE)
  )
  tw_r_script <- file.path(tw_root, "bindings", "r", "tabweave.R")
  tw_lib_candidates <- c(
    file.path(tw_root, "build", "libtabweave.dylib"),
    file.path(tw_root, "build", "libtabweave.so"),
    file.path(tw_root, "build", "tabweave.dll")
  )
  skip_if_not(file.exists(tw_r_script) && any(file.exists(tw_lib_candidates)),
              "Built sibling ../XGMLP TabWeave repository not found.")

  old_tw_root <- Sys.getenv("TABWEAVE_ROOT", unset = NA_character_)
  Sys.setenv(TABWEAVE_ROOT = tw_root)
  on.exit({
    if (is.na(old_tw_root)) Sys.unsetenv("TABWEAVE_ROOT") else Sys.setenv(TABWEAVE_ROOT = old_tw_root)
  }, add = TRUE)

  tw_env <- new.env(parent = globalenv())
  source(tw_r_script, local = tw_env)
  tw_env$register_tabweave_evaluator()

  expect_true(has_evaluator("tabweave"))
  expect_true(has_evaluator("tabweave_tabarena"))
  expect_true(evoFE:::.is_tabweave_evaluator("tabweave_tabarena"))

  res_live <- run_competition_pipeline(
    train = tr_mock,
    test = te_mock,
    target_col = "target",
    task = "classification",
    preset = "fast",
    preset_overrides = list(s2_gen = 1L, s2_pop = 2L, s2_nrounds = 40L),
    evaluators = c("lightgbm", "tabweave"),
    cv_folds = 3L,
    bag_folds = TRUE,
    threads = 1L,
    seed = 88L,
    verbose = FALSE
  )
  expect_s3_class(res_live, "evo_competition_run")
  expect_length(res_live$predictions, n_te)
  expect_true(all(is.finite(res_live$predictions)))
  expect_true(all(res_live$predictions >= 0 & res_live$predictions <= 1))

  rds_path <- tempfile(fileext = ".rds")
  on.exit(unlink(rds_path), add = TRUE)
  saveRDS(res_live$final_model, rds_path)
  reloaded_model <- readRDS(rds_path)
  reloaded_preds <- predict_model(reloaded_model, res_live$test_mega, bag_folds = TRUE, threads = 1L)
  expect_equal(reloaded_preds, res_live$predictions, tolerance = 1e-12)
})

test_that("transductive Stage 3, external_oof stacking, fold_ids export, and glm_lgb work in competition pipeline", {
  skip_if_not_installed("lightgbm")
  skip_if_not_installed("glmnet")

  set.seed(707)
  n_tr <- 100L
  n_te <- 30L
  mk_df <- function(n) {
    x1 <- stats::rnorm(n)
    x2 <- stats::rnorm(n)
    data.frame(
      x1 = x1,
      x2 = x2,
      c1 = factor(sample(c("A", "B", "C"), n, replace = TRUE))
    )
  }
  tr <- mk_df(n_tr)
  te <- mk_df(n_te)
  # Shifted unlabeled feature distribution on test to verify transductive mode works seamlessly
  te$x1 <- te$x1 + 1.5
  tr$target <- as.integer(tr$x1 + 0.5 * tr$x2 + (tr$c1 == "A") > 0.3)

  ext_oof <- stats::plogis(0.9 * tr$x1 + 0.4 * tr$x2)
  ext_te <- stats::plogis(0.9 * te$x1 + 0.4 * te$x2)

  res <- run_competition_pipeline(
    train = tr,
    test = te,
    target_col = "target",
    task = "classification",
    metric = "auc",
    preset = "fast",
    preset_overrides = list(s2_gen = 1L, s2_pop = 2L, s2_nrounds = 25L, s4_lgb_nrounds = 40L),
    evaluators = c("lightgbm", "glm_lgb"),
    cv_folds = 3L,
    transductive = "auto",
    external_oof = list(ext_model = list(oof = ext_oof, test = ext_te)),
    threads = 1L,
    seed = 707L,
    verbose = FALSE
  )

  expect_s3_class(res, "evo_competition_run")
  expect_true(isTRUE(res$transductive))
  expect_length(res$fold_ids, n_tr)
  expect_true("ext_model" %in% names(res$weights))
  expect_true("glm_lgb" %in% names(res$stage4_recipes))
  expect_length(res$predictions, n_te)
  expect_true(all(res$predictions >= 0 & res$predictions <= 1))

  res_no_trans <- run_competition_pipeline(
    train = tr,
    test = te,
    target_col = "target",
    task = "classification",
    metric = "auc",
    preset = "fast",
    preset_overrides = list(s2_gen = 1L, s2_pop = 2L, s2_nrounds = 25L, s4_lgb_nrounds = 40L),
    evaluators = "lightgbm",
    cv_folds = 3L,
    transductive = FALSE,
    threads = 1L,
    seed = 708L,
    verbose = FALSE
  )
  expect_false(isTRUE(res_no_trans$transductive))
})

test_that("CPU-calibrated presets scale fast < standard < max and keep bounded Stage 4 iterations", {
  cfg_f <- .competition_preset_config("fast")
  cfg_s <- .competition_preset_config("standard")
  cfg_m <- .competition_preset_config("max")

  expect_lte(cfg_f$s2_nrounds, 80L)
  expect_lt(cfg_f$s4_lgb_nrounds, cfg_s$s4_lgb_nrounds)
  expect_lt(cfg_s$s4_lgb_nrounds, cfg_m$s4_lgb_nrounds)
  expect_lte(cfg_m$s4_lgb_nrounds, 8000L)

  expect_lt(cfg_f$s4_xgb_nrounds, cfg_s$s4_xgb_nrounds)
  expect_lt(cfg_s$s4_xgb_nrounds, cfg_m$s4_xgb_nrounds)
  expect_lte(cfg_m$s4_xgb_nrounds, 6000L)

  expect_lt(cfg_f$s4_mlp_epochs, cfg_s$s4_mlp_epochs)
  expect_lt(cfg_s$s4_mlp_epochs, cfg_m$s4_mlp_epochs)
})

test_that("umap_genie batch multi-threading is reproducible and predict.evo_recipe preserves caller options", {
  skip_if_not_installed("uwot")
  skip_if_not_installed("genieclust")

  set.seed(808)
  dt <- data.table::data.table(
    x1 = stats::rnorm(60L),
    x2 = stats::rnorm(60L),
    x3 = stats::rnorm(60L),
    y = factor(rep(0:1, each = 30L))
  )
  dt_te <- data.table::data.table(
    x1 = stats::rnorm(25L),
    x2 = stats::rnorm(25L),
    x3 = stats::rnorm(25L)
  )

  g <- create_gene("umap_genie", c("x1", "x2", "x3"))
  old_th <- getOption("evoFE.threads")
  on.exit(options(evoFE.threads = old_th), add = TRUE)
  options(evoFE.threads = 2L)

  r1 <- evoFE:::with_seed(42L, apply_gene(g, data.table::copy(dt), data.table::copy(dt_te), target_col = "y", validate_genes = FALSE))
  r2 <- evoFE:::with_seed(42L, apply_gene(g, data.table::copy(dt), data.table::copy(dt_te), target_col = "y", validate_genes = FALSE))
  expect_identical(r1$train[[g$output_col]], r2$train[[g$output_col]])
  expect_identical(r1$val[[g$output_col]], r2$val[[g$output_col]])

  # Standalone predict.evo_recipe uses recipe$threads and restores caller evoFE.threads
  rec <- structure(
    list(
      best_individual = create_individual(
        genes = list(r1$gene),
        numeric_cols = c("x1", "x2", "x3"),
        all_numeric_cols = c("x1", "x2", "x3")
      ),
      target_col = "y",
      threads = 2L
    ),
    class = "evo_recipe"
  )
  options(evoFE.threads = 1L)
  seen_th <- NULL
  mock_env <- evoFE:::.resolve_predict_threads_env(rec, list())
  seen_th <- getOption("evoFE.threads")
  evoFE:::restore_core_env(mock_env)
  expect_identical(seen_th, 2L)
  expect_identical(getOption("evoFE.threads"), 1L)

  out_pred <- predict(rec, dt_te)
  expect_true(g$output_col %in% names(out_pred))
  expect_identical(getOption("evoFE.threads"), 1L)
})

test_that("glm_lgb forwards best_iteration when early stopping triggers", {
  skip_if_not_installed("lightgbm")
  skip_if_not_installed("glmnet")

  set.seed(909)
  x_tr <- matrix(stats::rnorm(120 * 4), ncol = 4); colnames(x_tr) <- paste0("x", 1:4)
  y_tr <- 2 * x_tr[, 1] + stats::rnorm(120, sd = 0.3)
  x_va <- matrix(stats::rnorm(40 * 4), ncol = 4); colnames(x_va) <- paste0("x", 1:4)
  y_va <- 2 * x_va[, 1] + stats::rnorm(40, sd = 0.3)

  fit <- evo_evaluators$glm_lgb$train_func(
    x_tr, y_tr, x_val = x_va, y_val = y_va,
    task = "regression", nrounds = 200L, early_stopping_rounds = 5L,
    learning_rate = 0.2, threads = 1L, compute_importances = FALSE
  )
  expect_true(!is.null(fit$best_iteration))
  expect_true(is.integer(fit$best_iteration) && fit$best_iteration >= 1L && fit$best_iteration <= 200L)
})

test_that(".required_tuner_packages gates only required packages per strategy", {
  expect_identical(evoFE:::.required_tuner_packages("bhbo"), "paradox")
  expect_identical(evoFE:::.required_tuner_packages("mbo"), c("mlr3mbo", "paradox", "bbotk"))
})

test_that("Stage 3 unsupervised refit populates state and responds to transductive unlabeled data", {
  withr::local_seed(911)
  n_tr <- 60L
  n_te <- 30L
  dt_tr <- data.table::data.table(
    x1 = stats::rnorm(n_tr),
    x2 = stats::rnorm(n_tr)
  )
  dt_te_base <- data.table::data.table(
    x1 = stats::rnorm(n_te),
    x2 = stats::rnorm(n_te)
  )
  dt_te_shift <- data.table::data.table(
    x1 = dt_te_base$x1 + 40.0,
    x2 = dt_te_base$x2 - 25.0
  )

  g_pca <- create_gene("pca", c("x1", "x2"))
  ind_raw <- create_individual(
    genes = list(g_pca),
    numeric_cols = c("x1", "x2"),
    all_numeric_cols = c("x1", "x2")
  )
  pool_base <- data.table::rbindlist(list(dt_tr, dt_te_base))
  pool_shift <- data.table::rbindlist(list(dt_tr, dt_te_shift))

  res_base <- apply_individual(
    evoFE:::strip_individual_state(ind_raw, keep_unsupervised = FALSE),
    data.table::copy(pool_base),
    target_col = NULL,
    full_data = data.table::copy(pool_base),
    global_unsupervised = TRUE,
    validate_genes = FALSE
  )
  res_shift <- apply_individual(
    evoFE:::strip_individual_state(ind_raw, keep_unsupervised = FALSE),
    data.table::copy(pool_shift),
    target_col = NULL,
    full_data = data.table::copy(pool_shift),
    global_unsupervised = TRUE,
    validate_genes = FALSE
  )

  st_base <- res_base$ind$genes[[1L]]$state
  st_shift <- res_shift$ind$genes[[1L]]$state
  expect_false(is.null(st_base))
  expect_false(is.null(st_shift))
  expect_gt(abs(st_shift$mu[["x1"]] - st_base$mu[["x1"]]), 5.0)
  expect_gt(stats::sd(res_base$train[[g_pca$output_col]]), 0.05)

  # End-to-end pipeline Stage 3 scout recipes never leave NULL state on stateful unsupervised genes
  tr_e2e <- data.table::copy(dt_tr)[, y := as.integer(x1 + 0.5 * x2 + stats::rnorm(n_tr, sd = 0.2) > 0)]
  pipe_trans <- run_competition_pipeline(
    train = tr_e2e, test = dt_te_shift, target_col = "y", task = "classification",
    evaluators = "lm", islands_per_evaluator = 1L, preset = "fast",
    preset_overrides = list(s2_gen = 1L, s2_pop = 3L), cv_folds = 2L,
    transductive = "all", threads = 1L, seed = 911L, verbose = FALSE
  )
  pipe_induc <- run_competition_pipeline(
    train = tr_e2e, test = dt_te_shift, target_col = "y", task = "classification",
    evaluators = "lm", islands_per_evaluator = 1L, preset = "fast",
    preset_overrides = list(s2_gen = 1L, s2_pop = 3L), cv_folds = 2L,
    transductive = "none", threads = 1L, seed = 911L, verbose = FALSE
  )
  expect_identical(pipe_trans$transductive, TRUE)
  expect_identical(pipe_induc$transductive, FALSE)
  expect_true(all(is.finite(pipe_trans$predictions)))
  expect_true(all(is.finite(pipe_induc$predictions)))
})

test_that("Stage 3 view tournament includes raw baseline and avoids overfitting noise mega views", {
  skip_if_not_installed("glmnet")
  withr::local_seed(912)
  n <- 120L
  train_mega <- data.table::data.table(
    x1 = stats::rnorm(n),
    x2 = stats::rnorm(n)
  )
  for (j in 1:8) {
    data.table::set(train_mega, j = paste0("eng_", j), value = stats::rnorm(n))
  }
  data.table::set(train_mega, j = "y", value = 3.0 * train_mega$x1 - 2.0 * train_mega$x2 + stats::rnorm(n, sd = 0.1))

  dummy_ind <- create_individual(
    genes = list(),
    numeric_cols = c("x1", "x2", paste0("eng_", 1:8)),
    all_numeric_cols = c("x1", "x2", paste0("eng_", 1:8))
  )
  dummy_rec <- structure(
    list(best_individual = dummy_ind, evaluator = "lm", task = "regression"),
    class = "evo_recipe"
  )
  cfg <- evoFE:::.competition_preset_config("fast")
  sel <- evoFE:::.select_stage3_views(
    train_mega = train_mega,
    stage2_recipes = list(lm = dummy_rec),
    scout_ens = structure(list(active_recipes = list()), class = "evo_ensemble"),
    active_evaluators = "lm",
    target_col = "y",
    task = "regression",
    metric = "rmse",
    cv_folds = 3L,
    cv_strategy = "random",
    group_col = NULL,
    time_col = NULL,
    max_search_rows = 1000L,
    adv_weights = NULL,
    target_transform = "none",
    cfg = cfg,
    evaluator_args = list(),
    threads = 1L,
    seed = 912L,
    verbose = FALSE,
    raw_cols = c("x1", "x2")
  )
  expect_equal(sel$view_types[["lm"]], "raw")
  expect_setequal(sel$views[["lm"]]$cols, c("x1", "x2"))
})

test_that("run_competition_pipeline honors canonical fold_ids, stage5_method = 'auto', and BHBO stage4_portfolio_k", {
  skip_if_not_installed("paradox")
  skip_if_not_installed("glmnet")
  skip_if_not_installed("lightgbm")
  withr::local_seed(913)

  n_tr <- 80L
  n_te <- 20L
  tr_dt <- data.table::data.table(
    x1 = stats::rnorm(n_tr),
    x2 = stats::rnorm(n_tr),
    x3 = stats::rnorm(n_tr)
  )
  tr_dt[, y := as.integer(1.4 * x1 - 1.1 * x2 + 0.6 * x1 * x3 + stats::rnorm(n_tr, sd = 0.3) > 0)]
  te_dt <- data.table::data.table(
    x1 = stats::rnorm(n_te),
    x2 = stats::rnorm(n_te),
    x3 = stats::rnorm(n_te)
  )

  # Balanced explicit 2-fold assignment
  custom_folds <- integer(n_tr)
  idx0 <- which(tr_dt$y == 0L)
  idx1 <- which(tr_dt$y == 1L)
  custom_folds[idx0] <- rep(1:2, length.out = length(idx0))
  custom_folds[idx1] <- rep(2:1, length.out = length(idx1))

  res <- run_competition_pipeline(
    train = tr_dt,
    test = te_dt,
    target_col = "y",
    task = "classification",
    metric = "logloss",
    evaluators = c("lm", "lightgbm"),
    islands_per_evaluator = 1L,
    tune_stage4 = "mbo",
    stage5_method = "auto",
    stage4_portfolio_k = 2L,
    preset = "fast",
    preset_overrides = list(
      s2_gen = 1L, s2_pop = 2L,
      mbo_iters = 2L, mbo_init_design = 3L,
      s4_lgb_nrounds = 25L
    ),
    cv_folds = 2L,
    fold_ids = custom_folds,
    threads = 1L,
    seed = 913L,
    verbose = FALSE
  )

  expect_s3_class(res, "evo_competition_run")
  expect_identical(res$fold_ids, custom_folds)
  expect_identical(res$stage4_recipes[["lm"]]$fold_ids, custom_folds)
  expect_identical(res$stage4_recipes[["lightgbm"]]$fold_ids, custom_folds)
  expect_true(is.data.frame(res$stage5_selection_table))
  expect_gte(nrow(res$stage5_selection_table), 2L)
  expect_s3_class(res$final_model, "evo_ensemble")
  expect_length(res$predictions, n_te)
  expect_true(all(is.finite(res$predictions) & res$predictions >= 0 & res$predictions <= 1))
})

test_that("umap and umap_genie use dedup fast path on training rows and deduplicate test transforms", {
  skip_if_not_installed("uwot")
  skip_if_not_installed("genieclust")
  withr::local_seed(914)

  # 30 unique rows repeated 3x = 90 rows with heavy duplicates
  base_u <- data.table::data.table(
    x1 = stats::rnorm(30L),
    x2 = stats::rnorm(30L),
    x3 = stats::rnorm(30L)
  )
  dt_tr <- base_u[rep(seq_len(30L), each = 3L)]
  base_te <- data.table::data.table(
    x1 = stats::rnorm(12L),
    x2 = stats::rnorm(12L),
    x3 = stats::rnorm(12L)
  )
  dt_te <- base_te[rep(seq_len(12L), each = 4L)]

  old_v <- getOption("evoFE.verbose")
  old_th <- getOption("evoFE.threads")
  on.exit(options(evoFE.verbose = old_v, evoFE.threads = old_th), add = TRUE)
  options(evoFE.verbose = TRUE, evoFE.threads = 1L)

  # 1. UMAP
  g_u <- create_gene("umap", c("x1", "x2", "x3"))
  st_u <- evo_transformers$umap$fit_func(dt_tr, g_u)
  expect_true(isTRUE(st_u$valid))
  expect_equal(nrow(st_u$x_train), 30L)
  expect_length(st_u$fit_inv_idx, 90L)

  msgs_tr <- testthat::capture_messages(
    p_tr <- evo_transformers$umap$apply_func(dt_tr, g_u, state = st_u)
  )
  expect_true(any(grepl("Fast Path", msgs_tr, fixed = TRUE)))
  expect_false(any(grepl("Transform:", msgs_tr, fixed = TRUE)))
  expect_length(p_tr, 90L)
  # Repeated identical rows must get identical coordinates
  expect_identical(p_tr[1L], p_tr[2L])
  expect_identical(p_tr[2L], p_tr[3L])

  msgs_te <- testthat::capture_messages(
    p_te <- evo_transformers$umap$apply_func(dt_te, g_u, state = st_u)
  )
  expect_true(any(grepl("12 unique / 48 rows", msgs_te, fixed = TRUE)))
  expect_length(p_te, 48L)
  expect_identical(p_te[1L], p_te[2L])
  expect_identical(p_te[1L], p_te[4L])

  # 2. UMAP-Genie
  g_ug <- create_gene("umap_genie", c("x1", "x2", "x3"))
  st_ug <- evo_transformers$umap_genie$fit_func(dt_tr, g_ug)
  expect_true(isTRUE(st_ug$valid))
  expect_length(st_ug$fit_inv_idx, 90L)

  msgs_ug_tr <- testthat::capture_messages(
    p_ug_tr <- evo_transformers$umap_genie$apply_func(dt_tr, g_ug, state = st_ug)
  )
  expect_true(any(grepl("Fast Path", msgs_ug_tr, fixed = TRUE)))
  expect_length(p_ug_tr, 90L)
  expect_identical(p_ug_tr[1L], p_ug_tr[2L])

  msgs_ug_te <- testthat::capture_messages(
    p_ug_te <- evo_transformers$umap_genie$apply_func(dt_te, g_ug, state = st_ug)
  )
  expect_true(any(grepl("12 unique / 48 rows", msgs_ug_te, fixed = TRUE)))
  expect_length(p_ug_te, 48L)
  expect_identical(p_ug_te[1L], p_ug_te[4L])

  # 3. strip_individual_state preserves fitted stochastic UMAP state while stripping deterministic PCA
  g_pca <- create_gene("pca", c("x1", "x2", "x3"))
  st_pca <- evo_transformers$pca$fit_func(dt_tr, g_pca)
  g_u_fit <- g_u; g_u_fit$state <- st_u
  g_pca_fit <- g_pca; g_pca_fit$state <- st_pca
  ind_mix <- create_individual(
    genes = list(g_u_fit, g_pca_fit),
    numeric_cols = c("x1", "x2", "x3"),
    all_numeric_cols = c("x1", "x2", "x3")
  )
  ind_s3 <- evoFE:::strip_individual_state(
    ind_mix,
    keep_unsupervised = FALSE,
    preserve_transformers = c("umap", "umap_genie", "umap_lumbermark")
  )
  expect_identical(ind_s3$genes[[1L]]$state$training_embedding, st_u$training_embedding)
  expect_null(ind_s3$genes[[2L]]$state)
})

test_that("Phase 1: metric-aware target transform, constant hygiene, nonlinear drift, and MetaCV headroom selection work", {
  # 1. Metric-aware .resolve_target_transform
  y_mild <- seq(1, 100) # low skew (< 1.5), non-negative
  expect_equal(evoFE:::.resolve_target_transform(y_mild, "regression", "auto", metric = "rmsle"), "log1p")
  expect_equal(evoFE:::.resolve_target_transform(y_mild, "regression", "auto", metric = "rmse"), "none")
  y_skew_ord <- c(rep(0, 60), rep(1, 20), rep(2, 10), rep(3, 5), rep(4, 5))
  expect_equal(evoFE:::.resolve_target_transform(y_skew_ord, "regression", "auto", metric = "qwk"), "none")

  # 2. Nonlinear variance-shift adversarial detection
  withr::local_seed(1101)
  n_adv <- 400L
  tr_v <- data.table::data.table(x1 = stats::rnorm(n_adv, 0, 1), x2 = stats::rnorm(n_adv))
  te_v <- data.table::data.table(x1 = stats::rnorm(n_adv, 0, 4), x2 = stats::rnorm(n_adv))
  adv_v <- compute_adversarial_weights(tr_v, te_v)
  expect_gt(adv_v$adversarial_auc, 0.70)
  expect_gt(adv_v$feature_auc[["x1"]], 0.70)

  # 3. Stage 2 MetaCV champion selection prefers headroom/improvement over easier raw fold
  inds_mock <- list(list(id = 1L), list(id = 2L))
  # Island 1 had easier fold (raw fitness -10, gain +1, headroom 0.05)
  # Island 2 had harder fold (raw fitness -20, gain +8, headroom 0.30)
  pick_mc <- evoFE:::.pick_stage2_evaluator_champion(
    ev_inds = inds_mock,
    ev_fits = c(-10, -20),
    ev_headroom = c(0.05, 0.30),
    ev_impr = c(1, 8),
    use_metacv = TRUE
  )
  expect_equal(pick_mc, 2L)
  pick_cv <- evoFE:::.pick_stage2_evaluator_champion(
    ev_inds = inds_mock,
    ev_fits = c(-10, -20),
    ev_headroom = c(0.05, 0.30),
    ev_impr = c(1, 8),
    use_metacv = FALSE
  )
  expect_equal(pick_cv, 1L)
})

test_that("Phase 2: Stage 3 Mega-Matrix hygiene prunes constant/collinear engineered cols and confirms finalists on 2 folds", {
  withr::local_seed(1102)
  n <- 120L
  x1 <- stats::rnorm(n)
  x2 <- stats::rnorm(n)
  tr_m <- data.table::data.table(
    x1 = x1,
    x2 = x2,
    eng_const = rep(5.0, n),
    eng_dup = 2.0 * x1 + 1.0,
    eng_good = x1 * x2
  )
  te_m <- data.table::data.table(
    x1 = stats::rnorm(30L),
    x2 = stats::rnorm(30L),
    eng_const = rep(5.0, 30L),
    eng_dup = stats::rnorm(30L),
    eng_good = stats::rnorm(30L)
  )
  hyg <- evoFE:::.prune_mega_matrix_hygiene(tr_m, te_m, protected_cols = c("x1", "x2"))
  expect_true("eng_const" %in% hyg$dropped_const)
  expect_true("eng_dup" %in% hyg$dropped_collinear)
  expect_true(all(c("x1", "x2", "eng_good") %in% names(hyg$train_mega)))
  expect_identical(names(hyg$train_mega), names(hyg$test_mega))
})

test_that("Phase 3: realmlp_tabarena exposes WD/dropout and Stage 4 multi-seed bagging works", {
  skip_if_not_installed("glmnet")
  skip_if_not_installed("paradox")

  rmlp_env <- environment(get_evaluator("realmlp_tabarena")$train_func)
  expect_true(all(c("realmlp_wd", "realmlp_p_drop") %in% names(rmlp_env$tunable_defs)))

  withr::local_seed(1103)
  n_tr <- 90L
  n_te <- 25L
  tr <- data.table::data.table(
    x1 = stats::rnorm(n_tr),
    x2 = stats::rnorm(n_tr),
    const_col = rep(1.0, n_tr)
  )
  tr[, y := 2.5 * x1 - 1.5 * x2 + stats::rnorm(n_tr, sd = 0.4)]
  te <- data.table::data.table(
    x1 = stats::rnorm(n_te),
    x2 = stats::rnorm(n_te),
    const_col = rep(1.0, n_te)
  )

  run_ms <- run_competition_pipeline(
    train = tr,
    test = te,
    target_col = "y",
    task = "regression",
    evaluators = "lm",
    islands_per_evaluator = 1L,
    preset = "fast",
    preset_overrides = list(islands = 1L, s2_gen = 1L, s2_pop = 2L),
    stage4_seeds = 2L,
    cv_folds = 3L,
    bag_folds = TRUE,
    threads = 1L,
    seed = 1103L,
    verbose = FALSE
  )
  expect_true("const_col" %in% run_ms$dropped_constant_features)
  expect_equal(run_ms$stage4_seeds_used[["lm"]], 2L)
  expect_equal(length(run_ms$stage4_recipes[["lm"]]$fold_models), 6L)
  expect_length(run_ms$oof_predictions, n_tr)
  expect_true(all(is.finite(run_ms$oof_predictions)))

  # Phase 6: end-to-end production inference on unseen data with missing/extra columns
  te_unseen <- data.table::data.table(x1 = stats::rnorm(15L), x2 = stats::rnorm(15L), extra_junk = 1:15)
  p_unseen <- predict_model(run_ms, te_unseen)
  expect_length(p_unseen, 15L)
  expect_true(all(is.finite(p_unseen)))
})

test_that("Phase 4: ridge_stack handles negative de-biasing weights, intercept, and auto residual blending", {
  withr::local_seed(1104)
  n <- 300L
  folds <- rep(1:5, length.out = n)
  y_true <- stats::rnorm(n, mean = 5.0, sd = 2.0)
  shared_err <- stats::rnorm(n, sd = 1.5)
  # m1 has y + shared_err + bias; m2 has y + 2 * shared_err + bias -> 2*m1 - m2 cancels shared_err!
  p1 <- y_true + shared_err + 1.2 + stats::rnorm(n, sd = 0.1)
  p2 <- y_true + 2.0 * shared_err + 1.2 + stats::rnorm(n, sd = 0.1)
  vp <- list(m1 = p1, m2 = p2)

  st_simp <- evoFE:::.stack_select(y_true, vp, task = "regression", metric = "rmse",
                                   fold_partition = folds, seed = 1104L)
  st_ridge <- evoFE:::.ridge_stack_select(y_true, vp, task = "regression", metric = "rmse",
                                          fold_partition = folds, seed = 1104L)
  expect_gt(st_ridge$stack_cv_fitness, st_simp$stack_cv_fitness + 0.5)
  expect_lt(st_ridge$weights[["m2"]], 0.0)
  expect_lt(st_ridge$intercept, 0.0)

  # Binary logit-space ridge_stack with systematic intercept bias
  eta <- stats::rnorm(n, sd = 1.2)
  y_bin <- stats::rbinom(n, 1L, stats::plogis(eta))
  pb1 <- stats::plogis(eta + 1.5 + stats::rnorm(n, sd = 0.15))
  pb2 <- stats::plogis(eta + 1.5 + stats::rnorm(n, sd = 0.15))
  rs_bin <- evoFE:::.ridge_stack_select(y_bin, list(b1 = pb1, b2 = pb2),
                                        task = "classification", metric = "logloss",
                                        fold_partition = folds, seed = 1104L)
  st_bin <- evoFE:::.stack_select(y_bin, list(b1 = pb1, b2 = pb2),
                                  task = "classification", metric = "logloss",
                                  fold_partition = folds, stack_space = "logit", seed = 1104L)
  expect_gt(rs_bin$stack_cv_fitness, st_bin$stack_cv_fitness + 0.05)

  # Auto selection picks ridge_stack and returns precomputed selection_res cleanly
  sel_auto <- evoFE:::.select_nested_stage5_method(
    y_true = y_true, val_preds_list = vp, task = "regression", metric = "rmse",
    fold_partition = folds, seed = 1104L
  )
  expect_equal(sel_auto$method, "ridge_stack")
  expect_false(is.null(sel_auto$selection_res))
  expect_equal(length(sel_auto$selection_res$pooled_preds), n)
})

test_that("Phase 5: nested-CV post-processing covers Platt, multiclass Macro-F1 multipliers, QWK cutpoints, and regression clip", {
  withr::local_seed(1105)
  n <- 350L
  folds <- rep(1:5, length.out = n)

  # 1. Binary Platt scaling beats 1-param TS under intercept shift
  eta <- stats::rnorm(n, sd = 1.1)
  y_b <- stats::rbinom(n, 1L, stats::plogis(eta))
  p_shifted <- stats::plogis(1.4 + 0.8 * eta)
  cal_pl <- evoFE:::.fit_nested_gated_calibrator(y_b, p_shifted, task = "classification",
                                                 metric = "logloss", fold_partition = folds)
  expect_false(is.null(cal_pl))
  expect_equal(cal_pl$type, "platt")
  expect_gt(cal_pl$nested_improvement, 0.01)

  # 2. Multiclass Macro-F1 class multipliers on imbalanced 3-class problem
  n_mc <- 450L
  f_mc <- rep(1:5, length.out = n_mc)
  y_mc <- sample(0:2, n_mc, replace = TRUE, prob = c(0.75, 0.18, 0.07))
  Z <- matrix(stats::rnorm(n_mc * 3L, sd = 0.6), nrow = n_mc, ncol = 3L)
  Z[cbind(seq_len(n_mc), y_mc + 1L)] <- Z[cbind(seq_len(n_mc), y_mc + 1L)] + 1.6
  # Skew prior severely against minority class 2 so argmax rarely picks it
  Z[, 1L] <- Z[, 1L] + 1.4
  Z[, 3L] <- Z[, 3L] - 1.2
  ez <- exp(Z - apply(Z, 1L, max))
  P_mc <- ez / rowSums(ez)
  colnames(P_mc) <- c("c0", "c1", "c2")
  cal_mf1 <- evoFE:::.fit_nested_gated_calibrator(y_mc, P_mc, task = "multiclass",
                                                  metric = "macro_f1", num_class = 3L,
                                                  fold_partition = f_mc)
  expect_false(is.null(cal_mf1))
  expect_equal(cal_mf1$type, "mc_multipliers")
  expect_gt(cal_mf1$nested_improvement, 0.02)
  P_cal <- evoFE:::apply_post_calibrator(P_mc, cal_mf1)
  expect_equal(colnames(P_cal), colnames(P_mc))
  expect_equal(rowSums(P_cal), rep(1.0, n_mc), tolerance = 1e-8)

  # 3. Regression QWK Nelder-Mead ordinal cutpoints on shifted/compressed scores
  y_q <- sample(0:4, n, replace = TRUE, prob = c(0.15, 0.25, 0.30, 0.20, 0.10))
  p_q <- 1.2 + 0.45 * y_q + stats::rnorm(n, sd = 0.25)
  cal_q <- evoFE:::.fit_nested_gated_calibrator(y_q, p_q, task = "regression",
                                                metric = "qwk", fold_partition = folds)
  expect_false(is.null(cal_q))
  expect_equal(cal_q$type, "qwk_cutpoints")
  expect_gt(cal_q$nested_improvement, 0.05)

  # 4. Regression domain clip + affine on biased/overshooting predictions
  y_r <- stats::rexp(n, rate = 0.5)
  p_r <- 1.35 * y_r - 1.5 + stats::rnorm(n, sd = 0.3)
  cal_r <- evoFE:::.fit_nested_gated_calibrator(y_r, p_r, task = "regression",
                                                metric = "rmse", fold_partition = folds)
  expect_false(is.null(cal_r))
  expect_equal(cal_r$type, "reg_clip_affine")
  expect_gt(cal_r$nested_improvement, 0.1)
  p_r_cal <- evoFE:::apply_post_calibrator(c(-50, 5, 1e6), cal_r)
  expect_true(p_r_cal[1L] >= 0.0)
  expect_true(p_r_cal[3L] <= max(y_r) + 1e-9)
})

test_that("Phase 6: multi-evaluator competition run exposes diagnostics, timings, diversity, and predict_model()", {
  skip_if_not_installed("glmnet")
  skip_if_not_installed("lightgbm")
  withr::local_seed(1106)

  n_tr <- 120L
  n_te <- 25L
  tr <- data.table::data.table(
    x1 = stats::rnorm(n_tr),
    x2 = stats::rnorm(n_tr),
    cat1 = factor(sample(c("a", "b", "c"), n_tr, replace = TRUE))
  )
  tr[, y := as.integer(stats::rbinom(n_tr, 1L, stats::plogis(1.2 * x1 - 0.8 * x2 + ifelse(cat1 == "a", 0.7, -0.3))))]
  te <- data.table::data.table(
    x1 = stats::rnorm(n_te),
    x2 = stats::rnorm(n_te),
    cat1 = factor(sample(c("a", "b", "c"), n_te, replace = TRUE))
  )

  run_full <- run_competition_pipeline(
    train = tr,
    test = te,
    target_col = "y",
    task = "classification",
    metric = "logloss",
    evaluators = c("lm", "lightgbm"),
    islands_per_evaluator = 1L,
    preset = "fast",
    preset_overrides = list(s2_gen = 1L, s2_pop = 2L),
    stage5_method = "auto",
    stage5_residual_blender = "auto",
    cv_folds = 3L,
    threads = 1L,
    seed = 1106L,
    verbose = FALSE
  )

  expect_s3_class(run_full, "evo_competition_run")
  expect_length(run_full$oof_predictions, n_tr)
  expect_true(all(is.finite(run_full$oof_predictions)))
  expect_true(is.matrix(run_full$oof_correlation_matrix))
  expect_equal(dim(run_full$oof_correlation_matrix), c(2L, 2L))
  expect_true(all(c("stage0", "stage2", "stage3", "stage4", "stage5", "total") %in% names(run_full$stage_timings)))
  expect_true(is.list(run_full$post_processing_summary))
  expect_true("ridge_stack" %in% run_full$stage5_selection_table$method)

  # predict_model on the original test set reproduces finite predictions of exact length
  p_new <- predict_model(run_full, te)
  expect_length(p_new, n_te)
  expect_true(all(is.finite(p_new) & p_new >= 0 & p_new <= 1))

  # print & summary render cleanly without error
  out_p <- utils::capture.output(print(run_full))
  out_s <- utils::capture.output(print(summary(run_full)))
  expect_true(any(grepl("Stage 5:", out_p, fixed = TRUE)))
  expect_true(any(grepl("Timings:", out_s, fixed = TRUE)))

  # external_oof fail-fast check on mismatched newdata length in predict_model.evo_competition_run
  ext_oof <- as_oof_recipe(
    oof_preds = run_full$oof_predictions,
    y_true = tr$y,
    test_preds = run_full$predictions,
    task = "classification",
    metric = "logloss",
    fold_ids = run_full$fold_ids,
    name = "ext_m"
  )
  run_ext <- run_competition_pipeline(
    train = tr,
    test = te,
    target_col = "y",
    task = "classification",
    metric = "logloss",
    evaluators = "lm",
    islands_per_evaluator = 1L,
    preset = "fast",
    preset_overrides = list(islands = 1L, s2_gen = 1L, s2_pop = 2L),
    stage5_method = "equal",
    external_oof = list(ext_m = ext_oof),
    fold_ids = run_full$fold_ids,
    cv_folds = 3L,
    threads = 1L,
    seed = 1106L,
    verbose = FALSE
  )
  expect_error(predict_model(run_ext, te[1:5, ]), "Cannot score arbitrary 'newdata'")
})

test_that("Phase 3 & 5 extras: BHBO diversity portfolio prefers blend-improving trial and multiclass QWK cutpoints work", {
  # 1. Multiclass QWK cutpoint optimization
  withr::local_seed(1107)
  n_q <- 360L
  f_q <- rep(1:4, length.out = n_q)
  y_q <- sample(0:3, n_q, replace = TRUE, prob = c(0.10, 0.25, 0.45, 0.20))
  # Build compressed class probabilities whose expected value sits in [0.9, 2.1]
  P_q <- matrix(0.05, nrow = n_q, ncol = 4L)
  for (i in seq_len(n_q)) {
    mu_i <- 1.0 + 0.35 * y_q[i] + stats::rnorm(1L, sd = 0.20)
    w_i <- exp(-2.5 * (0:3 - mu_i)^2)
    P_q[i, ] <- w_i / sum(w_i)
  }
  colnames(P_q) <- paste0("g", 0:3)
  cal_qmc <- evoFE:::.fit_nested_gated_calibrator(
    y_q, P_q, task = "multiclass", metric = "qwk", num_class = 4L, fold_partition = f_q
  )
  expect_false(is.null(cal_qmc))
  expect_equal(cal_qmc$type, "qwk_cutpoints")
  expect_gt(cal_qmc$nested_improvement, 0.05)
  P_q_cal <- evoFE:::apply_post_calibrator(P_q, cal_qmc)
  expect_equal(dim(P_q_cal), dim(P_q))
  expect_equal(rowSums(P_q_cal), rep(1.0, n_q), tolerance = 1e-8)

  # 2. BHBO diversity-aware portfolio selection prefers complementary error over near-clone
  skip_if_not_installed("paradox")
  n_b <- 120L
  y_b <- stats::rnorm(n_b)
  e1 <- stats::rnorm(n_b, sd = 0.40)
  e2 <- -0.8 * e1 + stats::rnorm(n_b, sd = 0.25) # anti-correlated error -> huge blend lift!
  # Synthetic parameter space over discrete trial id 1..3
  ps <- paradox::ps(cfg_id = paradox::p_int(lower = 1L, upper = 3L))
  tdefs <- list(cfg_id = list(type = "integer", lower = 1L, upper = 3L))
  f_idx <- list(1:60, 61:120)
  preds_map <- list(
    "1" = y_b + e1,          # best solo
    "2" = y_b + 1.02 * e1,   # near-clone of 1 (cor = 1.0, slightly worse solo)
    "3" = y_b + e2           # noisier solo, massively diverse blend partner
  )
  eval_f <- function(dom, k) {
    id_s <- as.character(dom$cfg_id)
    idx <- f_idx[[k]]
    p <- preds_map[[id_s]][idx]
    sc <- -sqrt(mean((p - y_b[idx])^2))
    list(ok = TRUE, score = sc, res = list(predictions = p, model = list(id = id_s)), best_iteration = NULL, best_lambda = NULL)
  }
  score_blend <- function(tlist) {
    m <- length(tlist)
    mean(vapply(1:2, function(k) {
      idx <- f_idx[[k]]
      bp <- Reduce("+", lapply(tlist, function(t) t$fold_res[[k]]$predictions)) / m
      -sqrt(mean((bp - y_b[idx])^2))
    }, numeric(1L)))
  }
  bh <- evoFE:::.bhbo_optimize(
    eval_fold_fn = eval_f,
    eval_split_fn = NULL,
    cleanup_trial_fn = function(tr) tr,
    search_ps = ps,
    tunable_defs = tdefs,
    fixed_params = list(),
    mode = "cv_folds",
    k_max = 2L,
    n_rows_total = n_b,
    y_all = y_b,
    task = "regression",
    mbo_init_design = 3L,
    mbo_iters = 0L,
    bhbo_min_folds = 2L,
    bhbo_budget_folds = 6L,
    bhbo_keep_top_k = 2L,
    seed = 1107L,
    verbose = FALSE,
    retain_top_k_models = TRUE,
    score_blend_fn = score_blend
  )
  sel_ids <- vapply(bh$top_k_configs, function(cfg) cfg$params$cfg_id, integer(1L))
  expect_true(all(c(1L, 3L) %in% sel_ids))
})

test_that("TabWeave multi-seed bagging propagates seed/stage aliases and Stage 3 Fold-2 confirmation adapts", {
  # Snapshot and restore any TabWeave evaluator registrations across this test
  tw_keys <- grep("^tabweave", ls(evo_evaluators, all.names = TRUE), value = TRUE)
  saved_tw <- lapply(stats::setNames(tw_keys, tw_keys), function(k) get(k, envir = evo_evaluators))
  on.exit({
    cur_tw <- grep("^tabweave", ls(evo_evaluators, all.names = TRUE), value = TRUE)
    if (length(cur_tw) > 0L) rm(list = cur_tw, envir = evo_evaluators)
    for (k in names(saved_tw)) {
      assign(k, saved_tw[[k]], envir = evo_evaluators)
    }
  }, add = TRUE)

  # 1. Shared alias stripping + resolve_tuned_evaluator
  stripped <- evoFE:::.strip_shadowed_evaluator_aliases(
    list(tabweave_stage = 5L, stage = 4L, weight_decay = 0.01, realmlp_wd = 0.05,
         p_drop = 0.1, dropout = 0.2, realmlp_p_drop = 0.3),
    override_keys = c("stage", "realmlp_wd", "realmlp_p_drop")
  )
  expect_equal(stripped$stage, 4L)
  expect_null(stripped$tabweave_stage)
  expect_equal(stripped$realmlp_wd, 0.05)
  expect_null(stripped$weight_decay)
  expect_equal(stripped$realmlp_p_drop, 0.3)
  expect_null(stripped$p_drop)
  expect_null(stripped$dropout)

  # Keep both when caller explicitly provides both sides of an alias pair
  both_kept <- evoFE:::.strip_shadowed_evaluator_aliases(
    list(stage = 4L, tabweave_stage = 5L),
    override_keys = c("stage", "tabweave_stage")
  )
  expect_equal(both_kept$stage, 4L)
  expect_equal(both_kept$tabweave_stage, 5L)

  # 2. Mock TabWeave + tuned TabWeave for Stage 4 multi-seed seed & alias verification
  log_env <- new.env(parent = emptyenv())
  log_env$base_calls <- list()
  log_env$tuned_calls <- list()

  tw_base_train <- function(x_train, y_train, x_val = NULL, task = "classification",
                            threads = 1L, num_class = NULL, nrounds = 50L, ...) {
    extra <- list(...)
    log_env$base_calls[[length(log_env$base_calls) + 1L]] <- list(
      serializable = extra$serializable,
      seed = extra$seed,
      tabweave_seed = extra$tabweave_seed,
      stage = extra$stage,
      tabweave_stage = extra$tabweave_stage,
      ncol = ncol(x_train)
    )
    eff_seed <- if (!is.null(extra$tabweave_seed)) as.integer(extra$tabweave_seed) else if (!is.null(extra$seed)) as.integer(extra$seed) else 42L
    shift <- ((eff_seed %% 97L) - 48L) * 1e-3
    val_p <- if (!is.null(x_val)) stats::plogis(0.7 * x_val[, 1L] + shift) else NULL
    list(
      model = list(shift = shift),
      predictions = val_p,
      importances = stats::setNames(seq_len(ncol(x_train)), colnames(x_train))
    )
  }
  tw_base_pred <- function(model, x_new, task = "classification", ...) {
    stats::plogis(0.7 * x_new[, 1L] + model$shift)
  }
  tw_tuned_train <- function(x_train, y_train, x_val = NULL, task = "classification",
                             threads = 1L, num_class = NULL, fold_data = NULL, ...) {
    extra <- list(...)
    log_env$tuned_calls[[length(log_env$tuned_calls) + 1L]] <- list(
      seed = extra$seed,
      tabweave_seed = extra$tabweave_seed,
      stage = extra$stage,
      tabweave_stage = extra$tabweave_stage
    )
    if (!is.null(fold_data)) {
      fold_res <- lapply(fold_data, function(fd) {
        p <- stats::plogis(0.7 * fd$x_val[, 1L])
        sc <- evoFE:::compute_metric(fd$y_val, p, task, metric = if (!is.null(extra$metric)) extra$metric else "logloss")
        list(model = list(shift = 0.0), predictions = p, score = sc,
             importances = stats::setNames(seq_len(ncol(fd$x_train)), colnames(fd$x_train)))
      })
      return(list(best_params = list(stage = 4L), fold_res = fold_res))
    }
    res <- tw_base_train(x_train, y_train, x_val = x_val, task = task, threads = threads, ...)
    res$best_params <- list(stage = 4L)
    res
  }
  tw_traits <- list(is_tree = FALSE, iteration_param = NULL, scale_iterations_with_data = FALSE)
  register_evaluator("tabweave", train_func = tw_base_train, predict_func = tw_base_pred, traits = tw_traits)
  register_evaluator(
    "tabweave_tabarena",
    train_func = tw_tuned_train,
    predict_func = tw_base_pred,
    base_evaluator = "tabweave",
    traits = tw_traits
  )

  res_unw <- evoFE:::resolve_tuned_evaluator(
    "tabweave_tabarena",
    best_params = list(stage = 4L),
    extra_args = list(tabweave_stage = 5L, preset = "balanced"),
    always_unwrap = TRUE
  )
  expect_equal(res_unw$evaluator, "tabweave")
  expect_equal(res_unw$extra_args$stage, 4L)
  expect_null(res_unw$extra_args$tabweave_stage)
  expect_equal(res_unw$extra_args$preset, "balanced")

  withr::local_seed(1201)
  n_tr <- 90L
  n_te <- 20L
  tr_dt <- data.table::data.table(x1 = stats::rnorm(n_tr), x2 = stats::rnorm(n_tr))
  tr_dt[, y := as.integer(stats::rbinom(.N, 1L, stats::plogis(0.9 * x1 - 0.5 * x2)))]
  te_dt <- data.table::data.table(x1 = stats::rnorm(n_te), x2 = stats::rnorm(n_te))

  # 2a. Explicit tabweave_seed advances across Stage 4 multi-seed bagging
  res_s4_seed <- run_competition_pipeline(
    train = tr_dt, test = te_dt, target_col = "y", task = "classification",
    metric = "logloss", evaluators = "tabweave",
    preset = "fast", preset_overrides = list(s2_gen = 1L, s2_pop = 2L),
    evaluator_args = list(tabweave = list(tabweave_seed = 42L)),
    stage4_seeds = 2L, cv_folds = 3L, bag_folds = TRUE,
    threads = 1L, seed = 1201L, verbose = FALSE
  )
  expect_s3_class(res_s4_seed, "evo_competition_run")
  expect_equal(res_s4_seed$stage4_seeds_used[["tabweave"]], 2L)
  s4_base <- Filter(function(r) !isFALSE(r$serializable), log_env$base_calls)
  tw_seeds_seen <- sort(unique(vapply(s4_base, function(r) as.integer(r$tabweave_seed), integer(1L))))
  expect_identical(tw_seeds_seen, c(42L, 10042L))
  gen_seeds_seen <- sort(unique(vapply(s4_base, function(r) as.integer(r$seed), integer(1L))))
  expect_equal(length(gen_seeds_seen), 2L)
  expect_equal(diff(gen_seeds_seen), 10000L)

  # 2b. Tuned tabweave_tabarena with best_params=list(stage=4L) clears shadowed tabweave_stage on seed 2
  log_env$base_calls <- list()
  log_env$tuned_calls <- list()
  res_s4_tuned <- run_competition_pipeline(
    train = tr_dt, test = te_dt, target_col = "y", task = "classification",
    metric = "logloss", evaluators = "tabweave_tabarena",
    preset = "fast", preset_overrides = list(s2_gen = 1L, s2_pop = 2L),
    stage4_seeds = 2L, cv_folds = 3L, bag_folds = TRUE,
    threads = 1L, seed = 1202L, verbose = FALSE
  )
  expect_s3_class(res_s4_tuned, "evo_competition_run")
  expect_gt(length(log_env$tuned_calls), 0L)
  s4_unwrapped <- Filter(function(r) !isFALSE(r$serializable), log_env$base_calls)
  expect_gt(length(s4_unwrapped), 0L)
  expect_true(all(vapply(s4_unwrapped, function(r) identical(r$stage, 4L) && is.null(r$tabweave_stage), logical(1L))))
  expect_true(all(vapply(s4_unwrapped, function(r) !is.null(r$tabweave_seed) && is.finite(r$tabweave_seed), logical(1L))))

  # 3. Stage 3 adaptive Fold-2 confirmation for heavy TabWeave (decisive vs close Fold-1 race)
  s3_dt <- data.table::data.table(
    x1 = stats::rnorm(120L),
    x2 = stats::rnorm(120L),
    own_f1 = stats::rnorm(120L),
    mega_f1 = stats::rnorm(120L),
    mega_f2 = stats::rnorm(120L)
  )
  s3_dt[, y := as.integer(stats::rbinom(.N, 1L, stats::plogis(0.8 * x1)))]
  fake_rec <- list(
    target_col = "y",
    best_individual = list(
      numeric_cols = c("x1", "x2", "own_f1"),
      categorical_cols = character(0),
      datetime_cols = character(0),
      genes = list()
    )
  )
  cfg_s3 <- evoFE:::.competition_preset_config("fast")

  mode_env <- new.env(parent = emptyenv())
  mode_env$mode <- "decisive"
  mode_env$eval_n_cols <- integer(0)
  tw_s3_train <- function(x_train, y_train, x_val = NULL, task = "classification",
                          threads = 1L, num_class = NULL, ...) {
    nc <- ncol(x_train)
    mode_env$eval_n_cols <- c(mode_env$eval_n_cols, nc)
    extra <- list(...)
    yv <- extra$y_val
    p <- if (identical(mode_env$mode, "decisive")) {
      # Mega (5 cols) decisively beats own (3 cols) and raw (2 cols)
      if (nc >= 5L) ifelse(yv == 1, 0.92, 0.08) else ifelse(yv == 1, 0.62, 0.38)
    } else {
      # All views nearly tied within close_tol
      prob_hi <- if (nc >= 5L) 0.752 else if (nc == 3L) 0.751 else 0.750
      ifelse(yv == 1, prob_hi, 1.0 - prob_hi)
    }
    list(
      model = list(nc = nc),
      predictions = p,
      importances = stats::setNames(rep(1.0, nc), colnames(x_train))
    )
  }
  register_evaluator("tabweave", train_func = tw_s3_train, predict_func = tw_base_pred, traits = tw_traits)

  # 3a. Decisive Fold-1 winner -> skips Fold 2 completely
  v_dec <- evoFE:::.select_stage3_views(
    train_mega = s3_dt,
    stage2_recipes = list(tabweave = fake_rec),
    scout_ens = NULL,
    active_evaluators = "tabweave",
    target_col = "y", task = "classification", metric = "logloss",
    cv_folds = 3L, cv_strategy = "random", group_col = NULL, time_col = NULL,
    max_search_rows = 500L, adv_weights = NULL, target_transform = "none",
    cfg = cfg_s3, evaluator_args = list(), threads = 1L, seed = 1203L,
    verbose = FALSE, raw_cols = c("x1", "x2")
  )
  expect_equal(v_dec$views$tabweave$n_confirm_folds, 1L)
  expect_equal(v_dec$views$tabweave$selected, "mega")
  n_calls_dec <- length(mode_env$eval_n_cols)

  # 3b. Close Fold-1 race -> confirms on Fold 2 with at most 2 extra calls (top-2 finalists only)
  mode_env$mode <- "close"
  mode_env$eval_n_cols <- integer(0)
  v_close <- evoFE:::.select_stage3_views(
    train_mega = s3_dt,
    stage2_recipes = list(tabweave = fake_rec),
    scout_ens = NULL,
    active_evaluators = "tabweave",
    target_col = "y", task = "classification", metric = "logloss",
    cv_folds = 3L, cv_strategy = "random", group_col = NULL, time_col = NULL,
    max_search_rows = 500L, adv_weights = NULL, target_transform = "none",
    cfg = cfg_s3, evaluator_args = list(), threads = 1L, seed = 1203L,
    verbose = FALSE, raw_cols = c("x1", "x2")
  )
  expect_equal(v_close$views$tabweave$n_confirm_folds, 2L)
  expect_lte(length(mode_env$eval_n_cols) - n_calls_dec, 2L)
})

test_that("Batch 1: conjugate Beta transformer bandit uses objective NA mask, empirical micro-probe seeding, and decays online without hardcoded evaluator bias", {
  skip_if_not_installed("glmnet")
  withr::local_seed(1402)
  n <- 300L
  x1 <- stats::rnorm(n)
  x2 <- stats::rnorm(n)
  df_clean <- data.frame(
    x1 = x1,
    x2 = x2,
    x_rep = sample(c(1.0, 2.0, 3.0, 4.0, 5.0), n, replace = TRUE),
    x_skew = exp(stats::rnorm(n, sd = 1.2)),
    cat_hc = factor(sample(paste0("lvl_", 1:15), n, replace = TRUE)),
    y = as.integer(stats::rbinom(n, 1L, stats::plogis(1.4 * x1 - 1.1 * x2 + 2.2 * (x1 * x2))))
  )

  # 1. Objective degeneracy mask only: neutral across ALL evaluators (lightgbm, realmlp, tabweave, custom)
  pr_tree <- evoFE:::.compute_data_transformer_priors(df_clean, target_col = "y", evaluator = "lightgbm")
  pr_nn   <- evoFE:::.compute_data_transformer_priors(df_clean, target_col = "y", evaluator = "realmlp")
  pr_tw   <- evoFE:::.compute_data_transformer_priors(df_clean, target_col = "y", evaluator = "tabweave")
  expect_identical(pr_tree, pr_nn)
  expect_identical(pr_tree, pr_tw)
  expect_equal(pr_tree[["log"]], 1.0)
  expect_equal(pr_tree[["pacmap_genie"]], 1.0)
  expect_equal(pr_tree[["fourier_basis"]], 1.0)
  # Only mathematically all-zero NA indicators are gated when no NAs exist
  expect_lt(pr_tree[["is_na"]], 0.05)
  expect_lt(pr_tree[["row_na_count"]], 0.05)

  # With NAs present, is_na / row_na_count keep full neutral weight 1.0
  df_na <- df_clean
  df_na$x_skew[1:10] <- NA_real_
  pr_na <- evoFE:::.compute_data_transformer_priors(df_na, target_col = "y", evaluator = "lightgbm")
  expect_equal(pr_na[["is_na"]], 1.0)
  expect_equal(pr_na[["row_na_count"]], 1.0)

  # 2. Empirical micro-probe seeds weak Beta pseudo-counts for this exact evaluator & dataset
  probe_lm <- evoFE:::.probe_evaluator_family_priors(
    data = df_clean, target_col = "y", task = "classification", metric = "auc",
    evaluator = "lm",
    allowed_t = c("multiply", "divide", "yeo_johnson", "rank_transform", "pca", "pacmap_genie"),
    threads = 1L
  )
  expect_true(is.list(probe_lm) && length(probe_lm$deltas) >= 2L)
  expect_true("binary_arith" %in% names(probe_lm$deltas))
  # Strong x1*x2 signal means binary_arith empirically beats baseline on lm
  expect_gt(probe_lm$deltas[["binary_arith"]], 0.0)
  # Slow manifold_clust is not probed and stays neutral Beta(1, 1)
  bandit_p <- evoFE:::.init_transformer_bandit(
    df_clean, target_col = "y", evaluator = "lm",
    allowed_t = c("multiply", "divide", "yeo_johnson", "rank_transform", "pacmap_genie"),
    probe_seed = probe_lm
  )
  expect_equal(bandit_p$fam_alpha[["manifold_clust"]], 1.0)
  expect_equal(bandit_p$fam_beta[["manifold_clust"]], 1.0)
  expect_gt(
    bandit_p$fam_alpha[["binary_arith"]] / (bandit_p$fam_alpha[["binary_arith"]] + bandit_p$fam_beta[["binary_arith"]]),
    0.5
  )

  # 3. Online conjugate Bayesian updates reward winning ops and smoothly decay prior counts
  bandit <- evoFE:::.init_transformer_bandit(df_clean, target_col = "y", evaluator = "lightgbm",
                                             allowed_t = c("subtract", "divide", "log", "sqrt"))
  ind_win <- create_individual(numeric_cols = c("x1", "x2"), categorical_cols = "cat_hc")
  ind_win$fitness <- 0.85
  attr(ind_win, "evo_mut_meta") <- list(op = "subtract", parent_fitness = 0.80, added_cols = "sub_1")

  ind_lose <- create_individual(numeric_cols = c("x1", "x2"), categorical_cols = "cat_hc")
  ind_lose$fitness <- 0.78
  attr(ind_lose, "evo_mut_meta") <- list(op = "log", parent_fitness = 0.80, added_cols = "log_1")

  up <- evoFE:::.update_transformer_bandit(bandit, list(ind_win, ind_lose))
  expect_null(attr(up$pop[[1L]], "evo_mut_meta", exact = TRUE))
  expect_null(attr(up$pop[[2L]], "evo_mut_meta", exact = TRUE))
  expect_gt(up$bandit$op_alpha[["subtract"]], 0.5)
  expect_equal(up$bandit$op_alpha[["log"]], 0.0)
  expect_gt(up$bandit$op_beta[["log"]], 0.5)
  st_after <- evoFE:::.bandit_posterior_stats(up$bandit, c("subtract", "log"))
  expect_gt(st_after$mu[1L], st_after$mu[2L])

  # 4. End-to-end multi-island evolve_features runs cleanly with empirical micro-probe + per-island bandits
  rec <- evolve_features(
    data = df_clean,
    target_col = "y",
    task = "classification",
    evaluator = c("lightgbm", "lm"),
    allowed_transformers = c("add", "subtract", "multiply", "log", "yeo_johnson", "groupby_mean", "frequency_encode"),
    generations = 2L,
    pop_size = 4L,
    islands = 2L,
    cv_folds = 2L,
    threads = 1L,
    seed = 1402L,
    verbose = FALSE
  )
  expect_s3_class(rec, "evo_recipe")
  expect_null(attr(rec$best_individual, "evo_mut_meta", exact = TRUE))
  for (ib in rec$island_bests) {
    expect_null(attr(ib, "evo_mut_meta", exact = TRUE))
  }
})

test_that("Batch 3: C++ residual-guided gene proposer detects interactions, unary non-linearities, and groupby signals deterministically", {
  withr::local_seed(1501)
  n <- 400L
  x1 <- stats::rnorm(n)
  x2 <- stats::rnorm(n)
  x3 <- stats::rnorm(n)
  x4 <- stats::rnorm(n)
  grp <- factor(sample(paste0("g", 1:6), n, replace = TRUE))
  id_noise <- factor(paste0("id_", seq_len(n)))

  # 1. Pure multiplicative residual r = x1 * x2 (zero linear correlation with x1 or x2)
  r_mul <- x1 * x2 + stats::rnorm(n, sd = 0.08)
  res_1t <- evoFE:::rcpp_score_residual_proposals(
    resid = r_mul,
    num_cols = list(x1, x2, x3, x4),
    cat_cols = list(as.integer(grp), as.integer(id_noise)),
    cat_cardinalities = c(nlevels(grp), nlevels(id_noise)),
    top_k = 10L, min_score = 1e-3, threads = 1L
  )
  res_2t <- evoFE:::rcpp_score_residual_proposals(
    resid = r_mul,
    num_cols = list(x1, x2, x3, x4),
    cat_cols = list(as.integer(grp), as.integer(id_noise)),
    cat_cardinalities = c(nlevels(grp), nlevels(id_noise)),
    top_k = 10L, min_score = 1e-3, threads = 2L
  )
  expect_equal(res_1t$op[1L], "multiply")
  expect_setequal(c(res_1t$col1[1L], res_1t$col2[1L]), c(1L, 2L))
  expect_gt(res_1t$score[1L], 0.85)
  # Determinism across threads
  expect_identical(res_1t$op, res_2t$op)
  expect_identical(res_1t$col1, res_2t$col1)
  expect_identical(res_1t$col2, res_2t$col2)
  expect_equal(res_1t$score, res_2t$score, tolerance = 1e-12)
  # Pure-noise unique ID column never ranks as a spurious categorical signal
  expect_false(any(res_1t$op == "cat_encode" & res_1t$col1 == 2L))

  # 2. Pure quadratic unary residual r = x1^2 (zero linear correlation with x1)
  r_sq <- x1^2 - mean(x1^2) + stats::rnorm(n, sd = 0.08)
  res_sq <- evoFE:::rcpp_score_residual_proposals(
    resid = r_sq,
    num_cols = list(x1, x2, x3),
    cat_cols = list(),
    cat_cardinalities = integer(0),
    top_k = 6L, min_score = 1e-3, threads = 1L
  )
  expect_equal(res_sq$op[1L], "square")
  expect_equal(res_sq$col1[1L], 1L)
  expect_gt(res_sq$score[1L], 0.85)

  # 3. Groupby difference residual r = x1 - mean_g(x1)
  g_means <- stats::ave(x1, grp, FUN = mean)
  x1_shift <- x1 + as.numeric(grp) * 3.0
  g_means_shift <- stats::ave(x1_shift, grp, FUN = mean)
  r_gb <- (x1_shift - g_means_shift) + stats::rnorm(n, sd = 0.05)
  res_gb <- evoFE:::rcpp_score_residual_proposals(
    resid = r_gb,
    num_cols = list(x1_shift, x2),
    cat_cols = list(as.integer(grp)),
    cat_cardinalities = nlevels(grp),
    top_k = 8L, min_score = 1e-3, threads = 1L
  )
  expect_true(any(res_gb$op == "groupby_diff" & res_gb$col1 == 1L & res_gb$col2 == 1L))

  # 4. R wrapper .build_residual_proposals + .sample_residual_proposal respect allowed ops & no duplicates
  dt_res <- data.table::data.table(x1 = x1, x2 = x2, x3 = x3, grp = grp, y = 2.0 * x1 + r_mul)
  fake_best <- create_individual(
    genes = list(),
    numeric_cols = c("x1", "x2", "x3"),
    categorical_cols = "grp",
    all_numeric_cols = c("x1", "x2", "x3"),
    all_categorical_cols = "grp"
  )
  fake_best$val_preds <- 2.0 * x1
  fake_best$y_val <- dt_res$y
  props <- evoFE:::.build_residual_proposals(fake_best, dt_res, target_col = "y", task = "regression", threads = 1L)
  expect_true(is.list(props) && length(props) >= 1L)
  expect_equal(props[[1L]]$op, "multiply")
  expect_setequal(props[[1L]]$input_cols, c("x1", "x2"))

  # Disallowing multiply cleanly returns NULL when no other ops are allowed
  expect_null(evoFE:::.sample_residual_proposal(
    props, allowed_t = "pca", task = "regression",
    avail_num = c("x1", "x2", "x3"), avail_cat = "grp",
    tainted_cols = character(0), existing_genes = list()
  ))

  # Mutating with residual_proposals works cleanly and strips transient meta in evolution
  rec1 <- evolve_features(
    data = dt_res, target_col = "y", task = "regression", evaluator = "lm",
    allowed_transformers = c("multiply", "subtract", "add", "divide", "log", "groupby_diff"),
    generations = 2L, pop_size = 4L, cv_folds = 2L, threads = 1L, seed = 1501L, verbose = FALSE
  )
  rec2 <- evolve_features(
    data = dt_res, target_col = "y", task = "regression", evaluator = "lm",
    allowed_transformers = c("multiply", "subtract", "add", "divide", "log", "groupby_diff"),
    generations = 2L, pop_size = 4L, cv_folds = 2L, threads = 1L, seed = 1501L, verbose = FALSE
  )
  expect_equal(rec1$best_individual$fitness, rec2$best_individual$fitness, tolerance = 1e-12)
  expect_identical(
    vapply(rec1$best_individual$genes, function(g) g$output_col, character(1)),
    vapply(rec2$best_individual$genes, function(g) g$output_col, character(1))
  )
})

test_that("Batch 3: Stage 3 adaptive block-LOFO groups sibling genes, prioritizes redundant cols, and confirms on 3 folds in max preset", {
  skip_if_not_installed("glmnet")
  withr::local_seed(1502)

  n <- 300L
  x1 <- stats::rnorm(n)
  x2 <- stats::rnorm(n)
  eng_signal <- x1 * x2
  eng_dup <- x1 + stats::rnorm(n, sd = 0.04) # |r| > 0.99 with x1, below 0.9995 hygiene drop
  train_mega <- data.table::data.table(
    x1 = x1,
    x2 = x2,
    eng_signal = eng_signal,
    eng_dup = eng_dup,
    pca_blk_1 = stats::rnorm(n),
    pca_blk_2 = stats::rnorm(n),
    pca_blk_3 = stats::rnorm(n),
    noise_1 = stats::rnorm(n),
    noise_2 = stats::rnorm(n),
    noise_3 = stats::rnorm(n),
    noise_4 = stats::rnorm(n)
  )
  train_mega[, y := 2.0 * x1 - 1.5 * x2 + 2.5 * eng_signal + stats::rnorm(n, sd = 0.15)]

  # Create mock multi-component sibling genes for pca_blk_1..3
  pca_genes <- lapply(1:3, function(ci) {
    g <- list(
      transformer_name = "pca",
      input_cols = c("x1", "x2"),
      params = list(comp_idx = ci),
      output_col = paste0("pca_blk_", ci)
    )
    g
  })
  dummy_ind <- create_individual(
    genes = pca_genes,
    numeric_cols = c("x1", "x2", "eng_signal"),
    all_numeric_cols = setdiff(names(train_mega), "y")
  )
  dummy_rec <- structure(
    list(best_individual = dummy_ind, evaluator = "lm", task = "regression", target_col = "y"),
    class = "evo_recipe"
  )

  # 1. Verify sibling grouping & collinear prioritization helper directly
  sib_map <- evoFE:::.extract_stage3_sibling_map(list(lm = dummy_rec), NULL)
  expect_equal(length(unique(unname(sib_map[c("pca_blk_1", "pca_blk_2", "pca_blk_3")]))), 1L)
  cor_info <- evoFE:::.compute_subsampled_cor_matrix(train_mega, setdiff(names(train_mega), "y"))
  blocks <- evoFE:::.build_stage3_lofo_blocks(
    eng_cols = setdiff(names(train_mega), c("x1", "x2", "y")),
    sibling_map = sib_map,
    imp_vec = stats::setNames(c(10, 8, 12, 0.5, 0.2, 0.2, 0.2, 0.1, 0.1, 0.1, 0.1), setdiff(names(train_mega), "y")),
    own_cols = c("x1", "x2", "eng_signal"),
    raw_cols = c("x1", "x2"),
    cur_cols = setdiff(names(train_mega), "y"),
    cor_info = cor_info,
    cor_flag = 0.92,
    budget = 10L
  )
  # Collinear eng_dup is tested first
  expect_equal(blocks[[1L]], "eng_dup")
  # pca_blk_1..3 are grouped into one single coherent ablation block
  pca_blk_hits <- Filter(function(b) any(b == "pca_blk_1"), blocks)
  expect_equal(length(pca_blk_hits), 1L)
  expect_setequal(pca_blk_hits[[1L]], c("pca_blk_1", "pca_blk_2", "pca_blk_3"))

  # 2. End-to-end .select_stage3_views with max preset confirms on 3 folds and keeps eng_signal
  cfg_max <- evoFE:::.competition_preset_config("max")
  sel <- evoFE:::.select_stage3_views(
    train_mega = train_mega,
    stage2_recipes = list(lm = dummy_rec),
    scout_ens = NULL,
    active_evaluators = "lm",
    target_col = "y",
    task = "regression",
    metric = "rmse",
    cv_folds = 4L,
    cv_strategy = "random",
    group_col = NULL,
    time_col = NULL,
    max_search_rows = 1000L,
    adv_weights = NULL,
    target_transform = "none",
    cfg = cfg_max,
    evaluator_args = list(),
    threads = 1L,
    seed = 1502L,
    verbose = FALSE,
    raw_cols = c("x1", "x2")
  )
  v_lm <- sel$views[["lm"]]
  expect_true(v_lm$selected %in% c("raw", "own", "mega", "mega_pruned"))
  expect_equal(v_lm$n_confirm_folds, 3L)
  expect_true("eng_signal" %in% v_lm$cols)
  expect_true(all(c("x1", "x2") %in% v_lm$cols))
  expect_lt(length(v_lm$cols), ncol(train_mega) - 1L)
  expect_true(is.finite(v_lm$scores$mega_lofo) || identical(v_lm$selected, "own"))
})

test_that("Batch 4: fold-local lgb_oof_encode, cross-family Stage 4 OOF seeds, and multi-view Stage 4 pool work end-to-end", {
  skip_if_not_installed("lightgbm")
  skip_if_not_installed("glmnet")
  withr::local_seed(1602)

  n_tr <- 120L
  n_te <- 30L
  tr_dt <- data.table::data.table(
    x1 = stats::rnorm(n_tr),
    x2 = stats::rnorm(n_tr),
    x3 = stats::rnorm(n_tr)
  )
  tr_dt[, y := as.integer(stats::rbinom(.N, 1L, stats::plogis(1.2 * x1 - 1.0 * x2 + 1.1 * (x1 * x2))))]
  te_dt <- data.table::data.table(
    x1 = stats::rnorm(n_te),
    x2 = stats::rnorm(n_te),
    x3 = stats::rnorm(n_te)
  )

  # 1. lgb_oof_encode transformer computes leak-free inner-K OOF on train and predicts on test (incl. model_str fallback)
  g_lgb <- create_gene("lgb_oof_encode", c("x1", "x2", "x3"))
  st_lgb <- evo_transformers$lgb_oof_encode$fit_func(tr_dt, g_lgb, "y")
  expect_true(isTRUE(st_lgb$valid))
  expect_length(st_lgb$loo_train, n_tr)
  expect_true(all(is.finite(st_lgb$loo_train) & st_lgb$loo_train >= 0 & st_lgb$loo_train <= 1))
  p_te_live <- evo_transformers$lgb_oof_encode$apply_func(te_dt, g_lgb, st_lgb)
  st_ser <- st_lgb
  st_ser$model <- NULL
  p_te_ser <- evo_transformers$lgb_oof_encode$apply_func(te_dt, g_lgb, st_ser)
  expect_equal(p_te_live, p_te_ser, tolerance = 1e-10)

  # 2. Cross-family OOF seed generator routes ridge_oof_encode -> trees (not glm_lgb) and lgb_oof_encode -> smooth/neural
  s_lgb <- evoFE:::.build_stage4_cross_family_seeds(tr_dt, "lightgbm", "y", "classification")
  s_glm_lgb <- evoFE:::.build_stage4_cross_family_seeds(tr_dt, "glm_lgb", "y", "classification")
  s_lm <- evoFE:::.build_stage4_cross_family_seeds(tr_dt, "lm", "y", "classification")
  expect_equal(s_lgb[[1L]]$transformer_name, "ridge_oof_encode")
  expect_length(s_glm_lgb, 0L)
  expect_equal(s_lm[[1L]]$transformer_name, "lgb_oof_encode")

  # 3. End-to-end run_competition_pipeline with Stage 4 cross-family OOF seeds, multi-view pool, and auto rank_average
  run_b4 <- run_competition_pipeline(
    train = tr_dt,
    test = te_dt,
    target_col = "y",
    task = "classification",
    metric = "auc",
    preset = "fast",
    evaluators = c("lightgbm", "lm"),
    cv_folds = 3L,
    rank_average = "auto",
    stage5_stack_space = "auto",
    stage4_oof_stack_features = "all",
    stage4_multi_view = "all",
    threads = 1L,
    seed = 1602L,
    verbose = FALSE
  )
  expect_s3_class(run_b4, "evo_competition_run")
  expect_true(is.list(run_b4$stage4_alt_recipes))
  # Cross-family OOF injection must match Stage 3 CV-gate acceptance and never contaminate alt_view
  for (ev_nm in c("lightgbm", "lm")) {
    v_ev <- run_b4$stage3_views[[ev_nm]]
    expect_true(is.logical(v_ev$cf_oof_accepted) && length(v_ev$cf_oof_accepted) == 1L)
    expect_true(is.finite(v_ev$cf_oof_score))
    prim_ops <- vapply(run_b4$stage4_recipes[[ev_nm]]$best_individual$genes, function(g) g$transformer_name, character(1L))
    expect_identical(v_ev$cf_oof_op %in% prim_ops, isTRUE(v_ev$cf_oof_accepted))
    alt_rec_ev <- run_b4$stage4_alt_recipes[[paste0(ev_nm, "__altview")]]
    if (!is.null(alt_rec_ev)) {
      alt_ops <- vapply(alt_rec_ev$best_individual$genes, function(g) g$transformer_name, character(1L))
      expect_false(v_ev$cf_oof_op %in% alt_ops)
    }
  }
  expect_length(run_b4$predictions, n_te)
  expect_true(all(is.finite(run_b4$predictions)))

  # 3b. Deterministic Stage 3 CV-gate proof on symmetric XOR:
  #     - lm MUST accept lgb_oof_encode AND preserve pure lm as alt_view
  #     - lightgbm MUST reject useless ridge_oof_encode (zero linear signal on symmetric XOR)
  withr::local_seed(1609)
  n_xor <- 240L
  xor_tr <- data.table::data.table(
    x1 = stats::rnorm(n_xor),
    x2 = stats::rnorm(n_xor),
    x3 = stats::rnorm(n_xor)
  )
  xor_tr[, y := 3.0 * ifelse(x1 * x2 > 0, 1.0, -1.0) + stats::rnorm(.N, sd = 0.25)]
  xor_te <- data.table::data.table(x1 = stats::rnorm(30L), x2 = stats::rnorm(30L), x3 = stats::rnorm(30L))
  run_xor <- run_competition_pipeline(
    train = xor_tr,
    test = xor_te,
    target_col = "y",
    task = "regression",
    metric = "rmse",
    preset = "fast",
    preset_overrides = list(s2_gen = 1L, s2_pop = 2L),
    evaluators = c("lightgbm", "lm"),
    tune_stage4 = "none",
    cv_folds = 3L,
    stage4_oof_stack_features = "all",
    stage4_multi_view = "all",
    threads = 1L,
    seed = 1609L,
    verbose = FALSE
  )
  expect_true(isTRUE(run_xor$stage3_views$lm$cf_oof_accepted))
  expect_true(any(vapply(run_xor$stage4_recipes$lm$best_individual$genes, function(g) g$transformer_name == "lgb_oof_encode", logical(1L))))
  expect_true(grepl("_pure$", run_xor$stage3_views$lm$alt_view$type))
  expect_true("lm__altview" %in% names(run_xor$stage4_alt_recipes))
  expect_false(any(vapply(run_xor$stage4_alt_recipes$lm__altview$best_individual$genes, function(g) g$transformer_name == "lgb_oof_encode", logical(1L))))
  expect_false(isTRUE(run_xor$stage3_views$lightgbm$cf_oof_accepted))
  expect_false(any(vapply(run_xor$stage4_recipes$lightgbm$best_individual$genes, function(g) g$transformer_name == "ridge_oof_encode", logical(1L))))

  # predict_model on fresh newdata executes seamlessly with cross-family seeds + alt views
  p_fresh <- predict_model(run_b4, te_dt[1:10, ], threads = 1L)
  expect_length(p_fresh, 10L)
  expect_true(all(is.finite(p_fresh)))

  # 4. When tune_stage4 != "none", Stage 4 multi-view runner-up runs its own tuning (not unwrapped/copied)
  if (requireNamespace("paradox", quietly = TRUE)) {
    run_b4_tuned <- run_competition_pipeline(
      train = tr_dt,
      test = te_dt,
      target_col = "y",
      task = "classification",
      metric = "auc",
      preset = "fast",
      preset_overrides = list(mbo_iters = 1L, mbo_init_design = 2L),
      evaluators = "lm",
      tune_stage4 = "mbo",
      cv_folds = 2L,
      stage3_dae = "all",
      stage4_multi_view = "all",
      stage4_oof_stack_features = "none",
      threads = 1L,
      seed = 1603L,
      verbose = FALSE
    )
    expect_gte(length(run_b4_tuned$stage4_alt_recipes), 1L)
    alt_rec <- run_b4_tuned$stage4_alt_recipes[[1L]]
    expect_true(is_tuned_evaluator(alt_rec$evaluator))
    expect_true(!is.null(alt_rec$best_individual$best_params))
  }
})

test_that("Batch 5: C++ Swap-Noise DAE transformer, transductive Stage 3 DAE, and Stage 4.5 fold-honest pseudo-labeling work cleanly", {
  skip_if_not_installed("lightgbm")
  skip_if_not_installed("glmnet")
  withr::local_seed(1701)

  # 1. C++ rcpp_dae_fit & rcpp_dae_transform recover low-dim manifold & flag out-of-manifold anomaly with higher recon error
  n <- 240L
  z1 <- stats::rnorm(n)
  z2 <- stats::rnorm(n)
  X_clean <- cbind(
    x1 = z1 + stats::rnorm(n, sd = 0.05),
    x2 = 2.0 * z1 - z2 + stats::rnorm(n, sd = 0.05),
    x3 = -z1 + 1.5 * z2 + stats::rnorm(n, sd = 0.05),
    x4 = z2 + stats::rnorm(n, sd = 0.05),
    x5 = z1 + z2 + stats::rnorm(n, sd = 0.05)
  )
  dae_mod <- evoFE:::rcpp_dae_fit(X_clean, latent_dim = 3L, hidden_dim = 32L, n_epochs = 25L,
                                  batch_size = 64L, swap_prob = 0.15, seed = 42L, threads = 1L)
  expect_true(isTRUE(dae_mod$valid))
  expect_true(is.finite(dae_mod$final_loss) && dae_mod$final_loss < 0.5)

  X_anom <- X_clean[1:20, , drop = FALSE]
  X_anom[, 2L] <- -X_anom[, 2L] + 4.0 # break linear manifold relationship
  out_clean <- evoFE:::rcpp_dae_transform(dae_mod, X_clean[1:20, , drop = FALSE], include_recon_error = TRUE, threads = 1L)
  out_anom <- evoFE:::rcpp_dae_transform(dae_mod, X_anom, include_recon_error = TRUE, threads = 1L)
  expect_equal(ncol(out_clean), 4L)
  expect_gt(mean(out_anom[, 4L]), mean(out_clean[, 4L]))

  # 2. dae_embed transformer integrates with create_gene / fit_func / apply_func cleanly
  df_dae <- data.table::as.data.table(X_clean)
  g_dae <- create_gene("dae_embed", colnames(X_clean))
  st_dae <- evo_transformers$dae_embed$fit_func(df_dae, g_dae, NULL)
  expect_true(isTRUE(st_dae$valid))
  v_dae <- evo_transformers$dae_embed$apply_func(df_dae[1:15, ], g_dae, st_dae)
  expect_length(v_dae, 15L)
  expect_true(all(is.finite(v_dae)))

  # 3. End-to-end run_competition_pipeline with stage3_dae = "all" and pseudo_label = "soft" + fresh predict_model()
  tr_dt <- data.table::as.data.table(X_clean[1:140, ])
  tr_dt[, y := as.integer(stats::rbinom(.N, 1L, stats::plogis(1.5 * x1 - 1.2 * x4)))]
  te_dt <- data.table::as.data.table(X_clean[141:240, ])
  run_b5 <- run_competition_pipeline(
    train = tr_dt,
    test = te_dt,
    target_col = "y",
    task = "classification",
    metric = "auc",
    preset = "fast",
    evaluators = c("lightgbm", "lm"),
    cv_folds = 3L,
    stage3_dae = "all",
    pseudo_label = "soft",
    threads = 1L,
    seed = 1701L,
    verbose = FALSE
  )
  expect_s3_class(run_b5, "evo_competition_run")
  expect_true(!is.null(run_b5$inference_spec$stage3_dae_spec))
  expect_true(any(grepl("^dae_tr_", names(run_b5$train_mega))))
  expect_true(is.list(run_b5$stage4_pseudo_recipes))
  expect_length(run_b5$predictions, nrow(te_dt))
  expect_true(all(is.finite(run_b5$predictions)))

  # Fresh newdata inference runs transductive DAE transform seamlessly
  p_fresh <- predict_model(run_b5, te_dt[1:12, ], threads = 1L)
  expect_length(p_fresh, 12L)
  expect_true(all(is.finite(p_fresh)))
})

test_that("Batch 6: residual cat-pair / num-cat scoring, row_zero_count / row_skew / mahalanobis_dist, and Stage 2b ensemble-residual discovery work cleanly", {
  skip_if_not_installed("lightgbm")
  skip_if_not_installed("glmnet")
  withr::local_seed(1801)

  # 1. Higher-order Cat x Cat XOR residual and Discretized-Num x Cat residual detected by C++ proposer
  n <- 400L
  c1 <- factor(sample(c("A", "B", "C", "D"), n, replace = TRUE))
  c2 <- factor(sample(c("X", "Y", "Z", "W"), n, replace = TRUE))
  c3 <- factor(sample(c("P", "Q"), n, replace = TRUE))
  x1 <- stats::rnorm(n)
  x2 <- stats::rnorm(n)
  # Pure pairwise XOR interaction between c1 and c2 (zero main effects!)
  r_xor <- ifelse(((as.integer(c1) + as.integer(c2)) %% 2L) == 0L, 1.0, -1.0) + stats::rnorm(n, sd = 0.15)
  res_cp <- evoFE:::rcpp_score_residual_proposals(
    resid = r_xor,
    num_cols = list(x1, x2),
    cat_cols = list(as.integer(c1), as.integer(c2), as.integer(c3)),
    cat_cardinalities = c(4L, 4L, 2L),
    top_k = 8L, min_score = 1e-3, threads = 1L
  )
  expect_equal(res_cp$op[1L], "cat_pair_encode")
  expect_true(isTRUE(res_cp$col1_is_cat[1L]) && isTRUE(res_cp$col2_is_cat[1L]))
  expect_setequal(c(res_cp$col1[1L], res_cp$col2[1L]), c(1L, 2L))
  expect_gt(res_cp$score[1L], 0.5)

  # Pure Discretized-Num x Cat sign-flip residual (zero linear x1 effect, zero c3 main effect)
  r_nc <- ifelse(c3 == "P", ifelse(x1 > 0, 1.0, -1.0), ifelse(x1 > 0, -1.0, 1.0)) + stats::rnorm(n, sd = 0.15)
  res_nc <- evoFE:::rcpp_score_residual_proposals(
    resid = r_nc,
    num_cols = list(x1, x2),
    cat_cols = list(as.integer(c3)),
    cat_cardinalities = 2L,
    top_k = 8L, min_score = 1e-3, threads = 1L
  )
  expect_true(any(res_nc$op == "num_cat_pair_encode" & res_nc$col1 == 1L & res_nc$col2 == 1L))

  # 2. C++ row_zero_count, row_skew, and shrinkage mahalanobis_dist transformers
  df_t <- data.table::data.table(
    a = c(0, 1, 0, 10, stats::rnorm(46)),
    b = c(0, 2, 0, 0.1, stats::rnorm(46)),
    c = c(5, 3, 0, 0.1, stats::rnorm(46)),
    d = c(0, 4, 0, 0.1, stats::rnorm(46))
  )
  g_rz <- create_gene("row_zero_count", c("a", "b", "c", "d"))
  v_rz <- evo_transformers$row_zero_count$apply_func(df_t, g_rz, NULL)
  expect_equal(v_rz[1:3], c(3, 0, 4))

  g_sk <- create_gene("row_skew", c("a", "b", "c", "d"))
  v_sk <- evo_transformers$row_skew$apply_func(df_t, g_sk, NULL)
  expect_length(v_sk, nrow(df_t))
  expect_gt(v_sk[4L], 0.5) # strong positive right skew at (10, 0.1, 0.1, 0.1)
  expect_true(all(is.finite(v_sk) & v_sk >= -10 & v_sk <= 10))

  g_mh <- create_gene("mahalanobis_dist", c("a", "b", "c", "d"))
  st_mh <- evo_transformers$mahalanobis_dist$fit_func(df_t[5:50, ], g_mh, NULL)
  expect_true(isTRUE(st_mh$valid))
  v_mh_norm <- evo_transformers$mahalanobis_dist$apply_func(df_t[5:20, ], g_mh, st_mh)
  v_mh_out <- evo_transformers$mahalanobis_dist$apply_func(data.table::data.table(a = 15, b = -15, c = 15, d = -15), g_mh, st_mh)
  expect_gt(v_mh_out[1L], max(v_mh_norm))

  # 3. End-to-end Stage 2b ensemble-residual discovery + fresh predict_model()
  tr_2b <- data.table::data.table(x1 = x1[1:220], x2 = x2[1:220], x3 = stats::rnorm(220))
  tr_2b[, y := 1.5 * x1 - 1.2 * x2 + 2.5 * (x1 * x2) + stats::rnorm(.N, sd = 0.25)]
  te_2b <- data.table::data.table(x1 = x1[221:270], x2 = x2[221:270], x3 = stats::rnorm(50))
  run_2b <- run_competition_pipeline(
    train = tr_2b,
    test = te_2b,
    target_col = "y",
    task = "regression",
    metric = "rmse",
    preset = "fast",
    evaluators = c("lm", "lightgbm"),
    cv_folds = 3L,
    ensemble_residual_round = "all",
    threads = 1L,
    seed = 1801L,
    verbose = FALSE
  )
  expect_s3_class(run_2b, "evo_competition_run")
  expect_true(is.list(run_2b$stage2b_genes))
  expect_length(run_2b$predictions, nrow(te_2b))
  expect_true(all(is.finite(run_2b$predictions)))
  p_2b_fresh <- predict_model(run_2b, te_2b[1:10, ], threads = 1L)
  expect_length(p_2b_fresh, 10L)
  expect_true(all(is.finite(p_2b_fresh)))
})

test_that("verbose = TRUE logs all adaptive pipeline stages while verbose = FALSE stays silent and bit-identical", {
  skip_if_not_installed("glmnet")
  skip_if_not_installed("lightgbm")

  set.seed(2026)
  n_tr <- 260L
  n_te <- 40L
  mk_df <- function(n) {
    x1 <- stats::rnorm(n)
    x2 <- stats::rnorm(n)
    x3 <- stats::rnorm(n)
    x4 <- stats::rnorm(n)
    g <- factor(sample(c("a", "b", "c"), n, replace = TRUE))
    data.table::data.table(x1 = x1, x2 = x2, x3 = x3, x4 = x4, g = g)
  }
  tr <- mk_df(n_tr)
  tr[, y := 1.4 * x1 - 1.1 * x2 + 2.0 * (x1 * x2) + 0.5 * (g == "a") + stats::rnorm(.N, sd = 0.3)]
  te <- mk_df(n_te)

  run_loud <- NULL
  msgs_loud <- testthat::capture_messages({
    run_loud <- run_competition_pipeline(
      train = tr,
      test = te,
      target_col = "y",
      task = "regression",
      metric = "rmse",
      preset = "fast",
      evaluators = c("lm", "lightgbm"),
      tune_stage4 = "none",
      cv_folds = 3L,
      stage3_dae = "all",
      stage4_oof_stack_features = "all",
      stage4_multi_view = "all",
      stage5_residual_blender = "auto",
      ensemble_residual_round = "all",
      pseudo_label = "soft",
      preset_overrides = list(s2_gen = 2L, s2_pop = 2L),
      threads = 1L,
      seed = 4242L,
      verbose = TRUE
    )
  })
  log_txt <- paste(msgs_loud, collapse = "\n")

  expect_true(grepl("\\[Prior Micro-Probe\\]", log_txt))
  expect_true(grepl("\\[Prior Gate\\]", log_txt))
  expect_true(grepl("Bandit\\] Top families", log_txt))
  expect_true(grepl("Residual Proposer\\] Refreshed", log_txt))
  expect_true(grepl("\\[Stage 3 DAE\\] Fitting Swap-Noise DAE", log_txt))
  expect_true(grepl("\\[Stage 3 DAE\\] Appended", log_txt))
  expect_true(grepl("\\[Stage 3 View Tournament\\] Screening", log_txt))
  expect_true(grepl("\\[Stage 3 LOFO\\]", log_txt))
  expect_true(grepl("\\[Stage 3 Confirm\\]", log_txt))
  expect_true(grepl("\\[Stage 3 Cross-Family OOF\\]", log_txt))
  if (any(vapply(run_loud$stage3_views, function(v) isTRUE(v$cf_oof_accepted), logical(1L)))) {
    expect_true(grepl("\\[Stage 4 Cross-Family OOF\\]", log_txt))
  }
  expect_true(grepl("\\[Auto Tournament\\]", log_txt))
  expect_true(grepl("\\[Auto Select\\] Winner:", log_txt))
  expect_true(grepl("\\[Residual Blender\\]", log_txt))
  expect_true(grepl("\\[Stage 5 Calibrator\\]", log_txt))
  expect_true(grepl("\\[Stage 2b Ensemble-Residual\\]", log_txt))
  expect_true(grepl("\\[Stage 4.5 Pseudo-Label\\]", log_txt))

  run_quiet <- NULL
  msgs_quiet <- testthat::capture_messages({
    run_quiet <- run_competition_pipeline(
      train = tr,
      test = te,
      target_col = "y",
      task = "regression",
      metric = "rmse",
      preset = "fast",
      evaluators = c("lm", "lightgbm"),
      tune_stage4 = "none",
      cv_folds = 3L,
      stage3_dae = "all",
      stage4_oof_stack_features = "all",
      stage4_multi_view = "all",
      stage5_residual_blender = "auto",
      ensemble_residual_round = "all",
      pseudo_label = "soft",
      preset_overrides = list(s2_gen = 2L, s2_pop = 2L),
      threads = 1L,
      seed = 4242L,
      verbose = FALSE
    )
  })
  expect_length(msgs_quiet, 0L)
  expect_equal(run_loud$predictions, run_quiet$predictions, tolerance = 1e-12)
})










