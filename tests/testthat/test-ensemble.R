test_that("caruana_select selects candidates greedily and returns normalized weights", {
  set.seed(42)
  n <- 100
  y_true <- rnorm(n, mean = 10, sd = 2)

  # Generate candidate predictions with different errors
  cand1 <- y_true + rnorm(n, mean = 0, sd = 1.0)
  cand2 <- y_true + rnorm(n, mean = 0, sd = 1.5)
  cand3 <- y_true + rnorm(n, mean = 0, sd = 2.0)

  val_preds_list <- list(island_1 = cand1, island_2 = cand2, island_3 = cand3)

  res <- caruana_select(
    y_true = y_true,
    val_preds_list = val_preds_list,
    task = "regression",
    metric = "default",
    rounds = 20,
    bag_samples = FALSE
  )

  expect_named(res$weights, c("island_1", "island_2", "island_3"))
  expect_equal(sum(res$weights), 1.0)
  expect_equal(nrow(res$history), 20)
  expect_true(res$weights["island_1"] > 0)
})

test_that("ensemble_islands validates inputs correctly", {
  data(mtcars)

  expect_error(
    ensemble_islands("not_a_recipe", data = mtcars),
    "must be an object of class 'evo_recipe'"
  )

  # Fake recipe without island_bests
  fake_recipe <- structure(list(best_individual = list(all_numeric_cols = "mpg")), class = "evo_recipe")
  expect_error(
    ensemble_islands(fake_recipe, data = mtcars, target_col = "mpg"),
    "No valid validation prediction vectors found"
  )

  # Non-existent target column
  expect_error(
    ensemble_islands(fake_recipe, data = mtcars, target_col = "nonexistent_col"),
    "Target column 'nonexistent_col' not found in 'data'"
  )
})

test_that("ensemble_islands works for binary classification and predict_model/print/summary S3 methods", {
  data(mtcars)
  df <- mtcars
  df$am <- as.integer(df$am)

  recipe <- evolve_features(
    data = df,
    target_col = "am",
    task = "classification",
    evaluator = "xgboost",
    generations = 2,
    pop_size = 2,
    islands = 3,
    cv_folds = 2,
    verbose = FALSE
  )

  expect_true(!is.null(recipe$island_bests))
  expect_equal(length(recipe$island_bests), 3)

  ens <- ensemble_islands(recipe, data = df, caruana_rounds = 10, verbose = FALSE)

  expect_s3_class(ens, "evo_ensemble")
  expect_true(sum(ens$weights) == 1.0)
  expect_true(length(ens$active_models) > 0)

  # Positional method = "caruana"
  ens_pos_caruana <- ensemble_islands(recipe, df, "caruana", caruana_rounds = 5, verbose = FALSE)
  expect_s3_class(ens_pos_caruana, "evo_ensemble")
  expect_equal(ens_pos_caruana$method, "caruana")

  # Positional method = "stack"
  ens_pos_stack <- ensemble_islands(recipe, df, "stack", seed = 1, verbose = FALSE)
  expect_s3_class(ens_pos_stack, "evo_ensemble")
  expect_equal(ens_pos_stack$method, "stack")

  # Predict model
  preds <- predict_model(ens, df[1:5, ])
  expect_true(is.numeric(preds))
  expect_equal(length(preds), 5)

  # Predict features
  feat_dt <- predict(ens, df[1:5, ])
  expect_s3_class(feat_dt, "data.table")
  expect_equal(nrow(feat_dt), 5)

  # S3 output checks
  expect_output(print(ens), "An evoFE Island Ensemble \\(Caruana\\)")
  sum_ens <- summary(ens)
  expect_s3_class(sum_ens, "summary_evo_ensemble")
  expect_output(print(sum_ens), "Summary of evoFE Caruana Ensemble")})

test_that("ensemble_islands works for regression tasks", {
  data(mtcars)

  recipe <- evolve_features(
    data = mtcars,
    target_col = "mpg",
    task = "regression",
    evaluator = "xgboost",
    generations = 2,
    pop_size = 2,
    islands = 2,
    cv_folds = 2,
    verbose = FALSE
  )

  ens <- ensemble_islands(recipe, data = mtcars, caruana_rounds = 10, verbose = FALSE)

  expect_s3_class(ens, "evo_ensemble")
  preds <- predict_model(ens, mtcars[1:5, ])
  expect_true(is.numeric(preds))
  expect_equal(length(preds), 5)
})

test_that("evolve_features supports per-island evaluators vector and ensemble_islands ensembles them", {
  testthat::skip_if_not_installed("glmnet")
  data(mtcars)
  df <- mtcars
  df$am <- as.integer(df$am)

  recipe <- evolve_features(
    data = df,
    target_col = "am",
    task = "classification",
    evaluator = c("xgboost", "lightgbm", "lm"),
    generations = 2,
    pop_size = 2,
    islands = 3,
    cv_folds = 2,
    verbose = FALSE
  )

  expect_equal(length(recipe$island_bests), 3)
  expect_equal(recipe$island_bests[[1]]$evaluator, "xgboost")
  expect_equal(recipe$island_bests[[2]]$evaluator, "lightgbm")
  expect_equal(recipe$island_bests[[3]]$evaluator, "lm")

  ens <- ensemble_islands(recipe, data = df, caruana_rounds = 10, verbose = FALSE)

  expect_s3_class(ens, "evo_ensemble")
  preds <- predict_model(ens, df[1:5, ])
  expect_true(is.numeric(preds))
  expect_equal(length(preds), 5)
})

test_that("ensemble_islands supports cross-recipe ensembling from a list of evo_recipe objects", {
  data(mtcars)
  df <- mtcars
  df$am <- as.integer(df$am)

  recipe_xgb <- evolve_features(
    data = df, target_col = "am", task = "classification", evaluator = "xgboost",
    generations = 2, pop_size = 2, islands = 2, cv_folds = 2, verbose = FALSE
  )

  recipe_lgb <- evolve_features(
    data = df, target_col = "am", task = "classification", evaluator = "lightgbm",
    generations = 2, pop_size = 2, islands = 2, cv_folds = 2, verbose = FALSE
  )

  ens <- ensemble_islands(
    recipe = list(xgb = recipe_xgb, lgb = recipe_lgb),
    data = df,
    caruana_rounds = 15,
    verbose = FALSE
  )

  expect_s3_class(ens, "evo_ensemble")
  expect_true(length(ens$active_models) > 0)

  preds <- predict_model(ens, df[1:5, ])
  expect_true(is.numeric(preds))
  expect_equal(length(preds), 5)
})

test_that("ensemble_islands method = 'stack' runs on regression with honest CV fitness", {
  testthat::skip_on_cran()
  testthat::skip_if_not_installed("glmnet")
  data(mtcars)
  set.seed(42)

  rec <- evolve_features(
    data = mtcars, target_col = "mpg", task = "regression", evaluator = "lm",
    generations = 1, pop_size = 4, cv_folds = 3, islands = 3, verbose = FALSE
  )

  ens <- ensemble_islands(rec, data = mtcars, method = "stack", seed = 1, verbose = FALSE)

  expect_s3_class(ens, "evo_ensemble")
  expect_identical(ens$method, "stack")
  expect_null(ens$caruana_history)
  expect_true(is.finite(ens$stack_cv_fitness))
  expect_true(is.finite(ens$ensemble_val_fitness))
  expect_true(all(ens$weights >= 0))
  expect_equal(sum(ens$weights), 1, tolerance = 1e-8)
  expect_true(length(ens$active_models) > 0)

  preds <- predict_model(ens, mtcars[1:5, ])
  expect_true(is.numeric(preds))
  expect_equal(length(preds), 5)
})

test_that("stacked weights are reproducible under a fixed seed", {
  testthat::skip_on_cran()
  testthat::skip_if_not_installed("glmnet")
  data(mtcars)
  set.seed(42)

  rec <- evolve_features(
    data = mtcars, target_col = "mpg", task = "regression", evaluator = "lm",
    generations = 1, pop_size = 4, cv_folds = 3, islands = 3, verbose = FALSE
  )

  a <- ensemble_islands(rec, data = mtcars, method = "stack", seed = 11, verbose = FALSE)
  b <- ensemble_islands(rec, data = mtcars, method = "stack", seed = 11, verbose = FALSE)

  expect_equal(a$weights, b$weights)
  expect_equal(a$stack_cv_fitness, b$stack_cv_fitness)
})

test_that("ensemble_islands method = 'stack' supports binary classification and multiclass", {
  testthat::skip_on_cran()
  testthat::skip_if_not_installed("glmnet")

  df_bin <- mtcars
  df_bin$am <- as.integer(df_bin$am)
  set.seed(42)
  rec_bin <- evolve_features(
    data = df_bin, target_col = "am", task = "classification", evaluator = "lm",
    generations = 1, pop_size = 4, cv_folds = 3, islands = 2, verbose = FALSE
  )
  ens_bin <- ensemble_islands(rec_bin, data = df_bin, method = "stack", seed = 2, verbose = FALSE)
  expect_s3_class(ens_bin, "evo_ensemble")
  expect_true(is.finite(ens_bin$stack_cv_fitness))

  set.seed(7)
  rec_multi <- evolve_features(
    data = iris, target_col = "Species", task = "multiclass", evaluator = "xgboost",
    generations = 1, pop_size = 3, cv_folds = 3, islands = 3, verbose = FALSE
  )
  ens_multi <- ensemble_islands(rec_multi, data = iris, method = "stack",
                                stack_folds = 3, seed = 3, verbose = FALSE)
  expect_s3_class(ens_multi, "evo_ensemble")
  expect_true(is.finite(ens_multi$stack_cv_fitness))
  expect_true(all(ens_multi$weights >= 0))
  expect_equal(sum(ens_multi$weights), 1, tolerance = 1e-8)

  preds <- predict_model(ens_multi, iris[1:6, ])
  expect_true(is.numeric(preds))
})

test_that("stack method falls back to internal folds in split mode", {
  testthat::skip_on_cran()
  testthat::skip_if_not_installed("glmnet")
  data(mtcars)
  set.seed(42)

  rec <- evolve_features(
    data = mtcars, target_col = "mpg", task = "regression", evaluator = "lm",
    generations = 1, pop_size = 4, islands = 2,
    evaluation_strategy = "split", verbose = FALSE
  )

  msgs <- character(0)
  ens <- withCallingHandlers(
    ensemble_islands(rec, data = mtcars, method = "stack", seed = 4, verbose = TRUE),
    message = function(m) {
      msgs <<- c(msgs, m$message)
      invokeRestart("muffleMessage")
    }
  )

  expect_s3_class(ens, "evo_ensemble")
  expect_true(any(grepl("internal folds", msgs)))
  expect_true(is.finite(ens$stack_cv_fitness))
})

test_that("ensemble_islands harmonizes mixed recipes with different evaluation strategies (split + cv)", {
  testthat::skip_on_cran()
  testthat::skip_if_not_installed("glmnet")
  data(iris)
  set.seed(42)

  rec1 <- evolve_features(
    data = iris, target_col = "Species", task = "multiclass", evaluator = "lightgbm",
    generations = 1, pop_size = 2, islands = 2, evaluation_strategy = "split", verbose = FALSE
  )
  rec2 <- evolve_features(
    data = iris, target_col = "Species", task = "multiclass", evaluator = "lightgbm",
    generations = 1, pop_size = 2, islands = 2, evaluation_strategy = "cv", cv_folds = 2, verbose = FALSE
  )

  res <- list(recipe1 = rec1, recipe2 = rec2)

  ens_stack <- ensemble_islands(res, data = iris, method = "stack", threads = 2, verbose = FALSE)
  expect_s3_class(ens_stack, "evo_ensemble")
  expect_true(is.finite(ens_stack$stack_cv_fitness))
  expect_equal(sum(ens_stack$weights), 1, tolerance = 1e-8)
  preds_s <- predict_model(ens_stack, iris[1:5, ])
  expect_true(is.matrix(preds_s) || is.numeric(preds_s))

  ens_car <- ensemble_islands(res, data = iris, method = "caruana", caruana_rounds = 10, threads = 2, verbose = FALSE)
  expect_s3_class(ens_car, "evo_ensemble")
  expect_true(is.finite(ens_car$ensemble_val_fitness))
  expect_equal(sum(ens_car$weights), 1, tolerance = 1e-8)
  preds_c <- predict_model(ens_car, iris[1:5, ])
  expect_true(is.matrix(preds_c) || is.numeric(preds_c))
})

test_that("ensemble_islands method = 'stack' handles metacv tournament recipes with incomplete fold predictions", {
  skip_on_cran()
  set.seed(42)
  res <- evolve_features(
    iris, "Species",
    task = "multiclass",
    evaluation_strategy = "metacv",
    metacv_selection = "tournament",
    islands = 3,
    generations = 1,
    pop_size = 3,
    verbose = FALSE
  )
  ens <- ensemble_islands(res, iris, method = "stack", verbose = FALSE)
  expect_s3_class(ens, "evo_ensemble")
  expect_equal(ens$method, "stack")
  expect_true(is.finite(ens$stack_cv_fitness))
  expect_true(ens$stack_cv_fitness > -Inf)
  expect_true(is.finite(ens$ensemble_val_fitness))
  expect_true(ens$ensemble_val_fitness > -Inf)
  expect_equal(sum(ens$weights), 1, tolerance = 1e-8)
})

test_that("ensemble_islands method = 'equal' and 'uniform' work on standard and metacv recipes", {
  data(mtcars)
  df <- mtcars
  df$am <- as.integer(df$am)

  rec <- evolve_features(
    df, "am",
    task = "classification",
    evaluator = "lightgbm",
    evaluation_strategy = "metacv",
    metacv_selection = "fitness",
    islands = 3,
    generations = 1,
    pop_size = 2,
    verbose = FALSE
  )

  # Test method = 'equal'
  ens_eq <- ensemble_islands(rec, df, method = "equal", verbose = FALSE)
  expect_s3_class(ens_eq, "evo_ensemble")
  expect_equal(ens_eq$method, "equal")
  expect_equal(length(ens_eq$weights), 3)
  expect_equal(unname(ens_eq$weights), rep(1 / 3, 3), tolerance = 1e-8)

  # Test alias method = 'uniform'
  ens_uni <- ensemble_islands(rec, df, method = "uniform", verbose = FALSE)
  expect_s3_class(ens_uni, "evo_ensemble")
  expect_equal(ens_uni$method, "equal")

  # Predict model on new data works
  preds_eq <- predict_model(ens_eq, df[1:4, ])
  expect_equal(length(preds_eq), 4)
  expect_true(is.numeric(preds_eq))
})

test_that("ensemble_islands caches aligned predictions by reference in recipe$alignment_cache", {
  data(mtcars)
  df <- mtcars
  df$am <- as.integer(df$am)

  rec <- evolve_features(
    df, "am",
    task = "classification",
    evaluator = "lightgbm",
    evaluation_strategy = "metacv",
    metacv_selection = "fitness",
    islands = 3,
    generations = 1,
    pop_size = 2,
    verbose = FALSE
  )

  expect_true(!is.null(rec$alignment_cache))
  expect_true(is.environment(rec$alignment_cache))

  # First call with Caruana runs alignment
  out_first <- testthat::capture_messages({
    ens1 <- ensemble_islands(rec, df, method = "caruana", caruana_rounds = 5, verbose = TRUE)
  })
  expect_true(any(grepl("Aligning out-of-fold validation predictions", out_first)))

  # Second call with Stacking hits the cache
  out_second <- testthat::capture_messages({
    ens2 <- ensemble_islands(rec, df, method = "stack", verbose = TRUE)
  })
  expect_true(any(grepl("\\[Cache Hit\\] Using cached aligned", out_second)))
  expect_s3_class(ens2, "evo_ensemble")
  expect_equal(ens2$method, "stack")
})

test_that("ensemble_islands inherits extra parameters and threads from recipe", {
  # Mock evaluator that records arguments passed to train_func
  recorded_args <- new.env(parent = emptyenv())
  register_evaluator(
    "param_tracker_eval",
    train_func = function(x_train, y_train, x_val = NULL, y_val = NULL,
                          task = "regression", threads = 2, num_class = NULL, ...) {
      args <- list(...)
      recorded_args$last_threads <- threads
      recorded_args$last_batch_size <- args$batch_size
      recorded_args$last_custom_flag <- args$custom_flag
      list(
        model = list(weights = colMeans(x_train)),
        predictions = if (!is.null(x_val)) rowMeans(x_val) else NULL,
        importances = stats::setNames(rep(1, ncol(x_train)), colnames(x_train))
      )
    },
    predict_func = function(model, x_new, task, ...) {
      rowMeans(x_new)
    }
  )

  df <- data.frame(x1 = rnorm(30), x2 = rnorm(30), y = rnorm(30))

  rec <- evolve_features(
    df, "y",
    task = "regression",
    evaluator = "param_tracker_eval",
    islands = 2,
    generations = 1,
    pop_size = 2,
    threads = 8,
    batch_size = 2048,
    custom_flag = "inherited_value",
    verbose = FALSE
  )

  expect_equal(rec$threads, 8)
  expect_equal(rec$extra_args$batch_size, 2048)
  expect_equal(rec$extra_args$custom_flag, "inherited_value")

  # Ensemble should inherit threads = 8 and batch_size = 2048 without re-specifying
  ens <- ensemble_islands(rec, df, method = "equal", verbose = FALSE)

  expect_equal(ens$threads, 8)
  expect_equal(recorded_args$last_threads, 8)
  expect_equal(recorded_args$last_batch_size, 2048)
  expect_equal(recorded_args$last_custom_flag, "inherited_value")

  # Overriding in ensemble_islands should take precedence
  ens_override <- ensemble_islands(
    rec, df, method = "equal",
    threads = 4, batch_size = 1024, custom_flag = "overridden",
    verbose = FALSE
  )
  expect_equal(ens_override$threads, 4)
  expect_equal(recorded_args$last_threads, 4)
  expect_equal(recorded_args$last_batch_size, 1024)
  expect_equal(recorded_args$last_custom_flag, "overridden")
})

test_that("ensemble_islands supports rank_average parameter and defaults for auc", {
  df <- data.frame(
    x1 = rnorm(40),
    x2 = rnorm(40),
    y = rep(c(0, 1), each = 20)
  )

  rec_auc <- evolve_features(
    df, "y",
    task = "classification",
    evaluator = "lightgbm",
    metric = "auc",
    islands = 2,
    generations = 1,
    pop_size = 2,
    cv_folds = 2,
    verbose = FALSE
  )

  # Should default to TRUE when metric is auc
  ens_default <- ensemble_islands(rec_auc, df, method = "equal", verbose = FALSE)
  expect_true(ens_default$rank_average)

  p_ens <- predict_model(ens_default, df)
  expect_equal(length(p_ens), nrow(df))
  expect_true(all(p_ens >= 0 & p_ens <= 1))

  # Explicit override rank_average = FALSE
  ens_no_rank <- ensemble_islands(rec_auc, df, method = "equal", rank_average = FALSE, verbose = FALSE)
  expect_false(ens_no_rank$rank_average)

  # caruana method with rank_average = TRUE
  ens_caruana <- ensemble_islands(rec_auc, df, method = "caruana", rank_average = TRUE, caruana_rounds = 5, verbose = FALSE)
  expect_true(ens_caruana$rank_average)

  p_caruana <- predict_model(ens_caruana, df)
  expect_equal(length(p_caruana), nrow(df))
  expect_true(all(p_caruana >= 0 & p_caruana <= 1))
})

test_that("ensemble_islands excludes holdout rows on 3-way split recipes and multiclass rank_average is batch-size invariant", {
  set.seed(77)
  n <- 60
  df_split <- data.frame(
    x1 = stats::rnorm(n),
    x2 = stats::rnorm(n),
    y = stats::rnorm(n)
  )

  rec_split <- evolve_features(
    df_split, "y",
    task = "regression",
    evaluator = "realmlp",
    evaluation_strategy = "split",
    split_ratio = c(0.6, 0.2, 0.2),
    islands = 2,
    generations = 1,
    pop_size = 2,
    realmlp_epochs = 10,
    verbose = FALSE
  )

  n_non_holdout <- sum(rec_split$split_ids != "holdout")
  ens_split <- ensemble_islands(rec_split, df_split, method = "equal", verbose = FALSE)
  expect_s3_class(ens_split, "evo_ensemble")
  for (ind_act in ens_split$active_recipes) {
    expect_lte(ind_act$train_size, n_non_holdout)
  }

  # Multiclass rank_average batch-size invariance (single row vs batch uses same validation ECDF)
  rec_mc <- evolve_features(
    iris, "Species",
    task = "multiclass",
    evaluator = "realmlp",
    islands = 2,
    generations = 1,
    pop_size = 2,
    cv_folds = 2,
    realmlp_epochs = 10,
    verbose = FALSE
  )
  ens_mc_rank <- ensemble_islands(rec_mc, iris, method = "equal", rank_average = TRUE, verbose = FALSE)
  preds_batch <- predict_model(ens_mc_rank, iris[1:5, ])
  preds_single <- predict_model(ens_mc_rank, iris[1, , drop = FALSE])
  expect_equal(as.numeric(preds_batch[1, ]), as.numeric(preds_single[1, ]), tolerance = 1e-5)
})

test_that("apply_individual with validate_genes = FALSE preserves accepted genes during full-data refit", {
  withr::with_options(list(evoFE.redundancy_cor_threshold = 0.99), {
    dt <- data.table::data.table(
      x1 = seq(1, 20, length.out = 20),
      x2 = seq(1, 20, length.out = 20) + stats::rnorm(20, sd = 1e-4),
      y = seq(1, 20, length.out = 20)
    )
    g <- create_gene("add", c("x1", "x2"))
    ind <- create_individual(genes = list(g), numeric_cols = c("x1", "x2"))

    # With validate_genes = TRUE and target_col set, add(x1, x2) is collinear (>0.99) with x1 and gets pruned
    res_pruned <- apply_individual(ind, data.table::copy(dt), NULL, target_col = "y",
                                   allow_prune = TRUE, validate_genes = TRUE)
    expect_length(res_pruned$ind$genes, 0L)

    # With validate_genes = FALSE (post-evolution refit), the accepted gene is preserved
    res_kept <- apply_individual(ind, data.table::copy(dt), NULL, target_col = "y",
                                 allow_prune = TRUE, validate_genes = FALSE)
    expect_length(res_kept$ind$genes, 1L)
    expect_true(g$output_col %in% names(res_kept$train))
  })
})

test_that("stratified CV folds and LOO target encoding and post-hoc calibration work end-to-end", {
  # 1. Stratified CV folds preserve minority class across all folds
  set.seed(42)
  df_imb <- data.frame(
    x = stats::rnorm(50),
    y = c(rep(1L, 5), rep(0L, 45))
  )
  folds_strat <- .build_cv_folds(df_imb, cv_folds = 5, strategy = "random",
                                 target_col = "y", task = "classification")
  for (k in 1:5) {
    expect_equal(sum(df_imb$y[folds_strat == k] == 1L), 1L)
  }

  # 2. LOO target encoding prevents self-target leakage on training split while using full map on val
  tr_dt <- data.table::data.table(
    cat = factor(c("A", "A", "B", "B")),
    y = c(1, 0, 1, 0)
  )
  va_dt <- data.table::data.table(
    cat = factor(c("A", "B")),
    y = c(1, 0)
  )
  g_te <- create_gene("target_encode", "cat")
  res_te <- apply_gene(g_te, data.table::copy(tr_dt), data.table::copy(va_dt),
                       target_col = "y", validate_genes = FALSE)
  # Row 1 (cat = A, y = 1) has LOO target = 0 inside category A, whereas Row 2 (cat = A, y = 0) has LOO target = 1
  expect_lt(res_te$train[[g_te$output_col]][1], res_te$train[[g_te$output_col]][2])
  # Validation set uses the full-fold category map (identical for all A rows)
  expect_equal(res_te$val[[g_te$output_col]][1], 0.5, tolerance = 1e-6)

  # 3. Post-hoc calibration for ts_refinement and cal_rmse / cal_mae
  set.seed(99)
  y_bin <- rep(c(0, 1), each = 30)
  # Overconfident uncalibrated probabilities
  p_raw <- ifelse(y_bin == 1, 0.99, 0.01)
  p_raw[c(1, 31)] <- c(0.99, 0.01) # misclassified points with high confidence
  cal_ts <- fit_post_calibrator(y_bin, p_raw, task = "classification", metric = "ts_refinement")
  expect_equal(cal_ts$type, "ts_binary")
  expect_lt(cal_ts$beta, 1.0) # temperature T > 1 softens overconfident logits
  p_cal <- apply_post_calibrator(p_raw, cal_ts)
  raw_ll <- -mean(y_bin * log(p_raw) + (1 - y_bin) * log(1 - p_raw))
  cal_ll <- -mean(y_bin * log(p_cal) + (1 - y_bin) * log(1 - p_cal))
  expect_lt(cal_ll, raw_ll)

  # Linear post-hoc calibration for cal_rmse and cal_mae
  x_reg <- seq(-2, 2, length.out = 40)
  y_reg <- 10 + 3 * x_reg
  cal_l2 <- fit_post_calibrator(y_reg, x_reg, task = "regression", metric = "cal_rmse")
  expect_equal(cal_l2$type, "linear")
  expect_equal(cal_l2$a, 10, tolerance = 1e-6)
  expect_equal(cal_l2$b, 3, tolerance = 1e-6)
  expect_equal(apply_post_calibrator(x_reg, cal_l2), y_reg, tolerance = 1e-6)

  cal_l1 <- fit_post_calibrator(y_reg, x_reg, task = "regression", metric = "cal_mae")
  expect_equal(cal_l1$type, "linear")
  expect_equal(apply_post_calibrator(x_reg, cal_l1), y_reg, tolerance = 1e-3)
})

test_that("bag_folds = TRUE trains and averages K fold models in evolve_features and ensemble_islands", {
  set.seed(42)
  df <- data.frame(
    x1 = stats::rnorm(60),
    x2 = stats::rnorm(60),
    cat = factor(sample(c("A", "B", "C"), 60, replace = TRUE))
  )
  df$y <- as.integer(df$x1 + ifelse(df$cat == "A", 0.8, -0.4) > 0)

  rec_bag <- evolve_features(
    df, "y",
    task = "classification",
    evaluator = "realmlp",
    generations = 1,
    pop_size = 2,
    cv_folds = 3,
    bag_folds = TRUE,
    realmlp_epochs = 10,
    verbose = FALSE
  )

  expect_true(isTRUE(rec_bag$bag_folds))
  expect_length(rec_bag$fold_models, 3L)

  preds_bag <- predict_model(rec_bag, df[1:10, ])
  preds_single <- predict_model(rec_bag, df[1:10, ], bag_folds = FALSE)
  expect_length(preds_bag, 10L)
  expect_true(all(preds_bag >= 0 & preds_bag <= 1))
  # K-fold bagged predictions differ from single unvalidated full-data refit
  expect_false(isTRUE(all.equal(preds_bag, preds_single)))

  # ensemble_islands inherits bag_folds and reuses fold_models without retraining
  ens_bag <- ensemble_islands(rec_bag, df, method = "equal", verbose = FALSE)
  expect_true(isTRUE(ens_bag$bag_folds))
  expect_false(is.null(ens_bag$active_fold_models))
  ens_preds <- predict_model(ens_bag, df[1:10, ])
  expect_equal(ens_preds, preds_bag, tolerance = 1e-12)
})

test_that("cross-island cat_schema does not bleed onto numeric islands in ensemble_islands", {
  testthat::skip_if_not_installed("glmnet")
  data(mtcars)
  df <- mtcars
  df$am <- as.integer(df$am)

  dt_num <- data.table::as.data.table(df[, setdiff(names(df), "am")])
  dt_num[, gene_wt := wt]
  foreign_cs <- list(
    cols = 11L,
    names = "qbc_dummy",
    levels = list(qbc_dummy = c("1", "2")),
    cardinalities = c(qbc_dummy = 2L)
  )
  x_san <- .sanitize_feature_matrix(dt_num, cat_schema = foreign_cs)
  expect_null(attr(x_san, "cat_schema", exact = TRUE))

  set.seed(123)
  rec <- suppressWarnings(evolve_features(
    data = df,
    target_col = "am",
    task = "classification",
    evaluator = "xgboost",
    generations = 1,
    pop_size = 2,
    islands = 2,
    cv_folds = 2,
    verbose = FALSE
  ))

  num_cols <- setdiff(names(df), "am")
  g_cat <- create_gene("quantile_binning_cat", input_cols = "mpg")
  g_num <- create_gene("smooth_clip", input_cols = "wt")

  ind1 <- create_individual(list(g_cat), numeric_cols = num_cols, categorical_cols = character(0), datetime_cols = character(0))
  ind2 <- create_individual(list(g_num), numeric_cols = num_cols, categorical_cols = character(0), datetime_cols = character(0))

  res1 <- apply_individual(ind1, data.table::as.data.table(df), target_col = "am", validate_genes = FALSE)
  feats1 <- extract_individual_features(res1$ind, target_col = "am")
  x1 <- .sanitize_feature_matrix(res1$train[, feats1, with = FALSE])
  ind1 <- strip_loo_state(res1$ind)
  ind1$cat_schema <- attr(x1, "cat_schema", exact = TRUE)
  ind1$evaluator <- "xgboost"

  set.seed(1)
  p1 <- stats::runif(nrow(df), 0.1, 0.9)
  p2 <- stats::runif(nrow(df), 0.1, 0.9)
  p1[df$am == 1] <- pmin(0.95, p1[df$am == 1] + 0.2)
  p2[df$am == 1] <- pmin(0.95, p2[df$am == 1] + 0.15)
  ind1$val_preds <- p1
  ind1$y_val <- df$am
  ind1$raw_fitness <- 0.85
  ind1$fitness <- 0.85

  ind2$evaluator <- "xgboost"
  ind2$val_preds <- p2
  ind2$y_val <- df$am
  ind2$raw_fitness <- 0.84
  ind2$fitness <- 0.84

  rec$best_individual <- ind1
  rec$cat_schema <- ind1$cat_schema
  rec$best_model <- NULL
  rec$island_bests <- list(ind1, ind2)
  rec$aligned_island_preds <- NULL
  rec$aligned_island_y <- NULL

  ens <- suppressWarnings(ensemble_islands(rec, df, method = "stack", seed = 1, verbose = FALSE))
  expect_s3_class(ens, "evo_ensemble")
  expect_true("recipe1_island_1" %in% names(ens$active_cat_schemas))
  expect_false("recipe1_island_2" %in% names(ens$active_cat_schemas))

  preds <- predict_model(ens, df[1:5, ])
  expect_length(preds, 5L)
  expect_true(all(is.finite(preds) & preds >= 0 & preds <= 1))
})

test_that("Batch 3B: caruana logit space, metric-aware stacking, smooth rank mapper, and blender order work", {
  skip_if_not_installed("glmnet")
  withr::local_seed(777)

  # 1. caruana_select with stack_space = "logit" matches logit blending fitness
  n <- 120L
  y <- rbinom(n, 1L, 0.4)
  z_good <- ifelse(y == 1L, stats::rnorm(n, 1.5, 0.7), stats::rnorm(n, -1.5, 0.7))
  z_other <- ifelse(y == 1L, stats::rnorm(n, 0.8, 0.9), stats::rnorm(n, -0.8, 0.9))
  p_list <- list(m1 = stats::plogis(z_good), m2 = stats::plogis(z_other))

  car_log <- evoFE:::caruana_select(
    y_true = y, val_preds_list = p_list,
    task = "classification", metric = "logloss",
    rounds = 15L, stack_space = "logit", verbose = FALSE
  )
  blend_log <- evoFE:::.blend_ensemble_preds(p_list, car_log$weights, stack_space = "logit")
  expect_equal(car_log$final_fitness, evoFE:::compute_metric(y, blend_log, "classification", "logloss"), tolerance = 1e-12)

  # 2. .stack_select directly optimizes AUC and MAE and uses diagonal multinomial weights
  p_auc_good <- stats::plogis(ifelse(y == 1L, stats::rnorm(n, 2.0, 0.4), stats::rnorm(n, -2.0, 0.4)))
  p_auc_weak <- stats::runif(n, 0.2, 0.8)
  st_auc <- evoFE:::.stack_select(
    y_true = y,
    val_preds_list = list(strong = p_auc_good, noise = p_auc_weak),
    task = "classification", metric = "auc", seed = 1L, verbose = FALSE
  )
  expect_gt(st_auc$weights[["strong"]], 0.85)
  expect_true(!is.null(st_auc$pooled_preds))
  expect_length(st_auc$pooled_preds, n)

  y_reg <- seq(1, 20, length.out = n) + stats::rnorm(n, sd = 0.5)
  p_mae_good <- y_reg + stats::rnorm(n, sd = 0.3)
  p_mae_bad <- y_reg + stats::rnorm(n, sd = 8.0)
  st_mae <- evoFE:::.stack_select(
    y_true = y_reg,
    val_preds_list = list(good = p_mae_good, bad = p_mae_bad),
    task = "regression", metric = "mae", seed = 1L, verbose = FALSE
  )
  expect_gt(st_mae$weights[["good"]], 0.85)

  # Multinomial diagonal vs permuted cross-class model
  n_mc <- 90L
  lv <- c("c0", "c1", "c2")
  y_mc_idx <- rep(0:2, each = 30L)
  p_mc_diag <- matrix(0.1, nrow = n_mc, ncol = 3L, dimnames = list(NULL, lv))
  p_mc_diag[cbind(seq_len(n_mc), y_mc_idx + 1L)] <- 0.8
  p_mc_perm <- p_mc_diag[, c(2L, 3L, 1L), drop = FALSE]
  colnames(p_mc_perm) <- lv
  st_mc <- evoFE:::.stack_select(
    y_true = y_mc_idx,
    val_preds_list = list(diag_ok = p_mc_diag, permuted = p_mc_perm),
    task = "multiclass", metric = "logloss", num_class = 3L, classes = lv,
    stack_space = "prob", seed = 1L, verbose = FALSE
  )
  expect_gt(st_mc$weights[["diag_ok"]], 0.90)

  # 3. .make_smooth_rank_mapper avoids upper/lower tail ties
  vp <- seq(0.1, 0.9, length.out = 50L)
  rmap <- evoFE:::.make_smooth_rank_mapper(vp)
  lo_vals <- rmap(c(-0.5, -0.1, 0.05))
  hi_vals <- rmap(c(0.95, 1.2, 2.0))
  expect_true(all(diff(lo_vals) > 0) && all(lo_vals > 0) && all(lo_vals < rmap(0.1)))
  expect_true(all(diff(hi_vals) > 0) && all(hi_vals < 1) && all(hi_vals > rmap(0.9)))

  # 4. .build_residual_design excludes supervised/tainted genes at fit time
  dt_rb <- data.table::data.table(x1 = stats::rnorm(60L), c1 = factor(sample(c("A", "B"), 60L, TRUE)), y = rbinom(60L, 1L, 0.5))
  g_te <- create_gene("target_encode", "c1")
  g_unsup <- create_gene("log", "x1")
  ind_rb <- create_individual(list(g_te, g_unsup), numeric_cols = "x1", categorical_cols = "c1")
  des_rb <- evoFE:::.build_residual_design(list(m1 = ind_rb), dt_rb, target_col = "y", mode = "lm")
  expect_false(g_te$output_col %in% des_rb$spec$feature_names)
  expect_true(g_unsup$output_col %in% des_rb$spec$feature_names)

  # 5. Multiclass rank_average switches metric to "auc" and stores rank_ecdfs without duplicate index keys
  df_mc <- data.frame(x1 = stats::rnorm(90L), x2 = stats::rnorm(90L), y = factor(rep(lv, 30L)))
  rec_mc <- evolve_features(
    df_mc, "y", task = "multiclass", evaluator = "lm",
    generations = 1L, pop_size = 2L, islands = 2L, cv_folds = 2L, verbose = FALSE
  )
  ens_mc_rank <- ensemble_islands(
    rec_mc, df_mc, method = "equal", metric = "ts_refinement",
    rank_average = TRUE, train_models = FALSE, verbose = FALSE
  )
  expect_equal(ens_mc_rank$metric, "auc")
  expect_false(any(c("1", "2") %in% names(ens_mc_rank$rank_ecdfs)))
})

test_that("LAPS pair lookahead, D1 correlation penalty scaling, and as_oof_recipe work cleanly", {
  skip_if_not_installed("glmnet")

  # 1. Pair lookahead improves over 1-step greedy on complementary pair
  set.seed(505)
  n <- 120L
  x1 <- stats::rnorm(n)
  x2 <- stats::rnorm(n)
  y <- x1 + x2
  p_a <- 2.0 * x1
  p_b <- 2.0 * x2
  p_c <- 0.6 * y # Best standalone (RMSE ~0.57), worse than 1/3*(p_c + p_a + p_b) (RMSE ~0.19)
  res_laps <- caruana_select(
    y_true = y,
    val_preds_list = list(a = p_a, b = p_b, c = p_c),
    task = "regression",
    metric = "rmse",
    rounds = 6L,
    patience = 4L,
    bag_samples = FALSE,
    pair_lookahead = TRUE,
    seed = 505L,
    verbose = FALSE
  )
  expect_gt(res_laps$weights[["a"]] + res_laps$weights[["b"]], 0.5)

  # 2. Correlation-group penalty scaling penalizes near-duplicate block vs unique diverse model
  dup1 <- y + stats::rnorm(n, sd = 0.25)
  dup2 <- dup1 + stats::rnorm(n, sd = 0.005)
  dup3 <- dup1 + stats::rnorm(n, sd = 0.005)
  uniq <- y + stats::rnorm(n, sd = 0.25)
  pf <- evoFE:::.compute_stack_penalty_factor(list(d1 = dup1, d2 = dup2, d3 = dup3, u1 = uniq))
  expect_gt(pf[1], 1.5)
  expect_equal(pf[4], 1.0)
  expect_equal(evoFE:::.compute_stack_penalty_factor(list(d1 = dup1, u1 = uniq)), c(1.0, 1.0))

  # 3. as_oof_recipe integrates cleanly with ensemble_islands(method = "laps" / "stack")
  df <- data.frame(x1 = x1, x2 = x2, y = y)
  rec_lm <- evolve_features(
    df, "y", task = "regression", evaluator = "lm",
    generations = 1L, pop_size = 2L, islands = 1L, cv_folds = 3L,
    seed = 11L, verbose = FALSE
  )
  rec_ext <- as_oof_recipe(
    oof_preds = y + stats::rnorm(n, sd = 0.05),
    y_true = y,
    test_preds = (df$x1[1:10] + df$x2[1:10]),
    task = "regression",
    metric = "rmse",
    fold_ids = rec_lm$fold_ids,
    name = "ext_oracle"
  )
  ens_laps <- ensemble_islands(
    list(lm = rec_lm, ext = rec_ext),
    data = df, target_col = "y", method = "laps",
    metric = "rmse", seed = 11L, verbose = FALSE
  )
  expect_s3_class(ens_laps, "evo_ensemble")
  expect_equal(ens_laps$method, "laps")
  expect_output(print(ens_laps), "LAPS")
  p_ext <- predict_model(ens_laps, df[1:10, , drop = FALSE])
  expect_length(p_ext, 10L)
  expect_true(all(is.finite(p_ext)))
})

test_that("analytical simplex stacker produces valid weights across regression, binary, and multiclass", {
  withr::local_seed(921)
  n <- 150L
  folds <- rep(1:3, length.out = n)

  # 1. Regression (including a collinear duplicate model)
  x <- matrix(stats::rnorm(n * 3L), ncol = 3L)
  y_reg <- 2.0 * x[, 1] - 1.5 * x[, 2] + stats::rnorm(n, sd = 0.25)
  p1 <- 2.0 * x[, 1] + stats::rnorm(n, sd = 0.6)
  p2 <- 2.0 * x[, 1] - 1.5 * x[, 2] + stats::rnorm(n, sd = 0.15)
  p3 <- p2 + stats::rnorm(n, sd = 1e-4)

  w_reg <- evoFE:::.fit_simplex_loss_weights(
    y_clean = y_reg,
    raw_clean = list(m1 = p1, m2 = p2, m3 = p3),
    work_clean = list(m1 = p1, m2 = p2, m3 = p3),
    task = "regression",
    foldid = folds,
    seed = 1L
  )
  expect_length(w_reg, 3L)
  expect_true(all(is.finite(w_reg) & w_reg >= -1e-12))
  expect_equal(sum(w_reg), 1.0, tolerance = 1e-6)
  expect_lt(w_reg[1L], 0.25)

  # 2. Binary classification (prob and logit)
  eta <- 1.6 * x[, 1] - 1.2 * x[, 2]
  y_bin <- stats::rbinom(n, 1L, stats::plogis(eta))
  pb1 <- stats::plogis(0.4 * eta)
  pb2 <- stats::plogis(0.95 * eta + stats::rnorm(n, sd = 0.2))
  eps <- 1e-6
  lb1 <- stats::qlogis(pmin(pmax(pb1, eps), 1 - eps))
  lb2 <- stats::qlogis(pmin(pmax(pb2, eps), 1 - eps))

  w_bin_prob <- evoFE:::.fit_simplex_loss_weights(
    y_clean = y_bin, raw_clean = list(a = pb1, b = pb2), work_clean = list(a = pb1, b = pb2),
    task = "classification", use_logit = FALSE, foldid = folds, seed = 2L
  )
  w_bin_logit <- evoFE:::.fit_simplex_loss_weights(
    y_clean = y_bin, raw_clean = list(a = pb1, b = pb2), work_clean = list(a = lb1, b = lb2),
    task = "classification", use_logit = TRUE, foldid = folds, seed = 2L
  )
  expect_equal(sum(w_bin_prob), 1.0, tolerance = 1e-6)
  expect_equal(sum(w_bin_logit), 1.0, tolerance = 1e-6)
  expect_true(all(w_bin_prob >= -1e-12) && all(w_bin_logit >= -1e-12))
  expect_gt(w_bin_logit[2L], w_bin_logit[1L])

  # 3. Multiclass classification (prob and logit)
  Z <- cbind(x[, 1], x[, 2], -x[, 1] - 0.5 * x[, 2])
  softmax <- function(M) {
    Ms <- M - apply(M, 1L, max)
    E <- exp(Ms)
    E / rowSums(E)
  }
  P_true <- softmax(1.5 * Z)
  y_mc <- apply(P_true, 1L, function(pr) sample.int(3L, 1L, prob = pr)) - 1L
  Pm1 <- softmax(0.2 * Z)
  Pm2 <- softmax(1.3 * Z)
  Lm1 <- log(pmax(Pm1, eps)); Lm2 <- log(pmax(Pm2, eps))

  w_mc_prob <- evoFE:::.fit_simplex_loss_weights(
    y_clean = y_mc, raw_clean = list(a = Pm1, b = Pm2), work_clean = list(a = Pm1, b = Pm2),
    task = "multiclass", num_class = 3L, use_logit = FALSE, foldid = folds, seed = 3L
  )
  w_mc_logit <- evoFE:::.fit_simplex_loss_weights(
    y_clean = y_mc, raw_clean = list(a = Pm1, b = Pm2), work_clean = list(a = Lm1, b = Lm2),
    task = "multiclass", num_class = 3L, use_logit = TRUE, foldid = folds, seed = 3L
  )
  expect_equal(sum(w_mc_prob), 1.0, tolerance = 1e-6)
  expect_equal(sum(w_mc_logit), 1.0, tolerance = 1e-6)
  expect_gt(w_mc_logit[2L], w_mc_logit[1L])
})

test_that("nested-CV-gated logloss calibrator helps overconfident predictions and skips calibrated ones", {
  withr::local_seed(922)
  n <- 300L
  folds <- rep(1:5, length.out = n)
  eta <- stats::rnorm(n, sd = 1.2)
  p_true <- stats::plogis(eta)
  y_bin <- stats::rbinom(n, 1L, p_true)

  # Overconfident predictions (true beta ~= 0.25-0.4) -> should fit calibrator with beta < 1
  p_over <- stats::plogis(3.2 * eta)
  cal_over <- evoFE:::.fit_nested_gated_calibrator(
    y_true = y_bin, oof_preds = p_over, task = "classification",
    metric = "logloss", fold_partition = folds
  )
  expect_false(is.null(cal_over))
  expect_lt(cal_over$beta, 0.7)
  expect_gt(cal_over$nested_improvement, 1e-4)

  # Well-calibrated predictions -> nested OOF gain <= 1e-5 so returns NULL
  cal_ok <- evoFE:::.fit_nested_gated_calibrator(
    y_true = y_bin, oof_preds = p_true, task = "classification",
    metric = "logloss", fold_partition = folds
  )
  expect_null(cal_ok)

  # Multiclass overconfident check
  Z <- cbind(stats::rnorm(n), stats::rnorm(n), stats::rnorm(n))
  softmax <- function(M) { Ms <- M - apply(M, 1L, max); E <- exp(Ms); E / rowSums(E) }
  P_true <- softmax(1.0 * Z)
  y_mc <- apply(P_true, 1L, function(pr) sample.int(3L, 1L, prob = pr)) - 1L
  P_over <- softmax(3.0 * Z)
  cal_mc <- evoFE:::.fit_nested_gated_calibrator(
    y_true = y_mc, oof_preds = P_over, task = "multiclass",
    metric = "logloss", num_class = 3L, fold_partition = folds
  )
  expect_false(is.null(cal_mc))
  expect_lt(cal_mc$beta, 0.7)
})

test_that("same-gene different-best_params portfolio members keep isolated pre-trained fold_models", {
  skip_if_not_installed("glmnet")
  withr::local_seed(923)
  n <- 60L
  df <- data.table::data.table(x1 = stats::rnorm(n), x2 = stats::rnorm(n))
  df[, y := 2.0 * x1 - x2 + stats::rnorm(n, sd = 0.2)]
  folds <- rep(1:2, length.out = n)

  ind_best <- create_individual(genes = list(), numeric_cols = c("x1", "x2"), all_numeric_cols = c("x1", "x2"))
  ind_best$evaluator <- "lm"
  ind_best$best_params <- list(alpha = 0.1)
  ind_best$y_val <- df$y
  fm_best <- evoFE:::.fit_fold_models_bag(
    ind = ind_best, data_dt = df, fold_ids = folds, target_col = "y",
    task = "regression", evaluator = "lm", best_params = ind_best$best_params, threads = 1L, verbose = FALSE
  )
  ind_best$fold_models <- fm_best
  ind_best$val_preds <- df$y + stats::rnorm(n, sd = 0.2)

  ind_port <- ind_best
  ind_port$best_params <- list(alpha = 0.9)
  fm_port <- evoFE:::.fit_fold_models_bag(
    ind = ind_port, data_dt = df, fold_ids = folds, target_col = "y",
    task = "regression", evaluator = "lm", best_params = ind_port$best_params, threads = 1L, verbose = FALSE
  )
  ind_port$fold_models <- fm_port
  ind_port$val_preds <- df$y + stats::rnorm(n, sd = 0.25)

  rec <- structure(
    list(
      best_individual = ind_best,
      island_bests = list(ind_best, ind_port),
      evaluator = "lm",
      task = "regression",
      target_col = "y",
      metric = "rmse",
      fold_ids = folds,
      fold_models = fm_best,
      bag_folds = TRUE,
      threads = 1L
    ),
    class = "evo_recipe"
  )

  ens <- ensemble_islands(rec, df, method = "equal", bag_folds = TRUE, verbose = FALSE)
  expect_length(ens$active_fold_models, 2L)
  expect_identical(ens$active_recipes[[1L]]$best_params, list(alpha = 0.1))
  expect_identical(ens$active_recipes[[2L]]$best_params, list(alpha = 0.9))
})

test_that("auto ensemble selection supports Hybrid D1+LAPS nested blend and formats print cleanly", {
  withr::local_seed(1401)
  n <- 300L
  folds <- rep(1:5, length.out = n)
  x1 <- stats::rnorm(n)
  x2 <- stats::rnorm(n)
  x3 <- stats::rnorm(n)
  y <- as.integer(1.4 * x1 + 1.1 * x2 + 0.9 * x3 + stats::rnorm(n, sd = 0.6) > 0)

  # Create 5 diverse models including near-duplicate cluster so D1 and LAPS differ
  m1 <- stats::plogis(1.2 * x1 + 0.6 * x2 + stats::rnorm(n, sd = 0.35))
  m2 <- stats::plogis(0.7 * x1 + 1.3 * x2 + stats::rnorm(n, sd = 0.35))
  m3 <- stats::plogis(0.5 * x1 + 0.5 * x2 + 1.2 * x3 + stats::rnorm(n, sd = 0.35))
  m4 <- stats::plogis(stats::qlogis(pmin(pmax(m1, 1e-4), 1 - 1e-4)) + stats::rnorm(n, sd = 0.03))
  m5 <- stats::plogis(stats::qlogis(pmin(pmax(m1, 1e-4), 1 - 1e-4)) + stats::rnorm(n, sd = 0.03))
  vp <- list(m1 = m1, m2 = m2, m3 = m3, m4 = m4, m5 = m5)

  sel <- evoFE:::.select_nested_stage5_method(
    y_true = y, val_preds_list = vp, task = "classification", metric = "auc",
    fold_partition = folds, rank_average = TRUE, stack_space_opt = "prob",
    seed = 1401L, threads = 1L
  )
  expect_true(sel$method %in% c("equal", "stack", "ridge_stack", "stack_laps", "laps"))
  expect_true(is.finite(sel$nested_cv_fitness))
  expect_equal(sum(sel$selection_res$weights), 1.0, tolerance = 1e-6)
  expect_true(all(sel$selection_res$weights >= 0))

  # Verify print.evo_ensemble & print.summary_evo_ensemble format stack_laps cleanly
  fake_ens <- structure(
    list(
      method = "stack_laps",
      evaluator = "lightgbm",
      task = "classification",
      metric = "auc",
      rank_average = TRUE,
      single_best_fitness = 0.85,
      ensemble_val_fitness = 0.88,
      stack_cv_fitness = 0.875,
      weights = c(m1 = 0.5, m2 = 0.5),
      active_recipes = list(m1 = list(genes = list()), m2 = list(genes = list()))
    ),
    class = "evo_ensemble"
  )
  expect_output(print(fake_ens), "Hybrid D1\\+LAPS")
  expect_output(print(fake_ens), "Stack CV Fitness")
  expect_output(print(summary(fake_ens)), "Hybrid D1\\+LAPS")
})

test_that("Batch 4: Stage 5 auto rank-space competition, LOMO copy-control pruning, and GBM residual blender work cleanly", {
  skip_if_not_installed("lightgbm")
  withr::local_seed(1601)

  n <- 240L
  x1 <- stats::rnorm(n)
  x2 <- stats::rnorm(n)
  eta <- 1.4 * x1 - 1.1 * x2 + 0.9 * (x1 * x2)
  y <- as.integer(stats::rbinom(n, 1L, stats::plogis(eta)))
  folds <- rep(1:4, length.out = n)

  p1 <- stats::plogis(1.3 * x1 - 0.9 * x2 + stats::rnorm(n, sd = 0.25))
  p2 <- stats::plogis(1.1 * x1 - 1.2 * x2 + 0.7 * (x1 * x2) + stats::rnorm(n, sd = 0.25))
  p3 <- stats::plogis(0.9 * x1 - 0.8 * x2 + 0.5 * (x1 * x2) + stats::rnorm(n, sd = 0.35))
  # Deliberately poisoned model whose extreme tail probabilities hurt simplex stack unless pruned
  p_bad <- stats::plogis(-1.2 * x1 + 1.1 * x2 + stats::rnorm(n, sd = 0.3))
  vp_list <- list(m1 = p1, m2 = p2, m3 = p3, m_bad = p_bad)

  # 1. allow_rank_auto competes both unranked (logit/prob) and ranked (rank/rank_logit + ridge_stack on ranks)
  sel_auto <- evoFE:::.select_nested_stage5_method(
    y_true = y,
    val_preds_list = vp_list,
    task = "classification",
    metric = "auc",
    fold_partition = folds,
    rank_average = TRUE,
    stack_space_opt = "auto",
    seed = 1601L,
    threads = 1L,
    allow_rank_auto = TRUE
  )
  expect_true(is.data.frame(sel_auto$table))
  expect_true(all(c("logit", "prob", "rank", "rank_logit") %in% sel_auto$table$space_label))
  expect_true(any(sel_auto$table$method == "ridge_stack" & sel_auto$table$rank_average))
  expect_true(is.logical(sel_auto$rank_average))
  expect_true(is.finite(sel_auto$nested_cv_fitness))

  # 2. LOMO copy-control pruning drops harmful/noisy member only when nested CV + folds + bootstrap confirm gain
  eval_m <- function(yt, pr) compute_metric(yt, pr, task = "classification", metric = "logloss")
  vp_lomo <- list(m1 = p1, m2 = p2, m3 = p3, m_bad = p_bad)
  base_st <- evoFE:::.stack_select(
    y_true = y, val_preds_list = vp_lomo, task = "classification", metric = "logloss",
    stack_folds = 4L, fold_partition = folds, alpha = 0.5, seed = 1601L,
    rank_average = FALSE, stack_space = "prob", verbose = FALSE
  )
  lomo <- evoFE:::.prune_stage5_candidates_lomo(
    y_true = y,
    val_preds_list = vp_lomo,
    task = "classification",
    metric = "logloss",
    folds = folds,
    stack_alpha = 0.5,
    seed = 1601L,
    rank_average = FALSE,
    stack_space = "prob",
    eval_metric = eval_m,
    base_st = base_st
  )
  expect_true(!is.null(lomo))
  expect_gte(length(lomo$dropped_names), 1L)
  expect_gt(lomo$st_pruned$stack_cv_fitness, base_st$stack_cv_fitness)
  expect_true(all(lomo$st_pruned$weights[lomo$dropped_names] == 0.0))

  # 3. Shallow depth-2 GBM residual blender catches a nonlinear regime shift missed by linear stack
  dt_reg <- data.table::data.table(x1 = x1, x2 = x2, y = 2.0 * x1 - 1.5 * x2 + 3.0 * ifelse(x1 > 0 & x2 > 0, 1.0, -0.3) + stats::rnorm(n, sd = 0.2))
  base_p1 <- 2.0 * x1 - 1.5 * x2 + stats::rnorm(n, sd = 0.15)
  base_p2 <- 1.9 * x1 - 1.6 * x2 + stats::rnorm(n, sd = 0.15)
  ind_dummy <- create_individual(
    genes = list(),
    numeric_cols = c("x1", "x2"),
    all_numeric_cols = c("x1", "x2")
  )
  rb_gbm <- evoFE:::.fit_residual_blender(
    y_true = dt_reg$y,
    val_preds_list = list(m1 = base_p1, m2 = base_p2),
    weights = c(m1 = 0.5, m2 = 0.5),
    active_recipes = list(m1 = ind_dummy, m2 = ind_dummy),
    data = dt_reg,
    target_col = "y",
    task = "regression",
    metric = "rmse",
    stack_space = "prob",
    residual_blender = "gbm",
    fold_partition = folds,
    seed = 1601L,
    threads = 1L,
    verbose = FALSE
  )
  expect_s3_class(rb_gbm, "evo_residual_blender")
  expect_equal(rb_gbm$mode, "gbm")
  expect_gt(rb_gbm$blender_score, rb_gbm$base_score)

  p_new <- evoFE:::.predict_residual_blender(
    rb_gbm,
    base_preds = 0.5 * base_p1[1:20] + 0.5 * base_p2[1:20],
    newdata = dt_reg[1:20, ],
    preds_list = list(m1 = base_p1[1:20], m2 = base_p2[1:20])
  )
  expect_length(p_new, 20L)
  expect_true(all(is.finite(p_new)))
})





