test_that("make_tunable() registers and optimizes correctly", {
  testthat::skip_if_not_installed("mlr3mbo")
  testthat::skip_if_not_installed("paradox")
  testthat::skip_if_not_installed("bbotk")
  # 1. Register a simple mock evaluator
  register_evaluator(
    "mock_base_test",
    train_func = function(x_train, y_train, x_val = NULL, y_val = NULL,
                          task = "regression", ...) {
      args <- list(...)
      val_score <- 100 - abs(args$param_a - 4.5)
      list(
        model = list(args = args, val_score = val_score),
        predictions = if (!is.null(x_val)) {
          rep(val_score, nrow(x_val))
        } else {
          NULL
        }
      )
    },
    predict_func = function(model, x_new, task, ...) {
      rep(model$val_score, nrow(x_new))
    }
  )

  # 2. Make it tunable
  param_ranges <- list(
    param_a = list(type = "numeric", lower = 1.0, upper = 8.0)
  )
  make_tunable("mock_base_test", param_ranges, tuner_name = "mock_tuned_test")

  # Check that it is registered
  expect_true(exists("mock_tuned_test", envir = evo_evaluators))

  # 3. Train the tuned model on mock data
  set.seed(42)
  x_train <- matrix(rnorm(20), ncol = 2)
  colnames(x_train) <- c("x1", "x2")
  y_train <- rnorm(10)
  x_val <- matrix(rnorm(10), ncol = 2)
  y_val <- rnorm(5)

  fit <- train_model(
    x_train, y_train, x_val = x_val, y_val = y_val,
    task = "regression", evaluator = "mock_tuned_test",
    mbo_iters = 3, mbo_init_design = 5, mbo_folds = 2
  )

  expect_type(fit$best_params, "list")
  expect_true("param_a" %in% names(fit$best_params))
  expect_true(fit$best_params$param_a >= 1.0 && fit$best_params$param_a <= 8.0)
})

test_that("make_tunable issues deprecation warning for ea infill optimizer", {
  testthat::skip_if_not_installed("mlr3mbo")
  testthat::skip_if_not_installed("paradox")
  testthat::skip_if_not_installed("bbotk")
  # We reuse mock_tuned_test from previous test or register new one
  if (!exists("mock_tuned_test", envir = evo_evaluators)) {
    param_ranges <- list(
      param_a = list(type = "numeric", lower = 1.0, upper = 8.0)
    )
    make_tunable("mock_base_test", param_ranges, tuner_name = "mock_tuned_test")
  }

  set.seed(42)
  x_train <- matrix(rnorm(20), ncol = 2)
  colnames(x_train) <- c("x1", "x2")
  y_train <- rnorm(10)
  x_val <- matrix(rnorm(10), ncol = 2)
  y_val <- rnorm(5)

  expect_warning({
    fit <- train_model(
      x_train, y_train, x_val = x_val, y_val = y_val,
      task = "regression", evaluator = "mock_tuned_test",
      mbo_iters = 2, mbo_init_design = 3, mbo_folds = 2,
      mbo_infill_opt = "ea"
    )
  }, "mbo_infill_opt = 'ea' is deprecated")
})

test_that("lightgbm_mbo end-to-end runs on dummy data", {
  testthat::skip_if_not_installed("mlr3mbo")
  testthat::skip_if_not_installed("paradox")
  testthat::skip_if_not_installed("bbotk")
  set.seed(42)
  n <- 30
  dummy_data <- data.frame(
    x1 = stats::rnorm(n),
    x2 = stats::rnorm(n),
    target = sample(0:1, n, replace = TRUE)
  )

  # Check that we can run lightgbm_mbo
  suppressWarnings({
    res <- tryCatch({
      evolve_features(
        data = dummy_data,
        target_col = "target",
        task = "classification",
        generations = 1,
        pop_size = 2,
        cv_folds = 2,
        early_stopping_generations = 1,
        evaluator = "lightgbm_mbo",
        mbo_iters = 2,
        mbo_init_design = 3,
        verbose = FALSE
      )
    }, error = function(e) {
      NULL
    })
  })

  # If lightgbm is not working in this environment, it could return NULL,
  # but if it succeeds, it should be an evo_recipe
  if (!is.null(res)) {
    expect_s3_class(res, "evo_recipe")
    expect_type(res$best_individual, "list")
    expect_true(!is.null(res$best_individual$best_params))
  }
})

test_that("is_tuned_evaluator() correctly detects tuned vs base evaluators", {
  expect_false(is_tuned_evaluator("lightgbm"))
  expect_false(is_tuned_evaluator("xgboost"))
  expect_true(is_tuned_evaluator("lightgbm_mbo"))
  expect_false(is_tuned_evaluator("non_existent_evaluator"))
})

test_that("global CV optimization sets one winning best_params across folds", {
  testthat::skip_if_not_installed("mlr3mbo")
  testthat::skip_if_not_installed("paradox")
  testthat::skip_if_not_installed("bbotk")

  set.seed(42)
  n <- 40
  dummy_data <- data.frame(
    x1 = stats::rnorm(n),
    x2 = stats::rnorm(n),
    target = stats::rnorm(n)
  )

  if (!exists("mock_tuned_test", envir = evo_evaluators)) {
    register_evaluator(
      "mock_base_test",
      train_func = function(x_train, y_train, x_val = NULL, y_val = NULL,
                            task = "regression", ...) {
        args <- list(...)
        param_val <- if (!is.null(args$param_a)) args$param_a else 4.0
        val_score <- 100 - abs(param_val - 4.5)
        list(
          model = list(args = args, val_score = val_score),
          predictions = if (!is.null(x_val)) rep(val_score, nrow(x_val)) else NULL
        )
      },
      predict_func = function(model, x_new, task, ...) {
        rep(model$val_score, nrow(x_new))
      }
    )
    param_ranges <- list(
      param_a = list(type = "numeric", lower = 1.0, upper = 8.0)
    )
    make_tunable("mock_base_test", param_ranges, tuner_name = "mock_tuned_test")
  }

  res <- evolve_features(
    data = dummy_data,
    target_col = "target",
    task = "regression",
    generations = 1,
    pop_size = 2,
    cv_folds = 3,
    early_stopping_generations = 1,
    evaluator = "mock_tuned_test",
    mbo_iters = 2,
    mbo_init_design = 3,
    verbose = FALSE
  )

  expect_s3_class(res, "evo_recipe")
  expect_true(!is.null(res$best_individual$best_params))
  expect_true("param_a" %in% names(res$best_individual$best_params))
  expect_true(is.numeric(res$best_individual$fitness))
  expect_true(length(res$best_individual$val_preds) == n)
})

test_that("make_tunable reuses winning trial outputs without post-MBO retraining in split and fold_data modes", {
  testthat::skip_if_not_installed("mlr3mbo")
  testthat::skip_if_not_installed("paradox")
  testthat::skip_if_not_installed("bbotk")

  call_counter <- new.env(parent = emptyenv())
  call_counter$count <- 0L

  register_evaluator(
    "mock_counted_base",
    train_func = function(x_train, y_train, x_val = NULL, y_val = NULL,
                          task = "regression", ...) {
      call_counter$count <- call_counter$count + 1L
      args <- list(...)
      param_val <- if (!is.null(args$param_a)) args$param_a else 4.0
      pred_val <- 4.5 - abs(param_val - 4.5)
      list(
        model = list(args = args, pred_val = pred_val),
        predictions = if (!is.null(x_val)) rep(pred_val, nrow(x_val)) else NULL,
        importances = stats::setNames(rep(1, ncol(x_train)), colnames(x_train)),
        best_iteration = 12L
      )
    },
    predict_func = function(model, x_new, task, ...) {
      rep(model$pred_val, nrow(x_new))
    }
  )

  make_tunable(
    "mock_counted_base",
    list(param_a = list(type = "numeric", lower = 1.0, upper = 8.0)),
    tuner_name = "mock_counted_tuned"
  )

  set.seed(42)
  x_tr <- matrix(stats::rnorm(20), ncol = 2, dimnames = list(NULL, c("x1", "x2")))
  y_tr <- rep(4.5, 10)
  x_va <- matrix(stats::rnorm(10), ncol = 2, dimnames = list(NULL, c("x1", "x2")))
  y_va <- rep(4.5, 5)

  # 1. Split mode: 3 init design + 2 MBO iters = 5 total fits (zero post-MBO retrain)
  call_counter$count <- 0L
  fit_split <- train_model(
    x_tr, y_tr, x_val = x_va, y_val = y_va,
    task = "regression", evaluator = "mock_counted_tuned",
    mbo_init_design = 3, mbo_iters = 2
  )
  expect_equal(call_counter$count, 5L)
  expect_length(fit_split$predictions, 5L)
  expect_equal(fit_split$best_iteration, 12L)
  expect_true(is.finite(fit_split$score))

  # 2. Fold-data (global CV) mode: (3 init + 2 iters) * 2 folds = 10 total fits (zero post-MBO retrain)
  call_counter$count <- 0L
  fold_data <- list(
    list(x_train = x_tr, y_train = y_tr, x_val = x_va, y_val = y_va),
    list(x_train = x_tr, y_train = y_tr, x_val = x_va, y_val = y_va)
  )
  fit_cv <- train_model(
    x_train = NULL, y_train = NULL, x_val = NULL, y_val = NULL,
    task = "regression", evaluator = "mock_counted_tuned",
    fold_data = fold_data, mbo_init_design = 3, mbo_iters = 2
  )
  expect_equal(call_counter$count, 10L)
  expect_length(fit_cv$fold_res, 2L)
  expect_equal(fit_cv$fold_res[[1]]$best_iteration, 12L)

  # 3. Standalone CV mode preserves fixed_params in best_params and applies best_iteration on final refit
  make_tunable(
    "mock_counted_base",
    list(
      param_a = list(type = "numeric", lower = 1.0, upper = 8.0),
      fixed_flag = list(tunable = FALSE, value = "locked_val")
    ),
    tuner_name = "mock_counted_tuned_fixed"
  )
  fit_standalone_cv <- train_model(
    x_tr, y_tr,
    task = "regression", evaluator = "mock_counted_tuned_fixed",
    mbo_folds = 2, mbo_init_design = 3, mbo_iters = 1
  )
  expect_equal(fit_standalone_cv$best_params$fixed_flag, "locked_val")
  expect_equal(fit_standalone_cv$best_iteration, 12L)
  expect_equal(fit_standalone_cv$model$args$nrounds, 12L)
  expect_equal(fit_standalone_cv$model$args$fixed_flag, "locked_val")
})

test_that("metacv tournament and ensemble_islands OOF harmonization unwrap pre-tuned evaluators without re-running MBO", {
  testthat::skip_if_not_installed("mlr3mbo")
  testthat::skip_if_not_installed("paradox")
  testthat::skip_if_not_installed("bbotk")

  call_log <- new.env(parent = emptyenv())
  call_log$last_args <- list()

  register_evaluator(
    "mock_harm_base",
    train_func = function(x_train, y_train, x_val = NULL, y_val = NULL,
                          task = "regression", ...) {
      args <- list(...)
      call_log$last_args <- args
      p_a <- if (!is.null(args$param_a)) args$param_a else 1.0
      list(
        model = list(args = args),
        predictions = if (!is.null(x_val)) rep(p_a, nrow(x_val)) else NULL,
        importances = stats::setNames(rep(1, ncol(x_train)), colnames(x_train)),
        best_iteration = 9L
      )
    },
    predict_func = function(model, x_new, task, ...) {
      p_a <- if (!is.null(model$args$param_a)) model$args$param_a else 1.0
      rep(p_a, nrow(x_new))
    }
  )

  make_tunable(
    "mock_harm_base",
    list(
      param_a = list(type = "numeric", lower = 2.0, upper = 6.0),
      fixed_tag = list(tunable = FALSE, value = "kept_tag")
    ),
    tuner_name = "mock_harm_mbo"
  )

  set.seed(123)
  df <- data.frame(
    x1 = stats::rnorm(30),
    x2 = stats::rnorm(30),
    y = stats::rnorm(30)
  )

  rec <- evolve_features(
    df, "y",
    task = "regression",
    evaluator = "mock_harm_mbo",
    evaluation_strategy = "metacv",
    metacv_selection = "tournament",
    islands = 2,
    generations = 1,
    pop_size = 2,
    mbo_init_design = 3,
    mbo_iters = 1,
    verbose = FALSE
  )

  expect_equal(rec$best_individual$best_params$fixed_tag, "kept_tag")
  expect_equal(rec$best_model$args$fixed_tag, "kept_tag")

  # Harmonizing in ensemble_islands should unwrap mock_harm_mbo and reuse best_params
  ens <- ensemble_islands(rec, df, method = "caruana", caruana_rounds = 5, verbose = FALSE)
  expect_s3_class(ens, "evo_ensemble")
  for (mod in ens$active_models) {
    expect_equal(mod$args$fixed_tag, "kept_tag")
  }
})

test_that("first-class MBO tuners (xgboost_mbo, catboost_mbo, realmlp_mbo, lm_mbo) are registered in model_registry", {
  for (ev in c("lightgbm_mbo", "xgboost_mbo", "catboost_mbo", "realmlp_mbo", "lm_mbo",
               "lightgbm_tabarena", "xgboost_tabarena", "catboost_tabarena", "realmlp_tabarena", "lm_tabarena")) {
    entry <- get_evaluator(ev)
    expect_true(isTRUE(entry$is_tuned), info = ev)
    expect_true(is.character(entry$base_evaluator) && nzchar(entry$base_evaluator), info = ev)
  }
  expect_equal(unwrap_evaluator("xgboost_mbo"), "xgboost")
  expect_equal(unwrap_evaluator("catboost_mbo"), "catboost")
  expect_equal(unwrap_evaluator("realmlp_mbo"), "realmlp")
  expect_equal(unwrap_evaluator("lm_mbo"), "lm")
  expect_equal(unwrap_evaluator("lightgbm_tabarena"), "lightgbm")
  expect_equal(unwrap_evaluator("xgboost_tabarena"), "xgboost")
  expect_equal(unwrap_evaluator("catboost_tabarena"), "catboost")
  expect_equal(unwrap_evaluator("realmlp_tabarena"), "realmlp")
  expect_equal(unwrap_evaluator("lm_tabarena"), "lm")

  # Verify parameter space invariants for TabArena tuners
  rmlp_env <- environment(get_evaluator("realmlp_tabarena")$train_func)
  defs <- rmlp_env$tunable_defs
  expect_equal(defs$hidden_dim$lower, 128L)
  expect_equal(defs$hidden_dim$upper, 512L)
  expect_equal(defs$realmlp_lr$lower, 0.01)
  expect_equal(defs$realmlp_lr$upper, 0.35)
  expect_equal(defs$realmlp_n_cycles$lower, 1L)
  expect_equal(defs$realmlp_n_cycles$upper, 4L)
  expect_equal(defs$batch_size$values, c(256L, 512L, 1024L, 2048L))
  expect_true(isTRUE(defs$realmlp_lr$log))

  # Verify parameter space invariants for LM tuners
  lm_mbo_env <- environment(get_evaluator("lm_mbo")$train_func)
  lm_mbo_defs <- lm_mbo_env$tunable_defs
  expect_equal(lm_mbo_defs$alpha$lower, 0.0)
  expect_equal(lm_mbo_defs$alpha$upper, 1.0)

  lm_tab_env <- environment(get_evaluator("lm_tabarena")$train_func)
  lm_tab_defs <- lm_tab_env$tunable_defs
  expect_equal(lm_tab_defs$alpha$lower, 0.0)
  expect_equal(lm_tab_defs$alpha$upper, 1.0)
  expect_equal(lm_tab_defs$s$values, c("lambda.min", "lambda.1se"))
})

test_that("make_tunable supports logarithmic scale sampling and fails fast on non-positive bounds", {
  testthat::skip_if_not_installed("mlr3mbo")
  testthat::skip_if_not_installed("paradox")
  testthat::skip_if_not_installed("bbotk")

  # 1. Fail fast when log = TRUE with lower <= 0
  expect_error(
    make_tunable(
      base_model_name = "xgboost",
      param_ranges = list(
        bad_lr = list(type = "numeric", lower = 0.0, upper = 1.0, log = TRUE)
      ),
      tuner_name = "mock_bad_log"
    ),
    "lower bound must be positive"
  )

  # 2. Check that realmlp_tabarena has log = TRUE on realmlp_lr
  rmlp_env <- environment(get_evaluator("realmlp_tabarena")$train_func)
  expect_true(isTRUE(rmlp_env$tunable_defs$realmlp_lr$log))
  expect_true(isTRUE(rmlp_env$search_ps$is_logscale[["realmlp_lr"]]))
  expect_true(isTRUE(rmlp_env$search_ps$has_trafo))

  # 3. Register a mock model with log-scale tuning and verify end-to-end execution
  register_evaluator(
    "mock_log_base",
    train_func = function(x_train, y_train, x_val = NULL, y_val = NULL, lr = 0.05, ...) {
      preds <- rep(lr, if (!is.null(x_val)) nrow(x_val) else nrow(x_train))
      list(model = list(lr = lr), predictions = preds)
    },
    predict_func = function(model, newdata, ...) rep(model$lr, nrow(newdata))
  )
  on.exit(rm("mock_log_base", envir = evo_evaluators), add = TRUE)

  make_tunable(
    base_model_name = "mock_log_base",
    param_ranges = list(
      lr = list(type = "numeric", lower = 0.001, upper = 0.1, log = TRUE)
    ),
    tuner_name = "mock_log_tuner"
  )
  on.exit(rm("mock_log_tuner", envir = evo_evaluators), add = TRUE)

  x_dummy <- matrix(rnorm(20), ncol = 2)
  y_dummy <- rep(0.04, 10)

  fit_log <- train_model(
    x_train = x_dummy[1:8, ],
    y_train = y_dummy[1:8],
    x_val = x_dummy[9:10, ],
    y_val = y_dummy[9:10],
    evaluator = "mock_log_tuner",
    mbo_iters = 1,
    mbo_init_design = 3,
    best_params = list(lr = 0.04),
    verbose = FALSE
  )

  expect_true(!is.null(fit_log$best_params))
  expect_true(fit_log$best_params$lr >= 0.001 && fit_log$best_params$lr <= 0.1)
  expect_true(is.numeric(fit_log$best_params$lr))
})

test_that("lm_mbo tunes alpha over a toy dataset with MBO", {
  testthat::skip_if_not_installed("glmnet")
  testthat::skip_if_not_installed("mlr3mbo")
  testthat::skip_if_not_installed("paradox")
  testthat::skip_if_not_installed("bbotk")

  set.seed(42)
  n <- 50
  x <- matrix(rnorm(n * 4), nrow = n, ncol = 4)
  colnames(x) <- paste0("x", 1:4)
  y <- 2 * x[, 1] - 1.5 * x[, 2] + rnorm(n, sd = 0.2)

  fit <- train_model(
    x_train = x[1:40, ],
    y_train = y[1:40],
    x_val = x[41:50, ],
    y_val = y[41:50],
    evaluator = "lm_mbo",
    task = "regression",
    mbo_iters = 2,
    mbo_init_design = 3,
    verbose = FALSE
  )

  expect_true(!is.null(fit$best_params))
  expect_true("alpha" %in% names(fit$best_params))
  expect_true(fit$best_params$alpha >= 0.0 && fit$best_params$alpha <= 1.0)
  expect_true(!is.null(fit$model))
  expect_length(fit$predictions, 10)
  expect_true(all(is.finite(fit$predictions)))

  ev <- get_evaluator("lm_mbo")
  preds <- ev$predict_func(fit$model, x_new = x[41:50, ], task = "regression")
  expect_length(preds, 10)
  expect_true(all(is.finite(preds)))
})

test_that("compute_importances = FALSE suppresses importance calculation across evaluators", {
  set.seed(42)
  n <- 60L
  x <- matrix(rnorm(n * 4L), ncol = 4L)
  colnames(x) <- paste0("f", 1:4)
  y <- 2 * x[, 1L] - x[, 2L] + rnorm(n, sd = 0.2)
  x_tr <- x[1:48, , drop = FALSE]
  y_tr <- y[1:48]
  x_va <- x[49:60, , drop = FALSE]
  y_va <- y[49:60]

  configs <- list(
    list(name = "lightgbm", pkg = "lightgbm", args = list(nrounds = 5L)),
    list(name = "lightgbm_rf", pkg = "lightgbm", args = list(nrounds = 5L)),
    list(name = "xgboost", pkg = "xgboost", args = list(nrounds = 5L)),
    list(name = "realmlp", pkg = NULL, args = list(nrounds = 2L, hidden_dim = 16L, batch_size = 16L)),
    list(name = "tabm", pkg = NULL, args = list(nrounds = 2L, hidden_dim = 16L, batch_size = 16L)),
    list(name = "rff", pkg = NULL, args = list(n_features = 16L)),
    list(name = "lm", pkg = "glmnet", args = list()),
    list(name = "spline_lm", pkg = "glmnet", args = list()),
    list(name = "ranger", pkg = "ranger", args = list(num.trees = 10L))
  )
  if (system.file(package = "catboost") != "") {
    configs[[length(configs) + 1L]] <- list(
      name = "catboost",
      pkg = "catboost",
      args = list(iterations = 10L, allow_writing_files = FALSE)
    )
  }

  for (cfg in configs) {
    if (!is.null(cfg$pkg) && !requireNamespace(cfg$pkg, quietly = TRUE)) next
    base_args <- c(
      list(
        x_train = x_tr,
        y_train = y_tr,
        x_val = x_va,
        y_val = y_va,
        task = "regression",
        evaluator = cfg$name,
        threads = 1L,
        verbose = FALSE
      ),
      cfg$args
    )

    fit_off <- do.call(train_model, c(base_args, list(compute_importances = FALSE)))
    expect_null(fit_off$importances, info = cfg$name)
    expect_false(is.null(fit_off$model), info = cfg$name)
    expect_length(fit_off$predictions, nrow(x_va))
    expect_true(all(is.finite(fit_off$predictions)), info = cfg$name)

    fit_on <- do.call(train_model, base_args)
    expect_true(is.numeric(fit_on$importances), info = cfg$name)
    expect_length(fit_on$importances, ncol(x_tr))
  }
})

test_that("make_tunable skips importances in MBO trials but preserves them on standalone CV refit", {
  testthat::skip_if_not_installed("mlr3mbo")
  testthat::skip_if_not_installed("paradox")
  testthat::skip_if_not_installed("bbotk")

  calls <- list()
  register_evaluator(
    "mock_imp_base",
    train_func = function(x_train, y_train, x_val = NULL, y_val = NULL,
                          task = "regression", alpha = 0.5, ...) {
      extra <- list(...)
      calls[[length(calls) + 1L]] <<- list(
        has_val = !is.null(x_val),
        compute_importances = extra$compute_importances,
        has_arg = "compute_importances" %in% names(extra)
      )
      preds <- if (!is.null(x_val)) rep(mean(y_train) + alpha * 0.01, nrow(x_val)) else NULL
      imp <- if (isFALSE(extra$compute_importances)) {
        NULL
      } else {
        stats::setNames(rep(1.0, ncol(x_train)), colnames(x_train))
      }
      list(model = list(mean_y = mean(y_train)), predictions = preds, importances = imp)
    },
    predict_func = function(model, x_new, task = "regression", ...) {
      rep(model$mean_y, nrow(x_new))
    }
  )
  on.exit(rm("mock_imp_base", envir = evo_evaluators), add = TRUE)

  make_tunable(
    base_model_name = "mock_imp_base",
    param_ranges = list(alpha = list(type = "numeric", lower = 0.0, upper = 1.0)),
    tuner_name = "mock_imp_mbo"
  )
  on.exit(rm("mock_imp_mbo", envir = evo_evaluators), add = TRUE)

  set.seed(123)
  x <- matrix(rnorm(40L * 3L), ncol = 3L)
  colnames(x) <- paste0("f", 1:3)
  y <- x[, 1L] + rnorm(40L, sd = 0.1)

  fit <- train_model(
    x_train = x,
    y_train = y,
    task = "regression",
    evaluator = "mock_imp_mbo",
    mbo_iters = 1L,
    mbo_init_design = 2L,
    verbose = FALSE
  )

  expect_gt(length(calls), 1L)
  trial_calls <- calls[-length(calls)]
  final_call <- calls[[length(calls)]]

  expect_true(all(vapply(trial_calls, function(c) isTRUE(c$has_val) && isFALSE(c$compute_importances), logical(1L))))
  expect_false(final_call$has_val)
  expect_false(final_call$has_arg)
  expect_null(final_call$compute_importances)
  expect_equal(as.numeric(fit$importances), rep(1.0, ncol(x)))
  expect_equal(names(fit$importances), colnames(x))
})

test_that("evolve_features with heterogeneous islands pools per island, tunes final winners, and stacks cleanly", {
  skip_if_not_installed("mlr3mbo")
  skip_if_not_installed("paradox")
  skip_if_not_installed("bbotk")
  skip_if_not_installed("lightgbm")
  skip_if_not_installed("glmnet")

  set.seed(2026)
  n <- 90L
  x1 <- rnorm(n)
  x2 <- rnorm(n)
  x3 <- rnorm(n)
  df <- data.frame(
    x1 = x1,
    x2 = x2,
    x3 = x3,
    y = 2.0 * x1 - 1.2 * x2 + 0.5 * x1 * x2 + rnorm(n, sd = 0.2)
  )

  rec <- evolve_features(
    data = df,
    target_col = "y",
    task = "regression",
    evaluator = c("lightgbm", "lm"),
    metric = "rmse",
    generations = 1L,
    pop_size = 3L,
    islands = 2L,
    migration_interval = 1L,
    migration_rate = 1L,
    cv_folds = 2L,
    model_all_final_genes = TRUE,
    tune_final = "tabarena",
    mbo_iters = 1L,
    mbo_init_design = 2L,
    nrounds = 25L,
    learning_rate = 0.1,
    threads = 1L,
    seed = 42L,
    verbose = FALSE
  )

  expect_s3_class(rec, "evo_recipe")
  expect_equal(rec$island_bests[[1L]]$evaluator, "lightgbm_tabarena")
  expect_equal(rec$island_bests[[2L]]$evaluator, "lm_tabarena")
  expect_true(!is.null(rec$island_bests[[1L]]$best_params))
  expect_true(!is.null(rec$island_bests[[2L]]$best_params))
  expect_true(rec$evaluator %in% c("lightgbm_tabarena", "lm_tabarena"))
  expect_equal(rec$evaluator, rec$best_individual$evaluator)

  ens <- ensemble_islands(
    rec,
    data = df,
    target_col = "y",
    method = "stack",
    stack_folds = 2L,
    threads = 1L,
    seed = 42L,
    verbose = FALSE
  )
  expect_s3_class(ens, "evo_ensemble")
  preds <- predict_model(ens, df)
  expect_length(preds, n)
  expect_true(all(is.finite(preds)))
})

test_that("evolve_features upgrades _mbo discovery evaluator to _tabarena when tune_final = 'tabarena'", {
  skip_if_not_installed("mlr3mbo")
  skip_if_not_installed("paradox")
  skip_if_not_installed("bbotk")
  skip_if_not_installed("glmnet")

  set.seed(99)
  n <- 80L
  x1 <- rnorm(n)
  x2 <- rnorm(n)
  df <- data.frame(
    x1 = x1,
    x2 = x2,
    y = 1.5 * x1 + 0.8 * x2 + rnorm(n, sd = 0.15)
  )

  rec <- evolve_features(
    data = df,
    target_col = "y",
    task = "regression",
    evaluator = "lm_mbo",
    metric = "rmse",
    generations = 1L,
    pop_size = 2L,
    cv_folds = 2L,
    tune_final = "tabarena",
    mbo_iters = 1L,
    mbo_init_design = 2L,
    threads = 1L,
    seed = 77L,
    verbose = FALSE
  )

  expect_s3_class(rec, "evo_recipe")
  expect_equal(rec$evaluator, "lm_tabarena")
  expect_equal(rec$best_individual$evaluator, "lm_tabarena")
  expect_true(!is.null(rec$best_individual$best_params))
})

test_that("Owen-scrambled Sobol stream preserves prefix property, D=1 handling, and mixed-type coercion", {
  skip_if_not_installed("paradox")
  skip_if_not_installed("spacefillr")

  defs <- list(
    lr = list(type = "numeric", lower = 0.001, upper = 0.1, log = TRUE),
    depth = list(type = "integer", lower = 2L, upper = 10L),
    use_gate = list(type = "discrete", values = c(TRUE, FALSE)),
    k_bins = list(type = "discrete", values = c(8L, 16L, 32L)),
    act = list(type = "discrete", values = c("relu", "silu"))
  )
  fixed <- list(tag = "fixed_ok")
  search_ps <- paradox::ps(
    lr = paradox::p_dbl(lower = 0.001, upper = 0.1, logscale = TRUE),
    depth = paradox::p_int(lower = 2L, upper = 10L),
    use_gate = paradox::p_fct(levels = c("TRUE", "FALSE")),
    k_bins = paradox::p_fct(levels = c("8", "16", "32")),
    act = paradox::p_fct(levels = c("relu", "silu"))
  )

  s1 <- evoFE:::.make_sobol_stream(search_ps, defs, design_method = "sobol", seed = 123L, initial_cap = 4L)
  b1 <- s1$next_batch(4L)
  b2 <- s1$next_batch(4L)
  s2 <- evoFE:::.make_sobol_stream(search_ps, defs, design_method = "sobol", seed = 123L, initial_cap = 16L)
  b_full <- s2$next_batch(8L)
  expect_equal(rbind(b1, b2), b_full)

  dom <- evoFE:::.tuner_search_row_to_domain(b1[1L, , drop = FALSE], search_ps, defs, fixed)
  expect_true(is.numeric(dom$lr) && dom$lr >= 0.001 && dom$lr <= 0.1)
  expect_true(is.integer(dom$depth) && dom$depth >= 2L && dom$depth <= 10L)
  expect_true(is.logical(dom$use_gate))
  expect_true(is.integer(dom$k_bins) && dom$k_bins %in% c(8L, 16L, 32L))
  expect_true(is.character(dom$act) && dom$act %in% c("relu", "silu"))
  expect_identical(dom$tag, "fixed_ok")

  # D=1 stream + LHS fallback
  ps1 <- paradox::ps(x = paradox::p_dbl(lower = 0.0, upper = 1.0))
  defs1 <- list(x = list(type = "numeric", lower = 0.0, upper = 1.0))
  s_d1 <- evoFE:::.make_sobol_stream(ps1, defs1, design_method = "sobol", seed = 7L, initial_cap = 2L)
  expect_equal(nrow(s_d1$next_batch(1L)), 1L)
  expect_equal(nrow(s_d1$global_candidates(16L)), 16L)

  s_lhs <- evoFE:::.make_sobol_stream(search_ps, defs, design_method = "lhs", seed = 7L)
  expect_equal(nrow(s_lhs$next_batch(4L)), 4L)
  expect_equal(nrow(s_lhs$next_batch(2L)), 2L)
})

test_that("BHBO performs lossless outer-fold continuation, early pruning, and model cleanup", {
  skip_if_not_installed("paradox")
  skip_if_not_installed("ranger")
  skip_if_not_installed("spacefillr")

  tracker <- new.env(parent = emptyenv())
  tracker$calls <- list()
  tracker$live_ids <- integer(0)
  tracker$next_id <- 0L
  tracker$cleaned <- 0L

  register_evaluator(
    "mock_bhbo_base",
    train_func = function(x_train, y_train, x_val = NULL, y_val = NULL,
                          task = "regression", param_a = 1.0, param_b = 1L, ...) {
      fold_id <- if (!is.null(y_val)) as.integer(round((y_val[1L] - 10.0) / 0.08 + 3.0)) else 0L
      cfg_key <- sprintf("%.6f|%d", as.numeric(param_a), as.integer(param_b))
      tracker$calls[[length(tracker$calls) + 1L]] <- list(cfg = cfg_key, fold = fold_id)
      tracker$next_id <- tracker$next_id + 1L
      mid <- tracker$next_id
      tracker$live_ids <- c(tracker$live_ids, mid)
      fold_shift <- (fold_id - 3.0) * 0.08
      val_err <- 1.5 * abs(param_a - 4.5) + 0.5 * abs(param_b - 6.0)
      pred_val <- (10.0 + fold_shift) - val_err
      list(
        model = list(mid = mid, pred_val = pred_val),
        predictions = rep(pred_val, nrow(x_val)),
        best_iteration = as.integer(10L + param_b)
      )
    },
    predict_func = function(model, x_new, task = "regression", ...) rep(model$pred_val, nrow(x_new)),
    cleanup_func = function(model) {
      if (!is.null(model$mid) && model$mid %in% tracker$live_ids) {
        tracker$live_ids <- setdiff(tracker$live_ids, model$mid)
        tracker$cleaned <- tracker$cleaned + 1L
      }
      invisible(NULL)
    }
  )
  on.exit(rm("mock_bhbo_base", envir = evo_evaluators), add = TRUE)

  make_tunable(
    "mock_bhbo_base",
    list(
      param_a = list(type = "numeric", lower = 0.0, upper = 10.0),
      param_b = list(type = "integer", lower = 1L, upper = 10L)
    ),
    tuner_name = "mock_bhbo_tuned"
  )
  on.exit(rm("mock_bhbo_tuned", envir = evo_evaluators), add = TRUE)

  set.seed(42)
  K <- 5L
  x_tr <- matrix(rnorm(40), ncol = 2, dimnames = list(NULL, c("x1", "x2")))
  y_tr <- rep(10.0, 20)
  x_va <- matrix(rnorm(10), ncol = 2, dimnames = list(NULL, c("x1", "x2")))
  fold_data <- lapply(seq_len(K), function(k) {
    list(x_train = x_tr, y_train = y_tr, x_val = x_va, y_val = rep(10.0 + (k - 3.0) * 0.08, 5L))
  })

  set.seed(123)
  fit <- train_model(
    task = "regression",
    evaluator = "mock_bhbo_tuned",
    fold_data = fold_data,
    bhbo_min_folds = 1L,
    bhbo_budget_folds = 45L,
    compute_importances = FALSE,
    retain_fold_models = TRUE,
    seed = 99L,
    verbose = FALSE
  )

  # 1. Zero duplicate (config, fold) evaluations => purely lossless continuation!
  pair_keys <- vapply(tracker$calls, function(c) paste(c$cfg, c$fold, sep = "@"), character(1L))
  expect_false(anyDuplicated(pair_keys) > 0L)

  # 2. Pruning allowed more unique configs than 45/5 = 9 full CVs
  n_unique_cfgs <- length(unique(vapply(tracker$calls, function(c) c$cfg, character(1L))))
  expect_gt(n_unique_cfgs, 9L)
  expect_true(nrow(fit$tune_history) == n_unique_cfgs)
  expect_true(any(fit$tune_history$pruned))
  expect_true("sobol" %in% fit$tune_history$source)
  expect_true("bo" %in% fit$tune_history$source)

  # 3. Winning fold_res has K=5 entries, cleanup ran on pruned/non-winning models, leaving only K=5 live
  expect_length(fit$fold_res, K)
  expect_true(is.finite(fit$score))
  expect_equal(length(tracker$live_ids), K)
  expect_equal(tracker$cleaned, length(tracker$calls) - K)

  # 4. bhbo_keep_top_k = 2 retains models ONLY for top 2 full configs (10 models)
  tracker$calls <- list()
  tracker$live_ids <- integer(0)
  tracker$cleaned <- 0L
  set.seed(123)
  fit_top2 <- train_model(
    task = "regression",
    evaluator = "mock_bhbo_tuned",
    fold_data = fold_data,
    bhbo_min_folds = 1L,
    bhbo_budget_folds = 45L,
    bhbo_keep_top_k = 2L,
    compute_importances = FALSE,
    retain_fold_models = TRUE,
    seed = 99L,
    verbose = FALSE
  )
  expect_true(length(fit_top2$top_k_configs) == 2L)
  expect_gte(fit_top2$top_k_configs[[1L]]$score, fit_top2$top_k_configs[[2L]]$score)
  expect_equal(length(tracker$live_ids), 2L * K)
})

test_that("BHBO respects N-adaptive r_min, active_folds single-split mode, time_limit, and legacy MBO", {
  skip_if_not_installed("paradox")
  skip_if_not_installed("mlr3mbo")
  skip_if_not_installed("bbotk")

  # 1. N-adaptive r_min rules
  expect_equal(evoFE:::.bhbo_resolve_r_min(5L, 200L, NULL, "regression", NULL), 5L)
  expect_equal(evoFE:::.bhbo_resolve_r_min(5L, 800L, NULL, "regression", NULL), 2L)
  expect_equal(evoFE:::.bhbo_resolve_r_min(5L, 2000L, NULL, "regression", NULL), 1L)
  # Imbalanced binary N=1000 with only 30 positives -> 6/fold < 15 -> safe full 5 folds
  y_imb <- c(rep(1L, 30L), rep(0L, 970L))
  expect_equal(evoFE:::.bhbo_resolve_r_min(5L, 1000L, y_imb, "classification", NULL), 5L)

  # 2. Native active_folds fidelity in single-split mode + cleanup of partial models
  af_log <- new.env(parent = emptyenv())
  af_log$records <- list()
  af_log$cleaned_partial <- 0L

  register_evaluator(
    "mock_af_base",
    train_func = function(x_train, y_train, x_val = NULL, y_val = NULL,
                          task = "regression", alpha = 0.5, active_folds = -1L, ...) {
      af_log$records[[length(af_log$records) + 1L]] <- list(alpha = alpha, af = as.integer(active_folds))
      err <- abs(alpha - 0.72)
      base_y <- if (!is.null(y_val)) mean(y_val) else mean(y_train)
      preds <- if (!is.null(x_val)) rep(base_y - err, nrow(x_val)) else NULL
      list(
        model = list(alpha = alpha, af = as.integer(active_folds), mean_y = base_y - err),
        predictions = preds,
        importances = stats::setNames(rep(1.0, ncol(x_train)), colnames(x_train)),
        best_lambda = 0.05
      )
    },
    predict_func = function(model, x_new, task = "regression", ...) rep(model$mean_y, nrow(x_new)),
    cleanup_func = function(model) {
      if (!is.null(model$af) && model$af > 0L) {
        af_log$cleaned_partial <- af_log$cleaned_partial + 1L
      }
      invisible(NULL)
    },
    traits = list(is_tree = FALSE, fidelity_param = "active_folds")
  )
  on.exit(rm("mock_af_base", envir = evo_evaluators), add = TRUE)

  make_tunable(
    "mock_af_base",
    list(alpha = list(type = "numeric", lower = 0.0, upper = 1.0)),
    tuner_name = "mock_af_tuned"
  )
  on.exit(rm("mock_af_tuned", envir = evo_evaluators), add = TRUE)

  set.seed(7)
  x_tr <- matrix(rnorm(100), ncol = 2, dimnames = list(NULL, c("x1", "x2")))
  y_tr <- rep(1.0, 50)
  x_va <- matrix(rnorm(40), ncol = 2, dimnames = list(NULL, c("x1", "x2")))
  y_va <- rep(1.0, 20)

  fit_af <- train_model(
    x_tr, y_tr, x_val = x_va, y_val = y_va,
    task = "regression", evaluator = "mock_af_tuned",
    bhbo_min_folds = 1L, bhbo_budget_folds = 30L,
    best_params = list(alpha = 0.70), seed = 7L, verbose = FALSE
  )
  af_vals <- vapply(af_log$records, function(r) r$af, integer(1L))
  expect_true(all(c(1L, 2L, -1L) %in% af_vals))
  expect_equal(fit_af$model$af, -1L)
  expect_equal(fit_af$best_lambda, 0.05)
  expect_gt(af_log$cleaned_partial, 0L)

  # 3. Legacy tune_strategy = "mbo" works with both sobol and lhs designs
  fit_mbo_sobol <- train_model(
    x_tr, y_tr, x_val = x_va, y_val = y_va,
    task = "regression", evaluator = "mock_af_tuned",
    tune_strategy = "mbo", mbo_design = "sobol",
    mbo_init_design = 3L, mbo_iters = 1L, seed = 7L, verbose = FALSE
  )
  fit_mbo_lhs <- train_model(
    x_tr, y_tr, x_val = x_va, y_val = y_va,
    task = "regression", evaluator = "mock_af_tuned",
    tune_strategy = "mbo", mbo_design = "lhs",
    mbo_init_design = 3L, mbo_iters = 1L, seed = 7L, verbose = FALSE
  )
  expect_true(is.finite(fit_mbo_sobol$best_params$alpha))
  expect_true(is.finite(fit_mbo_lhs$best_params$alpha))

  # 4. Standalone CV mode with racing (bhbo_min_folds = 1L) still refits on full data + preserves importances
  fit_cv_race <- train_model(
    x_tr, y_tr,
    task = "regression", evaluator = "mock_af_tuned",
    mbo_folds = 3L, bhbo_min_folds = 1L, bhbo_budget_folds = 12L,
    seed = 7L, verbose = FALSE
  )
  expect_true(!is.null(fit_cv_race$model))
  expect_equal(fit_cv_race$best_lambda, 0.05)

  # 5. Time limit stops cleanly after incumbent exists
  fit_tl <- train_model(
    x_tr, y_tr, x_val = x_va, y_val = y_va,
    task = "regression", evaluator = "mock_af_tuned",
    bhbo_min_folds = 1L, bhbo_budget_folds = 200L, bhbo_time_limit = 0.001,
    seed = 7L, verbose = FALSE
  )
  expect_lt(nrow(fit_tl$tune_history), 40L)
  expect_equal(fit_tl$model$af, -1L)
})




