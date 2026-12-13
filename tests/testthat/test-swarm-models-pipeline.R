test_that("sanitize_feature_matrix aligns cat_schema, NA levels, types, and column order without foreign schema bleed", {
  dt_tr <- data.table::data.table(
    num_a = c(1.5, 2.5, NA_real_, 4.0, 5.0),
    int_b = 1:5,
    log_c = c(TRUE, FALSE, NA, TRUE, FALSE),
    fac_na = addNA(factor(c("alpha", "beta", NA, "alpha", "gamma"))),
    chr_d = c("u", "v", "u", NA_character_, "w")
  )
  data.table::setattr(dt_tr, ".row_id", 1:5)

  sub_dt <- evoFE:::.shallow_select_dt(dt_tr, c("num_a", "fac_na", "chr_d"))
  expect_equal(names(sub_dt), c("num_a", "fac_na", "chr_d"))
  expect_equal(attr(sub_dt, ".row_id", exact = TRUE), 1:5)

  x_tr <- evoFE:::.sanitize_feature_matrix(dt_tr, threads = 1L)
  cs_tr <- attr(x_tr, "cat_schema", exact = TRUE)
  expect_true(is.matrix(x_tr))
  expect_equal(colnames(x_tr), names(dt_tr))
  expect_true(all(c("fac_na", "chr_d") %in% cs_tr$names))
  # Row 3 of fac_na is explicit NA level in addNA(factor), so its integer code must be finite (not dropped to NA)
  expect_true(is.finite(x_tr[3L, "fac_na"]))
  expect_equal(unname(x_tr[1L, "log_c"]), 1.0)
  expect_equal(unname(x_tr[2L, "log_c"]), 0.0)
  expect_true(is.na(x_tr[3L, "log_c"]))

  # Validation data with:
  # - reordered columns + extra unused column + missing column (int_b)
  # - unseen factor level ("unseen_lvl"), explicit NA, character->factor, all-NA logical for chr_d
  dt_va <- data.table::data.table(
    extra_ignore = 101:104,
    chr_d = c(NA, NA, NA, NA), # all-NA logical vector in R!
    fac_na = c("beta", "unseen_lvl", NA_character_, "alpha"),
    log_c = c(FALSE, TRUE, FALSE, NA),
    num_a = c(10.0, Inf, -Inf, 20.0)
  )
  x_va <- evoFE:::.sanitize_feature_matrix(
    dt_va, threads = 1L, cat_schema = cs_tr, feature_names = colnames(x_tr)
  )
  expect_equal(colnames(x_va), colnames(x_tr))
  expect_equal(nrow(x_va), 4L)
  # Missing int_b column filled with NA_real_
  expect_true(all(is.na(x_va[, "int_b"])))
  # Inf / -Inf sanitized to NA_real_
  expect_true(all(is.na(x_va[2:3, "num_a"])))
  # "beta" and "alpha" match training codes; "unseen_lvl" -> NA; NA matches explicit NA level in fac_na!
  expect_equal(x_va[1L, "fac_na"], x_tr[2L, "fac_na"])
  expect_true(is.na(x_va[2L, "fac_na"]))
  expect_equal(x_va[3L, "fac_na"], x_tr[3L, "fac_na"])
  expect_equal(x_va[4L, "fac_na"], x_tr[1L, "fac_na"])
  # All-NA logical chr_d mapped cleanly to NA_real_
  expect_true(all(is.na(x_va[, "chr_d"])))

  # Foreign cat_schema must NOT bleed onto a plain numeric matrix with disjoint column names
  m_plain <- matrix(as.numeric(1:12), nrow = 4L, ncol = 3L)
  colnames(m_plain) <- c("z1", "z2", "z3")
  m_san <- evoFE:::.sanitize_feature_matrix(m_plain, threads = 1L, cat_schema = cs_tr)
  expect_null(attr(m_san, "cat_schema", exact = TRUE))
})

test_that("XGBoost >= 2/3 round-1 early stopping, multiclass row-major base_margin, and sample weights are exact", {
  skip_if_not_installed("xgboost")

  set.seed(101)
  n <- 80L
  x_tr <- matrix(rnorm(n * 4L), nrow = n, ncol = 4L)
  colnames(x_tr) <- paste0("x", 1:4)
  y_tr <- 2.0 * x_tr[, 1L] + rnorm(n, sd = 0.2)
  x_va <- matrix(rnorm(30L * 4L), nrow = 30L, ncol = 4L)
  colnames(x_va) <- paste0("x", 1:4)
  # Deliberately anti-correlated validation target so round 1 is best_iteration
  y_va_r1 <- -5.0 * x_va[, 1L]

  fit_r1 <- train_model(
    x_tr, y_tr, x_val = x_va, y_val = y_va_r1,
    task = "regression", evaluator = "xgboost",
    nrounds = 15L, early_stopping_rounds = 3L, eta = 0.3, max_depth = 3L,
    threads = 1L, verbose = FALSE
  )
  expect_equal(fit_r1$best_iteration, 1L)
  pred_r1 <- get_evaluator("xgboost")$predict_func(fit_r1$model, x_va, task = "regression", threads = 1L)
  expect_equal(as.numeric(fit_r1$predictions), as.numeric(pred_r1), tolerance = 1e-5)

  # Multiclass base_margin row-major layout + column-order alignment on predict
  y_mc <- rep(0:2, length.out = 60L)
  x_mc <- matrix(rnorm(60L * 3L), nrow = 60L, ncol = 3L)
  colnames(x_mc) <- c("f1", "f2", "f3")
  off_tr <- matrix(0.0, nrow = 60L, ncol = 3L)
  off_va <- matrix(0.0, nrow = 12L, ncol = 3L)
  off_va[, 1L] <- 10.0 # Huge margin boost exclusively for class 1 on every row!
  x_mc_va <- matrix(rnorm(12L * 3L), nrow = 12L, ncol = 3L)
  colnames(x_mc_va) <- c("f3", "f1", "f2") # Permuted columns

  fit_mc <- train_model(
    x_mc, y_mc, x_val = x_mc_va, y_val = rep(0:2, length.out = 12L),
    task = "multiclass", evaluator = "xgboost", num_class = 3L,
    nrounds = 3L, eta = 0.05, max_depth = 2L,
    train_offset = off_tr, val_offset = off_va,
    threads = 1L, verbose = FALSE
  )
  expect_equal(dim(fit_mc$predictions), c(12L, 3L))
  expect_equal(rowSums(fit_mc$predictions), rep(1.0, 12L), tolerance = 1e-6)
  expect_true(all(fit_mc$predictions[, 1L] > 0.99))

  pred_mc_new <- get_evaluator("xgboost")$predict_func(
    fit_mc$model, x_mc_va, task = "multiclass", newoffset = off_va, threads = 1L
  )
  expect_equal(fit_mc$predictions, pred_mc_new, tolerance = 1e-5)
})

test_that("Sample weights and multiclass dropped/singleton class normalization work across evaluators", {
  # Weighted simple 1D dataset where high-x points have y=10 (weight 100) vs y=0 (weight 1)
  set.seed(202)
  n <- 60L
  x_w <- matrix(c(rep(1.0, n), rnorm(n)), ncol = 2L)
  colnames(x_w) <- c("c1", "c2")
  y_w <- c(rep(10.0, n / 2L), rep(0.0, n / 2L))
  w_hi <- c(rep(50.0, n / 2L), rep(1.0, n / 2L))
  w_lo <- c(rep(1.0, n / 2L), rep(50.0, n / 2L))

  weighted_evs <- c("lm", "spline_lm")
  if (requireNamespace("lightgbm", quietly = TRUE)) weighted_evs <- c(weighted_evs, "lightgbm", "glm_lgb")
  if (requireNamespace("xgboost", quietly = TRUE)) weighted_evs <- c(weighted_evs, "xgboost")
  if (requireNamespace("ranger", quietly = TRUE)) weighted_evs <- c(weighted_evs, "ranger")
  if (requireNamespace("catboost", quietly = TRUE)) weighted_evs <- c(weighted_evs, "catboost")

  for (ev in weighted_evs) {
    if (ev %in% c("lm", "spline_lm", "glm_lgb") && !requireNamespace("glmnet", quietly = TRUE)) next
    f_hi <- train_model(x_w, y_w, task = "regression", evaluator = ev, nrounds = 20L, weights = w_hi, threads = 1L, verbose = FALSE)
    f_lo <- train_model(x_w, y_w, task = "regression", evaluator = ev, nrounds = 20L, weights = w_lo, threads = 1L, verbose = FALSE)
    p_hi <- mean(get_evaluator(ev)$predict_func(f_hi$model, x_w[1:5, , drop = FALSE], task = "regression", threads = 1L))
    p_lo <- mean(get_evaluator(ev)$predict_func(f_lo$model, x_w[1:5, , drop = FALSE], task = "regression", threads = 1L))
    expect_gt(p_hi, p_lo + 1.0)
    if (!is.null(get_evaluator(ev)$cleanup_func)) {
      get_evaluator(ev)$cleanup_func(f_hi$model)
      get_evaluator(ev)$cleanup_func(f_lo$model)
    }
  }

  # Multiclass with 4 declared classes (0, 1, 2, 3) where class 2 is completely missing in train
  # and class 3 is a singleton (only 1 sample in train)!
  set.seed(303)
  x_mc <- matrix(rnorm(45L * 4L), nrow = 45L, ncol = 4L)
  colnames(x_mc) <- paste0("f", 1:4)
  y_mc_tr <- factor(c(rep("c0", 22L), rep("c1", 22L), "c3"), levels = c("c0", "c1", "c2", "c3"))
  x_mc_va <- matrix(rnorm(10L * 4L), nrow = 10L, ncol = 4L)
  colnames(x_mc_va) <- rev(colnames(x_mc)) # Also test column-order alignment!
  y_mc_va <- factor(rep(c("c0", "c1", "c2", "c3"), length.out = 10L), levels = c("c0", "c1", "c2", "c3"))

  mc_evs <- c("realmlp", "tabm", "rff")
  if (requireNamespace("lightgbm", quietly = TRUE)) mc_evs <- c(mc_evs, "lightgbm")
  if (requireNamespace("xgboost", quietly = TRUE)) mc_evs <- c(mc_evs, "xgboost")
  if (requireNamespace("glmnet", quietly = TRUE)) mc_evs <- c(mc_evs, "lm", "spline_lm")
  if (requireNamespace("glmnet", quietly = TRUE) && requireNamespace("lightgbm", quietly = TRUE)) mc_evs <- c(mc_evs, "glm_lgb")
  if (requireNamespace("ranger", quietly = TRUE)) mc_evs <- c(mc_evs, "ranger")
  if (requireNamespace("catboost", quietly = TRUE)) mc_evs <- c(mc_evs, "catboost")

  for (ev in mc_evs) {
    fit_m <- train_model(
      x_mc, y_mc_tr, x_val = x_mc_va, y_val = y_mc_va,
      task = "multiclass", evaluator = ev, num_class = 4L,
      nrounds = 8L, epochs = 4L, n_features = 32L,
      threads = 1L, verbose = FALSE
    )
    expect_true(is.matrix(fit_m$predictions), info = ev)
    expect_equal(dim(fit_m$predictions), c(10L, 4L), info = ev)
    expect_equal(rowSums(fit_m$predictions), rep(1.0, 10L), tolerance = 1e-5, info = ev)
    expect_true(all(is.finite(fit_m$predictions) & fit_m$predictions >= 0.0), info = ev)

    pr_m <- get_evaluator(ev)$predict_func(fit_m$model, x_mc_va, task = "multiclass", threads = 1L)
    expect_equal(dim(pr_m), c(10L, 4L), info = ev)
    expect_equal(rowSums(pr_m), rep(1.0, 10L), tolerance = 1e-5, info = ev)
    if (!is.null(get_evaluator(ev)$cleanup_func)) {
      get_evaluator(ev)$cleanup_func(fit_m$model)
    }
  }
})

test_that("glm_lgb merges external offsets additively and LightGBM cleanup_func releases handles idempotently", {
  skip_if_not_installed("lightgbm")
  skip_if_not_installed("glmnet")

  set.seed(404)
  n <- 70L
  x_tr <- matrix(rnorm(n * 3L), nrow = n, ncol = 3L)
  colnames(x_tr) <- c("x1", "x2", "x3")
  y_tr <- 1.5 * x_tr[, 1L] + rnorm(n, sd = 0.3)
  x_va <- matrix(rnorm(15L * 3L), nrow = 15L, ncol = 3L)
  colnames(x_va) <- c("x1", "x2", "x3")
  y_va <- 1.5 * x_va[, 1L]

  fit_off <- train_model(
    x_tr, y_tr, x_val = x_va, y_val = y_va,
    task = "regression", evaluator = "glm_lgb",
    nrounds = 10L, train_offset = rep(0.0, n), val_offset = rep(25.0, 15L),
    threads = 1L, verbose = FALSE
  )
  pr_zero <- get_evaluator("glm_lgb")$predict_func(fit_off$model, x_va, task = "regression", newoffset = rep(0.0, 15L), threads = 1L)
  pr_plus <- get_evaluator("glm_lgb")$predict_func(fit_off$model, x_va, task = "regression", newoffset = rep(25.0, 15L), threads = 1L)
  expect_equal(as.numeric(pr_plus - pr_zero), rep(25.0, 15L), tolerance = 1e-5)
  expect_equal(as.numeric(fit_off$predictions), as.numeric(pr_plus), tolerance = 1e-5)

  # Idempotent native handle cleanup on glm_lgb and lightgbm
  expect_no_error(get_evaluator("glm_lgb")$cleanup_func(fit_off$model))
  expect_no_error(get_evaluator("glm_lgb")$cleanup_func(fit_off$model))
})

test_that("RealMLP clean-train + NA-val uses training mean with zero validation leakage (#7.1)", {
  set.seed(505)
  n <- 96L
  x_tr <- matrix(rnorm(n * 4L, mean = 3.0, sd = 1.0), nrow = n, ncol = 4L)
  colnames(x_tr) <- paste0("f", 1:4)
  y_tr <- 1.5 * x_tr[, 1L] - 0.8 * x_tr[, 2L] + rnorm(n, sd = 0.1)

  # Validation matrix has NAs even though x_tr had zero NAs
  x_va_a <- matrix(rnorm(20L * 4L, mean = 3.0, sd = 1.0), nrow = 20L, ncol = 4L)
  colnames(x_va_a) <- colnames(x_tr)
  x_va_a[1L, 1L] <- NA_real_
  x_va_a[2L, 3L] <- NA_real_
  y_va <- rnorm(20L)

  fit_a <- train_model(
    x_tr, y_tr, x_val = x_va_a, y_val = y_va,
    task = "regression", evaluator = "realmlp",
    epochs = 6L, hidden_dim = 32L, seed = 77L, threads = 1L, verbose = FALSE
  )
  pred_a <- get_evaluator("realmlp")$predict_func(fit_a$model, x_va_a, task = "regression", threads = 1L)
  expect_equal(as.numeric(fit_a$predictions), as.numeric(pred_a), tolerance = 1e-5)

  # Perturbing rows 5..20 of x_va must NOT alter row 1's prediction (zero validation-median leakage)
  x_va_b <- x_va_a
  x_va_b[5:20, 1L] <- 999.0
  pred_b <- get_evaluator("realmlp")$predict_func(fit_a$model, x_va_b, task = "regression", threads = 1L)
  expect_equal(pred_a[1L], pred_b[1L], tolerance = 1e-6)
})

test_that("make_tunable BHBO & MBO guard NaNs, boundary ULPs, fold-spike false pruning, and handle leaks", {
  skip_if_not_installed("paradox")

  defs <- list(
    lr = list(type = "numeric", lower = 1e-4, upper = 0.3, log = TRUE),
    depth = list(type = "integer", lower = 2L, upper = 10L),
    mode = list(type = "discrete", values = c("fast", "exact"))
  )
  coerced <- evoFE:::.tuner_coerce_domain_params(
    list(lr = NA_real_, depth = NaN, mode = NA_character_),
    defs,
    fixed_params = list(fixed_flag = TRUE)
  )
  expect_true(is.finite(coerced$lr) && coerced$lr >= 1e-4 && coerced$lr <= 0.3)
  expect_true(is.integer(coerced$depth) && coerced$depth >= 2L && coerced$depth <= 10L)
  expect_equal(coerced$mode, "fast")
  expect_true(isTRUE(coerced$fixed_flag))

  # Exact log-scale boundary seed row passes paradox search_ps$check_dt with zero ULP drift
  s_ps <- paradox::ps(
    lr = paradox::p_dbl(lower = 1e-4, upper = 0.3, logscale = TRUE),
    depth = paradox::p_int(lower = 2L, upper = 10L),
    mode = paradox::p_fct(levels = c("fast", "exact"))
  )
  seed_lo <- evoFE:::.tuner_seed_best_params_row(list(lr = 1e-4, depth = 2L, mode = "fast"), defs, s_ps)
  seed_hi <- evoFE:::.tuner_seed_best_params_row(list(lr = 0.3, depth = 10L, mode = "exact"), defs, s_ps)
  expect_no_error(s_ps$check_dt(seed_lo[, s_ps$ids(), with = FALSE]))
  expect_no_error(s_ps$check_dt(seed_hi[, s_ps$ids(), with = FALSE]))

  # Fold-racing no-false-prune when incumbent spiked on fold 1 but candidate's offset-adjusted score beats incumbent mean
  inc_tr <- list(id = 1L, mode = "cv_folds", r = 4L, fold_scores = c(0.95, 0.70, 0.70, 0.70), raw_score = 0.7625, failed = FALSE)
  other_tr1 <- list(id = 2L, mode = "cv_folds", r = 4L, fold_scores = c(0.91, 0.66, 0.66, 0.66), raw_score = 0.7225, failed = FALSE)
  other_tr2 <- list(id = 3L, mode = "cv_folds", r = 4L, fold_scores = c(0.89, 0.64, 0.64, 0.64), raw_score = 0.7025, failed = FALSE)
  cand_tr <- list(id = 4L, mode = "cv_folds", r = 1L, fold_scores = c(0.92, NA, NA, NA), raw_score = 0.92, failed = FALSE)
  all_trs <- list(inc_tr, other_tr1, other_tr2, cand_tr)
  fo <- evoFE:::.bhbo_compute_fold_offsets(all_trs[1:3], 4L, inc_tr)
  expect_false(evoFE:::.bhbo_should_prune(
    cand_tr, r_now = 1L, k_max = 4L, inc_trial = inc_tr,
    all_trials = all_trs, sigma_pair = 0.01, offsets = fo$offsets
  ))

  # Native handle leak tracker with intermittent NaN predictions + split mode bhbo_keep_top_k = 3 + standalone CV weights
  leak_env <- new.env(parent = emptyenv())
  leak_env$next_id <- 0L
  leak_env$live <- integer(0L)
  leak_env$weight_lengths <- integer(0L)

  register_evaluator(
    "mock_leak_check_base",
    train_func = function(x_train, y_train, x_val = NULL, y_val = NULL, task = "regression", ...) {
      dots <- list(...)
      if (!is.null(dots$weights)) {
        leak_env$weight_lengths <- c(leak_env$weight_lengths, length(dots$weights))
        if (length(dots$weights) != nrow(x_train)) stop("Unsliced sample weights!")
      }
      leak_env$next_id <- leak_env$next_id + 1L
      mid <- leak_env$next_id
      leak_env$live <- c(leak_env$live, mid)
      alpha <- if (!is.null(dots$alpha)) as.numeric(dots$alpha) else 0.5
      preds <- if (!is.null(x_val)) {
        if (alpha > 0.85) rep(NaN, nrow(x_val)) else rep(mean(y_train) - abs(alpha - 0.4), nrow(x_val))
      } else {
        NULL
      }
      list(model = list(id = mid, alpha = alpha, mu = mean(y_train)), predictions = preds)
    },
    predict_func = function(model, x_new, task, ...) rep(model$mu, nrow(x_new)),
    cleanup_func = function(model) {
      if (is.list(model) && !is.null(model$id)) {
        leak_env$live <- setdiff(leak_env$live, model$id)
      }
      invisible(NULL)
    }
  )
  on.exit(suppressWarnings(rm("mock_leak_check_base", "mock_leak_check_tuned", envir = evo_evaluators)), add = TRUE)

  make_tunable(
    "mock_leak_check_base",
    list(alpha = list(type = "numeric", lower = 0.0, upper = 1.0)),
    tuner_name = "mock_leak_check_tuned"
  )

  x_t <- matrix(rnorm(60L * 2L), ncol = 2L)
  colnames(x_t) <- c("a", "b")
  y_t <- rnorm(60L)
  x_v <- matrix(rnorm(20L * 2L), ncol = 2L)
  colnames(x_v) <- c("a", "b")
  y_v <- rnorm(20L)

  # 1. Split mode with bhbo_keep_top_k = 3 & retain_fold_models = FALSE (default): only 1 winning model stays live!
  fit_sp <- train_model(
    x_t, y_t, x_val = x_v, y_val = y_v,
    task = "regression", evaluator = "mock_leak_check_tuned",
    mbo_init_design = 6L, mbo_iters = 4L, bhbo_keep_top_k = 3L,
    seed = 12L, verbose = FALSE
  )
  expect_equal(length(leak_env$live), 1L)
  expect_equal(leak_env$live, fit_sp$model$id)
  get_evaluator("mock_leak_check_tuned")$cleanup_func(fit_sp$model)
  expect_equal(length(leak_env$live), 0L)

  # 2. Standalone CV mode slices full-length weights across inner CV folds and refits 1 final model
  fit_cv_w <- train_model(
    x_t, y_t,
    task = "regression", evaluator = "mock_leak_check_tuned",
    mbo_folds = 3L, mbo_init_design = 4L, mbo_iters = 2L,
    weights = runif(nrow(x_t), 0.5, 2.0),
    seed = 19L, verbose = FALSE
  )
  expect_true(all(c(40L, 60L) %in% leak_env$weight_lengths))
  expect_equal(length(leak_env$live), 1L)
  get_evaluator("mock_leak_check_tuned")$cleanup_func(fit_cv_w$model)
  expect_equal(length(leak_env$live), 0L)

  # 3. Legacy MBO numerical stability on constant/all-NaN response & duplicate seed point
  if (requireNamespace("mlr3mbo", quietly = TRUE) && requireNamespace("bbotk", quietly = TRUE)) {
    register_evaluator(
      "mock_const_base",
      train_func = function(x_train, y_train, x_val = NULL, y_val = NULL, task = "regression", ...) {
        list(model = list(ok = TRUE), predictions = if (!is.null(x_val)) rep(NaN, nrow(x_val)) else NULL)
      },
      predict_func = function(model, x_new, task, ...) rep(0.0, nrow(x_new))
    )
    on.exit(suppressWarnings(rm("mock_const_base", "mock_const_mbo", envir = evo_evaluators)), add = TRUE)
    make_tunable(
      "mock_const_base",
      list(alpha = list(type = "numeric", lower = 0.01, upper = 0.5, log = TRUE)),
      tuner_name = "mock_const_mbo"
    )
    fit_const <- expect_no_warning(train_model(
      x_t, y_t, x_val = x_v, y_val = y_v,
      task = "regression", evaluator = "mock_const_mbo",
      tune_strategy = "mbo", mbo_init_design = 3L, mbo_iters = 2L,
      best_params = list(alpha = 0.01), seed = 5L, verbose = FALSE
    ))
    expect_true(is.finite(fit_const$best_params$alpha))
    expect_true(fit_const$best_params$alpha >= 0.01 && fit_const$best_params$alpha <= 0.5)
  }
})

test_that("Smooth rank mapper, Gram-matrix Caruana/Simplex stacker, and log1p fold smearing are exact", {
  set.seed(606)
  # 1. Exact tie & continuous midrank parity against reference tapply formula
  ref_rank_mapper <- function(vp, max_knots = 2048L) {
    v <- sort(as.numeric(vp[is.finite(vp)]))
    n <- length(v)
    probs_all <- (seq_len(n) - 0.5) / n
    u_x <- unique(v)
    m_u <- match(v, u_x)
    u_p <- as.numeric(tapply(probs_all, m_u, mean))
    if (length(u_x) > max_knots) {
      keep <- unique(as.integer(round(seq.int(1L, length(u_x), length.out = max_knots))))
      u_x <- u_x[keep]
      u_p <- u_p[keep]
    }
    x_min <- u_x[1L]; x_max <- u_x[length(u_x)]
    y_min <- u_p[1L]; y_max <- u_p[length(u_p)]
    iqr_s <- max(1e-8, stats::IQR(v, na.rm = TRUE), (x_max - x_min) * 0.1)
    function(new_p) {
      xp <- as.numeric(new_p)
      out <- stats::approx(x = u_x, y = u_p, xout = xp, method = "linear", rule = 2L, ties = "ordered")$y
      lo <- is.finite(xp) & (xp < x_min)
      if (any(lo)) out[lo] <- y_min * exp(-((x_min - xp[lo]) / iqr_s))
      hi <- is.finite(xp) & (xp > x_max)
      if (any(hi)) out[hi] <- 1.0 - (1.0 - y_max) * exp(-((xp[hi] - x_max) / iqr_s))
      out[!is.finite(xp)] <- 0.5
      out
    }
  }

  for (vp_case in list(rnorm(3000L), sample(round(rnorm(25L), 2L), 3000L, replace = TRUE))) {
    f_fast <- evoFE:::.make_smooth_rank_mapper(vp_case)
    f_ref <- ref_rank_mapper(vp_case)
    grid_x <- c(-10.0, rnorm(200L), 10.0, NA_real_, Inf)
    expect_equal(f_fast(grid_x), f_ref(grid_x), tolerance = 1e-12)
  }

  # 2. Caruana regression RMSE Gram-matrix fast path matches custom-function RMSE path identically
  y_reg <- rnorm(400L, mean = 50.0, sd = 5.0)
  p_list <- list(
    m1 = y_reg + rnorm(400L, sd = 1.2),
    m2 = y_reg + rnorm(400L, sd = 1.5),
    m3 = y_reg + rnorm(400L, sd = 1.8),
    m4 = y_reg + 3.0 + rnorm(400L, sd = 2.0)
  )
  custom_neg_rmse <- function(y, p) -sqrt(mean((as.numeric(p) - as.numeric(y))^2))
  ca_fast <- evoFE:::caruana_select(y_reg, p_list, task = "regression", metric = "rmse", rounds = 25L, pair_lookahead = TRUE, seed = 7L)
  ca_ref <- evoFE:::caruana_select(y_reg, p_list, task = "regression", metric = custom_neg_rmse, rounds = 25L, pair_lookahead = TRUE, seed = 7L)
  expect_equal(ca_fast$weights, ca_ref$weights, tolerance = 1e-12)
  expect_equal(ca_fast$final_fitness, ca_ref$final_fitness, tolerance = 1e-12)

  # 3. Simplex regression loss stacker resists catastrophic cancellation at huge target offset (1e8)
  y_huge <- 1e8 + rnorm(200L, sd = 1.0)
  p_huge <- list(
    a = y_huge + rnorm(200L, sd = 0.2),
    b = y_huge + rnorm(200L, sd = 2.0)
  )
  fid_h <- rep(1:5, length.out = 200L)
  w_huge <- evoFE:::.fit_simplex_loss_weights(
    y_clean = y_huge, raw_clean = p_huge, work_clean = p_huge,
    task = "regression", foldid = fid_h, seed = 1L
  )
  expect_gt(w_huge[1L], 0.90)
  expect_equal(sum(w_huge), 1.0, tolerance = 1e-12)

  # 4. .fit_fold_models_bag log1p smearing respects metric ("rmse" smears on train residuals; "rmsle" sets factor = 1)
  skip_if_not_installed("glmnet")
  dt_bag <- data.table::data.table(x1 = rnorm(80L), x2 = rnorm(80L))
  dt_bag[, y := exp(1.2 + 0.5 * x1 + rnorm(80L, sd = 0.6))]
  ind_b <- evoFE:::create_individual(list(), numeric_cols = c("x1", "x2"))
  fids <- rep(1:4, length.out = 80L)
  bag_rmse <- evoFE:::.fit_fold_models_bag(
    ind = ind_b, data_dt = dt_bag, fold_ids = fids, target_col = "y",
    task = "regression", classes = NULL, num_class = NULL, metric = "rmse",
    evaluator = "lm", target_transform = "log1p", threads = 1L
  )
  bag_rmsle <- evoFE:::.fit_fold_models_bag(
    ind = ind_b, data_dt = dt_bag, fold_ids = fids, target_col = "y",
    task = "regression", classes = NULL, num_class = NULL, metric = "rmsle",
    evaluator = "lm", target_transform = "log1p", threads = 1L
  )
  expect_true(all(vapply(bag_rmse, function(fm) isTRUE(fm$use_smearing) && fm$target_transform_state$smearing > 1.01, logical(1L))))
  expect_true(all(vapply(bag_rmsle, function(fm) !isTRUE(fm$use_smearing), logical(1L))))
})

test_that("predict_model.evo_ensemble formats flat multiclass vectors before rank_average (#7.2) and ensemble_islands uses full cache key (#7.3)", {
  skip_if_not_installed("glmnet")

  # #7.2: Evaluator returning flat column-major numeric vector of length N * K on multiclass predict
  register_evaluator(
    "mock_flat_mc",
    train_func = function(x_train, y_train, x_val = NULL, y_val = NULL, task = "multiclass", num_class = 3L, ...) {
      n_va <- if (!is.null(x_val)) nrow(x_val) else nrow(x_train)
      p <- matrix(runif(n_va * num_class, 0.1, 0.9), nrow = n_va, ncol = num_class)
      p <- p / rowSums(p)
      list(model = list(num_class = num_class), predictions = p)
    },
    predict_func = function(model, x_new, task, ...) {
      n <- nrow(x_new)
      k <- model$num_class
      p <- matrix(seq_len(n * k) / (n * k + 1.0), nrow = n, ncol = k)
      p <- p / rowSums(p)
      as.numeric(p) # Deliberately flat vector of length N * K!
    }
  )
  on.exit(suppressWarnings(rm("mock_flat_mc", envir = evo_evaluators)), add = TRUE)

  set.seed(707)
  df_mc <- data.frame(
    x1 = rnorm(45L), x2 = rnorm(45L),
    y = factor(rep(c("clsA", "clsB", "clsC"), length.out = 45L))
  )
  rec1 <- evolve_features(
    df_mc, "y", task = "multiclass", evaluator = "mock_flat_mc",
    generations = 1L, pop_size = 2L, islands = 2L, cv_folds = 3L,
    bag_folds = FALSE, seed = 31L, verbose = FALSE
  )
  ens_rank_mc <- ensemble_islands(
    rec1, data = df_mc, target_col = "y",
    method = "equal", rank_average = TRUE, bag_folds = FALSE,
    threads = 1L, verbose = FALSE
  )
  pr_rank_mc <- predict_model(ens_rank_mc, df_mc[1:8, c("x1", "x2")])
  expect_true(is.matrix(pr_rank_mc))
  expect_equal(dim(pr_rank_mc), c(8L, 3L))
  expect_equal(colnames(pr_rank_mc), c("clsA", "clsB", "clsC"))
  expect_equal(rowSums(pr_rank_mc), rep(1.0, 8L), tolerance = 1e-6)

  # #7.3: Two islands with same raw feature count (3/4 raw) and 0 genes produce IDENTICAL
  # individual_to_recipe_string() ("[Original features only] (active: 3/4 raw, 0 genes)")
  # while differing in WHICH raw features are active (x1,x2,x3 vs x1,x2,x4)!
  # Using individual_to_cache_key() ensures island_2 trains its own model on x4 instead of reusing best_model.
  df_reg <- data.frame(x1 = rnorm(50L), x2 = rnorm(50L), x3 = rnorm(50L), x4 = rnorm(50L))
  df_reg$y <- 2.0 * df_reg$x1 - 1.5 * df_reg$x4 + rnorm(50L, sd = 0.1)
  rec_base <- evolve_features(
    df_reg, "y", task = "regression", evaluator = "lm",
    generations = 1L, pop_size = 1L, islands = 1L, cv_folds = 3L,
    bag_folds = FALSE, seed = 41L, verbose = FALSE
  )
  all_raw <- c("x1", "x2", "x3", "x4")
  ind_a <- evoFE:::create_individual(list(), numeric_cols = c("x1", "x2", "x3"), all_numeric_cols = all_raw)
  ind_b <- evoFE:::create_individual(list(), numeric_cols = c("x1", "x2", "x4"), all_numeric_cols = all_raw)
  expect_equal(evoFE:::individual_to_recipe_string(ind_a), evoFE:::individual_to_recipe_string(ind_b))
  expect_false(identical(evoFE:::individual_to_cache_key(ind_a), evoFE:::individual_to_cache_key(ind_b)))

  ind_a <- evaluate_fitness(ind_a, df_reg, "y", "regression", cv_folds = 3L, fold_ids = rec_base$fold_ids, evaluator = "lm", allow_prune = FALSE, threads = 1L)
  ind_b <- evaluate_fitness(ind_b, df_reg, "y", "regression", cv_folds = 3L, fold_ids = rec_base$fold_ids, evaluator = "lm", allow_prune = FALSE, threads = 1L)

  fit_a_full <- evoFE:::.fit_final_individual_model(
    ind_a, data.table::as.data.table(df_reg), "y", "regression", NULL, NULL, "rmse", "lm",
    NULL, list(), threads = 1L
  )
  rec_two <- rec_base
  rec_two$best_individual <- ind_a
  rec_two$best_model <- fit_a_full$model
  rec_two$fold_models <- NULL
  rec_two$bag_folds <- FALSE
  rec_two$island_bests <- list(ind_a, ind_b)

  ens_two <- ensemble_islands(rec_two, data = df_reg, target_col = "y", method = "equal", bag_folds = FALSE, threads = 1L, verbose = FALSE)
  expect_equal(length(ens_two$active_models), 2L)
  expect_false(identical(ens_two$active_models[[1L]], ens_two$active_models[[2L]]))
  expect_equal(ens_two$active_models[[1L]]$feature_names, c("x1", "x2", "x3"))
  expect_equal(ens_two$active_models[[2L]]$feature_names, c("x1", "x2", "x4"))
  pr_two <- predict_model(ens_two, df_reg[1:10, 1:4])
  expect_equal(length(pr_two), 10L)
  expect_true(all(is.finite(pr_two)))
})

test_that("Residual blender handles categorical OHE, strips tainted genes & fit.preval, and skips rank_average", {
  skip_if_not_installed("glmnet")

  set.seed(808)
  n <- 120L
  cat_f <- factor(sample(c("grp1", "grp2", "grp3"), n, replace = TRUE))
  x1 <- rnorm(n)
  # Strong categorical + linear residual left unmodeled by constant base OOF!
  y <- ifelse(cat_f == "grp3", 4.0, ifelse(cat_f == "grp2", -2.0, 0.0)) + 1.5 * x1 + rnorm(n, sd = 0.2)
  dt <- data.table::data.table(x1 = x1, cat_f = cat_f, y = y)

  ind <- evoFE:::create_individual(
    genes = list(list(transformer_name = "target_encode", input_cols = "cat_f", output_col = "te_leaked", params = list())),
    numeric_cols = "x1",
    categorical_cols = "cat_f"
  )
  cs <- list(names = "cat_f", levels = list(cat_f = levels(cat_f)))

  # 1. Skips whenever rank_average = TRUE (including regression!)
  rb_skip <- evoFE:::.fit_residual_blender(
    y_true = y, val_preds_list = list(m1 = rep(0.5, n)), weights = c(m1 = 1.0),
    active_recipes = list(m1 = ind), data = dt, target_col = "y",
    task = "regression", metric = "rmse", residual_blender = "lm",
    active_cat_schemas = list(m1 = cs), rank_average = TRUE
  )
  expect_null(rb_skip)

  # 2. Fits categorical OHE in mode = "lm", strips tainted target_enc gene, frees fit.preval, and predicts on test without y
  rb <- evoFE:::.fit_residual_blender(
    y_true = y, val_preds_list = list(m1 = rep(0.0, n)), weights = c(m1 = 1.0),
    active_recipes = list(m1 = ind), data = dt, target_col = "y",
    task = "regression", metric = "rmse", residual_blender = "lm",
    active_cat_schemas = list(m1 = cs), fold_partition = rep(1:4, length.out = n),
    rank_average = FALSE, seed = 42L
  )
  expect_s3_class(rb, "evo_residual_blender")
  expect_null(rb$fit$fit.preval)
  expect_length(rb$active_recipes$m1$genes, 0L)
  expect_false(is.null(rb$spec$lm_ohe_state))

  dt_test <- data.table::data.table(
    x1 = c(1.0, -1.0, 0.5),
    cat_f = factor(c("grp3", "grp2", "unseen_grp"), levels = c("grp2", "grp3", "unseen_grp"))
  )
  pr_rb <- evoFE:::.predict_residual_blender(rb, base_preds = rep(0.0, 3L), newdata = dt_test)
  expect_equal(length(pr_rb), 3L)
  expect_true(all(is.finite(pr_rb)))
  expect_gt(pr_rb[1L], pr_rb[2L] + 2.0)
})

test_that("as_oof_recipe realigns permuted multiclass columns & 2-col binary matrices, and run_competition_pipeline validates external_oof & missing test factors (#7.4)", {
  set.seed(909)
  # 1. Multiclass permuted column order in oof_preds and test_preds
  classes_canon <- c("alpha", "beta", "gamma")
  y_mc <- factor(rep(classes_canon, each = 10L), levels = classes_canon)
  # Build true probabilities in canonical order, then permute columns to (gamma, alpha, beta)
  p_true <- matrix(0.05, nrow = 30L, ncol = 3L, dimnames = list(NULL, classes_canon))
  for (i in 1:30) p_true[i, as.character(y_mc[i])] <- 0.90
  p_perm <- p_true[, c("gamma", "alpha", "beta")]
  t_perm <- p_perm[1:6, , drop = FALSE]

  oof_rec_mc <- as_oof_recipe(
    oof_preds = p_perm, y_true = y_mc, test_preds = t_perm,
    task = "multiclass", classes = classes_canon
  )
  expect_equal(colnames(oof_rec_mc$best_individual$val_preds), classes_canon)
  expect_equal(oof_rec_mc$best_individual$val_preds[, "alpha"], p_true[, "alpha"], tolerance = 1e-12)
  expect_equal(oof_rec_mc$best_model$test_preds[, "gamma"], p_true[1:6, "gamma"], tolerance = 1e-12)
  expect_gt(oof_rec_mc$best_individual$fitness, 0.80)

  # 2. Binary 2-column matrix (p0, p1) in as_oof_recipe
  y_bin <- factor(rep(c("neg", "pos"), each = 15L), levels = c("neg", "pos"))
  p_pos <- ifelse(y_bin == "pos", 0.85, 0.15)
  p_mat2 <- cbind(neg = 1.0 - p_pos, pos = p_pos)
  oof_rec_bin <- as_oof_recipe(
    oof_preds = p_mat2, y_true = y_bin, test_preds = p_mat2[1:5, ],
    task = "classification", metric = "auc"
  )
  expect_equal(length(oof_rec_bin$best_individual$val_preds), 30L)
  expect_equal(oof_rec_bin$best_individual$val_preds, p_pos)
  expect_equal(length(oof_rec_bin$best_model$test_preds), 5L)

  # 3. run_competition_pipeline fails fast at Stage 0 when external_oof has wrong row count
  skip_if_not_installed("glmnet")
  tr_df <- data.frame(
    x1 = rnorm(40L),
    cat_only_tr = factor(sample(c("L1", "L2", "L3"), 40L, replace = TRUE)),
    y = rnorm(40L)
  )
  te_df <- data.frame(
    x1 = rnorm(12L),
    cat_only_tr = factor(sample(c("L2", "L3", "UNSEEN"), 12L, replace = TRUE))
  )
  expect_error(
    run_competition_pipeline(
      train = tr_df, test = te_df, target_col = "y",
      preset = "fast", evaluators = "lm", cv_folds = 2L,
      external_oof = list(bad = list(oof = rnorm(15L), test = rnorm(12L))),
      verbose = FALSE
    ),
    "expected nrow\\(train\\) = 40"
  )

  # 4. #7.4: End-to-end fast run_competition_pipeline with external_oof + unseen test factor level -> NA (not level 1!)
  ext_ok <- list(ext_lm = list(oof = tr_df$y + rnorm(40L, sd = 0.5), test = rnorm(12L)))
  cp_res <- run_competition_pipeline(
    train = tr_df, test = te_df, target_col = "y",
    preset = "fast", evaluators = "lm", cv_folds = 2L,
    preset_overrides = list(s2_gen = 1L, s2_pop = 2L, islands = 1L),
    external_oof = ext_ok, threads = 1L, seed = 99L, verbose = FALSE
  )
  expect_equal(length(cp_res$predictions), 12L)
  expect_true(all(is.finite(cp_res$predictions)))
  # Unseen test factor level "UNSEEN" harmonized to NA (not coerced to "L1")
  unseen_rows <- which(as.character(te_df$cat_only_tr) == "UNSEEN")
  if (length(unseen_rows) > 0L && "cat_only_tr" %in% names(cp_res$test_mega)) {
    expect_true(all(is.na(cp_res$test_mega$cat_only_tr[unseen_rows])))
  }
})
