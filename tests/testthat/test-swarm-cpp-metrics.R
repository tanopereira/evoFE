test_that("C++ binary classification metrics match reference formulas across target types and edge cases", {
  set.seed(101)
  n <- 500L
  y01 <- sample(0:1, n, replace = TRUE, prob = c(0.65, 0.35))
  p <- plogis(rnorm(n, mean = ifelse(y01 == 1L, 0.7, -0.7)))
  # Inject exact ties and ultra-small probabilities (< 1e-12)
  p[1:10] <- 0.42
  p[11:15] <- 1e-14
  p[16:20] <- 5e-13

  # Reference R formulas
  p_cl <- pmax(pmin(p, 1 - 1e-15), 1e-15)
  ref_ll <- exp(mean(y01 * log(p_cl) + (1 - y01) * log(1 - p_cl)))
  r <- rank(p)
  n_pos <- sum(y01 == 1L)
  n_neg <- sum(y01 == 0L)
  ref_auc <- (sum(r[y01 == 1L]) - n_pos * (n_pos + 1) / 2) / (as.numeric(n_pos) * n_neg)

  ord <- order(p, decreasing = TRUE)
  ps <- p[ord]
  ys <- as.numeric(y01[ord] == 1L)
  ge <- c(which(abs(ps[-n] - ps[-1L]) > 1e-12), n)
  ctp <- cumsum(ys)[ge]
  dtp <- c(ctp[1L], diff(ctp))
  ref_aucpr <- sum(dtp * (ctp / ge)) / n_pos

  targets <- list(
    dbl = as.double(y01),
    int = as.integer(y01),
    lgl = as.logical(y01),
    fac = factor(ifelse(y01 == 1L, "yes", "no"), levels = c("no", "yes")),
    chr = ifelse(y01 == 1L, "yes", "no"),
    pm1 = ifelse(y01 == 1L, 1.0, -1.0)
  )

  for (yt in targets) {
    expect_equal(evoFE:::compute_exp_neg_logloss(yt, p), ref_ll, tolerance = 1e-12)
    expect_equal(evoFE:::compute_auc(yt, p), ref_auc, tolerance = 1e-12)
    expect_equal(evoFE:::compute_aucpr(yt, p), ref_aucpr, tolerance = 1e-12)
  }

  # Ultra-small probabilities (< 1e-12) remain strictly ordered in ROC-AUC
  expect_equal(evoFE:::compute_auc(c(0L, 0L, 1L, 1L), c(1e-15, 2e-15, 5e-14, 9e-14)), 1.0, tolerance = 1e-12)

  # Single-class validation folds
  expect_equal(evoFE:::compute_auc(rep(0L, 10L), runif(10L)), 0.5)
  expect_equal(evoFE:::compute_auc(rep(1L, 10L), runif(10L)), 0.5)
  expect_equal(evoFE:::compute_aucpr(rep(0L, 10L), runif(10L)), 0.0)
  expect_equal(evoFE:::compute_aucpr(rep(1L, 10L), runif(10L)), 1.0)

  # NA targets are ignored cleanly, while non-finite predictions on valid targets fail with 0.0
  y_na <- c(y01, NA_integer_, NA_integer_)
  p_na_ok <- c(p, NA_real_, Inf)
  expect_equal(evoFE:::compute_auc(y_na, p_na_ok), ref_auc, tolerance = 1e-12)
  expect_equal(evoFE:::compute_exp_neg_logloss(y_na, p_na_ok), ref_ll, tolerance = 1e-12)

  p_cheat <- c(0.95, rep(NA_real_, n - 1L))
  y_cheat <- c(1L, sample(0:1, n - 1L, replace = TRUE))
  expect_equal(evoFE:::compute_f1(y_cheat, p_cheat), 0.0)
  expect_equal(evoFE:::compute_mcc(y_cheat, p_cheat), 0.0)
  expect_equal(evoFE:::compute_balanced_accuracy(y_cheat, p_cheat), 0.0)
  expect_equal(evoFE:::compute_accuracy(y_cheat, p_cheat), 0.0)
  expect_equal(evoFE:::compute_aucpr(y_cheat, p_cheat), 0.0)
  expect_equal(evoFE:::compute_qwk_binary(y_cheat, p_cheat), 0.0)
})

test_that("optimize_threshold matches exact cumulative optimum across all 5 metrics", {
  set.seed(202)
  n <- 400L
  y <- sample(0:1, n, replace = TRUE, prob = c(0.85, 0.15))
  p <- plogis(rnorm(n, mean = ifelse(y == 1L, -0.4, -1.8), sd = 0.9))
  p[1:8] <- 0.25 # tied cut

  for (m in c("f1", "mcc", "balanced_accuracy", "accuracy", "qwk")) {
    opt <- optimize_threshold(y, p, metric = m)
    expect_true(is.finite(opt$threshold) && opt$threshold >= 0.02 && opt$threshold <= 0.98)
    expect_gte(opt$best_score, opt$default_score - 1e-12)
    sc_at_tau <- switch(m,
      f1 = evoFE:::compute_f1(y, p, threshold = opt$threshold),
      mcc = evoFE:::compute_mcc(y, p, threshold = opt$threshold),
      balanced_accuracy = evoFE:::compute_balanced_accuracy(y, p, threshold = opt$threshold),
      accuracy = evoFE:::compute_accuracy(y, p, threshold = opt$threshold),
      qwk = evoFE:::compute_qwk_binary(y, p, threshold = opt$threshold)
    )
    expect_equal(sc_at_tau, opt$best_score, tolerance = 1e-10)
  }

  # Degenerate n < 4 and single-class guards
  expect_equal(optimize_threshold(c(0, 1, 0), c(0.2, 0.8, 0.3), "f1")$threshold, 0.5)
  expect_equal(optimize_threshold(rep(1L, 20L), runif(20L), "mcc")$threshold, 0.5)
})

test_that("C++ multiclass and regression metrics enforce non-finite guards and thread parity", {
  set.seed(303)
  n <- 40000L
  nc <- 4L
  y_mc <- sample(0:(nc - 1L), n, replace = TRUE)
  Z <- matrix(rnorm(n * nc), nrow = n, ncol = nc)
  P <- exp(Z)
  P <- P / rowSums(P)

  for (m in c("logloss", "auc", "macro_f1", "accuracy", "qwk", "ts_refinement")) {
    s1 <- evoFE:::compute_metric(y_mc, P, "multiclass", m, num_class = nc, threads = 1L)
    s4 <- evoFE:::compute_metric(y_mc, P, "multiclass", m, num_class = nc, threads = 4L)
    expect_true(is.finite(s1))
    expect_equal(s1, s4, tolerance = 1e-11)
  }

  # Non-finite cell in any column of a valid target row fails cleanly to 0.0
  P_bad <- P
  P_bad[10L, ((y_mc[10L] + 1L) %% nc) + 1L] <- NaN
  for (m in c("logloss", "auc", "macro_f1", "accuracy", "qwk", "ts_refinement")) {
    expect_equal(evoFE:::compute_metric(y_mc, P_bad, "multiclass", m, num_class = nc, threads = 2L), 0.0)
  }

  # Regression metrics: threads=1 vs threads=4 parity + non-finite y_pred -> -Inf fitness
  y_reg <- abs(rnorm(n, mean = 10, sd = 3))
  p_reg <- pmax(0, y_reg + rnorm(n, sd = 0.8))
  for (m in c("rmse", "mae", "rmsle", "r2", "mape", "smape", "qwk")) {
    r1 <- evoFE:::compute_metric(y_reg, p_reg, "regression", m, threads = 1L)
    r4 <- evoFE:::compute_metric(y_reg, p_reg, "regression", m, threads = 4L)
    expect_equal(r1, r4, tolerance = 1e-11)

    p_bad <- p_reg
    p_bad[17L] <- NaN
    expect_equal(evoFE:::compute_metric(y_reg, p_bad, "regression", m), -Inf)
    p_all_na <- rep(NA_real_, n)
    expect_equal(evoFE:::compute_metric(y_reg, p_all_na, "regression", m), -Inf)
  }

  # Yeo-Johnson inverse preserves NA_real_ on partial OOF slices
  tt <- evoFE:::.fit_target_transform(c(1.0, 2.5, 5.0, 10.0, 20.0), method = "yeo_johnson")
  inv_na <- evoFE:::.invert_target_transform(c(tt$y_trans[1:2], NA_real_), tt$state)
  expect_true(is.na(inv_na[3L]))
  expect_equal(inv_na[1:2], c(1.0, 2.5), tolerance = 1e-5)
})

test_that("calibration metrics handle NA targets, non-finite predictions, constant preds, and alpha=0 safely", {
  # 1. Binary & multiclass TS-Refinement skip NA targets identically to pre-filtered inputs
  y_bin <- c(0, 1, 0, 1, 1, 0, 1, 0)
  p_bin <- c(0.15, 0.82, 0.25, 0.77, 0.91, 0.12, 0.65, 0.30)
  ts_clean <- compute_ts_refinement(y_bin, p_bin, task = "classification")
  ts_with_na <- compute_ts_refinement(c(y_bin, NA_real_, NA_real_), c(p_bin, 0.99, NA_real_), task = "classification")
  expect_equal(ts_with_na, ts_clean, tolerance = 1e-12)
  expect_equal(compute_ts_refinement(y_bin, c(p_bin[1:7], NaN), task = "classification"), Inf)
  expect_true(is.finite(compute_ts_refinement(rep(0, 8), p_bin, task = "classification", alpha = 0)))

  y_mc <- c(0L, 1L, 2L, 0L, 1L, 2L)
  P_mc <- matrix(c(
    0.75, 0.15, 0.10,
    0.10, 0.80, 0.10,
    0.15, 0.15, 0.70,
    0.70, 0.20, 0.10,
    0.15, 0.75, 0.10,
    0.20, 0.10, 0.70
  ), nrow = 6L, byrow = TRUE)
  ts_mc_clean <- compute_ts_refinement(y_mc, P_mc, task = "multiclass", num_class = 3L)
  P_mc_na <- rbind(P_mc, c(0.9, 0.05, 0.05), c(NA_real_, 0.5, 0.5))
  ts_mc_na <- compute_ts_refinement(c(y_mc, NA_integer_, NA_integer_), P_mc_na, task = "multiclass", num_class = 3L)
  expect_equal(ts_mc_na, ts_mc_clean, tolerance = 1e-12)
  expect_equal(compute_ts_refinement(y_mc, rbind(P_mc[1:5, ], c(0.5, NaN, 0.5)), task = "multiclass", num_class = 3L), Inf)

  # 2. cal_rmse & cal_mae reject NaN/Inf and <=2-point NA-padded predictions (no 0.0 cheat)
  yr <- as.double(1:10)
  expect_equal(compute_calibrated_rmse(yr, c(1:9, NaN)), Inf)
  expect_equal(compute_calibrated_rmse(yr, c(1:9, Inf)), Inf)
  expect_equal(compute_calibrated_rmse(yr, rep(NA_real_, 10L)), Inf)
  expect_equal(compute_calibrated_rmse(yr, c(1.0, 2.0, rep(NA_real_, 8L))), Inf)
  expect_equal(compute_calibrated_mae(yr, c(1:9, NaN)), Inf)
  expect_equal(compute_calibrated_mae(yr, rep(NA_real_, 10L)), Inf)
  expect_equal(compute_calibrated_mae(yr, c(1.0, 2.0, rep(NA_real_, 8L))), Inf)

  # Constant prediction calibrator parity for cal_mae & cal_rmse
  p_const <- rep(5.0, 7L)
  y_seven <- c(1.0, 2.0, 3.0, 4.0, 8.0, 9.0, 12.0)
  cal_mae_c <- evoFE:::fit_post_calibrator(y_seven, p_const, task = "regression", metric = "cal_mae")
  expect_equal(cal_mae_c$b, 0.0)
  expect_equal(cal_mae_c$a, stats::median(y_seven), tolerance = 1e-12)
  p_cal_mae <- evoFE:::apply_post_calibrator(p_const, cal_mae_c)
  expect_equal(mean(abs(y_seven - p_cal_mae)), compute_calibrated_mae(y_seven, p_const), tolerance = 1e-10)

  cal_rmse_c <- evoFE:::fit_post_calibrator(y_seven, p_const, task = "regression", metric = "cal_rmse")
  p_cal_rmse <- evoFE:::apply_post_calibrator(p_const, cal_rmse_c)
  expect_equal(sqrt(mean((y_seven - p_cal_rmse)^2)), compute_calibrated_rmse(y_seven, p_const), tolerance = 1e-10)

  # 3. Fast C++ apply_post_calibrator preserves dimnames and probability simplex
  colnames(P_mc) <- c("c0", "c1", "c2")
  rownames(P_mc) <- paste0("r", 1:6)
  cal_mc <- evoFE:::fit_post_calibrator(y_mc, P_mc, task = "multiclass", metric = "ts_refinement", num_class = 3L)
  P_cal <- evoFE:::apply_post_calibrator(P_mc, cal_mc, threads = 2L)
  expect_identical(dimnames(P_cal), dimnames(P_mc))
  expect_equal(unname(rowSums(P_cal)), rep(1.0, 6L), tolerance = 1e-12)
})

test_that("RealMLP, TabM, and RFF handle multiclass AUC validation, small/chunked batches, NaN/Inf inputs, and thread parity", {
  set.seed(404)
  n_tr <- 180L
  n_va <- 60L
  d <- 6L
  X_tr <- matrix(rnorm(n_tr * d), nrow = n_tr, ncol = d)
  X_va <- matrix(rnorm(n_va * d), nrow = n_va, ncol = d)
  X_tr[1, 1] <- NA_real_
  X_tr[2, 2] <- Inf
  X_va[3, 1] <- -Inf
  X_va[4, 3] <- NaN

  lin <- 1.8 * ifelse(is.finite(X_tr[, 1]), X_tr[, 1], 0) - 1.4 * ifelse(is.finite(X_tr[, 2]), X_tr[, 2], 0)
  y_mc_tr <- as.double(ifelse(lin < -0.6, 0L, ifelse(lin < 0.6, 1L, 2L)))
  lin_va <- 1.8 * ifelse(is.finite(X_va[, 1]), X_va[, 1], 0) - 1.4 * ifelse(is.finite(X_va[, 2]), X_va[, 2], 0)
  y_mc_va <- as.double(ifelse(lin_va < -0.6, 0L, ifelse(lin_va < 0.6, 1L, 2L)))

  # 1. Multiclass metric = "auc" validation across all three C++ engines
  fit_rmlp1 <- evoFE:::rcpp_realmlp_train(
    X_tr, y_mc_tr, x_val = X_va, y_val = y_mc_va,
    task = "multiclass", num_classes = 3L, metric = "auc",
    n_epochs = 12L, batch_size = 512L, early_stopping_rounds = 5L,
    hidden_dim = 32L, threads = 1L, seed = 99L
  )
  fit_rmlp2 <- evoFE:::rcpp_realmlp_train(
    X_tr, y_mc_tr, x_val = X_va, y_val = y_mc_va,
    task = "multiclass", num_classes = 3L, metric = "auc",
    n_epochs = 12L, batch_size = 512L, early_stopping_rounds = 5L,
    hidden_dim = 32L, threads = 2L, seed = 99L
  )
  expect_equal(fit_rmlp1$best_val_score, evoFE:::compute_multiclass_auc(y_mc_va, fit_rmlp1$val_preds, 3L), tolerance = 1e-6)
  expect_gt(fit_rmlp1$best_val_score, 0.70)
  expect_equal(fit_rmlp1$val_preds, fit_rmlp2$val_preds, tolerance = 1e-5)

  # Chunked (> 2048 rows), 1-row, 0-row, and RDS round-trip predict parity for RealMLP
  X_big <- matrix(rnorm(2300L * d), nrow = 2300L, ncol = d)
  st_rmlp <- unserialize(serialize(fit_rmlp1$model_state, NULL))
  p_big <- evoFE:::rcpp_realmlp_predict(st_rmlp, X_big, threads = 2L)
  p_one <- evoFE:::rcpp_realmlp_predict(st_rmlp, X_big[1L, , drop = FALSE], threads = 1L)
  p_zero <- evoFE:::rcpp_realmlp_predict(st_rmlp, X_big[0L, , drop = FALSE], threads = 1L)
  expect_equal(dim(p_big), c(2300L, 3L))
  expect_equal(as.numeric(p_one), as.numeric(p_big[1L, ]), tolerance = 1e-6)
  expect_equal(dim(p_zero), c(0L, 3L))
  expect_equal(rowSums(p_big), rep(1.0, 2300L), tolerance = 1e-6)

  # 2. TabM multiclass AUC + OOD categorical + 1-row/0-row predict
  X_tr_cat <- cbind(X_tr, sample(1:3, n_tr, replace = TRUE))
  X_va_cat <- cbind(X_va, sample(c(1:3, 99L, NA_integer_), n_va, replace = TRUE))
  fit_tabm <- evoFE:::rcpp_tabm_train(
    X_tr_cat, y_mc_tr, x_val = X_va_cat, y_val = y_mc_va,
    task = "multiclass", num_classes = 3L, metric = "auc",
    n_epochs = 10L, batch_size = 512L, early_stopping_rounds = 5L,
    k_ensemble = 4L, d_block = 32L, n_blocks = 2L,
    cat_cols = 7L, cat_cardinalities = 3L,
    threads = 2L, seed = 55L
  )
  expect_equal(fit_tabm$best_val_score, evoFE:::compute_multiclass_auc(y_mc_va, fit_tabm$val_preds, 3L), tolerance = 1e-6)
  p_tabm_1 <- evoFE:::rcpp_tabm_predict(fit_tabm$model_state, X_va_cat[1L, , drop = FALSE], threads = 1L)
  p_tabm_0 <- evoFE:::rcpp_tabm_predict(fit_tabm$model_state, X_va_cat[0L, , drop = FALSE], threads = 1L)
  expect_equal(as.numeric(p_tabm_1), as.numeric(fit_tabm$val_preds[1L, ]), tolerance = 1e-5)
  expect_equal(dim(p_tabm_0), c(0L, 3L))

  # 3. RFF multiclass AUC + GCV LDLT blocked trace parity (threads=1 vs threads=2) + 1-row/0-row predict
  fit_rff_mc <- evoFE:::rcpp_rff_train(
    X_tr, y_mc_tr, x_val = X_va, y_val = y_mc_va,
    task = "multiclass", num_classes = 3L, metric = "auc",
    n_features = 64L, threads = 2L, seed = 77L
  )
  expect_equal(fit_rff_mc$best_val_score, evoFE:::compute_multiclass_auc(y_mc_va, fit_rff_mc$val_preds, 3L), tolerance = 1e-6)
  p_rff_1 <- evoFE:::rcpp_rff_predict(fit_rff_mc$model_state, X_va[1L, , drop = FALSE], threads = 1L)
  p_rff_0 <- evoFE:::rcpp_rff_predict(fit_rff_mc$model_state, X_va[0L, , drop = FALSE], threads = 1L)
  expect_equal(as.numeric(p_rff_1), as.numeric(fit_rff_mc$val_preds[1L, ]), tolerance = 1e-6)
  expect_equal(dim(p_rff_0), c(0L, 3L))

  y_reg_tr <- 2.0 * ifelse(is.finite(X_tr[, 1]), X_tr[, 1], 0) + rnorm(n_tr, sd = 0.2)
  fit_rff_gcv1 <- evoFE:::rcpp_rff_train(X_tr, y_reg_tr, task = "regression", n_features = 160L, threads = 1L, seed = 123L)
  fit_rff_gcv2 <- evoFE:::rcpp_rff_train(X_tr, y_reg_tr, task = "regression", n_features = 160L, threads = 2L, seed = 123L)
  expect_equal(fit_rff_gcv1$best_lambda, fit_rff_gcv2$best_lambda)
  expect_equal(
    evoFE:::rcpp_rff_predict(fit_rff_gcv1$model_state, X_va, threads = 1L),
    evoFE:::rcpp_rff_predict(fit_rff_gcv2$model_state, X_va, threads = 2L),
    tolerance = 1e-6
  )
})

test_that("RealMLP native categorical embeddings, all-cat inputs, OOD/NA handling, and regression clamping work", {
  set.seed(505)
  n_tr <- 400L
  n_va <- 120L
  cat1_tr <- sample(1:8, n_tr, replace = TRUE)
  cat2_tr <- sample(1:15, n_tr, replace = TRUE)
  xnum_tr <- matrix(rnorm(n_tr * 3L), nrow = n_tr, ncol = 3L)
  X_tr <- cbind(xnum_tr, cat1_tr, cat2_tr)
  X_tr[1:5, 4L] <- NA_real_

  cat_eff_tr <- ifelse(is.na(X_tr[, 4L]), 0.0, ifelse(X_tr[, 4L] %in% c(2, 5, 7), 2.2, -1.5)) +
    ifelse(X_tr[, 5L] > 10, 1.4, -0.8)
  y_bin_tr <- as.double(plogis(1.2 * X_tr[, 1L] + cat_eff_tr) > runif(n_tr))
  y_reg_tr <- 2.0 * X_tr[, 1L] + 1.5 * cat_eff_tr + rnorm(n_tr, sd = 0.25)

  cat1_va <- sample(c(1:8, 99L, NA_integer_), n_va, replace = TRUE)
  cat2_va <- sample(c(1:15, 0L), n_va, replace = TRUE)
  X_va <- cbind(matrix(rnorm(n_va * 3L), nrow = n_va, ncol = 3L), cat1_va, cat2_va)
  cat_eff_va <- ifelse(is.na(cat1_va) | cat1_va > 8L, 0.0, ifelse(cat1_va %in% c(2, 5, 7), 2.2, -1.5)) +
    ifelse(cat2_va > 10L, 1.4, -0.8)
  y_bin_va <- as.double(plogis(1.2 * X_va[, 1L] + cat_eff_va) > 0.5)
  y_reg_va <- 2.0 * X_va[, 1L] + 1.5 * cat_eff_va

  # 1. Mixed numeric + categorical binary classification (with OOD & NA categories, RDS round-trip, thread parity)
  fit_cls1 <- evoFE:::rcpp_realmlp_train(
    X_tr, y_bin_tr, x_val = X_va, y_val = y_bin_va,
    task = "classification", metric = "ts_refinement",
    n_epochs = 20L, batch_size = 128L, hidden_dim = 64L,
    cat_cols = c(4L, 5L), cat_cardinalities = c(8L, 15L),
    threads = 1L, seed = 42L
  )
  fit_cls2 <- evoFE:::rcpp_realmlp_train(
    X_tr, y_bin_tr, x_val = X_va, y_val = y_bin_va,
    task = "classification", metric = "ts_refinement",
    n_epochs = 20L, batch_size = 128L, hidden_dim = 64L,
    cat_cols = c(4L, 5L), cat_cardinalities = c(8L, 15L),
    threads = 2L, seed = 42L
  )
  expect_true(all(is.finite(fit_cls1$val_preds)))
  expect_equal(fit_cls1$val_preds, fit_cls2$val_preds, tolerance = 1e-5)
  expect_equal(length(fit_cls1$importances), 5L)
  expect_equal(sum(fit_cls1$importances), 1.0, tolerance = 1e-6)
  expect_gt(fit_cls1$importances[4L], fit_cls1$importances[3L])

  st_cls <- unserialize(serialize(fit_cls1$model_state, NULL))
  p_cls <- evoFE:::rcpp_realmlp_predict(st_cls, X_va, threads = 2L)
  expect_equal(as.numeric(p_cls), as.numeric(fit_cls1$val_preds), tolerance = 1e-6)
  expect_equal(dim(evoFE:::rcpp_realmlp_predict(st_cls, X_va[0L, , drop = FALSE], threads = 1L)), c(0L, 1L))

  # 2. Regression with native categoricals + output clamping to [min(y_tr), max(y_tr)]
  fit_reg <- evoFE:::rcpp_realmlp_train(
    X_tr, y_reg_tr, x_val = X_va, y_val = y_reg_va,
    task = "regression", metric = "rmse",
    n_epochs = 20L, batch_size = 128L, hidden_dim = 64L,
    cat_cols = c(4L, 5L), cat_cardinalities = c(8L, 15L),
    threads = 2L, seed = 42L
  )
  expect_true(all(is.finite(fit_reg$val_preds)))
  expect_true(all(fit_reg$val_preds >= min(y_reg_tr) - 1e-9 & fit_reg$val_preds <= max(y_reg_tr) + 1e-9))
  p_reg <- evoFE:::rcpp_realmlp_predict(fit_reg$model_state, X_va, threads = 2L)
  expect_equal(as.numeric(p_reg), as.numeric(fit_reg$val_preds), tolerance = 1e-6)

  # 3. All-categorical dataset (n_num == 0) edge case
  X_only_cat_tr <- X_tr[, 4:5, drop = FALSE]
  X_only_cat_va <- X_va[, 4:5, drop = FALSE]
  fit_allcat <- evoFE:::rcpp_realmlp_train(
    X_only_cat_tr, y_bin_tr, x_val = X_only_cat_va, y_val = y_bin_va,
    task = "classification", metric = "ts_refinement",
    n_epochs = 12L, batch_size = 128L, hidden_dim = 32L,
    cat_cols = c(1L, 2L), cat_cardinalities = c(8L, 15L),
    threads = 1L, seed = 7L
  )
  expect_true(all(is.finite(fit_allcat$val_preds)))
  expect_equal(length(fit_allcat$importances), 2L)
  expect_equal(sum(fit_allcat$importances), 1.0, tolerance = 1e-6)
  p_allcat <- evoFE:::rcpp_realmlp_predict(fit_allcat$model_state, X_only_cat_va, threads = 1L)
  expect_equal(as.numeric(p_allcat), as.numeric(fit_allcat$val_preds), tolerance = 1e-6)
})
