# Regression and correctness suite for feature-engineering pipeline, C++ kernels, and transformers.

test_that("pure singleton ID columns never leak in-sample targets across supervised encoders", {
  n <- 120L
  dt <- data.table::data.table(
    id_cat = factor(paste0("id_", seq_len(n))),
    id_cat2 = factor(paste0("id2_", seq_len(n))),
    id_num = seq(10.123, 999.456, length.out = n),
    y_bin = rep(c(0.0, 1.0), n %/% 2L),
    y_mc = factor(rep(c("c1", "c2", "c3"), n %/% 3L))
  )

  # 1. With validate_genes = TRUE (evolution discovery), constant OOF ID encoders are rejected as constant
  for (tr_name in c("target_encode", "pooled_target_encode", "woe_encode", "target_quantile_encode", "target_sd_encode")) {
    g <- create_gene(tr_name, "id_cat")
    expect_error(
      apply_gene(g, data.table::copy(dt), target_col = "y_bin", validate_genes = TRUE),
      "Constant column",
      info = tr_name
    )
  }

  g_cite <- create_gene("cat_interaction_target_encode", c("id_cat", "id_cat2"))
  expect_error(
    apply_gene(g_cite, data.table::copy(dt), target_col = "y_bin", validate_genes = TRUE),
    "Constant column"
  )

  g_pte <- create_gene("pair_target_encode", c("id_cat", "id_cat2"))
  expect_error(
    apply_gene(g_pte, data.table::copy(dt), target_col = "y_bin", validate_genes = TRUE),
    "Constant column"
  )

  g_temc <- create_gene("target_encode_multiclass", "id_cat")
  g_temc$params$comp_idx <- 1L
  expect_error(
    apply_gene(g_temc, data.table::copy(dt), target_col = "y_mc", validate_genes = TRUE),
    "Constant column"
  )

  # 2. With validate_genes = FALSE (post-evolution refit), train column still gets leak-free constant OOF prior (never in-sample y)
  for (tr_name in c("target_encode", "pooled_target_encode", "woe_encode", "target_quantile_encode", "target_sd_encode")) {
    g <- create_gene(tr_name, "id_cat")
    res <- apply_gene(g, data.table::copy(dt), target_col = "y_bin", validate_genes = FALSE)
    col_v <- res$train[[g$output_col]]
    expect_true(all(is.finite(col_v)), info = tr_name)
    expect_equal(stats::sd(col_v), 0.0, tolerance = 1e-12, info = tr_name)
  }
})

test_that("NA targets are strictly isolated in woe_encode, pooled_target_encode, multiclass TE, KNN TE, and supervised DR", {
  # 1. woe_encode must never miscount NA targets as non-events
  dt_woe <- data.table::data.table(
    cat = factor(c(rep("A", 12), rep("B", 10))),
    y = c(1, 1, 1, 0, 0, 0, rep(NA_real_, 6), rep(c(1, 0), 5))
  )
  g_woe <- create_gene("woe_encode", "cat")
  st_woe <- evo_transformers$woe_encode$fit_func(dt_woe, g_woe, "y")
  # Both A (3 ev, 3 nev, 6 NA) and B (5 ev, 5 nev) have identical 50/50 event odds -> exact 0.0 WoE
  expect_equal(st_woe$mapping[list("A")]$woe, 0.0, tolerance = 1e-12)
  expect_equal(st_woe$mapping[list("B")]$woe, 0.0, tolerance = 1e-12)
  expect_true(all(is.finite(st_woe$loo_train)))

  # 2. pooled_target_encode handles categories with all-NA targets and zero within-category variance
  dt_pte <- data.table::data.table(
    cat = factor(c(rep("A", 6), rep("B", 6), rep("NA_ONLY", 8))),
    y = c(rep(0.0, 6), rep(1.0, 6), rep(NA_real_, 8))
  )
  g_pte <- create_gene("pooled_target_encode", "cat")
  res_pte <- apply_gene(g_pte, data.table::copy(dt_pte), data.table::copy(dt_pte), target_col = "y", validate_genes = FALSE)
  expect_true(all(is.finite(res_pte$train[[g_pte$output_col]])))
  expect_true(all(is.finite(res_pte$val[[g_pte$output_col]])))
  expect_equal(res_pte$val[[g_pte$output_col]][13L], 0.5, tolerance = 1e-12)

  # 3. target_encode_multiclass preserves factor class level positions when a rare class is absent in a fold
  dt_mc <- data.table::data.table(
    cat = factor(rep(c("x", "y", "z"), each = 10)),
    y = factor(c(rep("c2", 15), rep("c3", 15)), levels = c("c1", "c2", "c3"))
  )
  g_mc1 <- create_gene("target_encode_multiclass", "cat"); g_mc1$params$comp_idx <- 1L
  g_mc2 <- create_gene("target_encode_multiclass", "cat"); g_mc2$params$comp_idx <- 2L
  r_mc1 <- apply_gene(g_mc1, data.table::copy(dt_mc), data.table::copy(dt_mc), target_col = "y", validate_genes = FALSE)
  r_mc2 <- apply_gene(g_mc2, data.table::copy(dt_mc), data.table::copy(dt_mc), target_col = "y", validate_genes = FALSE)
  # Class 1 ("c1") has 0 occurrences -> smoothed encoding is 0 everywhere; Class 2 ("c2") separates x vs z
  expect_equal(r_mc1$val[[g_mc1$output_col]], rep(0.0, nrow(dt_mc)), tolerance = 1e-12)
  expect_gt(r_mc2$val[[g_mc2$output_col]][1L], r_mc2$val[[g_mc2$output_col]][25L] + 0.3)

  # 4. knn_target_encode excludes NA-target rows from reference neighbors while predicting all rows
  dt_knn <- data.table::data.table(
    x1 = c(rep(0.0, 10), rep(0.001, 20), rep(10.0, 10)),
    x2 = c(rep(0.0, 10), rep(0.001, 20), rep(10.0, 10)),
    y = c(rep(1.0, 10), rep(NA_real_, 20), rep(0.0, 10))
  )
  g_knn <- create_gene("knn_target_encode", c("x1", "x2"))
  g_knn$params$k <- 5L
  r_knn <- apply_gene(g_knn, data.table::copy(dt_knn), data.table::copy(dt_knn), target_col = "y", validate_genes = FALSE)
  expect_true(all(is.finite(r_knn$train[[g_knn$output_col]])))
  # Cluster near 0 has observed y == 1.0 (the 20 NA rows at 0.001 must not dilute it toward global_mean 0.5)
  expect_gt(r_knn$val[[g_knn$output_col]][1L], 0.80)
  expect_lt(r_knn$val[[g_knn$output_col]][35L], 0.20)

  # 5. supervised_bgpca, supervised_mca, supervised_famd ignore NA targets instead of creating a spurious NA class
  set.seed(77)
  n_dr <- 60L
  dt_sdr <- data.table::data.table(
    x1 = c(rnorm(25, -2), rnorm(25, 2), rnorm(10, 0)),
    x2 = rnorm(n_dr),
    c1 = factor(sample(c("a", "b", "c"), n_dr, replace = TRUE)),
    c2 = factor(sample(c("u", "v"), n_dr, replace = TRUE)),
    y_bin = c(rep(0L, 25), rep(1L, 25), rep(NA_integer_, 10))
  )
  for (spec in list(list("supervised_bgpca", c("x1", "x2")),
                    list("supervised_mca", c("c1", "c2")),
                    list("supervised_famd", c("x1", "c1")))) {
    g_dr <- create_gene(spec[[1L]], spec[[2L]])
    g_dr$params$comp_idx <- 1L
    st_dr <- evo_transformers[[spec[[1L]]]]$fit_func(dt_sdr, g_dr, "y_bin")
    expect_true(isTRUE(st_dr$valid), info = spec[[1L]])
    # Binary target with NAs has G = 2 valid classes -> rank <= G - 1 = 1 (not 2!)
    expect_equal(ncol(st_dr$v), 1L, info = spec[[1L]])
    expect_length(st_dr$loo_train_list[[1L]], n_dr)
  }
})

test_that("target_quantile_encode and numeric_target_encode match exact statistical definitions and scipen invariance", {
  set.seed(314)
  n <- 240L
  cats <- sample(c("A", "B", "C", "D", "RARE", NA), n, replace = TRUE, prob = c(0.3, 0.3, 0.2, 0.15, 0.02, 0.03))
  y <- rexp(n, rate = 0.5)
  y[sample.int(n, 12L)] <- NA_real_
  dt_char <- data.table::data.table(cat = cats, y = y)
  dt_fac <- data.table::data.table(cat = factor(cats), y = y)

  for (q_val in c(0.25, 0.5, 0.75)) {
    g_q <- create_gene("target_quantile_encode", "cat")
    g_q$params$q <- q_val
    g_q$params$smoothing <- 10

    r_char <- apply_gene(g_q, data.table::copy(dt_char), data.table::copy(dt_char), target_col = "y", validate_genes = FALSE)
    r_fac <- apply_gene(g_q, data.table::copy(dt_fac), data.table::copy(dt_fac), target_col = "y", validate_genes = FALSE)

    expect_equal(r_char$train[[g_q$output_col]], r_fac$train[[g_q$output_col]], tolerance = 1e-12)
    expect_equal(r_char$val[[g_q$output_col]], r_fac$val[[g_q$output_col]], tolerance = 1e-12)

    # Compare full mapping directly to stats::quantile(..., type = 7)
    gq_ref <- as.numeric(stats::quantile(y, probs = q_val, na.rm = TRUE, names = FALSE, type = 7))
    y_a <- y[!is.na(cats) & cats == "A" & !is.na(y)]
    qa_ref <- (length(y_a) * as.numeric(stats::quantile(y_a, probs = q_val, names = FALSE, type = 7)) + 10 * gq_ref) / (length(y_a) + 10)
    idx_a <- which(!is.na(cats) & cats == "A")[1L]
    expect_equal(r_fac$val[[g_q$output_col]][idx_a], qa_ref, tolerance = 1e-12)
  }

  # numeric_target_encode invariance under options(scipen) and -0.0/+0.0
  dt_nte <- data.table::data.table(
    x = c(rep(1e-5, 15L), rep(-0.0, 10L), rep(0.0, 10L), seq(0.001, 1.0, length.out = 60L), NA_real_),
    y = c(rep(10.0, 15L), rep(-5.0, 20L), seq(0.0, 2.0, length.out = 60L), 3.0)
  )
  g_nte <- create_gene("numeric_target_encode", "x")
  fit_res <- withr::with_options(list(scipen = 999L), {
    apply_gene(g_nte, data.table::copy(dt_nte), target_col = "y", validate_genes = FALSE)
  })
  dt_probe <- data.table::data.table(x = c(1e-5, 0.0, -0.0, NA_real_))
  pred_res <- withr::with_options(list(scipen = -5L), {
    apply_gene(fit_res$gene, data.table::copy(dt_probe), target_col = NULL)
  })
  p_vals <- pred_res$train[[g_nte$output_col]]
  expect_gt(p_vals[1L], 5.0) # Exact focal spike 1e-5 matched despite different scipen!
  expect_equal(p_vals[2L], p_vals[3L], tolerance = 1e-12) # +0.0 and -0.0 map identically
})

test_that("inference-time apply_individual and apply_gene preserve schema, factor levels, RNG state, and double types", {
  # 1. Single-row NA reciprocal and divide always return double (never logical)
  dt_na1 <- data.table::data.table(a = NA_real_, b = NA_real_)
  dt_tr <- data.table::data.table(a = c(1.0, 2.0, 4.0, 0.0), b = c(2.0, 0.0, 1.0, 4.0), y = c(1, 2, 3, 4))
  g_rec <- create_gene("reciprocal", "a")
  g_div <- create_gene("divide", c("a", "b"))
  ind_arith <- create_individual(genes = list(g_rec, g_div), numeric_cols = c("a", "b"))

  fit_ar <- apply_individual(ind_arith, data.table::copy(dt_tr), target_col = "y", validate_genes = FALSE)
  pred_ar <- apply_individual(fit_ar$ind, data.table::copy(dt_na1), target_col = NULL)
  expect_identical(typeof(pred_ar$train[[g_rec$output_col]]), "double")
  expect_identical(typeof(pred_ar$train[[g_div$output_col]]), "double")
  expect_true(is.na(pred_ar$train[[g_rec$output_col]][1L]))
  expect_true(is.na(pred_ar$train[[g_div$output_col]][1L]))

  # 2. Stateful categorical gene preserves full training factor levels on 1-row inference
  dt_bins <- data.table::data.table(x = as.double(1:40), y = rnorm(40))
  g_qbc <- create_gene("quantile_binning_cat", "x")
  g_qbc$params$Q <- 4L
  fit_qbc <- apply_gene(g_qbc, data.table::copy(dt_bins), target_col = "y")
  tr_lvls <- levels(fit_qbc$train[[g_qbc$output_col]])
  expect_length(tr_lvls, 4L)

  pred_1row <- apply_gene(fit_qbc$gene, data.table::data.table(x = 39.0), target_col = NULL)
  expect_identical(levels(pred_1row$train[[g_qbc$output_col]]), tr_lvls)
  expect_identical(as.integer(pred_1row$train[[g_qbc$output_col]]), 4L)

  # 3. Inference with 1 active raw feature out of 3 available must NOT activate extra columns or touch .Random.seed
  ind_1col <- create_individual(
    genes = list(),
    numeric_cols = "x1",
    all_numeric_cols = c("x1", "x2", "x3")
  )
  dt_3col <- data.table::data.table(x1 = 1:5, x2 = 6:10, x3 = 11:15)
  set.seed(12345)
  seed_before <- get(".Random.seed", envir = .GlobalEnv)
  res_inf <- apply_individual(ind_1col, shallow_copy_dt(dt_3col), target_col = NULL)
  seed_after <- get(".Random.seed", envir = .GlobalEnv)
  expect_identical(res_inf$ind$numeric_cols, "x1")
  expect_identical(seed_before, seed_after)

  # 4. 0-row validation split with .row_id = integer(0) produces 0 warnings
  full_dt <- data.table::data.table(x1 = rnorm(20), x2 = rnorm(20), y = rnorm(20))
  tr_s <- data.table::copy(full_dt); data.table::setattr(tr_s, ".row_id", seq_len(20L))
  va_0 <- data.table::copy(full_dt[0L]); data.table::setattr(va_0, ".row_id", integer(0))
  g_pca <- create_gene("pca", c("x1", "x2")); g_pca$params$comp_idx <- 1L
  expect_no_warning(
    res_0 <- apply_gene(g_pca, tr_s, va_0, target_col = "y", full_data = full_dt, global_unsupervised = TRUE)
  )
  expect_equal(nrow(res_0$val), 0L)
})

test_that("groupby, unsupervised encoders, and datetime fast paths handle Inf/NA/factors with exact parity", {
  # 1. Groupby factor-vs-character parity and Inf/NaN resilience
  dt_gb_char <- data.table::data.table(
    c1 = c("A", "A", "A", "B", "B", "NA_GRP", "NA_GRP", NA, NA),
    c2 = c("u", "v", "u", "w", NA, "u", "u", "v", "w"),
    num = c(10.0, 20.0, Inf, -5.0, 15.0, NA_real_, NaN, 4.0, 8.0)
  )
  dt_gb_fac <- data.table::copy(dt_gb_char)
  dt_gb_fac[, c1 := factor(c1)]
  dt_gb_fac[, c2 := factor(c2)]

  dt_te_char <- data.table::data.table(
    c1 = c("A", "B", "NA_GRP", "UNSEEN", NA),
    c2 = c("u", "w", "u", "z", "v"),
    num = c(15.0, 5.0, 12.0, 100.0, Inf)
  )
  dt_te_fac <- data.table::copy(dt_te_char)
  dt_te_fac[, c1 := factor(c1)]
  dt_te_fac[, c2 := factor(c2)]

  gb_names <- c(
    "groupby_mean", "groupby_median", "groupby_sd", "groupby_min", "groupby_max",
    "groupby_ratio", "groupby_zscore", "groupby_quantile", "groupby_signed_log",
    "groupby_diff", "groupby_median_diff", "groupby_range_pos", "groupby_rank", "groupby_count"
  )
  for (nm in gb_names) {
    g <- create_gene(nm, c("c1", "num"))
    st_c <- evo_transformers[[nm]]$fit_func(dt_gb_char, g)
    st_f <- evo_transformers[[nm]]$fit_func(dt_gb_fac, g)
    out_c <- evo_transformers[[nm]]$apply_func(dt_te_char, g, st_c)
    out_f <- evo_transformers[[nm]]$apply_func(dt_te_fac, g, st_f)
    expect_true(all(is.finite(out_c)), info = nm)
    expect_equal(out_f, out_c, tolerance = 1e-12, info = nm)
  }

  g_nu <- create_gene("groupby_nunique", c("c1", "c2"))
  st_nu_c <- evo_transformers$groupby_nunique$fit_func(dt_gb_char, g_nu)
  st_nu_f <- evo_transformers$groupby_nunique$fit_func(dt_gb_fac, g_nu)
  expect_equal(
    evo_transformers$groupby_nunique$apply_func(dt_te_fac, g_nu, st_nu_f),
    evo_transformers$groupby_nunique$apply_func(dt_te_char, g_nu, st_nu_c),
    tolerance = 1e-12
  )

  # 2. Unsupervised string/categorical encoders factor-vs-character parity
  for (nm in c("frequency_encode", "one_hot_encode", "feature_hash", "similarity_encode", "minhash_encode", "gap_encode")) {
    g <- create_gene(nm, "c1")
    if (!is.null(g$params$comp_idx)) g$params$comp_idx <- 1L
    st_c <- if (!is.null(evo_transformers[[nm]]$fit_func)) evo_transformers[[nm]]$fit_func(dt_gb_char, g) else NULL
    st_f <- if (!is.null(evo_transformers[[nm]]$fit_func)) evo_transformers[[nm]]$fit_func(dt_gb_fac, g) else NULL
    out_c <- evo_transformers[[nm]]$apply_func(dt_te_char, g, st_c)
    out_f <- evo_transformers[[nm]]$apply_func(dt_te_fac, g, st_f)
    expect_equal(out_f, out_c, tolerance = 1e-12, info = nm)
  }

  # 3. Datetime UTC / Date proleptic Gregorian fast path vs POSIXlt across leap years & pre-1970 dates
  ts_utc <- as.POSIXct(c(
    "1969-12-31 23:30:00", "1970-01-01 00:00:00", "2000-02-29 12:15:00",
    "2000-12-31 06:00:00", "2024-03-01 18:45:00", "2100-03-01 09:00:00", NA
  ), tz = "UTC")
  lt_ref <- as.POSIXlt(ts_utc, tz = "UTC")
  dt_ts <- data.table::data.table(ts = ts_utc, d = as.Date(ts_utc))

  for (comp in c("year", "month", "day", "hour", "day_of_week", "weekend")) {
    g <- create_gene("datetime_extract", "ts"); g$params$component <- comp
    got <- evo_transformers$datetime_extract$apply_func(dt_ts, g)
    exp_v <- switch(comp,
      year = lt_ref$year + 1900,
      month = lt_ref$mon + 1,
      day = lt_ref$mday,
      hour = lt_ref$hour,
      day_of_week = lt_ref$wday + 1,
      weekend = as.numeric(lt_ref$wday %in% c(0, 6))
    )
    exp_v[is.na(exp_v)] <- 0
    expect_equal(got, as.numeric(exp_v), tolerance = 1e-12, info = comp)
  }

  for (comp in c("hour_sin", "hour_cos", "wday_sin", "wday_cos", "month_sin", "month_cos", "yday_sin", "yday_cos")) {
    g <- create_gene("datetime_cyclic", "ts"); g$params$component <- comp
    got <- evo_transformers$datetime_cyclic$apply_func(dt_ts, g)
    exp_v <- switch(comp,
      hour_sin = sin(2 * pi * lt_ref$hour / 24),
      hour_cos = cos(2 * pi * lt_ref$hour / 24),
      wday_sin = sin(2 * pi * lt_ref$wday / 7),
      wday_cos = cos(2 * pi * lt_ref$wday / 7),
      month_sin = sin(2 * pi * lt_ref$mon / 12),
      month_cos = cos(2 * pi * lt_ref$mon / 12),
      yday_sin = sin(2 * pi * lt_ref$yday / 365.25),
      yday_cos = cos(2 * pi * lt_ref$yday / 365.25)
    )
    exp_v[is.na(exp_v)] <- 0
    expect_equal(got, as.numeric(exp_v), tolerance = 1e-12, info = comp)
  }
})

test_that("rcpp_sanitize_feature_matrix stamps sanitized attribute on clean matrices and handles ALTREP", {
  m_clean <- matrix(as.double(1:20), nrow = 5L, ncol = 4L)
  colnames(m_clean) <- paste0("f", 1:4)
  s1 <- evoFE:::.sanitize_feature_matrix(m_clean, threads = 1L)
  expect_true(isTRUE(attr(s1, "sanitized", exact = TRUE)))
  expect_null(attr(m_clean, "sanitized", exact = TRUE)) # Caller matrix must never be mutated in-place
  expect_equal(dim(s1), c(5L, 4L))
  expect_equal(colnames(s1), paste0("f", 1:4))

  # In-place edit on caller matrix after invisible(sanitize_feature_matrix(m)) must still sanitize Inf
  m_mut <- matrix(c(1.0, 2.0, 3.0, 4.0), nrow = 2L, ncol = 2L)
  invisible(evoFE:::.sanitize_feature_matrix(m_mut, threads = 1L))
  expect_null(attr(m_mut, "sanitized", exact = TRUE))
  m_mut[1L, 1L] <- Inf
  s_mut <- evoFE:::.sanitize_feature_matrix(m_mut, threads = 1L)
  expect_true(is.na(s_mut[1L, 1L]))
  expect_equal(s_mut[2L, 1L], 2.0)

  # ALTREP compact integer sequence column inside data.table
  dt_alt <- data.table::data.table(a = 1:50, b = seq_len(50L) * 1.5, c = factor(rep(c("x", "y"), 25L)))
  s_alt <- evoFE:::.sanitize_feature_matrix(dt_alt, threads = 1L)
  expect_true(isTRUE(attr(s_alt, "sanitized", exact = TRUE)))
  expect_equal(as.numeric(s_alt[, 1L]), as.numeric(1:50))
  expect_true(!is.null(attr(s_alt, "cat_schema", exact = TRUE)))

  # rcpp_validate_numeric_gene strided vs full correlation parity
  set.seed(19)
  n_v <- 10000L
  base_x <- rnorm(n_v)
  dt_val <- data.table::data.table(x = base_x, i_col = seq_len(n_v), y = rnorm(n_v))
  expect_equal(evoFE:::rcpp_validate_numeric_gene(rep(3.0, n_v), dt_val, "y", 0.99, 256L), 1L)
  expect_equal(evoFE:::rcpp_validate_numeric_gene(base_x * 2.0 + 1.0, dt_val, "y", 0.99, 256L), 2L)
  expect_equal(evoFE:::rcpp_validate_numeric_gene(as.double(seq_len(n_v)), dt_val, "y", 0.99, 256L), 2L)
  expect_equal(evoFE:::rcpp_validate_numeric_gene(rnorm(n_v), dt_val, "y", 0.99, 256L), 0L)
})

test_that("call-scoped preds_cache shares multi-component projections and backward-compatible legacy states round-trip", {
  set.seed(88)
  n <- 90L
  dt <- data.table::data.table(
    x1 = rnorm(n), x2 = rnorm(n), x3 = rnorm(n), x4 = rnorm(n),
    c1 = factor(sample(c("alpha", "beta", "gamma", "delta"), n, TRUE)),
    c2 = factor(sample(c("north", "south", "east"), n, TRUE)),
    y = rnorm(n)
  )
  tr <- dt[1:60]; va <- dt[61:90]

  make_siblings <- function(t_name, cols, n_comp = 2L) {
    lapply(seq_len(n_comp), function(ci) {
      g <- create_gene(t_name, cols)
      g$params$comp_idx <- ci
      if (t_name == "genie_centroid_dist") {
        g$params$k <- 3L
        g$params$gini_threshold <- 0.3
      }
      g$output_col <- evo_transformers[[t_name]]$name_generator(g)
      g
    })
  }

  genes <- c(
    make_siblings("pca", c("x1", "x2", "x3", "x4")),
    make_siblings("truncated_svd", c("x1", "x2", "x3", "x4")),
    make_siblings("mca", c("c1", "c2")),
    make_siblings("famd", c("x1", "x2", "c1")),
    make_siblings("between_group_pca", c("c1", "x1", "x2", "x3")),
    make_siblings("genie_centroid_dist", c("x1", "x2", "x3")),
    make_siblings("similarity_encode", "c1"),
    make_siblings("minhash_encode", "c1"),
    make_siblings("gap_encode", "c1")
  )
  ind <- create_individual(
    genes = genes,
    numeric_cols = c("x1", "x2", "x3", "x4"),
    categorical_cols = c("c1", "c2")
  )

  res <- apply_individual(ind, shallow_copy_dt(tr), shallow_copy_dt(va), target_col = "y",
                          allow_prune = FALSE, validate_genes = FALSE)
  expect_length(res$ind$genes, length(genes))

  # Inference via stripped LOO state matches validation outputs
  ind_inf <- evoFE:::strip_loo_state(res$ind)
  res_inf <- apply_individual(ind_inf, shallow_copy_dt(va), target_col = NULL)
  for (g in ind_inf$genes) {
    expect_equal(res_inf$train[[g$output_col]], res$val[[g$output_col]], tolerance = 1e-10, info = g$transformer_name)
  }

  # .cluster_knn_apply handles duplicate test rows and fit_inv_idx fast path cleanly
  dt_dup <- rbind(tr[1:15], tr[1:15], tr[1:15], tr[1:15], tr[1:10])
  g_mst <- create_gene("mst_score", c("x1", "x2", "x3"))
  r_mst <- apply_gene(g_mst, data.table::copy(dt_dup), data.table::copy(dt_dup), target_col = "y",
                      global_unsupervised = FALSE, validate_genes = FALSE)
  expect_equal(r_mst$train[[g_mst$output_col]][1:15], r_mst$train[[g_mst$output_col]][16:30])
  expect_equal(r_mst$val[[g_mst$output_col]][1:15], r_mst$val[[g_mst$output_col]][31:45])

  # Legacy character-keyed numeric_target_encode & pair_target_encode state compatibility
  g_nte_leg <- create_gene("numeric_target_encode", "x1")
  legacy_nte_state <- list(
    valid = TRUE,
    global_mean = 1.5,
    breaks = c(-2.0, 0.0, 2.0),
    bin_smoothed = c(1.0, 2.0, 3.0),
    mapping = data.table::data.table(x_key = c("0.5", ".__NA__"), smoothed = c(9.0, -1.0))
  )
  data.table::setkey(legacy_nte_state$mapping, x_key)
  out_leg <- evo_transformers$numeric_target_encode$apply_func(
    data.table::data.table(x1 = c(0.5, 0.2, NA_real_)), g_nte_leg, legacy_nte_state
  )
  expect_equal(out_leg, c(9.0, 3.0, -1.0), tolerance = 1e-12)
})
