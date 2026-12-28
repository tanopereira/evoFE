# Internal Sobol & BHBO Hyperparameter Tuning Helpers

.tuner_control_arg_names <- c(
  "fold_data", "tune_strategy", "mbo_design",
  "bhbo_min_folds", "bhbo_budget_folds", "bhbo_explore_frac",
  "bhbo_time_limit", "bhbo_keep_top_k",
  "mbo_iters", "mbo_init_design", "mbo_folds", "mbo_infill_opt"
)

.tuner_strip_control_args <- function(params) {
  for (nm in .tuner_control_arg_names) {
    params[[nm]] <- NULL
  }
  params
}

.required_tuner_packages <- function(tune_strategy = "bhbo") {
  if (identical(as.character(tune_strategy)[1L], "mbo")) {
    c("mlr3mbo", "paradox", "bbotk")
  } else {
    "paradox"
  }
}

.search_param_bounds <- function(search_ps, pname, def) {
  is_log <- identical(def$type, "numeric") && (isTRUE(def$log) || isTRUE(def$logscale))
  lo_def <- if (is_log) log(as.numeric(def$lower)) else as.numeric(def$lower)
  hi_def <- if (is_log) log(as.numeric(def$upper)) else as.numeric(def$upper)
  ps_lo <- if (!is.null(search_ps)) {
    tryCatch(as.numeric(search_ps$lower[[pname]]), error = function(e) NA_real_)
  } else {
    NA_real_
  }
  ps_hi <- if (!is.null(search_ps)) {
    tryCatch(as.numeric(search_ps$upper[[pname]]), error = function(e) NA_real_)
  } else {
    NA_real_
  }
  lo <- if (length(ps_lo) == 1L && is.finite(ps_lo)) ps_lo else lo_def
  hi <- if (length(ps_hi) == 1L && is.finite(ps_hi)) ps_hi else hi_def
  c(lo = lo, hi = hi)
}

.tuner_coerce_domain_params <- function(raw_list, tunable_defs, fixed_params = list()) {
  out <- vector("list", length(tunable_defs))
  names(out) <- names(tunable_defs)
  for (pname in names(tunable_defs)) {
    val <- if (is.list(raw_list) || is.vector(raw_list)) raw_list[[pname]] else NULL
    if (is.factor(val)) val <- as.character(val)
    def <- tunable_defs[[pname]]
    if (identical(def$type, "discrete")) {
      lvls_ch <- as.character(def$values)
      if (is.null(val) || length(val) != 1L || is.na(val) || !(as.character(val) %in% lvls_ch)) {
        val <- def$values[[1L]]
      }
      if (is.logical(def$values)) {
        val <- as.logical(val)
      } else if (is.numeric(def$values)) {
        if (is.integer(def$values) || all(def$values == as.integer(def$values))) {
          val <- as.integer(val)
        } else {
          val <- as.numeric(val)
        }
      } else {
        val <- as.character(val)
      }
    } else if (identical(def$type, "integer")) {
      lo <- as.numeric(def$lower)
      hi <- as.numeric(def$upper)
      num <- suppressWarnings(as.numeric(val))
      if (length(num) != 1L || !is.finite(num)) {
        num <- 0.5 * (lo + hi)
      }
      val <- as.integer(round(min(hi, max(lo, num))))
    } else {
      lo <- as.numeric(def$lower)
      hi <- as.numeric(def$upper)
      num <- suppressWarnings(as.numeric(val))
      if (length(num) != 1L || !is.finite(num)) {
        is_log <- isTRUE(def$log) || isTRUE(def$logscale)
        num <- if (is_log && lo > 0 && hi > 0) sqrt(lo * hi) else 0.5 * (lo + hi)
      }
      val <- as.numeric(min(hi, max(lo, num)))
    }
    out[[pname]] <- val
  }
  if (length(fixed_params) > 0L) {
    out <- utils::modifyList(fixed_params, out)
  }
  out
}

.tuner_search_row_to_domain <- function(row_dt, search_ps, tunable_defs, fixed_params = list()) {
  ids <- search_ps$ids()
  x_list <- as.list(row_dt[1L, ids, with = FALSE])
  raw <- if (isTRUE(search_ps$has_trafo)) search_ps$trafo(x_list) else x_list
  .tuner_coerce_domain_params(raw, tunable_defs, fixed_params)
}

.tuner_seed_best_params_row <- function(best_params, tunable_defs, search_ps, design_template = NULL) {
  if (is.null(best_params) || !is.list(best_params)) return(NULL)
  req_params <- names(tunable_defs)
  if (!all(req_params %in% names(best_params))) return(NULL)

  seed_list <- best_params[req_params]
  for (pname in req_params) {
    def <- tunable_defs[[pname]]
    if (is.null(def)) next
    if (def$type %in% c("numeric", "integer")) {
      val <- suppressWarnings(as.numeric(seed_list[[pname]]))
      if (length(val) != 1L || !is.finite(val)) return(NULL)
      val <- min(as.numeric(def$upper), max(as.numeric(def$lower), val))
      bnds <- .search_param_bounds(search_ps, pname, def)
      if (def$type == "numeric" && (isTRUE(def$log) || isTRUE(def$logscale))) {
        val <- log(max(1e-12, val))
        val <- min(bnds[["hi"]], max(bnds[["lo"]], val))
      } else if (def$type == "integer") {
        val <- as.integer(round(min(bnds[["hi"]], max(bnds[["lo"]], val))))
      } else {
        val <- min(bnds[["hi"]], max(bnds[["lo"]], val))
      }
      seed_list[[pname]] <- val
    } else if (def$type == "discrete") {
      val_ch <- as.character(seed_list[[pname]])
      lvls_ch <- as.character(def$values)
      if (length(val_ch) != 1L || !(val_ch %in% lvls_ch)) return(NULL)
      seed_list[[pname]] <- val_ch
    }
  }

  best_df <- data.table::as.data.table(seed_list)
  for (col in names(best_df)) {
    if (!is.null(design_template) && col %in% names(design_template)) {
      tmpl <- design_template[[col]]
      if (is.factor(tmpl)) {
        best_df[[col]] <- factor(as.character(best_df[[col]]), levels = levels(tmpl))
      } else if (is.integer(tmpl)) {
        best_df[[col]] <- as.integer(best_df[[col]])
      } else if (is.numeric(tmpl)) {
        best_df[[col]] <- as.numeric(best_df[[col]])
      } else {
        best_df[[col]] <- as.character(best_df[[col]])
      }
    } else {
      def <- tunable_defs[[col]]
      if (identical(def$type, "integer")) {
        best_df[[col]] <- as.integer(best_df[[col]])
      } else if (identical(def$type, "numeric")) {
        best_df[[col]] <- as.numeric(best_df[[col]])
      } else {
        best_df[[col]] <- as.character(best_df[[col]])
      }
    }
  }
  best_df
}

.tuner_config_key <- function(row_dt, tunable_defs) {
  parts <- vapply(names(tunable_defs), function(pname) {
    def <- tunable_defs[[pname]]
    v <- row_dt[[pname]][1L]
    if (identical(def$type, "discrete")) {
      as.character(v)
    } else if (identical(def$type, "integer")) {
      as.character(as.integer(round(as.numeric(v))))
    } else {
      formatC(signif(as.numeric(v), 6L), digits = 6L, format = "g")
    }
  }, character(1L))
  paste(parts, collapse = "|")
}

.tuner_coerce_search_dt <- function(dt, tunable_defs, search_ps = NULL) {
  out <- data.table::copy(dt)
  for (pname in names(tunable_defs)) {
    def <- tunable_defs[[pname]]
    if (identical(def$type, "integer")) {
      bnds <- .search_param_bounds(search_ps, pname, def)
      v <- pmin(bnds[["hi"]], pmax(bnds[["lo"]], as.numeric(out[[pname]])))
      out[[pname]] <- as.integer(round(v))
    } else if (identical(def$type, "numeric")) {
      bnds <- .search_param_bounds(search_ps, pname, def)
      out[[pname]] <- pmin(bnds[["hi"]], pmax(bnds[["lo"]], as.numeric(out[[pname]])))
    } else {
      out[[pname]] <- as.character(out[[pname]])
    }
  }
  out
}

.tuner_prepare_surrogate_df <- function(dt, tunable_defs) {
  cols <- lapply(names(tunable_defs), function(pname) {
    def <- tunable_defs[[pname]]
    v <- dt[[pname]]
    if (identical(def$type, "discrete")) {
      factor(as.character(v), levels = as.character(def$values))
    } else {
      as.numeric(v)
    }
  })
  names(cols) <- names(tunable_defs)
  as.data.frame(cols, stringsAsFactors = FALSE)
}

.make_sobol_stream <- function(search_ps, tunable_defs, design_method = c("sobol", "lhs"),
                               seed = NULL, initial_cap = 64L) {
  design_method <- match.arg(design_method)
  ids <- search_ps$ids()
  dim_d <- length(ids)
  use_sobol <- identical(design_method, "sobol") && requireNamespace("spacefillr", quietly = TRUE)

  if (!is.null(seed) && is.numeric(seed) && length(seed) >= 1L && is.finite(seed[1L])) {
    stream_seed <- max(1L, as.integer(abs(as.numeric(seed[1L])) %% (.Machine$integer.max - 100000L)) + 1L)
  } else {
    stream_seed <- sample.int(.Machine$integer.max - 100000L, size = 1L)
  }

  env <- new.env(parent = emptyenv())
  env$use_sobol <- use_sobol
  env$stream_seed <- stream_seed
  env$cursor <- 0L
  env$lhs_used <- FALSE
  env$cand_call <- 0L
  env$cap <- if (use_sobol) max(16L, as.integer(2^ceiling(log2(max(2L, as.integer(initial_cap)))))) else 0L
  env$u_mat <- if (use_sobol) {
    spacefillr::generate_sobol_owen_set(env$cap, dim = dim_d, seed = env$stream_seed)
  } else {
    NULL
  }

  map_unit_matrix <- function(u) {
    if (!is.matrix(u)) u <- matrix(u, ncol = dim_d)
    colnames(u) <- ids
    dt <- search_ps$qunif(u)
    .tuner_coerce_search_dt(dt, tunable_defs, search_ps = search_ps)
  }

  env$next_batch <- function(k) {
    k <- as.integer(k)
    if (k <= 0L) return(map_unit_matrix(matrix(numeric(0), nrow = 0L, ncol = dim_d)))
    if (env$use_sobol) {
      need <- env$cursor + k
      if (need > env$cap) {
        new_cap <- env$cap
        while (new_cap < need) new_cap <- new_cap * 2L
        env$cap <- new_cap
        env$u_mat <- spacefillr::generate_sobol_owen_set(env$cap, dim = dim_d, seed = env$stream_seed)
      }
      idx <- (env$cursor + 1L):need
      env$cursor <- need
      u_sub <- env$u_mat[idx, , drop = FALSE]
      map_unit_matrix(u_sub)
    } else if (!env$lhs_used && k >= 2L) {
      env$lhs_used <- TRUE
      dt <- paradox::generate_design_lhs(search_ps, n = k)$data
      .tuner_coerce_search_dt(dt, tunable_defs, search_ps = search_ps)
    } else {
      env$lhs_used <- TRUE
      dt <- paradox::generate_design_random(search_ps, n = k)$data
      .tuner_coerce_search_dt(dt, tunable_defs, search_ps = search_ps)
    }
  }

  env$global_candidates <- function(m = 768L) {
    m <- as.integer(m)
    env$cand_call <- env$cand_call + 1L
    if (requireNamespace("spacefillr", quietly = TRUE)) {
      c_seed <- ((env$stream_seed + env$cand_call * 7919L) %% (.Machine$integer.max - 1L)) + 1L
      u_cand <- spacefillr::generate_sobol_owen_set(m, dim = dim_d, seed = c_seed)
      map_unit_matrix(u_cand)
    } else {
      dt <- paradox::generate_design_random(search_ps, n = m)$data
      .tuner_coerce_search_dt(dt, tunable_defs, search_ps = search_ps)
    }
  }

  env$local_candidates <- function(top_rows_dt, n_local = 256L, progress = 0.5) {
    n_local <- as.integer(n_local)
    if (is.null(top_rows_dt) || nrow(top_rows_dt) == 0L || n_local <= 0L) {
      return(NULL)
    }
    n_anc <- nrow(top_rows_dt)
    anc_idx <- sample.int(n_anc, size = n_local, replace = TRUE)
    cand <- data.table::copy(top_rows_dt[anc_idx, , drop = FALSE])
    sigma <- max(0.04, 0.20 * (1.0 - 0.70 * min(1.0, max(0.0, progress))))
    p_mut <- min(1.0, 3.0 / max(1L, dim_d))

    mut_mat <- matrix(stats::runif(n_local * dim_d) < p_mut, nrow = n_local, ncol = dim_d)
    empty_rows <- which(rowSums(mut_mat) == 0L)
    if (length(empty_rows) > 0L) {
      mut_mat[cbind(empty_rows, sample.int(dim_d, length(empty_rows), replace = TRUE))] <- TRUE
    }

    pnames <- names(tunable_defs)
    for (j in seq_along(pnames)) {
      pname <- pnames[j]
      def <- tunable_defs[[pname]]
      rows_j <- which(mut_mat[, j])
      if (length(rows_j) == 0L) next
      if (identical(def$type, "discrete")) {
        lvls <- as.character(def$values)
        if (length(lvls) >= 2L) {
          flip <- rows_j[stats::runif(length(rows_j)) < 0.35]
          if (length(flip) > 0L) {
            cand[[pname]][flip] <- sample(lvls, length(flip), replace = TRUE)
          }
        }
      } else {
        bnds <- .search_param_bounds(search_ps, pname, def)
        lo <- bnds[["lo"]]
        hi <- bnds[["hi"]]
        span <- max(1e-12, hi - lo)
        cur <- as.numeric(cand[[pname]][rows_j])
        prop <- pmin(hi, pmax(lo, cur + stats::rnorm(length(rows_j), mean = 0.0, sd = sigma * span)))
        if (identical(def$type, "integer")) {
          cand[[pname]][rows_j] <- as.integer(round(prop))
        } else {
          cand[[pname]][rows_j] <- prop
        }
      }
    }
    .tuner_coerce_search_dt(cand, tunable_defs, search_ps = search_ps)
  }

  env
}

.bhbo_resolve_r_min <- function(k_max, n_rows, y_vec = NULL, task = "regression", bhbo_min_folds = NULL) {
  k_max <- as.integer(k_max)
  if (k_max <= 1L) return(1L)
  if (!is.null(bhbo_min_folds) && is.numeric(bhbo_min_folds) && is.finite(bhbo_min_folds)) {
    return(max(1L, min(k_max, as.integer(bhbo_min_folds))))
  }
  if (is.null(n_rows) || !is.finite(n_rows) || n_rows < 400L) {
    return(k_max)
  }
  if (task %in% c("classification", "multiclass") && !is.null(y_vec) && length(y_vec) > 0L) {
    tbl <- table(y_vec)
    min_per_fold <- if (length(tbl) > 0L) min(tbl) / k_max else Inf
    if (!is.finite(min_per_fold) || min_per_fold < 15) {
      return(k_max)
    }
  }
  if (n_rows < 1500L) {
    return(min(2L, k_max))
  }
  1L
}

.bhbo_compute_fold_offsets <- function(trials, k_max, inc_trial = NULL) {
  offsets <- numeric(k_max)
  if (k_max <= 1L || length(trials) == 0L) {
    return(list(offsets = offsets, sigma_pair = 1e-9))
  }

  full_idx <- which(vapply(trials, function(tr) !tr$failed && tr$r >= k_max && all(is.finite(tr$fold_scores[seq_len(k_max)])), logical(1L)))
  if (length(full_idx) >= 1L) {
    mat <- do.call(rbind, lapply(trials[full_idx], function(tr) tr$fold_scores[seq_len(k_max)]))
    dev <- mat - rowMeans(mat)
    m <- nrow(dev)
    beta <- (m / (m + 1.0)) * colMeans(dev)
    offsets <- beta - mean(beta)
  }

  sigma_pair <- NA_real_
  if (!is.null(inc_trial) && length(full_idx) >= 2L && all(is.finite(inc_trial$fold_scores[seq_len(k_max)]))) {
    inc_sc <- inc_trial$fold_scores[seq_len(k_max)]
    diff_vals <- unlist(lapply(trials[full_idx], function(tr) {
      if (identical(tr$id, inc_trial$id)) numeric(0) else tr$fold_scores[seq_len(k_max)] - inc_sc
    }), use.names = FALSE)
    if (length(diff_vals) >= 2L) {
      sd_d <- stats::sd(diff_vals)
      if (is.finite(sd_d) && sd_d > 0) sigma_pair <- sd_d
    }
  }
  if (!is.finite(sigma_pair)) {
    r1_scores <- vapply(trials, function(tr) {
      if (!tr$failed && tr$r >= 1L && is.finite(tr$fold_scores[1L])) tr$fold_scores[1L] else NA_real_
    }, numeric(1L))
    r1_scores <- r1_scores[is.finite(r1_scores)]
    if (length(r1_scores) >= 2L) {
      sd_r1 <- 0.5 * stats::sd(r1_scores)
      if (is.finite(sd_r1) && sd_r1 > 0) sigma_pair <- sd_r1
    }
  }
  if (!is.finite(sigma_pair) && !is.null(inc_trial) && k_max >= 2L &&
      all(is.finite(inc_trial$fold_scores[seq_len(k_max)]))) {
    inc_adj <- inc_trial$fold_scores[seq_len(k_max)] - offsets
    sd_inc <- 0.5 * stats::sd(inc_adj)
    if (!is.finite(sd_inc) || sd_inc <= 0) {
      sd_inc <- 0.5 * stats::sd(inc_trial$fold_scores[seq_len(k_max)])
    }
    if (is.finite(sd_inc) && sd_inc > 0) sigma_pair <- sd_inc
  }
  if (!is.finite(sigma_pair) || sigma_pair <= 0) sigma_pair <- 1e-9
  list(offsets = offsets, sigma_pair = sigma_pair)
}

.bhbo_adjusted_score <- function(trial, offsets) {
  if (isTRUE(trial$failed) || trial$r <= 0L) return(NA_real_)
  if (!identical(trial$mode, "cv_folds")) {
    return(if (is.finite(trial$raw_score)) trial$raw_score else NA_real_)
  }
  r <- trial$r
  if (length(trial$fold_scores) >= r && all(is.finite(trial$fold_scores[seq_len(r)]))) {
    mean(trial$fold_scores[seq_len(r)] - offsets[seq_len(r)])
  } else if (is.finite(trial$raw_score)) {
    trial$raw_score
  } else {
    NA_real_
  }
}

.bhbo_should_prune <- function(trial, r_now, k_max, inc_trial, all_trials, sigma_pair, offsets = NULL) {
  if (is.null(inc_trial) || r_now >= k_max || r_now < 1L) return(FALSE)

  if (identical(trial$mode, "param_fidelity")) {
    if (!is.finite(trial$raw_score) || !is.finite(inc_trial$raw_score)) return(FALSE)
    delta <- trial$raw_score - inc_trial$raw_score
    if (!is.finite(delta) || delta >= 0.0) return(FALSE)

    se_r <- max(1e-9, sigma_pair) / sqrt(r_now)
    catastrophic_mult <- if (r_now == 1L) 1.25 else 1.00
    if (delta < -catastrophic_mult * se_r) {
      return(TRUE)
    }

    seen_means <- vapply(all_trials, function(tr) {
      if (!identical(tr$id, trial$id) && !tr$failed && length(tr$fold_scores) >= r_now && is.finite(tr$fold_scores[r_now])) {
        tr$fold_scores[r_now]
      } else {
        NA_real_
      }
    }, numeric(1L))
    seen_means <- seen_means[is.finite(seen_means)]
    if (length(seen_means) < 3L) return(FALSE)

    q_prob <- if (r_now == 1L) 0.60 else 0.65
    q_cut <- stats::quantile(seen_means, probs = q_prob, names = FALSE, na.rm = TRUE)
    cand_mean <- trial$raw_score
    std_mult <- if (r_now == 1L) 0.50 else 0.35
    return(isTRUE((delta < -std_mult * se_r) && (cand_mean < q_cut)))
  }

  idx <- seq_len(r_now)
  if (length(trial$fold_scores) < r_now || length(inc_trial$fold_scores) < r_now) return(FALSE)
  if (!all(is.finite(trial$fold_scores[idx])) || !all(is.finite(inc_trial$fold_scores[idx]))) return(FALSE)

  delta_paired <- mean(trial$fold_scores[idx] - inc_trial$fold_scores[idx])
  delta_global <- if (!is.null(offsets) && length(offsets) >= r_now && is.finite(inc_trial$raw_score)) {
    mean(trial$fold_scores[idx] - offsets[idx]) - inc_trial$raw_score
  } else {
    -Inf
  }
  delta <- max(delta_paired, delta_global)
  if (!is.finite(delta) || delta >= 0.0) return(FALSE)

  se_r <- max(1e-9, sigma_pair) / sqrt(r_now)
  catastrophic_mult <- if (r_now == 1L) 1.25 else 1.00
  if (delta < -catastrophic_mult * se_r) {
    return(TRUE)
  }

  seen_means <- vapply(all_trials, function(tr) {
    if (!identical(tr$id, trial$id) && !tr$failed && tr$r >= r_now && all(is.finite(tr$fold_scores[idx]))) {
      mean(tr$fold_scores[idx])
    } else {
      NA_real_
    }
  }, numeric(1L))
  seen_means <- seen_means[is.finite(seen_means)]
  if (length(seen_means) < 3L) return(FALSE)

  q_prob <- if (r_now == 1L) 0.60 else 0.65
  q_cut <- stats::quantile(seen_means, probs = q_prob, names = FALSE, na.rm = TRUE)
  cand_mean <- mean(trial$fold_scores[idx])
  std_mult <- if (r_now == 1L) 0.50 else 0.35
  isTRUE((delta < -std_mult * se_r) && (cand_mean < q_cut))
}

.bhbo_propose_next <- function(trials, offsets, search_ps, tunable_defs, sobol_stream,
                               evaluated_keys, best_y, explore_frac = 0.15, progress = 0.5) {
  pick_unseen_sobol <- function() {
    for (attempt in 1:24) {
      batch <- sobol_stream$next_batch(1L)
      if (nrow(batch) == 0L) next
      key <- .tuner_config_key(batch, tunable_defs)
      if (!(key %in% evaluated_keys)) {
        return(list(row = batch, source = "sobol_explore"))
      }
    }
    batch16 <- sobol_stream$next_batch(16L)
    if (nrow(batch16) > 0L) {
      keys16 <- vapply(seq_len(nrow(batch16)), function(i) .tuner_config_key(batch16[i, , drop = FALSE], tunable_defs), character(1L))
      keep <- which(!(keys16 %in% evaluated_keys))
      if (length(keep) > 0L) {
        return(list(row = batch16[keep[1L], , drop = FALSE], source = "sobol_explore"))
      }
    }
    NULL
  }

  fin_scores <- vapply(trials, function(tr) .bhbo_adjusted_score(tr, offsets), numeric(1L))
  fin_idx <- which(is.finite(fin_scores))
  if (length(fin_idx) < 4L || !requireNamespace("ranger", quietly = TRUE) || stats::runif(1L) < explore_frac) {
    return(pick_unseen_sobol())
  }

  y_adj <- fin_scores[fin_idx]
  y_sd <- stats::sd(y_adj)
  if (!is.finite(y_sd) || y_sd <= 1e-12) {
    return(pick_unseen_sobol())
  }

  r_vec <- vapply(trials[fin_idx], function(tr) as.numeric(max(1L, tr$r)), numeric(1L))
  X_dt <- data.table::rbindlist(lapply(trials[fin_idx], function(tr) tr$search_row), use.names = TRUE)
  train_df <- .tuner_prepare_surrogate_df(X_dt, tunable_defs)
  train_df$.y <- y_adj

  rf <- tryCatch(
    ranger::ranger(
      .y ~ .,
      data = train_df,
      num.trees = 128L,
      min.node.size = 2L,
      case.weights = r_vec,
      respect.unordered.factors = "order",
      num.threads = 1L
    ),
    error = function(e) NULL
  )
  if (is.null(rf)) {
    return(pick_unseen_sobol())
  }

  ord <- order(y_adj, decreasing = TRUE)
  top_rows <- X_dt[ord[seq_len(min(3L, length(ord)))], , drop = FALSE]

  g_cand <- sobol_stream$global_candidates(768L)
  l_cand <- sobol_stream$local_candidates(top_rows, n_local = 256L, progress = progress)
  cand_dt <- if (!is.null(l_cand) && nrow(l_cand) > 0L) {
    data.table::rbindlist(list(g_cand, l_cand), use.names = TRUE)
  } else {
    g_cand
  }

  cand_keys <- vapply(seq_len(nrow(cand_dt)), function(i) {
    .tuner_config_key(cand_dt[i, , drop = FALSE], tunable_defs)
  }, character(1L))
  keep <- which(!duplicated(cand_keys) & !(cand_keys %in% evaluated_keys))
  if (length(keep) == 0L) {
    return(pick_unseen_sobol())
  }
  cand_dt <- cand_dt[keep, , drop = FALSE]
  cand_df <- .tuner_prepare_surrogate_df(cand_dt, tunable_defs)

  pred_mat <- stats::predict(rf, data = cand_df, predict.all = TRUE, num.threads = 1L)$predictions
  if (!is.matrix(pred_mat)) {
    pred_mat <- matrix(pred_mat, nrow = nrow(cand_dt))
  }
  mu <- rowMeans(pred_mat)
  sd_pred <- sqrt(pmax(1e-12, rowMeans((pred_mat - mu)^2)))
  ref_best <- if (is.finite(best_y)) best_y else max(y_adj)
  xi <- 0.01 * y_sd
  imp <- mu - ref_best - xi
  z <- imp / sd_pred
  ei <- imp * stats::pnorm(z) + sd_pred * stats::dnorm(z)
  finite_ei <- is.finite(ei)
  if (!any(finite_ei)) {
    return(pick_unseen_sobol())
  }
  if (max(ei[finite_ei]) <= 0.0) {
    ucb <- mu + 0.5 * sd_pred
    best_idx <- which.max(ifelse(is.finite(ucb), ucb, -Inf))
  } else {
    best_idx <- which.max(ifelse(finite_ei, ei, -Inf))
  }
  if (length(best_idx) == 0L || !is.finite(mu[best_idx[1L]])) {
    return(pick_unseen_sobol())
  }
  list(row = cand_dt[best_idx[1L], , drop = FALSE], source = "bo")
}

.bhbo_fmt_params <- function(params, max_show = 4L) {
  if (is.null(params) || length(params) == 0L) return("")
  nms <- names(params)
  if (is.null(nms)) return("")
  n_tot <- length(params)
  n_show <- if (is.null(max_show) || is.na(max_show) || max_show <= 0L) n_tot else min(n_tot, as.integer(max_show))
  parts <- vapply(seq_len(n_show), function(i) {
    v <- params[[i]]
    val_str <- if (length(v) != 1L) {
      paste(as.character(v), collapse = "/")
    } else if (is.logical(v)) {
      if (is.na(v)) "NA" else if (isTRUE(v)) "TRUE" else "FALSE"
    } else if (is.integer(v)) {
      sprintf("%d", v)
    } else if (is.numeric(v)) {
      if (!is.finite(v)) as.character(v)
      else if (abs(v - round(v)) <= 1e-12 && abs(v) < 1e7) sprintf("%d", as.integer(round(v)))
      else formatC(v, digits = 4L, format = "g")
    } else {
      as.character(v)
    }
    sprintf("%s=%s", nms[i], val_str)
  }, character(1L))
  out <- paste(parts, collapse = ", ")
  if (n_tot > n_show) {
    out <- sprintf("%s, +%d more", out, n_tot - n_show)
  }
  out
}

.bhbo_optimize <- function(eval_fold_fn, eval_split_fn, cleanup_trial_fn,
                           search_ps, tunable_defs, fixed_params,
                           mode = c("cv_folds", "param_fidelity", "single_fidelity"),
                           k_max = 1L, n_rows_total = NA_integer_, y_all = NULL,
                           task = "regression", mbo_init_design = 8L, mbo_iters = 5L,
                           bhbo_min_folds = NULL, bhbo_budget_folds = NULL,
                           bhbo_explore_frac = 0.15, bhbo_time_limit = NULL,
                           bhbo_keep_top_k = 1L, mbo_design = c("sobol", "lhs"),
                           best_params = NULL, seed = NULL, verbose = FALSE,
                           base_model_name = "model", retain_top_k_models = TRUE,
                           score_blend_fn = NULL) {
  mode <- match.arg(mode)
  mbo_design <- match.arg(mbo_design)
  k_max <- max(1L, as.integer(k_max))
  dim_d <- length(tunable_defs)

  r_min <- if (identical(mode, "single_fidelity") || k_max <= 1L) {
    k_max
  } else {
    .bhbo_resolve_r_min(k_max, n_rows_total, y_all, task, bhbo_min_folds)
  }

  rungs <- if (r_min >= k_max) {
    k_max
  } else if (r_min == 1L && k_max >= 4L) {
    c(1L, 2L, k_max)
  } else {
    c(r_min, k_max)
  }

  default_budget <- as.integer(max(1L, mbo_init_design) + max(0L, mbo_iters)) * k_max
  budget_units <- if (!is.null(bhbo_budget_folds) && is.numeric(bhbo_budget_folds) && is.finite(bhbo_budget_folds)) {
    max(k_max, as.integer(bhbo_budget_folds))
  } else {
    max(k_max, default_budget)
  }

  sobol_stream <- .make_sobol_stream(
    search_ps = search_ps,
    tunable_defs = tunable_defs,
    design_method = mbo_design,
    seed = seed,
    initial_cap = max(32L, as.integer(budget_units))
  )

  trials <- list()
  evaluated_keys <- character(0)
  inc_trial <- NULL
  best_full_score <- -Inf
  used_units <- 0L
  t_start <- proc.time()[["elapsed"]]
  keep_top_k <- max(1L, as.integer(bhbo_keep_top_k))
  keep_model_slots <- if (isTRUE(retain_top_k_models)) keep_top_k else 1L
  explore_frac <- min(0.95, max(0.0, as.numeric(bhbo_explore_frac)))

  fmt_budget_pct <- function() {
    as.integer(round(100.0 * as.numeric(used_units) / max(1.0, as.numeric(budget_units))))
  }
  log_bhbo_full <- function(tr, is_new, phase_tag = tr$source) {
    if (!isTRUE(verbose)) return(invisible(NULL))
    best_str <- if (is_new) {
      sprintf(" *NEW BEST (%s)", .bhbo_fmt_params(tr$domain_params, 4L))
    } else {
      sprintf(" (best %.4f)", best_full_score)
    }
    message(sprintf("  [BHBO #%d | folds %d/%d | %d/%d (%d%%) | %-13s] Full: %.4f%s",
                    tr$id, tr$r, k_max, used_units, budget_units, fmt_budget_pct(),
                    phase_tag, tr$raw_score, best_str))
  }

  make_trial <- function(search_row, source_tag) {
    dom <- .tuner_search_row_to_domain(search_row, search_ps, tunable_defs, fixed_params)
    list(
      id = length(trials) + 1L,
      mode = mode,
      search_row = search_row,
      domain_params = dom,
      key = .tuner_config_key(search_row, tunable_defs),
      source = source_tag,
      r = 0L,
      fold_scores = rep(NA_real_, k_max),
      fold_res = if (identical(mode, "cv_folds")) vector("list", k_max) else NULL,
      res = NULL,
      best_iters = integer(0),
      lambdas = numeric(0),
      raw_score = NA_real_,
      failed = FALSE,
      pruned = FALSE,
      full_eval = FALSE
    )
  }

  step_cost_to <- function(tr, target_r) {
    target_r <- as.integer(target_r)
    if (identical(mode, "cv_folds")) {
      max(0L, target_r - tr$r)
    } else if (identical(mode, "param_fidelity")) {
      target_r
    } else {
      if (tr$r >= 1L) 0L else 1L
    }
  }

  advance_trial <- function(tr, target_r) {
    target_r <- as.integer(target_r)
    if (tr$failed || tr$r >= target_r) return(tr)

    if (identical(mode, "cv_folds")) {
      for (k in seq.int(tr$r + 1L, target_r)) {
        ev <- eval_fold_fn(tr$domain_params, k)
        used_units <<- used_units + 1L
        if (!isTRUE(ev$ok) || !is.finite(ev$score)) {
          tr$failed <- TRUE
          tr$raw_score <- NA_real_
          cleanup_trial_fn(tr)
          tr$fold_res <- vector("list", k_max)
          return(tr)
        }
        tr$fold_scores[k] <- ev$score
        tr$fold_res[[k]] <- ev$res
        if (!is.null(ev$best_iteration)) tr$best_iters <- c(tr$best_iters, ev$best_iteration)
        if (!is.null(ev$best_lambda)) tr$lambdas <- c(tr$lambdas, ev$best_lambda)
        tr$r <- k
      }
      tr$raw_score <- mean(tr$fold_scores[seq_len(tr$r)])
    } else {
      af_arg <- if (identical(mode, "param_fidelity") && target_r < k_max) as.integer(target_r) else -1L
      need_cost <- if (identical(mode, "param_fidelity")) target_r else 1L
      retain_mod <- (target_r >= k_max)
      ev <- eval_split_fn(tr$domain_params, active_folds = af_arg, retain_model = retain_mod)
      used_units <<- used_units + need_cost
      if (!isTRUE(ev$ok) || !is.finite(ev$score)) {
        tr$failed <- TRUE
        tr$raw_score <- NA_real_
        cleanup_trial_fn(tr)
        tr$res <- NULL
        return(tr)
      }
      tr$r <- target_r
      tr$raw_score <- ev$score
      tr$fold_scores[target_r] <- ev$score
      if (retain_mod) {
        tr$res <- ev$res
      }
    }

    if (tr$r >= k_max && !tr$failed) {
      tr$full_eval <- TRUE
    }
    tr
  }

  # Diversity-aware greedy portfolio selection over completed full-fidelity trials
  extract_trial_oof_sub <- function(tr) {
    if (is.null(tr$fold_res) || length(tr$fold_res) == 0L) return(NULL)
    parts <- vector("list", length(tr$fold_res))
    for (fi in seq_along(tr$fold_res)) {
      fr <- tr$fold_res[[fi]]
      if (is.null(fr) || is.null(fr$predictions)) return(NULL)
      p <- as.numeric(fr$predictions)
      parts[[fi]] <- p
    }
    vec <- unlist(parts, use.names = FALSE)
    n_v <- length(vec)
    if (n_v == 0L) return(NULL)
    if (n_v > 8000L) {
      idx <- as.integer(round(seq.int(1L, n_v, length.out = 8000L)))
      vec <- vec[idx]
    }
    vec
  }

  trial_has_models <- function(tr) {
    if (identical(mode, "cv_folds")) {
      !is.null(tr$fold_res) && length(tr$fold_res) >= k_max &&
        all(vapply(tr$fold_res[seq_len(k_max)], function(fr) !is.null(fr) && !is.null(fr$model), logical(1L)))
    } else {
      !is.null(tr$res) && !is.null(tr$res$model)
    }
  }

  select_diverse_top_k <- function(cand_ids, k_slots, require_models = FALSE) {
    if (length(cand_ids) == 0L || k_slots <= 0L) return(integer(0))
    if (isTRUE(require_models)) {
      has_m <- vapply(trials[cand_ids], trial_has_models, logical(1L))
      if (any(has_m)) cand_ids <- cand_ids[has_m]
    }
    sc <- vapply(trials[cand_ids], function(t) t$raw_score, numeric(1L))
    ord <- order(sc, decreasing = TRUE)
    cand_ids <- cand_ids[ord]
    sc <- sc[ord]
    if (k_slots <= 1L || length(cand_ids) <= 1L) {
      return(cand_ids[seq_len(min(k_slots, length(cand_ids)))])
    }

    # Build compact OOF vectors for diversity & blend checks (only in cv_folds mode)
    oof_vecs <- if (identical(mode, "cv_folds")) {
      lapply(trials[cand_ids], extract_trial_oof_sub)
    } else {
      NULL
    }
    has_oofs <- !is.null(oof_vecs) && all(!vapply(oof_vecs, is.null, logical(1L)))
    if (!has_oofs) {
      return(cand_ids[seq_len(min(k_slots, length(cand_ids)))])
    }

    selected_pos <- 1L
    best_solo <- sc[1L]
    sc_sd <- if (length(sc) >= 2L) stats::sd(sc) else 0.0
    if (!is.finite(sc_sd)) sc_sd <- 0.0
    score_floor <- best_solo - max(3.0 * sc_sd, 0.05 * max(1.0, abs(best_solo)))

    eval_blend_pos <- function(pos_vec) {
      if (is.function(score_blend_fn)) {
        res_b <- tryCatch(score_blend_fn(trials[cand_ids[pos_vec]]), error = function(e) NA_real_)
        if (length(res_b) == 1L && is.finite(res_b)) return(as.numeric(res_b))
      }
      mean(sc[pos_vec])
    }

    max_cor_to_selected <- function(pos_c) {
      vc <- oof_vecs[[pos_c]]
      if (length(vc) < 3L || stats::sd(vc) <= 1e-12) return(1.0)
      mc <- -1.0
      for (sp in selected_pos) {
        vs <- oof_vecs[[sp]]
        if (length(vs) != length(vc) || stats::sd(vs) <= 1e-12) next
        cv <- suppressWarnings(stats::cor(vc, vs))
        if (is.finite(cv) && cv > mc) mc <- cv
      }
      if (!is.finite(mc)) 1.0 else mc
    }

    while (length(selected_pos) < min(k_slots, length(cand_ids))) {
      rem_pos <- setdiff(seq_along(cand_ids), selected_pos)
      cur_blend <- eval_blend_pos(selected_pos)
      best_div_pos <- NA_integer_
      best_div_score <- -Inf
      best_any_div_pos <- NA_integer_
      best_any_div_solo <- -Inf

      for (rp in rem_pos) {
        mc <- max_cor_to_selected(rp)
        if (mc >= 0.995) next
        b_sc <- eval_blend_pos(c(selected_pos, rp))
        if (is.finite(b_sc) && (b_sc > cur_blend || sc[rp] >= score_floor)) {
          if (b_sc > best_div_score) {
            best_div_score <- b_sc
            best_div_pos <- rp
          }
        }
        if (sc[rp] > best_any_div_solo) {
          best_any_div_solo <- sc[rp]
          best_any_div_pos <- rp
        }
      }

      next_pos <- if (!is.na(best_div_pos)) {
        best_div_pos
      } else if (!is.na(best_any_div_pos)) {
        best_any_div_pos
      } else {
        rem_pos[1L]
      }
      selected_pos <- c(selected_pos, next_pos)
    }

    cand_ids[selected_pos]
  }

  protected_ids <- function() {
    full_ids <- which(vapply(trials, function(t) isTRUE(t$full_eval) && !isTRUE(t$failed) && is.finite(t$raw_score), logical(1L)))
    if (length(full_ids) == 0L) return(integer(0))
    select_diverse_top_k(full_ids, keep_model_slots, require_models = isTRUE(retain_top_k_models))
  }

  sync_retained_models <- function() {
    keep_ids <- protected_ids()
    for (idx in seq_along(trials)) {
      tr <- trials[[idx]]
      if (isTRUE(tr$pruned) || isTRUE(tr$failed) || (isTRUE(tr$full_eval) && !(tr$id %in% keep_ids))) {
        trials[[idx]] <<- cleanup_trial_fn(tr)
      }
    }
  }

  record_full_if_better <- function(tr) {
    if (!isTRUE(tr$full_eval) || isTRUE(tr$failed) || !is.finite(tr$raw_score)) return(invisible(FALSE))
    if (is.null(inc_trial) || tr$raw_score > best_full_score) {
      best_full_score <<- tr$raw_score
      inc_trial <<- tr
      return(invisible(TRUE))
    }
    invisible(FALSE)
  }

  register_and_store <- function(tr) {
    trials[[tr$id]] <<- tr
    if (!(tr$key %in% evaluated_keys)) {
      evaluated_keys <<- c(evaluated_keys, tr$key)
    }
    tr
  }

  # Phase 1: Power-of-2 Owen-Scrambled Sobol screening
  seed_row <- .tuner_seed_best_params_row(best_params, tunable_defs, search_ps)
  if (r_min >= k_max) {
    n_total_max <- max(1L, as.integer(floor(budget_units / k_max)))
    n_init_eff <- min(max(1L, as.integer(mbo_init_design)), n_total_max)
    n_rem <- n_init_eff - if (!is.null(seed_row)) 1L else 0L
    s_batch <- if (n_rem > 0L) sobol_stream$next_batch(n_rem) else NULL
    init_rows <- if (!is.null(seed_row) && !is.null(s_batch) && nrow(s_batch) > 0L) {
      list(rows = data.table::rbindlist(list(seed_row, s_batch), use.names = TRUE),
           srcs = c("warm_start", rep("sobol", nrow(s_batch))))
    } else if (!is.null(seed_row)) {
      list(rows = seed_row, srcs = "warm_start")
    } else {
      list(rows = s_batch, srcs = rep("sobol", nrow(s_batch)))
    }
  } else {
    promo_cost <- if (identical(mode, "cv_folds")) (k_max - r_min) else k_max
    p2_target <- if (dim_d <= 5L) 8L else 16L
    desired_max <- max(p2_target, as.integer(mbo_init_design))
    max_aff <- as.integer(floor((0.50 * budget_units - promo_cost) / r_min))
    hard_aff <- max(1L, as.integer(floor((budget_units - promo_cost) / r_min)))
    cap_sobol <- min(desired_max, max(1L, min(max(2L, max_aff), hard_aff)))
    p2_choices <- c(32L, 16L, 8L, 4L, 2L)
    p2_fit <- p2_choices[p2_choices <= cap_sobol]
    n_sobol <- if (length(p2_fit) > 0L) p2_fit[1L] else max(1L, hard_aff)

    rows_list <- list()
    srcs <- character(0)
    if (!is.null(seed_row) && ((n_sobol + 1L) * r_min + promo_cost <= budget_units)) {
      rows_list[[1L]] <- seed_row
      srcs <- c(srcs, "warm_start")
    }
    s_batch <- sobol_stream$next_batch(n_sobol)
    if (!is.null(s_batch) && nrow(s_batch) > 0L) {
      rows_list[[length(rows_list) + 1L]] <- s_batch
      srcs <- c(srcs, rep("sobol", nrow(s_batch)))
    }
    init_rows <- list(
      rows = data.table::rbindlist(rows_list, use.names = TRUE),
      srcs = srcs
    )
  }

  if (isTRUE(verbose)) {
    n_init_planned <- nrow(init_rows$rows)
    if (r_min < k_max) {
      message(sprintf("  [BHBO] Budget: %d fold-units (%d folds, min-rung=%d) | Phase 1: %s screen (%d configs) -> top promotions -> Phase 2: BO + paired fold-racing",
                      budget_units, k_max, r_min, mbo_design, n_init_planned))
    } else {
      message(sprintf("  [BHBO] Budget: %d full-fidelity evals (%d fold-units) | Phase 1: %d %s -> Phase 2: BO",
                      as.integer(floor(budget_units / k_max)), budget_units, n_init_planned, mbo_design))
    }
  }

  for (idx in seq_len(nrow(init_rows$rows))) {
    row_i <- init_rows$rows[idx, , drop = FALSE]
    k_i <- .tuner_config_key(row_i, tunable_defs)
    if (k_i %in% evaluated_keys) next
    tr <- make_trial(row_i, init_rows$srcs[idx])
    if (step_cost_to(tr, r_min) > (budget_units - used_units)) break
    tr <- advance_trial(tr, r_min)
    register_and_store(tr)
    if (r_min >= k_max) {
      if (tr$full_eval && !tr$failed) {
        is_new <- record_full_if_better(tr)
        log_bhbo_full(tr, is_new)
      } else if (tr$failed && isTRUE(verbose)) {
        message(sprintf("  [BHBO #%d | folds %d/%d | %d/%d (%d%%) | %-13s] Failed",
                        tr$id, tr$r, k_max, used_units, budget_units, fmt_budget_pct(), tr$source))
      }
      sync_retained_models()
    }
  }

  if (r_min < k_max && isTRUE(verbose) && length(trials) > 0L) {
    p1_ok <- vapply(trials, function(t) !t$failed && is.finite(t$raw_score), logical(1L))
    n_p1_fail <- sum(!p1_ok)
    if (any(p1_ok)) {
      sc_p1 <- vapply(trials[p1_ok], function(t) t$raw_score, numeric(1L))
      fail_lbl <- if (n_p1_fail > 0L) sprintf(", %d failed", n_p1_fail) else ""
      message(sprintf("  [BHBO Phase 1 | folds %d/%d | %d/%d (%d%%)] Screened %d configs (score range %.4f..%.4f%s)",
                      r_min, k_max, used_units, budget_units, fmt_budget_pct(),
                      length(trials), min(sc_p1), max(sc_p1), fail_lbl))
    } else {
      message(sprintf("  [BHBO Phase 1 | folds %d/%d | %d/%d (%d%%)] Screened %d configs (all failed)",
                      r_min, k_max, used_units, budget_units, fmt_budget_pct(), length(trials)))
    }
  }

  # Promote top 1 (and #2 if affordable) from Phase 1 screen to full k_max
  if (r_min < k_max && length(trials) > 0L) {
    p1_fin <- which(vapply(trials, function(t) !t$failed && is.finite(t$raw_score), logical(1L)))
    if (length(p1_fin) > 0L) {
      p1_sc <- vapply(trials[p1_fin], function(t) t$raw_score, numeric(1L))
      p1_ord <- p1_fin[order(p1_sc, decreasing = TRUE)]
      promo_slots <- 1L
      p_top <- trials[[p1_ord[1L]]]
      promo_rungs <- if (identical(mode, "cv_folds")) rungs[rungs > p_top$r] else k_max
      for (r_tgt in promo_rungs) {
        if (step_cost_to(p_top, r_tgt) <= (budget_units - used_units)) {
          p_top <- advance_trial(p_top, r_tgt)
        }
      }
      trials[[p_top$id]] <- p_top
      if (isTRUE(p_top$full_eval) && !isTRUE(p_top$failed)) {
        is_new_1 <- record_full_if_better(p_top)
        log_bhbo_full(p_top, is_new_1, paste0(p_top$source, "->top1"))
      }

      if (length(p1_ord) >= 2L && (budget_units - used_units) >= (step_cost_to(trials[[p1_ord[2L]]], k_max) + k_max)) {
        p_sec <- trials[[p1_ord[2L]]]
        promo_rungs_2 <- if (identical(mode, "cv_folds")) rungs[rungs > p_sec$r] else k_max
        for (r_tgt in promo_rungs_2) {
          if (step_cost_to(p_sec, r_tgt) <= (budget_units - used_units)) {
            p_sec <- advance_trial(p_sec, r_tgt)
          }
        }
        trials[[p_sec$id]] <- p_sec
        if (isTRUE(p_sec$full_eval) && !isTRUE(p_sec$failed)) {
          is_new_2 <- record_full_if_better(p_sec)
          log_bhbo_full(p_sec, is_new_2, paste0(p_sec$source, "->top2"))
        }
        promo_slots <- 2L
      }

      if (length(p1_ord) > promo_slots) {
        for (lose_id in p1_ord[-seq_len(promo_slots)]) {
          trials[[lose_id]]$pruned <- TRUE
        }
      }
      sync_retained_models()
    }
  }

  # Phase 2 & 3: Continuous weighted-RF BO + paired fold-racing
  while (used_units < budget_units) {
    if (!is.null(bhbo_time_limit) && is.numeric(bhbo_time_limit) && is.finite(bhbo_time_limit) &&
        !is.null(inc_trial) && (proc.time()[["elapsed"]] - t_start) >= bhbo_time_limit) {
      break
    }

    rem <- budget_units - used_units
    if (r_min < k_max && rem < k_max) {
      stats_fo <- .bhbo_compute_fold_offsets(trials, k_max, inc_trial)
      paused <- which(vapply(trials, function(t) !t$failed && !t$pruned && t$r < k_max && t$r >= 1L, logical(1L)))
      if (length(paused) > 0L) {
        adj_p <- vapply(trials[paused], function(t) .bhbo_adjusted_score(t, stats_fo$offsets), numeric(1L))
        ord_p <- paused[order(adj_p, decreasing = TRUE)]
        promoted_any <- FALSE
        for (pid in ord_p) {
          tr_p <- trials[[pid]]
          need_full <- step_cost_to(tr_p, k_max)
          adj_val <- .bhbo_adjusted_score(tr_p, stats_fo$offsets)
          if (need_full > 0L && need_full <= rem && is.finite(adj_val) &&
              (is.null(inc_trial) || adj_val >= best_full_score - 0.5 * stats_fo$sigma_pair)) {
            tr_p <- advance_trial(tr_p, k_max)
            trials[[pid]] <- tr_p
            if (isTRUE(tr_p$full_eval) && !isTRUE(tr_p$failed)) {
              is_new_p <- record_full_if_better(tr_p)
              log_bhbo_full(tr_p, is_new_p, paste0(tr_p$source, "->promo"))
            }
            sync_retained_models()
            promoted_any <- TRUE
            break
          }
        }
        if (promoted_any) next
      }
      break
    }
    if (r_min >= k_max && rem < k_max) {
      break
    }

    stats_fo <- .bhbo_compute_fold_offsets(trials, k_max, inc_trial)
    best_adj <- if (!is.null(inc_trial)) best_full_score else {
      sc_all <- vapply(trials, function(t) .bhbo_adjusted_score(t, stats_fo$offsets), numeric(1L))
      if (any(is.finite(sc_all))) max(sc_all[is.finite(sc_all)]) else -Inf
    }

    prop <- .bhbo_propose_next(
      trials = trials,
      offsets = stats_fo$offsets,
      search_ps = search_ps,
      tunable_defs = tunable_defs,
      sobol_stream = sobol_stream,
      evaluated_keys = evaluated_keys,
      best_y = best_adj,
      explore_frac = explore_frac,
      progress = used_units / max(1.0, as.numeric(budget_units))
    )
    if (is.null(prop) || is.null(prop$row) || nrow(prop$row) == 0L) break

    tr <- make_trial(prop$row, prop$source)
    register_and_store(tr)

    for (r_tgt in rungs) {
      sc_cost <- step_cost_to(tr, r_tgt)
      if (sc_cost > (budget_units - used_units)) break
      tr <- advance_trial(tr, r_tgt)
      trials[[tr$id]] <- tr
      if (tr$failed) break
      if (r_tgt < k_max && .bhbo_should_prune(tr, r_tgt, k_max, inc_trial, trials, stats_fo$sigma_pair, offsets = stats_fo$offsets)) {
        tr$pruned <- TRUE
        trials[[tr$id]] <- tr
        if (verbose) {
          message(sprintf("  [BHBO #%d | folds %d/%d | %d/%d (%d%%) | %-13s] Pruned: %.4f (vs best %.4f)",
                          tr$id, r_tgt, k_max, used_units, budget_units, fmt_budget_pct(),
                          tr$source, tr$raw_score, best_full_score))
        }
        break
      }
    }

    if (tr$full_eval && !tr$failed) {
      is_new <- record_full_if_better(tr)
      log_bhbo_full(tr, is_new)
    } else if (tr$failed && isTRUE(verbose)) {
      message(sprintf("  [BHBO #%d | folds %d/%d | %d/%d (%d%%) | %-13s] Failed",
                      tr$id, tr$r, k_max, used_units, budget_units, fmt_budget_pct(), tr$source))
    } else if (!tr$pruned && tr$r > 0L && isTRUE(verbose)) {
      message(sprintf("  [BHBO #%d | folds %d/%d | %d/%d (%d%%) | %-13s] Paused: %.4f (budget limit)",
                      tr$id, tr$r, k_max, used_units, budget_units, fmt_budget_pct(), tr$source, tr$raw_score))
    }
    sync_retained_models()
  }

  # Final cleanup & history assembly
  stats_final <- .bhbo_compute_fold_offsets(trials, k_max, inc_trial)
  full_ids <- which(vapply(trials, function(t) isTRUE(t$full_eval) && !isTRUE(t$failed) && is.finite(t$raw_score), logical(1L)))
  if (is.null(inc_trial) && length(trials) > 0L) {
    fin_any <- which(vapply(trials, function(t) !isTRUE(t$failed) && is.finite(t$raw_score), logical(1L)))
    if (length(fin_any) > 0L) {
      adj_any <- vapply(trials[fin_any], function(t) .bhbo_adjusted_score(t, stats_final$offsets), numeric(1L))
      inc_trial <- trials[[fin_any[which.max(adj_any)]]]
    }
  }

  # Clean non-incumbent models except explicit retained top-k full trials
  keep_ids <- protected_ids()
  if (!is.null(inc_trial) && isTRUE(inc_trial$full_eval)) {
    keep_ids <- unique(c(keep_ids, inc_trial$id))
  }
  for (idx in seq_along(trials)) {
    if (!(trials[[idx]]$id %in% keep_ids)) {
      trials[[idx]] <- cleanup_trial_fn(trials[[idx]])
    }
  }
  if (!is.null(inc_trial) && inc_trial$id >= 1L && inc_trial$id <= length(trials)) {
    inc_trial <- trials[[inc_trial$id]]
  }

  top_k_configs <- NULL
  if (keep_top_k > 1L && length(full_ids) > 0L) {
    sel <- select_diverse_top_k(full_ids, keep_top_k, require_models = isTRUE(retain_top_k_models))
    top_k_configs <- lapply(trials[sel], function(t) {
      list(
        params = t$domain_params,
        score = t$raw_score,
        best_lambda = if (length(t$lambdas) > 0L) stats::median(t$lambdas) else NULL,
        fold_res = t$fold_res,
        res = t$res
      )
    })
  }

  hist_rows <- lapply(trials, function(t) {
    data.table::data.table(
      trial_id = t$id,
      r = t$r,
      full_eval = isTRUE(t$full_eval),
      pruned = isTRUE(t$pruned),
      score = t$raw_score,
      adj_score = .bhbo_adjusted_score(t, stats_final$offsets),
      source = t$source
    )
  })
  tune_history <- if (length(hist_rows) > 0L) {
    data.table::rbindlist(hist_rows, use.names = TRUE)
  } else {
    data.table::data.table(
      trial_id = integer(0), r = integer(0), full_eval = logical(0),
      pruned = logical(0), score = numeric(0), adj_score = numeric(0),
      source = character(0)
    )
  }

  elapsed_sec <- proc.time()[["elapsed"]] - t_start
  n_full <- length(full_ids)
  n_pruned <- sum(vapply(trials, function(t) isTRUE(t$pruned), logical(1L)))
  list(
    inc_trial = inc_trial,
    tune_history = tune_history,
    top_k_configs = top_k_configs,
    used_units = used_units,
    budget_units = budget_units,
    r_min = r_min,
    n_trials = length(trials),
    n_full = n_full,
    n_pruned = n_pruned,
    elapsed_sec = elapsed_sec
  )
}

#' Create a Tunable Evaluator from a Registered Base Model
#'
#' @description
#' Wraps an existing registered model evaluator in a hyperparameter optimization
#' loop using either Owen-scrambled Sobol Bayesian Hyperband Optimization
#' (\code{tune_strategy = "bhbo"}, default) or \pkg{mlr3mbo} (\code{"mbo"}).
#' It automatically generates a parameter space, constructs a cross-validation or
#' split-validation objective function, searches for the optimal hyperparameters,
#' and registers the tuned evaluator.
#'
#' @details
#' By default (\code{tune_strategy = "bhbo"}), tuning uses an Owen-scrambled Sobol
#' initial screen followed by a weighted random-forest surrogate optimizing
#' Expected Improvement over hybrid Sobol QMC + local trust-region candidates
#' with lossless paired outer-fold racing. Setting \code{tune_strategy = "mbo"}
#' uses \pkg{mlr3mbo} batch optimization with Sobol or LHS initialization.
#'
#' Evaluators registered via \code{make_tunable} accept several control parameters passed via \code{...}:
#' \describe{
#'   \item{\code{mbo_iters}}{Integer: Number of optimization iterations beyond the initial design (default 5). Under \code{tune_strategy = "bhbo"}, defines the total fold budget \code{(mbo_init_design + mbo_iters) * folds}.}
#'   \item{\code{mbo_init_design}}{Integer: Number of initial layout designs generated (default 8).}
#'   \item{\code{mbo_folds}}{Integer: Number of internal CV folds used for evaluation when no validation split is provided (default 3).}
#'   \item{\code{mbo_infill_opt}}{Character: Strategy for infill optimization in legacy \code{"mbo"} mode. Supported values are \code{"focussearch"} (default) and \code{"ea"} (deprecated).}
#'   \item{\code{tune_strategy}}{Character: Tuning engine, either \code{"bhbo"} (default; Owen-scrambled Sobol screening + continuous weighted random-forest BO with lossless paired fold-racing) or \code{"mbo"} (legacy \pkg{mlr3mbo} batch optimization).}
#'   \item{\code{mbo_design}}{Character: Initial space-filling design family, either \code{"sobol"} (default; Owen-scrambled Sobol sequence via \pkg{spacefillr} when available) or \code{"lhs"} (maximin Latin Hypercube).}
#'   \item{\code{bhbo_min_folds}}{Optional integer: Override for minimum starting fidelity folds in \code{"bhbo"}. When \code{NULL} (default), adapts automatically to sample size and minority class counts.}
#'   \item{\code{bhbo_budget_folds}}{Optional integer: Explicit fold-unit budget for \code{"bhbo"}. Defaults to \code{(mbo_init_design + mbo_iters) * K}.}
#'   \item{\code{bhbo_explore_frac}}{Numeric in \code{[0, 1)}: Probability of proposing a gap-filling Sobol continuation point instead of Expected Improvement (default 0.15).}
#'   \item{\code{bhbo_time_limit}}{Optional numeric: Wall-clock limit in seconds for \code{"bhbo"} once at least one full-fidelity incumbent is certified.}
#'   \item{\code{bhbo_keep_top_k}}{Integer: Number of top full-fidelity configurations retained in \code{top_k_configs} (default 1).}
#'   \item{\code{best_params}}{List: Optional list of initial parameters to seed the search.}
#' }
#'
#' @param base_model_name Character. Name of the registered base evaluator
#'   (e.g., \code{"xgboost"}, \code{"lightgbm"}).
#' @param param_ranges List. A nested list defining the parameter names, types, and bounds/values.
#'   Each parameter definition must be a list containing:
#'   \describe{
#'     \item{\code{type}}{Character: \code{"numeric"}, \code{"integer"}, or \code{"discrete"}.}
#'     \item{\code{lower}}{Numeric/Integer: Lower bound of the search space
#'       (required for \code{"numeric"} and \code{"integer"}).}
#'     \item{\code{upper}}{Numeric/Integer: Upper bound of the search space
#'       (required for \code{"numeric"} and \code{"integer"}).}
#'     \item{\code{log}}{Logical: Whether to sample on a logarithmic scale
#'       (optional for \code{"numeric"}, requires \code{lower > 0}).}
#'     \item{\code{values}}{Vector: Set of valid values (required for \code{"discrete"}).}
#'   }
#' @param tuner_name Character. The name under which to register the tuned evaluator. Defaults to
#'   \code{paste0(base_model_name, "_mbo")}.
#'
#' @return Invisibly returns \code{NULL}. Registers the tuned evaluator in the global \code{evo_evaluators} environment.
#'
#' @importFrom paradox ps p_dbl p_int p_fct generate_design_lhs
#' @importFrom bbotk ObjectiveRFun OptimInstanceBatchSingleCrit trm opt
#' @importFrom lhs maximinLHS
#' @importFrom utils modifyList
#'
#' @examples
#' \dontrun{
#' # 1. Register a simple mock evaluator
#' register_evaluator(
#'   "mock_base",
#'   train_func = function(x_train, y_train, x_val = NULL, y_val = NULL,
#'                         task = "regression", ...) {
#'     args <- list(...)
#'     val_score <- 100 - abs(args$param_a - 4.5)
#'     list(
#'       model = list(args = args, val_score = val_score),
#'       predictions = if (!is.null(x_val)) {
#'         rep(val_score, nrow(x_val))
#'       } else {
#'         NULL
#'       }
#'     )
#'   },
#'   predict_func = function(model, x_new, task, ...) {
#'     rep(model$val_score, nrow(x_new))
#'   }
#' )
#'
#' # 2. Make it tunable
#' param_ranges <- list(
#'   param_a = list(type = "numeric", lower = 1.0, upper = 8.0)
#' )
#' make_tunable("mock_base", param_ranges, tuner_name = "mock_tuned")
#'
#' # 3. Train the tuned model on mock data
#' x_train <- matrix(rnorm(20), ncol = 2)
#' colnames(x_train) <- c("x1", "x2")
#' y_train <- rnorm(10)
#' x_val <- matrix(rnorm(10), ncol = 2)
#' y_val <- rnorm(5)
#'
#' fit <- train_model(
#'   x_train, y_train, x_val = x_val, y_val = y_val,
#'   task = "regression", evaluator = "mock_tuned",
#'   mbo_iters = 3, mbo_init_design = 5, mbo_folds = 2
#' )
#' print(fit$best_params)
#' }
#' @export
make_tunable <- function(base_model_name, param_ranges, tuner_name = paste0(base_model_name, "_mbo")) {
  base_evaluator <- get_evaluator(base_model_name)
  
  # 2. Separate tunable and fixed parameters
  tunable_defs <- list()
  fixed_params <- list()
  
  for (pname in names(param_ranges)) {
    def <- param_ranges[[pname]]
    if (isFALSE(def$tunable)) {
      if (!"value" %in% names(def)) {
        stop(sprintf("Parameter '%s' is marked as not tunable (tunable=FALSE) but has no 'value'.", pname))
      }
      fixed_params[[pname]] <- def$value
    } else {
      tunable_defs[[pname]] <- def
    }
  }

  # 3. Convert tunable parameter ranges list into paradox ParamSets (domain and search space)
  make_param <- function(name, def, is_search = FALSE) {
    if (def$type == "numeric") {
      is_log <- isTRUE(def$log) || isTRUE(def$logscale)
      if (is_log) {
        if (!is.numeric(def$lower) || def$lower <= 0) {
          stop(sprintf("Parameter '%s' has log = TRUE, but lower bound must be positive (got %s).", name, as.character(def$lower)))
        }
        if (is_search) {
          paradox::p_dbl(lower = def$lower, upper = def$upper, logscale = TRUE)
        } else {
          paradox::p_dbl(lower = def$lower, upper = def$upper)
        }
      } else {
        paradox::p_dbl(lower = def$lower, upper = def$upper)
      }
    } else if (def$type == "integer") {
      paradox::p_int(lower = def$lower, upper = def$upper)
    } else if (def$type == "discrete") {
      paradox::p_fct(levels = as.character(def$values))
    } else {
      stop(sprintf("Unsupported parameter type: %s", def$type))
    }
  }

  domain_list <- lapply(names(tunable_defs), function(n) make_param(n, tunable_defs[[n]], is_search = FALSE))
  names(domain_list) <- names(tunable_defs)
  domain_ps <- do.call(paradox::ps, domain_list)

  search_list <- lapply(names(tunable_defs), function(n) make_param(n, tunable_defs[[n]], is_search = TRUE))
  names(search_list) <- names(tunable_defs)
  search_ps <- do.call(paradox::ps, search_list)

  # Maintain backwards-compatible 'ps' reference in closure environment
  ps <- domain_ps
  
  # 4. Create a dynamic training function wrapper
  tuned_train_func <- function(x_train = NULL, y_train = NULL, x_val = NULL, y_val = NULL,
                               task = "classification", threads = default_threads(), num_class = NULL,
                               metric = "default", mbo_iters = 5, mbo_init_design = 8,
                               mbo_folds = 3, mbo_infill_opt = "focussearch",
                               tune_strategy = c("bhbo", "mbo"),
                               mbo_design = c("sobol", "lhs"),
                               bhbo_min_folds = NULL,
                               bhbo_budget_folds = NULL,
                               bhbo_explore_frac = 0.15,
                               bhbo_time_limit = NULL,
                               bhbo_keep_top_k = 1L,
                               verbose = FALSE, best_params = NULL, fold_data = NULL, ...) {
    tune_strategy <- match.arg(tune_strategy)
    mbo_design <- match.arg(mbo_design)

    if (!mbo_infill_opt %in% c("focussearch", "ea")) {
      stop("mbo_infill_opt must be either 'focussearch' or 'ea'.")
    }
    if (mbo_infill_opt == "ea") {
      warning("mbo_infill_opt = 'ea' is deprecated and ignored. mlr3mbo handles infill optimisation internally.", call. = FALSE)
    }

    if (!requireNamespace("paradox", quietly = TRUE)) {
      stop("The package 'paradox' is required to use the tuned evaluator. Please install it.")
    }
    if (identical(tune_strategy, "mbo") &&
        (!requireNamespace("mlr3mbo", quietly = TRUE) || !requireNamespace("bbotk", quietly = TRUE))) {
      stop("The packages 'mlr3mbo', 'paradox', and 'bbotk' are required to use the tuned evaluator. Please install them.")
    }

    extra_args <- list(...)
    base_extra_args <- .tuner_strip_control_args(extra_args)
    want_importances <- !isFALSE(extra_args$compute_importances)
    if (is.null(fold_data) && !is.null(extra_args$fold_data)) {
      fold_data <- extra_args$fold_data
    }
    if (!is.null(extra_args$cv_folds)) {
      mbo_folds <- as.integer(extra_args$cv_folds)
    }

    use_fold_data <- !is.null(fold_data) && is.list(fold_data) && length(fold_data) > 0
    if (use_fold_data) {
      mbo_folds <- length(fold_data)
    }
    use_split <- !use_fold_data && !is.null(x_val) && !is.null(y_val)

    if (verbose) {
      metric_name <- if (is.function(metric)) "custom" else metric
      strat_lbl <- toupper(tune_strategy)
      mode_lbl <- if (use_fold_data) sprintf("global-cv-%d", mbo_folds) else if (use_split) "split" else sprintf("cv-%d", mbo_folds)
      message(sprintf("\n[%s] Starting %s Hyperparameter Tuning (Iters: %d, Strategy: %s, Design: %s, Metric: %s)...",
                      strat_lbl, base_model_name, mbo_iters, mode_lbl, mbo_design, metric_name))
    }

    if (!use_split && !use_fold_data) {
      x_train <- .sanitize_feature_matrix(x_train, threads = threads)
      folds <- stratified_kfold_ids(y_train, mbo_folds, task)
      n_tr_total <- nrow(x_train)
      cv_fold_data <- lapply(seq_len(mbo_folds), function(i) {
        idx_train <- which(folds != i)
        idx_val <- which(folds == i)
        list(
          idx_train = idx_train,
          idx_val = idx_val,
          n_total = n_tr_total,
          x_train = .slice_feature_matrix(x_train, idx_train),
          y_train = y_train[idx_train],
          x_val = .slice_feature_matrix(x_train, idx_val),
          y_val = y_train[idx_val],
          offset_args = .extract_sliced_offset_pair(base_extra_args, idx_train, idx_val, n_tr_total)
        )
      })
    }
    if (use_split) {
      x_train <- .sanitize_feature_matrix(x_train, threads = threads)
      x_val   <- .sanitize_feature_matrix(
        x_val, threads = threads,
        cat_schema = attr(x_train, "cat_schema", exact = TRUE),
        feature_names = colnames(x_train)
      )
    }

    keep_models <- isTRUE(extra_args$retain_fold_models)
    strip_shadowed_aliases <- function(params, proposal) {
      params <- .strip_shadowed_evaluator_aliases(params, names(proposal))
      params$retain_fold_models <- NULL
      params
    }
    cleanup_fold_list <- function(fl) {
      if (!is.null(fl) && !is.null(base_evaluator$cleanup_func)) {
        for (fr in fl) {
          if (!is.null(fr$model)) {
            tryCatch(base_evaluator$cleanup_func(fr$model), error = function(e) NULL)
          }
        }
      }
    }
    cleanup_trial_fn <- function(tr) {
      if (!is.null(tr$fold_res)) {
        cleanup_fold_list(tr$fold_res)
        for (k in seq_along(tr$fold_res)) {
          if (!is.null(tr$fold_res[[k]])) tr$fold_res[[k]]$model <- NULL
        }
      }
      if (!is.null(tr$res$model) && !is.null(base_evaluator$cleanup_func)) {
        tryCatch(base_evaluator$cleanup_func(tr$res$model), error = function(e) NULL)
      }
      if (!is.null(tr$res)) tr$res$model <- NULL
      tr
    }

    best_trial_cache <- new.env(parent = emptyenv())
    best_trial_cache$score <- -Inf
    best_trial_cache$worst_score <- Inf
    best_trial_cache$params <- NULL
    best_trial_cache$res <- NULL
    best_trial_cache$fold_res <- NULL
    best_trial_cache$best_iteration <- NULL
    best_trial_cache$best_lambda <- NULL
    best_trial_cache$tune_history <- NULL
    best_trial_cache$top_k_configs <- NULL

    extract_trial_lambda <- function(res) {
      lam <- if (!is.null(res$best_lambda)) res$best_lambda else if (!is.null(res$model$best_lambda)) res$model$best_lambda else NULL
      if (!is.null(lam) && is.numeric(lam) && length(lam) == 1L && is.finite(lam) && lam > 0) {
        as.numeric(lam)
      } else {
        NULL
      }
    }

    sanitize_trial_score <- function(val) {
      if (is.numeric(val) && length(val) == 1L && is.finite(val)) {
        if (val < best_trial_cache$worst_score) best_trial_cache$worst_score <- val
        return(as.numeric(val))
      }
      if (is.finite(best_trial_cache$worst_score)) {
        best_trial_cache$worst_score - max(1.0, 0.1 * abs(best_trial_cache$worst_score))
      } else {
        -1e6
      }
    }

    build_trial_params <- function(x) {
      tp <- utils::modifyList(base_extra_args, fixed_params)
      tp <- utils::modifyList(tp, x)
      tp <- strip_shadowed_aliases(tp, x)
      tp <- .tuner_strip_control_args(tp)
      tp$compute_importances <- FALSE
      tp
    }

    eval_single_cv_fold <- function(x, fold_idx, retain_model = TRUE) {
      trial_params <- build_trial_params(x)
      if (use_fold_data) {
        fd <- fold_data[[fold_idx]]
        fold_params <- .apply_offset_pair(trial_params, fd$offset_args)
        should_keep <- isTRUE(keep_models) && isTRUE(retain_model)
        if (!should_keep && is.null(fold_params$serializable)) {
          fold_params$serializable <- FALSE
        }
        res <- tryCatch(
          do.call(base_evaluator$train_func, .merge_call_args(
            list(x_train = fd$x_train, y_train = fd$y_train,
                 x_val = fd$x_val, y_val = fd$y_val,
                 task = task, threads = threads, num_class = num_class,
                 metric = metric, verbose = FALSE),
            fold_params
          )),
          error = function(e) NULL
        )
        if (is.null(res) || is.null(res$predictions)) {
          if (!is.null(res$model) && !is.null(base_evaluator$cleanup_func)) {
            tryCatch(base_evaluator$cleanup_func(res$model), error = function(e) NULL)
          }
          return(list(ok = FALSE, score = NA_real_, res = NULL, best_iteration = NULL, best_lambda = NULL))
        }
        eval_preds <- res$predictions
        eval_y_val <- fd$y_val
        tt_st_fi <- fd$tt_state
        if (!is.null(tt_st_fi)) {
          if (isTRUE(fd$use_smearing) && !is.null(res$model) && !is.null(fd$y_train_raw)) {
            tt_st_fi <- .estimate_model_train_smearing(
              tt_st_fi, base_model_name, res$model, fd$x_train,
              fd$y_train_raw, task = task, threads = threads
            )
          }
          eval_preds <- .invert_target_transform(eval_preds, tt_st_fi, use_smearing = isTRUE(fd$use_smearing))
          if (!is.null(fd$y_val_raw)) eval_y_val <- fd$y_val_raw
          res$tt_state <- tt_st_fi
        }
        sc <- compute_metric(eval_y_val, eval_preds, task, metric = metric, num_class = num_class, threads = threads)
        sc_ok <- is.numeric(sc) && length(sc) == 1L && is.finite(sc)
        res$score <- sc
        iter_val <- extract_best_iteration(res)
        res$best_iteration <- iter_val
        lam_val <- extract_trial_lambda(res)
        if (!is.null(lam_val)) res$best_lambda <- lam_val
        if (!should_keep || !sc_ok) {
          if (!is.null(base_evaluator$cleanup_func) && !is.null(res$model)) {
            tryCatch(base_evaluator$cleanup_func(res$model), error = function(e) NULL)
          }
          res$model <- NULL
        }
        if (!sc_ok) {
          return(list(ok = FALSE, score = NA_real_, res = NULL, best_iteration = iter_val, best_lambda = lam_val))
        }
        list(ok = TRUE, score = sc, res = res, best_iteration = iter_val, best_lambda = lam_val)
      } else {
        fd <- cv_fold_data[[fold_idx]]
        fold_params <- .slice_weights_and_offsets_extra_args(trial_params, fd$idx_train, fd$idx_val, fd$n_total)
        fold_params <- .apply_offset_pair(fold_params, fd$offset_args)
        if (is.null(fold_params$serializable)) {
          fold_params$serializable <- FALSE
        }
        res <- tryCatch(
          do.call(base_evaluator$train_func, .merge_call_args(
            list(x_train = fd$x_train, y_train = fd$y_train,
                 x_val = fd$x_val, y_val = fd$y_val,
                 task = task, threads = threads, num_class = num_class,
                 metric = metric, verbose = FALSE),
            fold_params
          )),
          error = function(e) NULL
        )
        if (is.null(res) || is.null(res$predictions)) {
          if (!is.null(res$model) && !is.null(base_evaluator$cleanup_func)) {
            tryCatch(base_evaluator$cleanup_func(res$model), error = function(e) NULL)
          }
          return(list(ok = FALSE, score = NA_real_, res = NULL, best_iteration = NULL, best_lambda = NULL))
        }
        iter_val <- extract_best_iteration(res)
        lam_val <- extract_trial_lambda(res)
        if (!is.null(base_evaluator$cleanup_func) && !is.null(res$model)) {
          tryCatch(base_evaluator$cleanup_func(res$model), error = function(e) NULL)
        }
        sc <- compute_metric(fd$y_val, res$predictions, task, metric = metric, num_class = num_class, threads = threads)
        sc_ok <- is.numeric(sc) && length(sc) == 1L && is.finite(sc)
        list(ok = sc_ok, score = if (sc_ok) sc else NA_real_, res = NULL, best_iteration = iter_val, best_lambda = lam_val)
      }
    }

    eval_split_fit <- function(x, active_folds = -1L, retain_model = TRUE) {
      trial_params <- build_trial_params(x)
      if (!is.null(active_folds) && active_folds > 0L && identical(base_evaluator$traits$fidelity_param, "active_folds")) {
        trial_params$active_folds <- as.integer(active_folds)
      } else if (identical(base_evaluator$traits$fidelity_param, "active_folds") && identical(as.integer(active_folds), -1L)) {
        trial_params$active_folds <- -1L
      }
      if (!isTRUE(retain_model) && is.null(trial_params$serializable)) {
        trial_params$serializable <- FALSE
      }
      res <- tryCatch(
        do.call(base_evaluator$train_func, .merge_call_args(
          list(x_train = x_train, y_train = y_train, x_val = x_val, y_val = y_val, task = task,
               threads = threads, num_class = num_class, metric = metric, verbose = FALSE),
          trial_params
        )),
        error = function(e) NULL
      )
      sc <- if (!is.null(res) && !is.null(res$predictions)) {
        compute_metric(y_val, res$predictions, task, metric = metric, num_class = num_class, threads = threads)
      } else {
        NA_real_
      }
      sc_ok <- !is.null(res) && is.numeric(sc) && length(sc) == 1L && is.finite(sc)
      if (!is.null(res)) res$score <- if (sc_ok) sc else NA_real_
      if ((!isTRUE(retain_model) || !sc_ok) && !is.null(res$model)) {
        if (!is.null(base_evaluator$cleanup_func)) {
          tryCatch(base_evaluator$cleanup_func(res$model), error = function(e) NULL)
        }
        res$model <- NULL
      }
      if (!sc_ok) {
        return(list(ok = FALSE, score = NA_real_, res = NULL))
      }
      list(ok = TRUE, score = sc, res = res)
    }

    # 4. Run optimization engine (BHBO vs legacy mlr3mbo)
    # Task-aware calibration for RealMLP classification: PyTabKit's classification LR default is 0.04
    # (vs 0.20 for regression), so cap the classification search ceiling at 0.12 (centered at ~0.035).
    eff_tunable_defs <- tunable_defs
    eff_search_ps <- search_ps
    if (identical(base_model_name, "realmlp") && task %in% c("classification", "multiclass") &&
        "realmlp_lr" %in% names(eff_tunable_defs) &&
        is.numeric(eff_tunable_defs$realmlp_lr$upper) && eff_tunable_defs$realmlp_lr$upper > 0.12 &&
        is.numeric(eff_tunable_defs$realmlp_lr$lower) && eff_tunable_defs$realmlp_lr$lower < 0.12) {
      eff_tunable_defs$realmlp_lr$upper <- 0.12
      eff_search_list <- lapply(names(eff_tunable_defs), function(n) make_param(n, eff_tunable_defs[[n]], is_search = TRUE))
      names(eff_search_list) <- names(eff_tunable_defs)
      eff_search_ps <- do.call(paradox::ps, eff_search_list)
    }

    if (identical(tune_strategy, "bhbo")) {
      fid_param <- if (!is.null(base_evaluator$traits)) base_evaluator$traits$fidelity_param else NULL
      bhbo_mode <- if (!use_split) {
        if (mbo_folds >= 2L) "cv_folds" else "single_fidelity"
      } else if (identical(fid_param, "active_folds")) {
        "param_fidelity"
      } else {
        "single_fidelity"
      }
      k_max_bhbo <- if (identical(bhbo_mode, "cv_folds")) {
        as.integer(mbo_folds)
      } else if (identical(bhbo_mode, "param_fidelity")) {
        if (!is.null(extra_args$k_folds) && is.numeric(extra_args$k_folds) && extra_args$k_folds > 0L) as.integer(extra_args$k_folds) else 5L
      } else {
        1L
      }
      n_rows_bhbo <- if (use_fold_data) {
        nrow(fold_data[[1L]]$x_train) + nrow(fold_data[[1L]]$x_val)
      } else {
        nrow(x_train)
      }
      y_all_bhbo <- if (use_fold_data) {
        c(fold_data[[1L]]$y_train, fold_data[[1L]]$y_val)
      } else {
        y_train
      }

      bhbo_score_blend_fn <- if (identical(bhbo_mode, "cv_folds")) {
        active_fd_list <- if (use_fold_data) fold_data else cv_fold_data
        n_fd <- length(active_fd_list)
        # Precompute deterministic per-fold subsample indices (<= 8000 total rows) for instant portfolio scoring
        fold_y_subs <- vector("list", n_fd)
        fold_idx_subs <- vector("list", n_fd)
        per_f_cap <- max(50L, as.integer(ceiling(8000L / max(1L, n_fd))))
        for (fi in seq_len(n_fd)) {
          fd_i <- active_fd_list[[fi]]
          yv_i <- if (!is.null(fd_i$y_val_raw)) fd_i$y_val_raw else fd_i$y_val
          n_vi <- length(yv_i)
          sub_i <- if (n_vi > per_f_cap) as.integer(round(seq.int(1L, n_vi, length.out = per_f_cap))) else seq_len(n_vi)
          fold_idx_subs[[fi]] <- sub_i
          fold_y_subs[[fi]] <- yv_i[sub_i]
        }
        function(trial_sub_list) {
          m_t <- length(trial_sub_list)
          if (m_t == 0L) return(-Inf)
          f_scores <- numeric(n_fd)
          for (fi in seq_len(n_fd)) {
            sub_i <- fold_idx_subs[[fi]]
            fd_i <- active_fd_list[[fi]]
            blend_p <- NULL
            for (ti in seq_len(m_t)) {
              fr <- trial_sub_list[[ti]]$fold_res[[fi]]
              if (is.null(fr) || is.null(fr$predictions)) return(-Inf)
              pr <- fr$predictions
              pr_s <- if (is.matrix(pr)) pr[sub_i, , drop = FALSE] else pr[sub_i]
              if (!is.null(fr$tt_state)) {
                pr_s <- .invert_target_transform(pr_s, fr$tt_state, use_smearing = isTRUE(fd_i$use_smearing))
              }
              blend_p <- if (is.null(blend_p)) pr_s else blend_p + pr_s
            }
            blend_p <- blend_p / m_t
            sc_f <- compute_metric(fold_y_subs[[fi]], blend_p, task, metric = metric, num_class = num_class, threads = threads)
            if (!is.finite(sc_f)) return(-Inf)
            f_scores[fi] <- sc_f
          }
          mean(f_scores)
        }
      } else {
        NULL
      }

      bhbo_res <- .bhbo_optimize(
        eval_fold_fn = function(dom, k) eval_single_cv_fold(dom, k, retain_model = keep_models),
        eval_split_fn = function(dom, active_folds = -1L, retain_model = TRUE) {
          eval_split_fit(dom, active_folds = active_folds, retain_model = retain_model)
        },
        cleanup_trial_fn = cleanup_trial_fn,
        search_ps = eff_search_ps,
        tunable_defs = eff_tunable_defs,
        fixed_params = fixed_params,
        mode = bhbo_mode,
        k_max = k_max_bhbo,
        n_rows_total = n_rows_bhbo,
        y_all = y_all_bhbo,
        task = task,
        mbo_init_design = mbo_init_design,
        mbo_iters = mbo_iters,
        bhbo_min_folds = bhbo_min_folds,
        bhbo_budget_folds = bhbo_budget_folds,
        bhbo_explore_frac = bhbo_explore_frac,
        bhbo_time_limit = bhbo_time_limit,
        bhbo_keep_top_k = bhbo_keep_top_k,
        mbo_design = mbo_design,
        best_params = best_params,
        seed = extra_args$seed,
        verbose = verbose,
        base_model_name = base_model_name,
        retain_top_k_models = isTRUE(keep_models),
        score_blend_fn = bhbo_score_blend_fn
      )

      best_trial_cache$tune_history <- bhbo_res$tune_history
      best_trial_cache$top_k_configs <- bhbo_res$top_k_configs
      if (!is.null(bhbo_res$inc_trial)) {
        inc_t <- bhbo_res$inc_trial
        best_hyperparams <- inc_t$domain_params
        best_trial_cache$score <- inc_t$raw_score
        best_trial_cache$params <- best_hyperparams
        if (use_fold_data && isTRUE(inc_t$full_eval) && !is.null(inc_t$fold_res)) {
          best_trial_cache$fold_res <- inc_t$fold_res
          best_trial_cache$best_lambda <- if (length(inc_t$lambdas) > 0L) stats::median(inc_t$lambdas) else NULL
        } else if (use_split && isTRUE(inc_t$full_eval) && !is.null(inc_t$res)) {
          best_trial_cache$res <- inc_t$res
          best_trial_cache$best_lambda <- extract_trial_lambda(inc_t$res)
        } else {
          best_trial_cache$best_iteration <- if (length(inc_t$best_iters) > 0L) as.integer(round(mean(inc_t$best_iters))) else NULL
          best_trial_cache$best_lambda <- if (length(inc_t$lambdas) > 0L) stats::median(inc_t$lambdas) else NULL
        }
      } else {
        best_hyperparams <- .tuner_search_row_to_domain(
          .make_sobol_stream(eff_search_ps, eff_tunable_defs, design_method = mbo_design, seed = extra_args$seed)$next_batch(1L),
          eff_search_ps, eff_tunable_defs, fixed_params
        )
      }

      if (verbose) {
        n_port <- if (!is.null(bhbo_res$top_k_configs)) length(bhbo_res$top_k_configs) else 1L
        port_lbl <- if (n_port > 1L) sprintf(" | Portfolio: top-%d configs", n_port) else ""
        best_sc_lbl <- if (!is.null(bhbo_res$inc_trial) && is.finite(bhbo_res$inc_trial$raw_score)) {
          sprintf(" | Best CV: %.5f", bhbo_res$inc_trial$raw_score)
        } else ""
        message(sprintf("[BHBO] %s complete in %.1fs (%d/%d fold-units | %d trials: %d full, %d pruned)%s%s | Params: %s",
                        base_model_name, bhbo_res$elapsed_sec, bhbo_res$used_units, bhbo_res$budget_units,
                        bhbo_res$n_trials, bhbo_res$n_full, bhbo_res$n_pruned, best_sc_lbl, port_lbl,
                        .bhbo_fmt_params(best_hyperparams, max_show = 0L)))
      }
    } else {
      # Legacy mlr3mbo optimization objective
      fn <- function(x) {
        if (use_fold_data) {
          scores <- rep(NA_real_, mbo_folds)
          trial_fold_res <- vector("list", mbo_folds)
          trial_lambdas <- numeric(0)
          trial_failed <- FALSE
          for (i in seq_len(mbo_folds)) {
            ev <- eval_single_cv_fold(x, i, retain_model = keep_models)
            if (!isTRUE(ev$ok)) {
              trial_failed <- TRUE
              break
            }
            scores[i] <- ev$score
            if (!is.null(ev$best_lambda)) trial_lambdas <- c(trial_lambdas, ev$best_lambda)
            trial_fold_res[[i]] <- ev$res
          }
          mean_score <- if (trial_failed) NA_real_ else mean(scores)
          is_new_best <- !trial_failed && is.finite(mean_score) &&
            (is.null(best_trial_cache$fold_res) || mean_score > best_trial_cache$score)
          if (is_new_best) {
            if (keep_models && !is.null(best_trial_cache$fold_res)) {
              cleanup_fold_list(best_trial_cache$fold_res)
            }
            best_trial_cache$score <- mean_score
            best_trial_cache$params <- x
            best_trial_cache$fold_res <- trial_fold_res
            best_trial_cache$best_lambda <- if (length(trial_lambdas) > 0L) stats::median(trial_lambdas) else NULL
          } else if (keep_models) {
            cleanup_fold_list(trial_fold_res)
          }
          out_score <- sanitize_trial_score(mean_score)
          if (verbose) {
            param_str <- paste0(names(x), "=", unlist(x), collapse = ", ")
            message(sprintf("  [MBO Eval] %s -> Global CV Fitness: %.4f", param_str, out_score))
          }
          return(out_score)
        } else if (use_split) {
          ev <- eval_split_fit(x, active_folds = -1L, retain_model = TRUE)
          res <- ev$res
          score <- ev$score
          if (!is.null(res) && is.finite(score) && (is.null(best_trial_cache$res) || score > best_trial_cache$score)) {
            if (!is.null(base_evaluator$cleanup_func) && !is.null(best_trial_cache$res$model)) {
              tryCatch(base_evaluator$cleanup_func(best_trial_cache$res$model), error = function(e) NULL)
            }
            best_trial_cache$score <- score
            best_trial_cache$params <- x
            best_trial_cache$res <- res
          } else if (!is.null(res$model) && !is.null(base_evaluator$cleanup_func)) {
            tryCatch(base_evaluator$cleanup_func(res$model), error = function(e) NULL)
          }
          out_score <- sanitize_trial_score(score)
          if (verbose) {
            param_str <- paste0(names(x), "=", unlist(x), collapse = ", ")
            message(sprintf("  [MBO Eval] %s -> Val Fitness: %.4f", param_str, out_score))
          }
          return(out_score)
        } else {
          scores <- rep(NA_real_, mbo_folds)
          trial_best_iters <- integer(0)
          trial_lambdas <- numeric(0)
          trial_failed <- FALSE
          for (i in seq_len(mbo_folds)) {
            ev <- eval_single_cv_fold(x, i, retain_model = FALSE)
            if (!isTRUE(ev$ok)) {
              trial_failed <- TRUE
              break
            }
            scores[i] <- ev$score
            if (!is.null(ev$best_iteration)) trial_best_iters <- c(trial_best_iters, ev$best_iteration)
            if (!is.null(ev$best_lambda)) trial_lambdas <- c(trial_lambdas, ev$best_lambda)
          }
          mean_score <- if (trial_failed) NA_real_ else mean(scores)
          if (!trial_failed && is.finite(mean_score) && mean_score > best_trial_cache$score) {
            best_trial_cache$score <- mean_score
            best_trial_cache$params <- x
            best_trial_cache$best_iteration <- if (length(trial_best_iters) > 0) as.integer(round(mean(trial_best_iters))) else NULL
            best_trial_cache$best_lambda <- if (length(trial_lambdas) > 0L) stats::median(trial_lambdas) else NULL
          }
          out_score <- sanitize_trial_score(mean_score)
          if (verbose) {
            param_str <- paste0(names(x), "=", unlist(x), collapse = ", ")
            message(sprintf("  [MBO Eval] %s -> CV Fitness: %.4f", param_str, out_score))
          }
          return(out_score)
        }
      }

      obj_fun_bbotk <- function(xs) {
        params_list <- lapply(xs, function(val) {
          if (is.factor(val)) as.character(val) else val
        })
        score <- fn(params_list)
        list(y = score)
      }

      codomain <- paradox::ps(y = paradox::p_dbl(tags = "maximize"))
      objective <- bbotk::ObjectiveRFun$new(
        fun = obj_fun_bbotk,
        domain = domain_ps,
        codomain = codomain
      )

      D <- length(domain_ps$ids())
      mbo_init_design <- max(mbo_init_design, D + 2)

      instance <- bbotk::OptimInstanceBatchSingleCrit$new(
        objective = objective,
        search_space = search_ps,
        terminator = bbotk::trm("evals", n_evals = mbo_init_design + mbo_iters)
      )

      sobol_stream <- .make_sobol_stream(search_ps, tunable_defs, design_method = mbo_design, seed = extra_args$seed)
      design <- sobol_stream$next_batch(mbo_init_design)
      seed_row <- .tuner_seed_best_params_row(best_params, tunable_defs, search_ps, design_template = design)
      if (!is.null(seed_row)) {
        if (nrow(design) > 1L) {
          design <- rbind(seed_row, design[seq_len(nrow(design) - 1L), , drop = FALSE])
        } else {
          design <- seed_row
        }
        if (verbose) {
          message("[MBO] Seeding initial design with best parameters from previous tuning.")
        }
      }

      # Deduplicate initial design rows to prevent GP (regr.km) covariance singularity
      if (nrow(design) > 1L) {
        d_keys <- vapply(seq_len(nrow(design)), function(i) .tuner_config_key(design[i, , drop = FALSE], tunable_defs), character(1L))
        keep_d <- which(!duplicated(d_keys))
        design <- design[keep_d, , drop = FALSE]
        d_keys <- d_keys[keep_d]
        repl_attempt <- 0L
        while (nrow(design) < mbo_init_design && repl_attempt < 8L) {
          repl_attempt <- repl_attempt + 1L
          extra_d <- sobol_stream$next_batch(max(4L, mbo_init_design - nrow(design)))
          if (nrow(extra_d) == 0L) break
          e_keys <- vapply(seq_len(nrow(extra_d)), function(i) .tuner_config_key(extra_d[i, , drop = FALSE], tunable_defs), character(1L))
          for (ei in seq_len(nrow(extra_d))) {
            if (!(e_keys[ei] %in% d_keys)) {
              design <- data.table::rbindlist(list(design, extra_d[ei, , drop = FALSE]), use.names = TRUE)
              d_keys <- c(d_keys, e_keys[ei])
              if (nrow(design) >= mbo_init_design) break
            }
          }
        }
      }
      seen_mbo_keys <- if (nrow(design) > 0L) {
        vapply(seq_len(nrow(design)), function(i) .tuner_config_key(design[i, , drop = FALSE], tunable_defs), character(1L))
      } else {
        character(0L)
      }

      total_target_evals <- as.integer(nrow(design) + max(0L, as.integer(mbo_iters)))
      if (total_target_evals != (mbo_init_design + mbo_iters)) {
        instance <- bbotk::OptimInstanceBatchSingleCrit$new(
          objective = objective,
          search_space = search_ps,
          terminator = bbotk::trm("evals", n_evals = max(1L, total_target_evals))
        )
      }

      if (nrow(design) > 0L) {
        instance$eval_batch(design)
      }

      eval_unseen_sobol_step <- function() {
        for (att in 1:16) {
          cand_b <- sobol_stream$next_batch(1L)
          if (nrow(cand_b) == 0L) return(FALSE)
          ck <- .tuner_config_key(cand_b, tunable_defs)
          if (!(ck %in% seen_mbo_keys)) {
            seen_mbo_keys <<- c(seen_mbo_keys, ck)
            tryCatch(instance$eval_batch(cand_b), error = function(e) NULL)
            return(TRUE)
          }
        }
        cand_b <- sobol_stream$next_batch(1L)
        if (nrow(cand_b) > 0L) {
          tryCatch(instance$eval_batch(cand_b), error = function(e) NULL)
          return(TRUE)
        }
        FALSE
      }

      # Advance via Sobol continuation while response has zero variance (constant/all-failed)
      while (nrow(instance$archive$data) < total_target_evals) {
        y_arch <- instance$archive$data$y
        y_sd_arch <- if (length(y_arch) >= 2L) stats::sd(y_arch) else NA_real_
        if (is.finite(y_sd_arch) && y_sd_arch > 1e-12) break
        if (!eval_unseen_sobol_step()) break
      }

      if (nrow(instance$archive$data) < total_target_evals) {
        tryCatch({
          optimizer <- bbotk::opt("mbo")
          surrogate <- mlr3mbo::default_surrogate(instance)
          if (inherits(surrogate, "SurrogateLearner")) {
            surrogate$learner$encapsulate(method = "none")
            if (surrogate$learner$id == "regr.km") {
              surrogate$learner$param_set$values$nugget.stability <- 1e-5
            }
          }
          optimizer$surrogate <- surrogate
          suppressWarnings(optimizer$optimize(instance))
        }, error = function(e) {
          while (nrow(instance$archive$data) < total_target_evals) {
            if (!eval_unseen_sobol_step()) break
          }
        })
      }

      raw_best <- if (!is.null(best_trial_cache$params)) {
        best_trial_cache$params
      } else if (!is.null(instance$result) && !is.null(instance$result$x_domain) && length(instance$result$x_domain) > 0L) {
        as.list(instance$result$x_domain[[1]])
      } else if (!is.null(instance$result) && nrow(instance$result) > 0L && all(domain_ps$ids() %in% names(instance$result))) {
        as.list(instance$result[1L, domain_ps$ids(), with = FALSE])
      } else {
        .tuner_search_row_to_domain(sobol_stream$next_batch(1L), search_ps, tunable_defs, fixed_params)
      }
      best_hyperparams <- .tuner_coerce_domain_params(raw_best, tunable_defs, fixed_params)

      if (verbose) {
        message(sprintf("[MBO] Optimization Complete for %s. Best parameters: %s",
                        base_model_name, paste0(names(best_hyperparams), "=", unlist(best_hyperparams), collapse = ", ")))
      }
    }

    # 5. Return cached winning trial outputs (or train on full data when no split/fold_data was used)
    if (use_fold_data) {
      if (!is.null(best_trial_cache$fold_res)) {
        all_null_imp <- all(vapply(best_trial_cache$fold_res, function(fr) is.null(fr$importances), logical(1L)))
        if (want_importances && all_null_imp && length(fold_data) >= 1L) {
          fd1 <- fold_data[[1L]]
          imp_params <- build_trial_params(best_hyperparams)
          imp_params$compute_importances <- TRUE
          if (is.null(imp_params$serializable)) {
            imp_params$serializable <- FALSE
          }
          imp_params <- .apply_offset_pair(imp_params, fd1$offset_args)
          imp_res <- tryCatch(
            do.call(base_evaluator$train_func, .merge_call_args(
              list(x_train = fd1$x_train, y_train = fd1$y_train,
                   x_val = fd1$x_val, y_val = fd1$y_val,
                   task = task, threads = threads, num_class = num_class,
                   metric = metric, verbose = FALSE),
              imp_params
            )),
            error = function(e) NULL
          )
          if (!is.null(imp_res)) {
            if (!is.null(imp_res$importances)) {
              best_trial_cache$fold_res[[1L]]$importances <- imp_res$importances
            }
            if (!is.null(base_evaluator$cleanup_func) && !is.null(imp_res$model)) {
              tryCatch(base_evaluator$cleanup_func(imp_res$model), error = function(e) NULL)
            }
          }
        }
        out <- list(
          best_params = best_hyperparams,
          fold_res = best_trial_cache$fold_res,
          score = best_trial_cache$score
        )
        if (!is.null(best_trial_cache$best_lambda)) {
          out$best_lambda <- best_trial_cache$best_lambda
        }
        if (!is.null(best_trial_cache$tune_history)) {
          out$tune_history <- best_trial_cache$tune_history
        }
        if (!is.null(best_trial_cache$top_k_configs)) {
          out$top_k_configs <- best_trial_cache$top_k_configs
        }
        return(out)
      }
      final_params <- build_trial_params(best_hyperparams)
      final_params$compute_importances <- if (want_importances) TRUE else FALSE

      fold_res <- vector("list", mbo_folds)
      for (i in seq_len(mbo_folds)) {
        fd <- fold_data[[i]]
        fold_final_params <- .apply_offset_pair(final_params, fd$offset_args)
        if (!keep_models && is.null(fold_final_params$serializable)) {
          fold_final_params$serializable <- FALSE
        }
        fr_i <- do.call(base_evaluator$train_func, .merge_call_args(
          list(x_train = fd$x_train, y_train = fd$y_train,
               x_val = fd$x_val, y_val = fd$y_val,
               task = task, threads = threads, num_class = num_class,
               metric = metric, verbose = FALSE),
          fold_final_params
        ))
        if (!is.null(fr_i) && !is.null(fr_i$predictions)) {
          eval_preds <- fr_i$predictions
          eval_y_val <- fd$y_val
          tt_st_fi <- fd$tt_state
          if (!is.null(tt_st_fi)) {
            if (isTRUE(fd$use_smearing) && !is.null(fr_i$model) && !is.null(fd$y_train_raw)) {
              tt_st_fi <- .estimate_model_train_smearing(
                tt_st_fi, base_model_name, fr_i$model, fd$x_train,
                fd$y_train_raw, task = task, threads = threads
              )
            }
            eval_preds <- .invert_target_transform(eval_preds, tt_st_fi, use_smearing = isTRUE(fd$use_smearing))
            if (!is.null(fd$y_val_raw)) eval_y_val <- fd$y_val_raw
            fr_i$tt_state <- tt_st_fi
          }
          fr_i$score <- compute_metric(eval_y_val, eval_preds, task, metric = metric, num_class = num_class, threads = threads)
        }
        if (!keep_models && !is.null(fr_i$model)) {
          if (!is.null(base_evaluator$cleanup_func)) {
            tryCatch(base_evaluator$cleanup_func(fr_i$model), error = function(e) NULL)
          }
          fr_i$model <- NULL
        }
        fold_res[[i]] <- fr_i
      }
      out <- list(
        best_params = best_hyperparams,
        fold_res = fold_res
      )
      if (!is.null(best_trial_cache$tune_history)) out$tune_history <- best_trial_cache$tune_history
      return(out)
    }

    if (use_split && !is.null(best_trial_cache$res)) {
      final_res <- best_trial_cache$res
      final_res$best_params <- best_hyperparams
      if (is.null(final_res$best_lambda) && !is.null(final_res$model$best_lambda)) {
        final_res$best_lambda <- final_res$model$best_lambda
      }
      if (!is.null(best_trial_cache$tune_history)) {
        final_res$tune_history <- best_trial_cache$tune_history
      }
      if (!is.null(best_trial_cache$top_k_configs)) {
        final_res$top_k_configs <- best_trial_cache$top_k_configs
      }
      return(final_res)
    }

    final_params <- utils::modifyList(base_extra_args, fixed_params)
    final_params <- utils::modifyList(final_params, best_hyperparams)
    final_params <- strip_shadowed_aliases(final_params, best_hyperparams)
    final_params <- .tuner_strip_control_args(final_params)
    if (!is.null(best_trial_cache$best_lambda) && is.null(final_params$lambda)) {
      final_params$lambda <- best_trial_cache$best_lambda
    }
    target_iters <- NULL
    if (!use_split && !use_fold_data && !is.null(best_trial_cache$best_iteration)) {
      avg_train_size <- mean(vapply(cv_fold_data, function(fd) nrow(fd$x_train), numeric(1)))
      target_iters <- if (.evaluator_scales_iterations(base_model_name)) {
        scale_evaluator_iterations(base_model_name, best_trial_cache$best_iteration, avg_train_size, nrow(x_train))
      } else {
        as.integer(best_trial_cache$best_iteration)
      }
      final_params <- apply_iteration_target(final_params, target_iters, base_model_name)
    }
    final_res <- do.call(base_evaluator$train_func, .merge_call_args(
      list(x_train = x_train, y_train = y_train, x_val = x_val, y_val = y_val, task = task,
           threads = threads, num_class = num_class, metric = metric, verbose = verbose),
      final_params
    ))
    if (!is.null(target_iters)) {
      final_res$best_iteration <- target_iters
    }
    if (is.null(final_res$best_lambda)) {
      if (!is.null(final_res$model$best_lambda)) {
        final_res$best_lambda <- final_res$model$best_lambda
      } else if (!is.null(best_trial_cache$best_lambda)) {
        final_res$best_lambda <- best_trial_cache$best_lambda
      }
    }
    final_res$best_params <- best_hyperparams
    if (!is.null(best_trial_cache$tune_history)) {
      final_res$tune_history <- best_trial_cache$tune_history
    }
    return(final_res)
  }
  
  # 6. Register under the new tuner name
  register_evaluator(
    name = tuner_name,
    train_func = tuned_train_func,
    predict_func = base_evaluator$predict_func,
    cleanup_func = base_evaluator$cleanup_func,
    base_evaluator = base_model_name,
    traits = if (!is.null(base_evaluator$traits)) base_evaluator$traits else list()
  )
}
