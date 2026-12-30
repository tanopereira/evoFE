# High-level competition pipeline orchestrating the Two-Phase Decoupled Strategy
# documented in ML_STRATEGY.md:
#   Stage 0: Recon, Drift Check & Target/Metric Setup
#   Stage 2: Leak-Free Multi-Evaluator Discovery (on subsampled rows when N > max_search_rows)
#   Stage 3: Unsupervised Mega-Matrix Synthesis onto 100% of train and test + View Tournament
#   Stage 4: High-Capacity 1-Gen Retraining with K-Fold Model Bagging (& Fold-Local Supervised Seeds)
#   Stage 5: Stacked Ensembling & Submission Export

#' Preset hyperparameter and budget configurations for run_competition_pipeline
#' @keywords internal
#' @noRd
.competition_preset_config <- function(preset = c("standard", "fast", "max"), overrides = list()) {
  preset <- match.arg(preset)
  cfg <- switch(preset,
    fast = list(
      islands = 2L,
      islands_per_evaluator = 1L,
      s2_gen = 2L,
      s2_pop = 4L,
      s2_mlp_gen = 2L,
      s2_mlp_pop = 3L,
      s2_nrounds = 80L,
      s2_es = 15L,
      s2_mlp_epochs = 12L,
      s2_mlp_es = 12L,
      s2_holdout = 0.0,
      s2_sd_penalty = 0.10,
      s2_complexity_penalty = NULL,
      s2_complexity_mode = "auto",
      s2_confirm_k = 0L,
      clust_cap = 2000L,
      s2_mbo_iters = 1L,
      s2_mbo_init_design = 2L,
      mbo_iters = 3L,
      mbo_init_design = 4L,
      s4_lgb_lr = 0.05,
      s4_lgb_nrounds = 600L,
      s4_lgb_es = 40L,
      s4_xgb_lr = 0.05,
      s4_xgb_nrounds = 500L,
      s4_xgb_es = 40L,
      s4_mlp_epochs = 32L,
      s4_mlp_es = 32L,
      s4_mlp_lr = -1.0,
      s4_mlp_hidden = 128L,
      s4_rf_ntrees = 150L,
      s4_rf_es = 25L,
      s2_tabweave_preset = "balanced",
      s4_tabweave_preset = "balanced",
      s3_lofo_budget = 6L,
      s3_confirm_folds = 2L,
      s4_oof_stack_features = FALSE,
      s4_multi_view = FALSE,
      s3_dae = FALSE,
      s4_pseudo_label = FALSE,
      s2b_ensemble_residual = FALSE
    ),
    standard = list(
      islands = 4L,
      islands_per_evaluator = 2L,
      s2_gen = 10L,
      s2_pop = 8L,
      s2_mlp_gen = 8L,
      s2_mlp_pop = 6L,
      s2_nrounds = 250L,
      s2_es = 25L,
      s2_mlp_epochs = 30L,
      s2_mlp_es = 30L,
      s2_holdout = 0.08,
      s2_sd_penalty = 0.15,
      s2_complexity_penalty = NULL,
      s2_complexity_mode = "auto",
      s2_confirm_k = 3L,
      clust_cap = 25000L,
      s2_mbo_iters = 3L,
      s2_mbo_init_design = 4L,
      mbo_iters = 8L,
      mbo_init_design = 6L,
      s4_lgb_lr = 0.02,
      s4_lgb_nrounds = 4000L,
      s4_lgb_es = 100L,
      s4_xgb_lr = 0.025,
      s4_xgb_nrounds = 3000L,
      s4_xgb_es = 100L,
      s4_mlp_epochs = 120L,
      s4_mlp_es = 120L,
      s4_mlp_lr = -1.0,
      s4_mlp_hidden = 256L,
      s4_rf_ntrees = 300L,
      s4_rf_es = 50L,
      s2_tabweave_preset = "balanced",
      s4_tabweave_preset = "balanced",
      s3_lofo_budget = 14L,
      s3_confirm_folds = 2L,
      s4_oof_stack_features = TRUE,
      s4_multi_view = FALSE,
      s3_dae = FALSE,
      s4_pseudo_label = FALSE,
      s2b_ensemble_residual = FALSE
    ),
    max = list(
      islands = 6L,
      islands_per_evaluator = 3L,
      s2_gen = 12L,
      s2_pop = 10L,
      s2_mlp_gen = 10L,
      s2_mlp_pop = 8L,
      s2_nrounds = 350L,
      s2_es = 30L,
      s2_mlp_epochs = 40L,
      s2_mlp_es = 40L,
      s2_holdout = 0.08,
      s2_sd_penalty = 0.20,
      s2_complexity_penalty = NULL,
      s2_complexity_mode = "auto",
      s2_confirm_k = 3L,
      clust_cap = 50000L,
      s2_mbo_iters = 5L,
      s2_mbo_init_design = 6L,
      mbo_iters = 16L,
      mbo_init_design = 8L,
      s4_lgb_lr = 0.01,
      s4_lgb_nrounds = 8000L,
      s4_lgb_es = 150L,
      s4_xgb_lr = 0.015,
      s4_xgb_nrounds = 6000L,
      s4_xgb_es = 150L,
      s4_mlp_epochs = 240L,
      s4_mlp_es = 240L,
      s4_mlp_lr = -1.0,
      s4_mlp_hidden = 384L,
      s4_rf_ntrees = 500L,
      s4_rf_es = 75L,
      s2_tabweave_preset = "balanced",
      s4_tabweave_preset = "best",
      s3_lofo_budget = 28L,
      s3_confirm_folds = 3L,
      s4_oof_stack_features = TRUE,
      s4_multi_view = TRUE,
      s3_dae = TRUE,
      s4_pseudo_label = TRUE,
      s2b_ensemble_residual = TRUE
    )
  )

  if (!is.null(overrides) && length(overrides) > 0L) {
    if (!is.list(overrides) || is.null(names(overrides)) || any(!nzchar(names(overrides)))) {
      stop("'preset_overrides' must be a named list of hyperparameter values.")
    }
    unknown <- setdiff(names(overrides), names(cfg))
    if (length(unknown) > 0L) {
      stop(sprintf(
        "Unknown preset_overrides key(s): %s. Allowed keys: %s",
        paste(unknown, collapse = ", "),
        paste(names(cfg), collapse = ", ")
      ))
    }
    for (nm in names(overrides)) {
      cfg[[nm]] <- overrides[[nm]]
    }
    # Keep early stopping patience tracking epochs unless explicitly overridden
    if ("s2_mlp_epochs" %in% names(overrides) && !"s2_mlp_es" %in% names(overrides)) {
      cfg$s2_mlp_es <- cfg$s2_mlp_epochs
    }
    if ("s4_mlp_epochs" %in% names(overrides) && !"s4_mlp_es" %in% names(overrides)) {
      cfg$s4_mlp_es <- cfg$s4_mlp_epochs
    }
  }
  cfg
}

#' Filter requested evaluators to registered backends whose packages are installed
#' @keywords internal
#' @noRd
.resolve_competition_evaluators <- function(evaluators) {
  if (!is.character(evaluators) || length(evaluators) == 0L) {
    stop("'evaluators' must be a non-empty character vector.")
  }
  evaluators <- unique(evaluators)
  pkg_map <- c(
    lightgbm = "lightgbm",
    lightgbm_rf = "lightgbm",
    glm_lgb = "lightgbm",
    xgboost = "xgboost",
    catboost = "catboost",
    keras3 = "keras3",
    lm = "glmnet",
    spline_lm = "glmnet",
    ranger = "ranger"
  )
  kept <- character(0)
  for (ev in evaluators) {
    if (!has_evaluator(ev)) {
      warning(sprintf("Evaluator '%s' is not registered in evo_evaluators; skipping.", ev))
      next
    }
    base_ev <- get_base_evaluator(ev)
    req_pkg <- unname(pkg_map[base_ev])
    if (!is.na(req_pkg) && nzchar(req_pkg) && !requireNamespace(req_pkg, quietly = TRUE)) {
      warning(sprintf("Package '%s' required for evaluator '%s' is not installed; skipping.", req_pkg, ev))
      next
    }
    kept <- c(kept, ev)
  }
  if (length(kept) == 0L) {
    stop("None of the requested 'evaluators' are available in this R installation.")
  }
  kept
}

#' Remap evaluator stage args for `evolve_features()` calls
#'
#' Translates `s` to `lm_s` because `evolve_features()` has multiple formal
#' arguments starting with `s` (`split_ratio`, `split_ids`, `seed`, `sd_penalty`,
#' `seed_genes`), so passing `s = ...` via `do.call()` fails partial matching.
#' @keywords internal
#' @noRd
.map_evaluator_args_for_evolve <- function(ev_args) {
  if (length(ev_args) == 0L) return(ev_args)
  if ("s" %in% names(ev_args)) {
    if (!("lm_s" %in% names(ev_args)) || is.null(ev_args[["lm_s"]])) {
      ev_args[["lm_s"]] <- ev_args[["s"]]
    }
    ev_args[["s"]] <- NULL
  }
  ev_args
}

#' Resolve Stage 4 multi-seed bagging count for a given evaluator
#' @keywords internal
#' @noRd
.resolve_stage4_seeds <- function(ev, base_ev, preset, stage4_seeds = NULL) {
  if (is.null(stage4_seeds)) {
    if (identical(preset, "max") && base_ev %in% c("realmlp", "tabm")) return(2L)
    return(1L)
  }
  if (is.numeric(stage4_seeds) && is.null(names(stage4_seeds)) && length(stage4_seeds) == 1L) {
    val <- as.integer(stage4_seeds)
    if (is.na(val) || val < 1L) stop("'stage4_seeds' must be a positive integer >= 1.")
    return(val)
  }
  if ((is.numeric(stage4_seeds) || is.list(stage4_seeds)) && !is.null(names(stage4_seeds))) {
    val <- if (ev %in% names(stage4_seeds)) {
      stage4_seeds[[ev]]
    } else if (base_ev %in% names(stage4_seeds)) {
      stage4_seeds[[base_ev]]
    } else if ("default" %in% names(stage4_seeds)) {
      stage4_seeds[["default"]]
    } else {
      1L
    }
    val <- as.integer(val)
    if (length(val) != 1L || is.na(val) || val < 1L) {
      stop(sprintf("Invalid 'stage4_seeds' entry for evaluator '%s'; must be an integer >= 1.", ev))
    }
    return(val)
  }
  stop("'stage4_seeds' must be NULL, a positive integer, or a named numeric vector/list per evaluator.")
}

#' Merge multiple Stage 4 seed recipes trained on identical canonical folds into one bagged recipe
#' @keywords internal
#' @noRd
.merge_multiseed_stage4_recipes <- function(seed_recs, fold_ids, task, metric, classes = NULL, threads = 1L) {
  if (length(seed_recs) <= 1L) return(seed_recs[[1L]])
  base_rec <- seed_recs[[1L]]
  n_s <- length(seed_recs)

  # Average OOF predictions across seeds (matching fold-bagged test prediction averaging)
  oofs <- lapply(seed_recs, function(r) r$best_individual$val_preds)
  ok_oofs <- !vapply(oofs, is.null, logical(1L))
  if (all(ok_oofs)) {
    avg_oof <- Reduce("+", oofs) / n_s
    if (identical(task, "multiclass") && is.matrix(avg_oof) && !is.null(classes)) {
      avg_oof <- format_multiclass_predictions(avg_oof, classes)
    }
    y_v <- base_rec$best_individual$y_val
    num_cls <- if (!is.null(classes)) length(classes) else NULL
    u_f <- sort(unique(fold_ids))
    f_mets <- vapply(u_f, function(fk) {
      idx_k <- which(fold_ids == fk)
      pk <- if (is.matrix(avg_oof)) avg_oof[idx_k, , drop = FALSE] else avg_oof[idx_k]
      sc <- tryCatch(
        if (identical(task, "multiclass")) {
          compute_metric(y_v[idx_k], pk, task = task, metric = metric, num_class = num_cls, threads = threads)
        } else {
          compute_metric(y_v[idx_k], pk, task = task, metric = metric, threads = threads)
        },
        error = function(e) NA_real_
      )
      if (length(sc) == 1L && is.finite(sc)) sc else NA_real_
    }, numeric(1L))
    fin_m <- f_mets[is.finite(f_mets)]
    new_score <- if (length(fin_m) > 0L) mean(fin_m) else base_rec$best_individual$raw_fitness
    base_rec$best_individual$val_preds <- avg_oof
    base_rec$best_individual$fold_metrics <- f_mets
    base_rec$best_individual$raw_fitness <- new_score
    base_rec$best_individual$fitness <- new_score
    base_rec$oof_preds <- avg_oof
  }

  # Concatenate all per-seed fold models (or full models wrapped as 1-fold bags when bag_folds = FALSE)
  all_fms <- list()
  for (r in seed_recs) {
    if (!is.null(r$fold_models) && length(r$fold_models) > 0L) {
      all_fms <- c(all_fms, r$fold_models)
    } else if (!is.null(r$best_model)) {
      all_fms[[length(all_fms) + 1L]] <- list(
        ind = r$best_individual,
        model = r$best_model,
        evaluator = unwrap_evaluator(r$evaluator),
        best_iteration = r$best_iteration,
        cat_schema = r$cat_schema,
        target_transform_state = r$target_transform_state,
        use_smearing = !identical(r$use_smearing, FALSE)
      )
    }
  }
  if (length(all_fms) > 0L) {
    base_rec$fold_models <- all_fms
    base_rec$bag_folds <- TRUE
  }
  if (!is.null(base_rec$island_bests) && length(base_rec$island_bests) >= 1L) {
    base_rec$island_bests[[1L]]$val_preds <- base_rec$best_individual$val_preds
    base_rec$island_bests[[1L]]$fold_metrics <- base_rec$best_individual$fold_metrics
    base_rec$island_bests[[1L]]$raw_fitness <- base_rec$best_individual$raw_fitness
    base_rec$island_bests[[1L]]$fitness <- base_rec$best_individual$fitness
    if (length(all_fms) > 0L) {
      base_rec$island_bests[[1L]]$fold_models <- all_fms
    }
  }
  base_rec$n_seeds_bagged <- n_s
  base_rec
}

#' Resolve Stage 4 tuned evaluator or fallback to untuned base
#' @keywords internal
#' @noRd
.resolve_stage4_evaluator <- function(ev, tune_stage4 = c("none", "tabarena", "mbo")) {
  .resolve_tuned_counterpart(ev, tune = tune_stage4)
}

#' Auto-select regression target transformation based on metric, skewness, and positivity
#' @keywords internal
#' @noRd
.resolve_target_transform <- function(y, task, target_transform, metric = NULL) {
  target_transform <- match.arg(target_transform, c("auto", "none", "log1p", "yeo_johnson", "rank_gauss"))
  if (task != "regression") return("none")
  if (target_transform != "auto") return(target_transform)
  y_num <- as.numeric(y[is.finite(y)])
  if (length(y_num) < 2L) return("none")
  cm <- if (!is.null(metric) && is.character(metric) && length(metric) == 1L) {
    canonical_metric_name(metric, task)
  } else {
    NULL
  }
  if (identical(cm, "qwk")) return("none")
  if (identical(cm, "rmsle")) {
    return(if (min(y_num) >= 0) "log1p" else "none")
  }
  if (length(y_num) < 20L) return("none")
  s <- stats::sd(y_num)
  if (!is.finite(s) || s < 1e-12) return("none")
  skew <- mean(((y_num - mean(y_num)) / s)^3)
  if (is.finite(skew) && skew > 1.5 && min(y_num) >= 0) "log1p" else "none"
}

#' Detect strictly constant or all-NA feature columns in a training data.table
#' @keywords internal
#' @noRd
.detect_constant_feature_cols <- function(dt, feature_cols, protected_cols = character(0)) {
  cand_cols <- setdiff(feature_cols, protected_cols)
  if (length(cand_cols) == 0L) return(character(0))
  is_const <- vapply(cand_cols, function(cn) {
    v <- dt[[cn]]
    if (is.null(v) || length(v) == 0L) return(TRUE)
    if (is.factor(v)) {
      iv <- as.integer(v)
      n_lv <- nlevels(v)
      if (n_lv == 0L) return(TRUE)
      sum(tabulate(iv[!is.na(iv)], nbins = n_lv) > 0L) <= 1L
    } else if (is.numeric(v) || is.logical(v) || inherits(v, c("Date", "POSIXt"))) {
      vn <- as.numeric(v)
      fin <- is.finite(vn)
      if (!any(fin)) return(TRUE)
      rg <- range(vn[fin])
      !is.finite(rg[1L]) || !is.finite(rg[2L]) || (rg[2L] - rg[1L]) <= 0.0
    } else {
      u <- unique(v[!is.na(v)])
      length(u) <= 1L
    }
  }, logical(1L))
  const_cols <- cand_cols[is_const]
  # Always keep at least one feature column
  if (length(const_cols) >= length(feature_cols)) {
    const_cols <- const_cols[-1L]
  }
  const_cols
}

#' Pick per-evaluator Stage 2 champion using MetaCV headroom/improvement when cross-fold
#' @keywords internal
#' @noRd
.pick_stage2_evaluator_champion <- function(ev_inds, ev_fits, ev_headroom = NULL,
                                            ev_impr = NULL, use_metacv = FALSE) {
  n_i <- length(ev_inds)
  if (n_i <= 1L) return(1L)
  if (isTRUE(use_metacv)) {
    has_hr <- !is.null(ev_headroom) && length(ev_headroom) == n_i && any(is.finite(ev_headroom))
    has_im <- !is.null(ev_impr) && length(ev_impr) == n_i && any(is.finite(ev_impr))
    if (has_hr) {
      hr_clean <- ifelse(is.finite(ev_headroom), ev_headroom, -Inf)
      im_clean <- if (has_im) ifelse(is.finite(ev_impr), ev_impr, -Inf) else rep(0.0, n_i)
      fit_clean <- ifelse(is.finite(ev_fits), ev_fits, -Inf)
      return(order(hr_clean, im_clean, fit_clean, decreasing = TRUE)[1L])
    }
    if (has_im) {
      im_clean <- ifelse(is.finite(ev_impr), ev_impr, -Inf)
      fit_clean <- ifelse(is.finite(ev_fits), ev_fits, -Inf)
      return(order(im_clean, fit_clean, decreasing = TRUE)[1L])
    }
  }
  which.max(ifelse(is.finite(ev_fits), ev_fits, -Inf))
}

#' Build evaluator-specific training arguments for Stage 2 or Stage 4
#' @keywords internal
#' @noRd
.evaluator_stage_args <- function(ev, stage, cfg, n_rows, custom_evaluator_args = NULL) {
  base_ev <- get_base_evaluator(ev)
  is_tuned <- is_tuned_evaluator(ev)
  is_tw <- .is_tabweave_evaluator(base_ev)
  is_tw_fixed_stage <- grepl("^tabweave_v0\\.[1-5]$", base_ev)
  is_glt <- .is_glt_evaluator(base_ev)
  args <- if (stage == 2L) {
    if (base_ev == "lightgbm") {
      list(
        learning_rate = 0.08,
        num_leaves = 63L,
        nrounds = cfg$s2_nrounds,
        early_stopping_rounds = cfg$s2_es
      )
    } else if (base_ev == "xgboost") {
      list(
        tree_method = "hist",
        eta = 0.08,
        max_depth = 6L,
        nrounds = cfg$s2_nrounds,
        early_stopping_rounds = cfg$s2_es
      )
    } else if (base_ev == "catboost") {
      list(
        learning_rate = 0.08,
        depth = 6L,
        nrounds = cfg$s2_nrounds,
        early_stopping_rounds = cfg$s2_es
      )
    } else if (base_ev == "realmlp") {
      bs <- if (n_rows >= 8192L) 2048L else -1L
      list(
        realmlp_epochs = cfg$s2_mlp_epochs,
        realmlp_lr = -1.0,
        # Patience == epochs: early stopping stays on (tracks best epoch) but never truncates cyclic schedule.
        early_stopping_rounds = cfg$s2_mlp_es,
        hidden_dim = min(128L, as.integer(cfg$s4_mlp_hidden)),
        batch_size = bs
      )
    } else if (base_ev == "lm") {
      list(alpha = 0.5, s = "lambda.min")
    } else if (base_ev == "glm_lgb") {
      list(
        glm_alpha = 0.5,
        glm_s = "lambda.min",
        learning_rate = 0.06,
        num_leaves = 7L,
        max_depth = 3L,
        min_data_in_leaf = 20L,
        nrounds = cfg$s2_nrounds,
        early_stopping_rounds = cfg$s2_es
      )
    } else if (base_ev == "lightgbm_rf") {
      list(
        boosting = "rf",
        bagging_freq = 1L,
        bagging_fraction = 0.80,
        feature_fraction = 0.80,
        num_leaves = 63L,
        nrounds = cfg$s2_nrounds,
        early_stopping_rounds = cfg$s2_es
      )
    } else if (base_ev == "ranger") {
      list(num.trees = 100L, save.memory = FALSE)
    } else if (base_ev == "spline_lm") {
      list(alpha = 0.5, s = "lambda.min")
    } else if (base_ev == "rff") {
      list(n_features = 256L)
    } else if (base_ev == "tabm") {
      bs <- if (n_rows >= 65536L) 512L else if (n_rows >= 8192L) 256L else -1L
      s2_n_blocks <- if (cfg$s2_mlp_epochs <= 16L || cfg$s4_mlp_hidden <= 64L) 1L else 2L
      list(
        epochs = cfg$s2_mlp_epochs,
        early_stopping_rounds = cfg$s2_mlp_es,
        d_block = 128L,
        n_blocks = s2_n_blocks,
        lr = if (bs >= 256L) 0.003 else 0.002,
        batch_size = bs
      )
    } else if (is_tw) {
      tw_s2_preset <- if (!is.null(cfg$s2_tabweave_preset) && nzchar(cfg$s2_tabweave_preset)) {
        as.character(cfg$s2_tabweave_preset)[1L]
      } else {
        "balanced"
      }
      tw_s2 <- list(
        serializable = FALSE,
        preset = tw_s2_preset
      )
      if (!is_tw_fixed_stage) {
        tw_s2$tabweave_stage <- 5L
      }
      tw_s2
    } else if (is_glt) {
      glt_s2_preset <- if (!is.null(cfg$s2_tabweave_preset) && nzchar(cfg$s2_tabweave_preset)) {
        as.character(cfg$s2_tabweave_preset)[1L]
      } else {
        "balanced"
      }
      list(
        serializable = FALSE,
        preset = glt_s2_preset
      )
    } else {
      list(nrounds = cfg$s2_nrounds, early_stopping_rounds = cfg$s2_es)
    }
  } else {
    # Stage 4 high-capacity retraining
    if (is_tuned) {
      mbo_it <- if (!is.null(cfg$mbo_iters)) as.integer(cfg$mbo_iters) else 10L
      mbo_id <- if (!is.null(cfg$mbo_init_design)) as.integer(cfg$mbo_init_design) else 8L
      if (base_ev == "lightgbm") {
        list(
          learning_rate = cfg$s4_lgb_lr,
          nrounds = cfg$s4_lgb_nrounds,
          early_stopping_rounds = cfg$s4_lgb_es,
          bagging_freq = 1L,
          mbo_iters = mbo_it,
          mbo_init_design = mbo_id
        )
      } else if (base_ev == "xgboost") {
        xgb_args <- list(
          tree_method = "hist",
          nrounds = cfg$s4_xgb_nrounds,
          early_stopping_rounds = cfg$s4_xgb_es,
          mbo_iters = mbo_it,
          mbo_init_design = mbo_id
        )
        if (!identical(ev, "xgboost_mbo")) {
          xgb_args$eta <- cfg$s4_xgb_lr
        }
        xgb_args
      } else if (base_ev == "catboost") {
        list(
          learning_rate = cfg$s4_xgb_lr,
          nrounds = cfg$s4_xgb_nrounds,
          early_stopping_rounds = cfg$s4_xgb_es,
          mbo_iters = mbo_it,
          mbo_init_design = mbo_id
        )
      } else if (base_ev == "realmlp") {
        bs <- if (n_rows >= 8192L) 2048L else -1L
        list(
          epochs = cfg$s4_mlp_epochs,
          early_stopping_rounds = cfg$s4_mlp_es,
          batch_size = bs,
          mbo_iters = mbo_it,
          mbo_init_design = mbo_id
        )
      } else if (base_ev == "lm") {
        list(
          alpha = 0.5,
          s = "lambda.min",
          mbo_iters = mbo_it,
          mbo_init_design = mbo_id
        )
      } else if (base_ev == "glm_lgb") {
        list(
          glm_alpha = 0.5,
          glm_s = "lambda.min",
          learning_rate = cfg$s4_lgb_lr,
          num_leaves = 7L,
          max_depth = 3L,
          min_data_in_leaf = 20L,
          nrounds = cfg$s4_lgb_nrounds,
          early_stopping_rounds = cfg$s4_lgb_es,
          mbo_iters = mbo_it,
          mbo_init_design = mbo_id
        )
      } else if (base_ev == "lightgbm_rf") {
        list(
          boosting = "rf",
          bagging_freq = 1L,
          bagging_fraction = 0.80,
          feature_fraction = 0.80,
          nrounds = cfg$s4_rf_ntrees,
          early_stopping_rounds = cfg$s4_rf_es,
          mbo_iters = mbo_it,
          mbo_init_design = mbo_id
        )
      } else if (base_ev == "ranger") {
        list(
          num.trees = 300L,
          save.memory = FALSE,
          mbo_iters = mbo_it,
          mbo_init_design = mbo_id
        )
      } else if (base_ev == "spline_lm") {
        list(
          alpha = 0.5,
          s = "lambda.min",
          mbo_iters = mbo_it,
          mbo_init_design = mbo_id
        )
      } else if (base_ev == "rff") {
        list(
          n_features = 512L,
          mbo_iters = mbo_it,
          mbo_init_design = mbo_id
        )
      } else if (base_ev == "tabm") {
        bs <- if (n_rows >= 65536L) 512L else if (n_rows >= 8192L) 256L else -1L
        s4_es <- if (cfg$s4_mlp_es < cfg$s4_mlp_epochs) {
          as.integer(cfg$s4_mlp_es)
        } else {
          min(as.integer(cfg$s4_mlp_es), max(24L, as.integer(ceiling(cfg$s4_mlp_epochs * 0.25))))
        }
        list(
          epochs = cfg$s4_mlp_epochs,
          early_stopping_rounds = s4_es,
          batch_size = bs,
          mbo_iters = mbo_it,
          mbo_init_design = mbo_id
        )
      } else if (is_tw) {
        tw_s4_preset <- if (!is.null(cfg$s4_tabweave_preset) && nzchar(cfg$s4_tabweave_preset)) {
          as.character(cfg$s4_tabweave_preset)[1L]
        } else {
          "balanced"
        }
        tw_s4_tuned <- list(
          preset = tw_s4_preset,
          mbo_iters = mbo_it,
          mbo_init_design = mbo_id
        )
        if (!is_tw_fixed_stage) {
          tw_s4_tuned$tabweave_stage <- 5L
        }
        tw_s4_tuned
      } else if (is_glt) {
        glt_s4_preset <- if (!is.null(cfg$s4_tabweave_preset) && nzchar(cfg$s4_tabweave_preset)) {
          as.character(cfg$s4_tabweave_preset)[1L]
        } else {
          "balanced"
        }
        list(
          preset = glt_s4_preset,
          mbo_iters = mbo_it,
          mbo_init_design = mbo_id
        )
      } else {
        list(
          learning_rate = cfg$s4_lgb_lr,
          nrounds = cfg$s4_lgb_nrounds,
          early_stopping_rounds = cfg$s4_lgb_es,
          mbo_iters = mbo_it,
          mbo_init_design = mbo_id
        )
      }
    } else {
      if (base_ev == "lightgbm") {
        list(
          learning_rate = cfg$s4_lgb_lr,
          num_leaves = 63L,
          feature_fraction = 0.75,
          bagging_fraction = 0.80,
          bagging_freq = 1L,
          lambda_l1 = 0.5,
          lambda_l2 = 2.0,
          nrounds = cfg$s4_lgb_nrounds,
          early_stopping_rounds = cfg$s4_lgb_es
        )
      } else if (base_ev == "xgboost") {
        list(
          tree_method = "hist",
          eta = cfg$s4_xgb_lr,
          max_depth = 6L,
          subsample = 0.80,
          colsample_bytree = 0.75,
          lambda = 2.0,
          nrounds = cfg$s4_xgb_nrounds,
          early_stopping_rounds = cfg$s4_xgb_es
        )
      } else if (base_ev == "catboost") {
        list(
          learning_rate = cfg$s4_xgb_lr,
          depth = 6L,
          subsample = 0.80,
          rsm = 0.75,
          l2_leaf_reg = 3.0,
          nrounds = cfg$s4_xgb_nrounds,
          early_stopping_rounds = cfg$s4_xgb_es
        )
      } else if (base_ev == "realmlp") {
        bs <- if (n_rows >= 8192L) 2048L else -1L
        list(
          epochs = cfg$s4_mlp_epochs,
          lr = cfg$s4_mlp_lr,
          # Patience == epochs: early stopping stays on (tracks best epoch) but never truncates cyclic schedule.
          early_stopping_rounds = cfg$s4_mlp_es,
          hidden_dim = cfg$s4_mlp_hidden,
          batch_size = bs
        )
      } else if (base_ev == "lm") {
        list(
          alpha = 0.5,
          s = "lambda.min"
        )
      } else if (base_ev == "glm_lgb") {
        list(
          glm_alpha = 0.5,
          glm_s = "lambda.min",
          learning_rate = cfg$s4_lgb_lr,
          num_leaves = 7L,
          max_depth = 3L,
          min_data_in_leaf = 20L,
          nrounds = cfg$s4_lgb_nrounds,
          early_stopping_rounds = cfg$s4_lgb_es
        )
      } else if (base_ev == "lightgbm_rf") {
        list(
          boosting = "rf",
          bagging_freq = 1L,
          bagging_fraction = 0.80,
          feature_fraction = 0.80,
          num_leaves = 63L,
          nrounds = cfg$s4_rf_ntrees,
          early_stopping_rounds = cfg$s4_rf_es
        )
      } else if (base_ev == "ranger") {
        list(
          num.trees = 300L,
          save.memory = FALSE
        )
      } else if (base_ev == "spline_lm") {
        list(
          alpha = 0.5,
          s = "lambda.min"
        )
      } else if (base_ev == "rff") {
        list(
          n_features = 512L
        )
      } else if (base_ev == "tabm") {
        bs <- if (n_rows >= 65536L) 512L else if (n_rows >= 8192L) 256L else -1L
        s4_es <- if (cfg$s4_mlp_es < cfg$s4_mlp_epochs) {
          as.integer(cfg$s4_mlp_es)
        } else {
          min(as.integer(cfg$s4_mlp_es), max(24L, as.integer(ceiling(cfg$s4_mlp_epochs * 0.25))))
        }
        list(
          epochs = cfg$s4_mlp_epochs,
          early_stopping_rounds = s4_es,
          d_block = as.integer(cfg$s4_mlp_hidden),
          n_blocks = 2L,
          lr = if (bs >= 256L) 0.003 else 0.002,
          batch_size = bs
        )
      } else if (is_tw) {
        tw_s4_preset <- if (!is.null(cfg$s4_tabweave_preset) && nzchar(cfg$s4_tabweave_preset)) {
          as.character(cfg$s4_tabweave_preset)[1L]
        } else {
          "balanced"
        }
        if (is_tw_fixed_stage) {
          list(preset = tw_s4_preset)
        } else {
          list(tabweave_stage = 5L, preset = tw_s4_preset)
        }
      } else if (is_glt) {
        glt_s4_preset <- if (!is.null(cfg$s4_tabweave_preset) && nzchar(cfg$s4_tabweave_preset)) {
          as.character(cfg$s4_tabweave_preset)[1L]
        } else {
          "balanced"
        }
        list(preset = glt_s4_preset)
      } else {
        list(nrounds = cfg$s4_xgb_nrounds, early_stopping_rounds = cfg$s4_xgb_es)
      }
    }
  }

  if (stage == 4L && is.null(args$compute_importances)) {
    args$compute_importances <- FALSE
  }

  if (stage == 2L && is_tuned) {
    s2_it <- if (!is.null(cfg$s2_mbo_iters)) as.integer(cfg$s2_mbo_iters) else 2L
    s2_id <- if (!is.null(cfg$s2_mbo_init_design)) as.integer(cfg$s2_mbo_init_design) else 3L
    if (base_ev %in% c("realmlp", "tabm")) {
      args$mbo_iters <- max(1L, as.integer(ceiling(s2_it * 0.7)))
      args$mbo_init_design <- max(2L, as.integer(ceiling(s2_id * 0.75)))
    } else {
      args$mbo_iters <- s2_it
      args$mbo_init_design <- s2_id
    }
  }

  if (!is.null(custom_evaluator_args) && is.list(custom_evaluator_args) && length(custom_evaluator_args) > 0L) {
    stage_key <- paste0("stage", stage)
    custom_keys <- character(0L)

    # 1. Global / top-level arguments (not keyed by evaluator or stage)
    section_keys <- c(
      "stage2", "stage4",
      "lightgbm", "lightgbm_rf", "glm_lgb", "xgboost", "realmlp", "catboost",
      "lm", "spline_lm", "rff", "ranger", "tabm", "glt",
      "tabweave", "tabweave_v0.1", "tabweave_v0.2", "tabweave_v0.3",
      "tabweave_v0.4", "tabweave_v0.5"
    )
    for (k in names(custom_evaluator_args)) {
      if (!k %in% section_keys && !has_evaluator(k)) {
        args[[k]] <- custom_evaluator_args[[k]]
        custom_keys <- c(custom_keys, k)
      }
    }

    # 2. Model-keyed arguments: evaluator_args[[ev]] or evaluator_args[[base_ev]]
    ev_custom <- if (ev %in% names(custom_evaluator_args)) {
      custom_evaluator_args[[ev]]
    } else if (base_ev %in% names(custom_evaluator_args)) {
      custom_evaluator_args[[base_ev]]
    } else {
      NULL
    }
    if (is.list(ev_custom)) {
      for (k in names(ev_custom)) {
        if (k %in% c("stage2", "stage4")) {
          if (k == stage_key && is.list(ev_custom[[k]])) {
            for (sub_k in names(ev_custom[[k]])) {
              args[[sub_k]] <- ev_custom[[k]][[sub_k]]
              custom_keys <- c(custom_keys, sub_k)
            }
          }
        } else {
          args[[k]] <- ev_custom[[k]]
          custom_keys <- c(custom_keys, k)
        }
      }
    }

    # 3. Stage-keyed arguments: evaluator_args[[stage_key]][[ev]] or evaluator_args[[stage_key]][[base_ev]]
    if (stage_key %in% names(custom_evaluator_args) && is.list(custom_evaluator_args[[stage_key]])) {
      st_custom <- custom_evaluator_args[[stage_key]]
      st_ev_custom <- if (ev %in% names(st_custom)) {
        st_custom[[ev]]
      } else if (base_ev %in% names(st_custom)) {
        st_custom[[base_ev]]
      } else {
        NULL
      }
      if (is.list(st_ev_custom)) {
        for (k in names(st_ev_custom)) {
          args[[k]] <- st_ev_custom[[k]]
          custom_keys <- c(custom_keys, k)
        }
      }
    }

    # Clear shadowed internal defaults when caller explicitly supplied a counterpart alias
    args <- .strip_shadowed_evaluator_aliases(args, custom_keys)
  }

  args
}

#' Prune Heavy Internal Caches from Stage Recipes While Preserving Documented Fields
#' @keywords internal
#' @noRd
.prune_stage_recipes <- function(recipes) {
  if (is.null(recipes) || !is.list(recipes)) return(recipes)
  for (i in seq_along(recipes)) {
    r <- recipes[[i]]
    if (inherits(r, "evo_recipe")) {
      r$history <- NULL
      r$fold_models <- NULL
      r$alignment_cache <- NULL
      if (!is.null(r$island_bests) && is.list(r$island_bests)) {
        for (k in seq_along(r$island_bests)) {
          if (is.list(r$island_bests[[k]])) {
            r$island_bests[[k]]$fold_models <- NULL
          }
        }
      }
      recipes[[i]] <- r
    }
  }
  recipes
}

#' Split an individual's genes into untainted unsupervised genes and unfitted supervised seed genes
#' @keywords internal
#' @noRd
.split_individual_tainted_genes <- function(ind) {
  if (is.null(ind) || length(ind$genes) == 0L) {
    return(list(
      unsup_ind = ind,
      sup_genes = list(),
      sup_output_cols = character(0),
      sup_input_cols = character(0)
    ))
  }
  clf <- .classify_tainted_genes(ind$genes)
  unsup_genes <- list()
  sup_genes <- list()
  sup_input_cols <- character(0)

  for (i in seq_along(ind$genes)) {
    g <- ind$genes[[i]]
    if (clf$tainted[i]) {
      sup_input_cols <- c(sup_input_cols, setdiff(g$input_cols, clf$tainted_cols))
      g_clean <- g
      g_clean$state <- NULL
      sup_genes <- c(sup_genes, list(g_clean))
    } else {
      unsup_genes <- c(unsup_genes, list(g))
    }
  }
  tainted_cols <- clf$tainted_cols

  sup_input_cols <- unique(sup_input_cols)
  unsup_ind <- ind
  unsup_ind$genes <- unsup_genes
  if (length(sup_input_cols) > 0L) {
    if (!is.null(unsup_ind$all_numeric_cols)) {
      unsup_ind$numeric_cols <- unique(c(unsup_ind$numeric_cols, intersect(sup_input_cols, unsup_ind$all_numeric_cols)))
    }
    if (!is.null(unsup_ind$all_categorical_cols)) {
      unsup_ind$categorical_cols <- unique(c(unsup_ind$categorical_cols, intersect(sup_input_cols, unsup_ind$all_categorical_cols)))
    }
    if (!is.null(unsup_ind$all_datetime_cols)) {
      unsup_ind$datetime_cols <- unique(c(unsup_ind$datetime_cols, intersect(sup_input_cols, unsup_ind$all_datetime_cols)))
    }
  }

  list(
    unsup_ind = unsup_ind,
    sup_genes = sup_genes,
    sup_output_cols = unique(tainted_cols),
    sup_input_cols = sup_input_cols
  )
}

#' Extract Stage 3 feature columns originating from a given Stage 2 recipe
#' @keywords internal
#' @noRd
.extract_recipe_view_cols <- function(ev, stage2_recipes, scout_ens, available_cols) {
  cols <- character(0)
  rec <- stage2_recipes[[ev]]
  if (!is.null(rec) && !is.null(rec$best_individual)) {
    cols <- c(cols, extract_individual_features(rec$best_individual, target_col = rec$target_col, unique = TRUE))
  }
  if (!is.null(rec) && !is.null(rec$island_bests) && is.list(rec$island_bests)) {
    for (ind_i in rec$island_bests) {
      if (!is.null(ind_i)) {
        cols <- c(cols, extract_individual_features(ind_i, target_col = rec$target_col, unique = TRUE))
      }
    }
  }
  if (!is.null(scout_ens) && is.list(scout_ens$active_recipes)) {
    prefix <- paste0(ev, "_island_")
    for (nm in names(scout_ens$active_recipes)) {
      if (identical(nm, ev) || startsWith(nm, prefix)) {
        cols <- c(cols, extract_individual_features(scout_ens$active_recipes[[nm]], target_col = scout_ens$target_col, unique = TRUE))
      }
    }
  }
  cols <- intersect(available_cols, unique(cols))
  if (length(cols) == 0L) available_cols else cols
}

#' Compute a deterministic subsampled Pearson correlation matrix for numeric columns
#'
#' Strictly unsupervised (zero target access, zero RNG draws). Shared across
#' Stage 3 hygiene deduplication and Stage 3 pairwise collinearity / LOFO prioritization.
#' @keywords internal
#' @noRd
.compute_subsampled_cor_matrix <- function(dt, num_cols, max_rows = 20000L, max_cols = 1500L) {
  p_num <- length(num_cols)
  n_tr <- nrow(dt)
  if (p_num < 2L || p_num > max_cols || n_tr < 5L) {
    return(NULL)
  }
  sub_idx <- if (n_tr > max_rows) {
    as.integer(round(seq.int(1L, n_tr, length.out = max_rows)))
  } else {
    seq_len(n_tr)
  }
  n_sub <- length(sub_idx)
  Z <- matrix(0.0, nrow = n_sub, ncol = p_num)
  valid_sd <- logical(p_num)
  for (j in seq_len(p_num)) {
    v <- as.numeric(dt[[num_cols[j]]][sub_idx])
    fin <- is.finite(v)
    if (sum(fin) >= 3L) {
      mu <- mean(v[fin])
      v[!fin] <- mu
      s <- stats::sd(v)
      if (is.finite(s) && s > 1e-12) {
        Z[, j] <- (v - mu) / s
        valid_sd[j] <- TRUE
      }
    }
  }
  if (sum(valid_sd) < 2L) {
    return(NULL)
  }
  cmat <- crossprod(Z) / max(1.0, as.numeric(n_sub - 1L))
  dimnames(cmat) <- list(num_cols, num_cols)
  names(valid_sd) <- num_cols
  list(cor = cmat, valid = valid_sd, cols = num_cols)
}

#' Prune constant, all-NA, and near-duplicate engineered columns from Stage 3 Mega-Matrix
#'
#' Strictly unsupervised (never touches target_col) and never drops protected raw,
#' group, time, or supervised-input columns.
#' @keywords internal
#' @noRd
.prune_mega_matrix_hygiene <- function(train_mega, test_mega,
                                       protected_cols = character(0),
                                       target_col = NULL,
                                       cor_threshold = 0.9995,
                                       max_rows = 20000L) {
  all_feats <- setdiff(names(train_mega), target_col)
  eng_cols <- setdiff(all_feats, protected_cols)
  if (length(eng_cols) == 0L) {
    return(list(
      train_mega = train_mega,
      test_mega = test_mega,
      dropped_const = character(0),
      dropped_collinear = character(0)
    ))
  }

  # 1. Constant / all-NA in train or all-NA in test (engineered columns only)
  drop_const <- .detect_constant_feature_cols(train_mega, all_feats, protected_cols = protected_cols)
  rem_eng <- setdiff(eng_cols, drop_const)
  if (length(rem_eng) > 0L && nrow(test_mega) > 0L) {
    all_na_test <- vapply(rem_eng, function(cn) {
      v <- test_mega[[cn]]
      if (is.null(v)) return(TRUE)
      if (is.numeric(v)) !any(is.finite(v)) else all(is.na(v))
    }, logical(1L))
    drop_const <- unique(c(drop_const, rem_eng[all_na_test]))
  }

  # 2. Exact / near-duplicate numeric engineered columns (|r| >= cor_threshold)
  surv_feats <- setdiff(all_feats, drop_const)
  surv_eng <- setdiff(surv_feats, protected_cols)
  drop_collinear <- character(0)

  if (length(surv_eng) > 0L && nrow(train_mega) >= 5L) {
    is_num_f <- vapply(surv_feats, function(cn) {
      v <- train_mega[[cn]]
      is.numeric(v) && !.is_datetime_col(v)
    }, logical(1L))
    num_feats <- surv_feats[is_num_f]
    # Order protected/raw first, then engineered by shorter name so raw & simpler forms survive
    prot_num <- intersect(protected_cols, num_feats)
    eng_num <- setdiff(num_feats, prot_num)
    if (length(eng_num) > 0L) {
      eng_num <- eng_num[order(nchar(eng_num), eng_num)]
      ord_num <- c(prot_num, eng_num)
      cor_info <- .compute_subsampled_cor_matrix(train_mega, ord_num, max_rows = max_rows, max_cols = 1500L)
      if (!is.null(cor_info)) {
        cmat <- cor_info$cor
        valid_sd <- unname(cor_info$valid)
        p_num <- length(ord_num)
        n_prot <- length(prot_num)
        kept_flag <- rep(TRUE, p_num)
        for (j in seq.int(n_prot + 1L, p_num)) {
          if (!valid_sd[j]) next
          prev_kept <- which(kept_flag[seq_len(j - 1L)] & valid_sd[seq_len(j - 1L)])
          if (length(prev_kept) > 0L && any(abs(cmat[prev_kept, j]) >= cor_threshold)) {
            kept_flag[j] <- FALSE
          }
        }
        drop_collinear <- ord_num[seq.int(n_prot + 1L, p_num)][!kept_flag[seq.int(n_prot + 1L, p_num)]]
      }
    }
  }

  drop_all <- unique(c(drop_const, drop_collinear))
  if (length(drop_all) > 0L && length(drop_all) < length(all_feats)) {
    keep_tr <- setdiff(names(train_mega), drop_all)
    keep_te <- setdiff(names(test_mega), drop_all)
    train_mega <- train_mega[, keep_tr, with = FALSE]
    test_mega <- test_mega[, keep_te, with = FALSE]
  } else {
    drop_const <- character(0)
    drop_collinear <- character(0)
  }

  list(
    train_mega = train_mega,
    test_mega = test_mega,
    dropped_const = drop_const,
    dropped_collinear = drop_collinear
  )
}

#' Map Stage 3 engineered column names to their canonical multi-component gene sibling key
#' @keywords internal
#' @noRd
.extract_stage3_sibling_map <- function(stage2_recipes, scout_ens) {
  sib_map <- character(0L)
  collect_ind <- function(ind) {
    if (is.null(ind) || is.null(ind$genes) || length(ind$genes) == 0L) return(NULL)
    for (g in ind$genes) {
      if (!is.null(g$output_col) && nzchar(g$output_col) && !(g$output_col %in% names(sib_map))) {
        sib_map[[g$output_col]] <<- .gene_sibling_key(g)
      }
    }
    NULL
  }
  if (is.list(stage2_recipes)) {
    for (rec in stage2_recipes) {
      if (is.list(rec)) {
        collect_ind(rec$best_individual)
        if (is.list(rec$island_bests)) {
          for (ind_i in rec$island_bests) collect_ind(ind_i)
        }
      }
    }
  }
  if (is.list(scout_ens) && is.list(scout_ens$active_recipes)) {
    for (ind_i in scout_ens$active_recipes) collect_ind(ind_i)
  }
  sib_map
}

#' Prioritize engineered feature blocks for Stage 3 adaptive LOFO & pairwise redundancy pruning
#'
#' Groups multi-component sibling genes into coherent ablation blocks and orders
#' candidates so collinear/redundant engineered blocks, top-importance train-overfit
#' impostor probes, and low-importance / cross-evaluator blocks are tested within budget.
#' @keywords internal
#' @noRd
.build_stage3_lofo_blocks <- function(eng_cols, sibling_map = character(0L),
                                      imp_vec = NULL, own_cols = character(0L),
                                      raw_cols = character(0L), cur_cols = character(0L),
                                      cor_info = NULL, cor_flag = 0.92, budget = 12L) {
  if (length(eng_cols) == 0L || budget <= 0L) return(list())

  # Group engineered columns by sibling gene key so multi-component transforms ablate coherently
  b_keys <- vapply(eng_cols, function(cn) {
    if (cn %in% names(sibling_map)) sibling_map[[cn]] else cn
  }, character(1L))
  u_keys <- unique(b_keys)
  blocks <- lapply(u_keys, function(k) eng_cols[b_keys == k])
  n_b <- length(blocks)
  if (n_b == 0L) return(list())

  # Normalize importances cleanly
  imp_norm <- stats::setNames(rep(0.0, length(cur_cols)), cur_cols)
  if (!is.null(imp_vec) && length(imp_vec) > 0L) {
    hit <- intersect(names(imp_vec), cur_cols)
    if (length(hit) > 0L) {
      vals <- pmax(0.0, as.numeric(imp_vec[hit]))
      vals[!is.finite(vals)] <- 0.0
      s_v <- sum(vals)
      if (s_v > 0.0) imp_norm[hit] <- vals / s_v
    }
  }

  has_cor <- !is.null(cor_info) && !is.null(cor_info$cor)
  cor_cols <- if (has_cor) intersect(cur_cols, cor_info$cols[cor_info$valid]) else character(0L)

  block_imp <- numeric(n_b)
  is_redundant <- logical(n_b)
  is_cross <- logical(n_b)
  widths <- integer(n_b)

  for (i in seq_len(n_b)) {
    blk <- blocks[[i]]
    widths[i] <- length(blk)
    block_imp[i] <- mean(imp_norm[blk])
    is_cross[i] <- !any(blk %in% own_cols)

    if (has_cor && length(cor_cols) >= 2L) {
      blk_cor <- intersect(blk, cor_cols)
      other_cor <- setdiff(cor_cols, blk)
      if (length(blk_cor) > 0L && length(other_cor) > 0L) {
        sub_c <- abs(cor_info$cor[blk_cor, other_cor, drop = FALSE])
        for (r_i in seq_along(blk_cor)) {
          cn_r <- blk_cor[r_i]
          hits_o <- other_cor[sub_c[r_i, ] >= cor_flag]
          if (length(hits_o) > 0L) {
            # Flag redundant if strongly correlated with a raw col or a higher-importance kept col
            if (any(hits_o %in% raw_cols) || any(imp_norm[hits_o] >= imp_norm[[cn_r]])) {
              is_redundant[i] <- TRUE
              break
            }
          }
        }
      }
    }
  }

  # Build prioritized queue up to budget:
  #   1) Redundant/collinear blocks (lowest importance first)
  #   2) Reserve up to 2 probes for top-importance engineered blocks ("impostor" overfit guard)
  #   3) Remaining blocks ordered by cross-evaluator first, then lowest importance, then wider block
  chosen <- integer(0L)
  red_idx <- which(is_redundant)
  if (length(red_idx) > 0L) {
    red_idx <- red_idx[order(block_imp[red_idx], -widths[red_idx])]
    chosen <- c(chosen, red_idx)
  }

  n_impostor <- if (budget >= 6L && n_b >= 4L) min(2L, as.integer(budget %/% 4L)) else 0L
  if (n_impostor > 0L) {
    rem_imp <- setdiff(seq_len(n_b), chosen)
    rem_pos <- rem_imp[block_imp[rem_imp] > 0.0]
    if (length(rem_pos) > 0L) {
      top_imp_idx <- rem_pos[order(-block_imp[rem_pos], -widths[rem_pos])]
      chosen <- c(chosen, top_imp_idx[seq_len(min(n_impostor, length(top_imp_idx)))])
    }
  }

  rem_all <- setdiff(seq_len(n_b), chosen)
  if (length(rem_all) > 0L) {
    rem_all <- rem_all[order(!is_cross[rem_all], block_imp[rem_all], -widths[rem_all])]
    chosen <- c(chosen, rem_all)
  }

  if (length(chosen) > budget) {
    chosen <- chosen[seq_len(budget)]
  }
  blocks[chosen]
}

#' Run a fast two-stage adaptive view tournament per evaluator across raw, own, full, and pruned mega-matrix views
#' @keywords internal
#' @noRd
.select_stage3_views <- function(train_mega, stage2_recipes, scout_ens, active_evaluators,
                                 target_col, task, metric, cv_folds, cv_strategy,
                                 group_col, time_col, max_search_rows, adv_weights,
                                 target_transform, cfg, evaluator_args, threads, seed,
                                 verbose, sup_seed_genes = NULL, sup_input_cols = NULL,
                                 raw_cols = NULL, extra_sibling_map = NULL,
                                 try_cross_family_oof = FALSE) {
  show_msg <- isTRUE(verbose) || (is.numeric(verbose) && verbose >= 1L)
  view_dt <- subsample_for_discovery(
    data = train_mega,
    target_col = target_col,
    max_rows = max_search_rows,
    task = task,
    cv_strategy = cv_strategy,
    group_col = group_col,
    time_col = time_col,
    adv_weights = adv_weights,
    seed = seed + 300L
  )

  # Build stratified / group-aware / time-aware fold splits (~80/20 for cv_folds >= 5)
  # Primary split uses the final fold (chronologically latest block for time CV);
  # when v_folds >= 3 and non-time CV on <= 50k rows, top finalists are confirmed on a 2nd fold.
  v_folds <- max(2L, min(as.integer(cv_folds), 5L, nrow(view_dt)))
  fold_ids <- .build_cv_folds(
    view_dt, v_folds, cv_strategy, time_col, group_col,
    target_col = target_col, task = task
  )
  u_vfolds <- sort(unique(fold_ids))
  build_split_pair <- function(val_fid) {
    sp_ids <- ifelse(fold_ids == val_fid, "val", "train")
    tr_i <- which(sp_ids == "train")
    va_i <- which(sp_ids == "val")
    tr_d <- data.table::as.data.table(view_dt[tr_i, ])
    va_d <- data.table::as.data.table(view_dt[va_i, ])
    data.table::setattr(tr_d, ".row_id", tr_i)
    data.table::setattr(va_d, ".row_id", va_i)
    list(split_ids = sp_ids, shared_splits = list(train = tr_d, val = va_d), n_train = length(tr_i))
  }
  split_primary <- build_split_pair(u_vfolds[length(u_vfolds)])
  can_confirm_fold2 <- (length(u_vfolds) >= 3L) && !identical(cv_strategy, "time") && (nrow(view_dt) <= 50000L)
  confirm_splits_cache <- list()
  get_confirm_split <- function(offset = 1L) {
    key <- as.character(offset)
    if (is.null(confirm_splits_cache[[key]])) {
      confirm_splits_cache[[key]] <<- build_split_pair(u_vfolds[length(u_vfolds) - offset])
    }
    confirm_splits_cache[[key]]
  }

  shared_full <- shallow_copy_dt(data.table::as.data.table(view_dt))
  view_state_cache <- new.env(hash = TRUE, parent = emptyenv())

  available_cols <- setdiff(names(view_dt), target_col)
  all_dt_cols <- available_cols[vapply(available_cols, function(cn) .is_datetime_col(view_dt[[cn]]), logical(1L))]
  all_num_cols <- setdiff(available_cols[vapply(available_cols, function(cn) is.numeric(view_dt[[cn]]), logical(1L))], all_dt_cols)
  all_cat_cols <- setdiff(available_cols, c(all_num_cols, all_dt_cols))
  view_cor_info <- .compute_subsampled_cor_matrix(view_dt, all_num_cols, max_rows = 20000L, max_cols = 1500L)
  sibling_map <- .extract_stage3_sibling_map(stage2_recipes, scout_ens)
  if (!is.null(extra_sibling_map) && length(extra_sibling_map) > 0L) {
    for (nm_s in names(extra_sibling_map)) {
      if (!(nm_s %in% names(sibling_map))) sibling_map[[nm_s]] <- extra_sibling_map[[nm_s]]
    }
  }

  # Pool unfitted supervised seed genes across evaluators (only when supervised_stage4 produced any)
  pooled_sup_genes <- if (!is.null(sup_seed_genes) && length(sup_seed_genes) > 0L) {
    raw_pool <- unlist(sup_seed_genes, recursive = FALSE)
    if (length(raw_pool) > 0L) normalize_seed_genes(raw_pool, available_cols) else list()
  } else {
    list()
  }

  .eval_view_cols <- function(cols, base_ev, ev_fast_evolve_args, seed_genes_ev = NULL,
                              need_imp = FALSE, split_obj = split_primary) {
    active_seed_genes <- if (!is.null(seed_genes_ev) && length(seed_genes_ev) > 0L) {
      normalize_seed_genes(seed_genes_ev, cols)
    } else {
      list()
    }
    ind <- create_individual(
      genes = active_seed_genes,
      numeric_cols = intersect(cols, all_num_cols),
      categorical_cols = intersect(cols, all_cat_cols),
      datetime_cols = intersect(cols, all_dt_cols),
      all_numeric_cols = all_num_cols,
      all_categorical_cols = all_cat_cols,
      all_datetime_cols = all_dt_cols
    )
    call_args <- list(
      ind = ind,
      data = view_dt,
      target_col = target_col,
      task = task,
      cv_folds = 1L,
      evaluation_strategy = "split",
      split_ids = split_obj$split_ids,
      shared_splits = split_obj$shared_splits,
      evaluator = base_ev,
      shared_full = shared_full,
      state_cache = view_state_cache,
      threads = threads,
      metric = metric,
      verbose = FALSE,
      allow_prune = TRUE,
      complexity_penalty = 0,
      sd_penalty = 0,
      cv_strategy = cv_strategy,
      time_col = time_col,
      group_col = group_col,
      target_transform = target_transform,
      n_samples = nrow(view_dt)
    )
    for (k in names(ev_fast_evolve_args)) {
      call_args[[k]] <- ev_fast_evolve_args[[k]]
    }
    call_args$compute_importances <- isTRUE(need_imp)
    evaluated <- tryCatch(do.call(evaluate_fitness, call_args), error = function(e) ind)
    score <- if (!is.null(evaluated$raw_fitness) && is.finite(evaluated$raw_fitness)) {
      evaluated$raw_fitness
    } else {
      evaluated$fitness
    }
    if (!is.finite(score)) score <- -Inf
    list(
      cols = cols,
      score = score,
      fold_scores = score,
      fold_metrics = evaluated$fold_metrics,
      importances = evaluated$importances,
      seed_genes = active_seed_genes,
      n_cols = length(cols)
    )
  }

  .pick_parsimonious_view <- function(cands_list) {
    if (length(cands_list) == 1L) return(cands_list[[1L]])
    ord_n <- order(vapply(cands_list, function(c) c$n_cols, integer(1)))
    ordered <- cands_list[ord_n]
    best_c <- ordered[[1L]]
    for (k in seq_along(ordered)[-1L]) {
      cand <- ordered[[k]]
      if (!is.finite(best_c$score)) {
        if (is.finite(cand$score) || cand$n_cols < best_c$n_cols) best_c <- cand
        next
      }
      if (!is.finite(cand$score)) next
      margin <- 1e-12
      fs_c <- cand$fold_scores
      fs_b <- best_c$fold_scores
      if (cand$n_cols > best_c$n_cols && !is.null(fs_c) && !is.null(fs_b) &&
          length(fs_c) >= 2L && length(fs_c) == length(fs_b)) {
        d <- fs_c - fs_b
        fin <- is.finite(d)
        n_fin <- sum(fin)
        if (n_fin >= 2L) {
          se_d <- stats::sd(d[fin]) / sqrt(n_fin)
          # Smooth complexity scale: tiny bar for +2 cols, stronger for large expansions
          col_scale <- min(1.0, log1p(cand$n_cols - best_c$n_cols) / log1p(max(1L, best_c$n_cols)))
          if (is.finite(se_d) && se_d > 0) {
            # Slightly higher bar when split across folds (mixed wins), never a hard disqualification
            mult <- if (sum(d[fin] > 0) < n_fin) 0.35 else 0.15
            margin <- max(1e-12, mult * se_d * col_scale)
          }
        }
      }
      if (cand$score > best_c$score + margin) {
        best_c <- cand
      }
    }
    best_c
  }

  views_list <- vector("list", length(active_evaluators))
  names(views_list) <- active_evaluators
  view_types_vec <- stats::setNames(character(length(active_evaluators)), active_evaluators)

  for (ev in active_evaluators) {
    base_ev <- get_base_evaluator(ev)
    ev_fast_args <- .evaluator_stage_args(
      base_ev, stage = 2L, cfg = cfg, n_rows = split_primary$n_train,
      custom_evaluator_args = evaluator_args
    )
    ev_fast_evolve_args <- .map_evaluator_args_for_evolve(ev_fast_args)
    ev_seed_genes <- if (!is.null(sup_seed_genes)) sup_seed_genes[[ev]] else NULL
    mega_seed_genes <- if (length(pooled_sup_genes) > length(ev_seed_genes)) pooled_sup_genes else ev_seed_genes
    ev_req_cols <- if (!is.null(sup_input_cols)) intersect(sup_input_cols[[ev]], available_cols) else character(0)

    own_cols <- unique(c(.extract_recipe_view_cols(ev, stage2_recipes, scout_ens, available_cols), ev_req_cols))
    raw_view_cols <- if (!is.null(raw_cols) && length(raw_cols) > 0L) {
      intersect(unique(c(raw_cols, ev_req_cols)), available_cols)
    } else {
      character(0)
    }
    n_cross_avail <- length(setdiff(available_cols, own_cols))
    want_prune <- !(n_cross_avail <= 1L && length(available_cols) <= 6L) &&
      length(available_cols) > 3L

    if (show_msg) {
      message(sprintf(
        "[Stage 3 View Tournament] Screening '%s' (%d mega cols, %d own cols, %d raw cols)...",
        ev, length(available_cols), length(own_cols), length(raw_view_cols)
      ))
    }

    # Stage A: screen all views on Fold 1 (reusing mega importances)
    res_mega <- .eval_view_cols(
      available_cols, base_ev, ev_fast_evolve_args,
      seed_genes_ev = mega_seed_genes, need_imp = want_prune,
      split_obj = split_primary
    )

    same_own_mega <- setequal(own_cols, available_cols) &&
      identical(length(ev_seed_genes), length(mega_seed_genes))
    res_own <- if (same_own_mega) {
      list(
        cols = available_cols,
        score = res_mega$score,
        fold_scores = res_mega$fold_scores,
        fold_metrics = res_mega$fold_metrics,
        seed_genes = res_mega$seed_genes,
        n_cols = length(available_cols)
      )
    } else {
      .eval_view_cols(
        own_cols, base_ev, ev_fast_evolve_args,
        seed_genes_ev = ev_seed_genes, need_imp = FALSE,
        split_obj = split_primary
      )
    }

    res_raw <- if (length(raw_view_cols) == 0L || setequal(raw_view_cols, available_cols) || setequal(raw_view_cols, own_cols)) {
      NULL
    } else {
      .eval_view_cols(
        raw_view_cols, base_ev, ev_fast_evolve_args,
        seed_genes_ev = ev_seed_genes, need_imp = FALSE,
        split_obj = split_primary
      )
    }

    imp_rank <- res_mega$importances

    res_pruned <- NULL
    if (want_prune && !is.null(imp_rank) && length(imp_rank) > 0L) {
      imp <- imp_rank[intersect(names(imp_rank), available_cols)]
      imp <- imp[is.finite(imp)]
      if (length(imp) > 0L) {
        imp_pos <- pmax(imp, 0)
        imp_sum <- sum(imp_pos)
        if (imp_sum > 0) {
          rel_imp <- imp_pos / imp_sum
          rel_sorted <- sort(rel_imp, decreasing = TRUE)
          cum_imp <- cumsum(rel_sorted)
          min_keep <- max(2L, min(5L, length(own_cols), length(available_cols)))
          idx95 <- which(cum_imp >= 0.95)[1L]
          n95 <- if (is.na(idx95)) length(rel_sorted) else max(min_keep, idx95)
          idx85 <- which(cum_imp >= 0.85)[1L]
          n85 <- if (is.na(idx85)) length(rel_sorted) else max(min_keep, idx85)

          cand_sets <- list(
            names(rel_sorted)[seq_len(min(n95, length(rel_sorted)))],
            names(rel_sorted)[seq_len(min(n85, length(rel_sorted)))]
          )
          cross_cols <- setdiff(available_cols, own_cols)
          if (length(cross_cols) > 0L) {
            rel_cross <- rel_imp[intersect(cross_cols, names(rel_imp))]
            rel_cross <- sort(rel_cross[rel_cross > 0], decreasing = TRUE)
            if (length(rel_cross) > 0L) {
              n_cross <- min(length(rel_cross), max(3L, min(15L, as.integer(floor(0.25 * length(cross_cols))))))
              cand_sets[[length(cand_sets) + 1L]] <- c(own_cols, names(rel_cross)[seq_len(n_cross)])
            }
          }
          # Raw + top engineered candidate (keeps all raw columns plus highest-gain engineered features)
          if (length(raw_view_cols) > 0L) {
            eng_only <- setdiff(available_cols, raw_view_cols)
            if (length(eng_only) > 0L) {
              rel_eng <- rel_imp[intersect(eng_only, names(rel_imp))]
              rel_eng <- sort(rel_eng[rel_eng > 0], decreasing = TRUE)
              if (length(rel_eng) > 0L) {
                n_eng_top <- min(length(rel_eng), max(3L, min(15L, as.integer(ceiling(0.35 * length(rel_eng))))))
                cand_sets[[length(cand_sets) + 1L]] <- c(raw_view_cols, names(rel_eng)[seq_len(n_eng_top)])
              }
            }
          }

          pruned_cands <- list()
          seen_keys <- character(0)
          for (raw_set in cand_sets) {
            pcols <- intersect(available_cols, unique(c(raw_set, ev_req_cols)))
            if (length(pcols) == 0L || setequal(pcols, available_cols) || setequal(pcols, own_cols) ||
                (length(raw_view_cols) > 0L && setequal(pcols, raw_view_cols))) next
            pkey <- paste(sort(pcols), collapse = "\r")
            if (pkey %in% seen_keys) next
            seen_keys <- c(seen_keys, pkey)
            eval_p <- .eval_view_cols(
              pcols, base_ev, ev_fast_evolve_args,
              seed_genes_ev = mega_seed_genes, need_imp = FALSE,
              split_obj = split_primary
            )
            pruned_cands[[length(pruned_cands) + 1L]] <- list(
              type = "mega_pruned",
              cols = eval_p$cols,
              score = eval_p$score,
              fold_scores = eval_p$fold_scores,
              fold_metrics = eval_p$fold_metrics,
              seed_genes = eval_p$seed_genes,
              n_cols = eval_p$n_cols
            )
          }
          if (length(pruned_cands) > 0L) {
            res_pruned <- .pick_parsimonious_view(pruned_cands)
          }
        }
      }
    }

    candidates <- list()
    if (!is.null(res_raw)) {
      candidates$raw <- list(
        type = "raw",
        cols = raw_view_cols,
        score = res_raw$score,
        fold_scores = res_raw$fold_scores,
        fold_metrics = res_raw$fold_metrics,
        seed_genes = res_raw$seed_genes,
        n_cols = length(raw_view_cols)
      )
    }
    candidates$own <- list(
      type = "own",
      cols = own_cols,
      score = res_own$score,
      fold_scores = res_own$fold_scores,
      fold_metrics = res_own$fold_metrics,
      seed_genes = res_own$seed_genes,
      n_cols = length(own_cols)
    )
    candidates$mega <- list(
      type = "mega",
      cols = available_cols,
      score = res_mega$score,
      fold_scores = res_mega$fold_scores,
      fold_metrics = res_mega$fold_metrics,
      seed_genes = res_mega$seed_genes,
      n_cols = length(available_cols)
    )
    if (!is.null(res_pruned)) {
      candidates$mega_pruned <- res_pruned
    }

    # Stage A.2: Adaptive Block-LOFO & Pairwise Redundancy Pruning (pure-fitness oriented)
    is_heavy_ev <- .is_tabweave_evaluator(base_ev) || .is_glt_evaluator(base_ev)
    base_lofo_budget <- if (!is.null(cfg$s3_lofo_budget)) as.integer(cfg$s3_lofo_budget) else 6L
    lofo_budget <- if (is_heavy_ev) {
      if (base_lofo_budget <= 8L) 0L else if (base_lofo_budget <= 16L) if (nrow(view_dt) <= 25000L) 4L else 0L else 6L
    } else if (nrow(view_dt) > 50000L) {
      max(4L, as.integer(base_lofo_budget %/% 2L))
    } else {
      base_lofo_budget
    }

    if (want_prune && lofo_budget > 0L) {
      protected_lofo <- unique(c(raw_view_cols, ev_req_cols))
      eng_cand_names <- intersect(c("mega", "mega_pruned", "own"), names(candidates))
      best_eng_start <- NULL
      for (cn_e in eng_cand_names) {
        ce <- candidates[[cn_e]]
        n_eng_ce <- length(setdiff(ce$cols, protected_lofo))
        if (n_eng_ce >= 2L && is.finite(ce$score)) {
          if (is.null(best_eng_start) || ce$score > best_eng_start$score + 1e-12 ||
              (abs(ce$score - best_eng_start$score) <= 1e-12 && ce$n_cols < best_eng_start$n_cols)) {
            best_eng_start <- ce
          }
        }
      }
      if (!is.null(best_eng_start)) {
        cur_cols <- best_eng_start$cols
        cur_score <- best_eng_start$score
        cur_fm <- best_eng_start$fold_metrics
        cur_sg <- best_eng_start$seed_genes
        eng_in_start <- setdiff(cur_cols, protected_lofo)
        lofo_blocks <- .build_stage3_lofo_blocks(
          eng_cols = eng_in_start,
          sibling_map = sibling_map,
          imp_vec = imp_rank,
          own_cols = own_cols,
          raw_cols = raw_view_cols,
          cur_cols = cur_cols,
          cor_info = view_cor_info,
          cor_flag = 0.92,
          budget = lofo_budget
        )
        dropped_lofo <- character(0L)
        min_cols_floor <- max(2L, length(ev_req_cols))
        if (show_msg && length(lofo_blocks) > 0L) {
          message(sprintf(
            "  [Stage 3 LOFO] '%s': probing %d engineered block(s) from '%s' (%d cols, base: %.5f)...",
            ev, length(lofo_blocks), best_eng_start$type, best_eng_start$n_cols, best_eng_start$score
          ))
        }
        for (blk in lofo_blocks) {
          blk_active <- intersect(blk, cur_cols)
          if (length(blk_active) == 0L) next
          cand_cols <- setdiff(cur_cols, blk_active)
          if (length(cand_cols) < min_cols_floor) next
          eval_d <- .eval_view_cols(
            cand_cols, base_ev, ev_fast_evolve_args,
            seed_genes_ev = cur_sg, need_imp = FALSE,
            split_obj = split_primary
          )
          # Accept drop when strictly better or tied within tiny noise floor while strictly fewer cols
          if (is.finite(eval_d$score) && (eval_d$score >= cur_score - 1e-9)) {
            cur_cols <- eval_d$cols
            cur_score <- eval_d$score
            cur_fm <- eval_d$fold_metrics
            cur_sg <- eval_d$seed_genes
            dropped_lofo <- c(dropped_lofo, blk_active)
          }
        }
        if (show_msg && length(lofo_blocks) > 0L) {
          if (length(dropped_lofo) > 0L) {
            drop_prev <- paste(utils::head(dropped_lofo, 4L), collapse = ", ")
            if (length(dropped_lofo) > 4L) drop_prev <- paste0(drop_prev, ", ...")
            message(sprintf(
              "  [Stage 3 LOFO] '%s': dropped %d col(s) [%s] -> %d cols (%.5f, %+.5f).",
              ev, length(dropped_lofo), drop_prev, length(cur_cols), cur_score, cur_score - best_eng_start$score
            ))
          } else {
            message(sprintf(
              "  [Stage 3 LOFO] '%s': kept all %d cols (no harmful/redundant blocks found).",
              ev, best_eng_start$n_cols
            ))
          }
        }
        if (length(dropped_lofo) > 0L) {
          dup_existing <- any(vapply(candidates, function(cx) {
            setequal(cx$cols, cur_cols) && identical(length(cx$seed_genes), length(cur_sg))
          }, logical(1L)))
          if (!dup_existing) {
            candidates$mega_lofo <- list(
              type = "mega_pruned",
              subtype = "lofo",
              cols = cur_cols,
              score = cur_score,
              fold_scores = cur_score,
              fold_metrics = cur_fm,
              seed_genes = cur_sg,
              n_cols = length(cur_cols),
              lofo_dropped = dropped_lofo
            )
          }
        }
      }
    }

    # Stage B: confirm top finalists on Fold 2 (and Fold 3 on max preset; adaptive close-race gate for heavy TabWeave/GLT)
    n_confirm_folds <- 1L
    confirm_offsets <- integer(0L)
    final_pool <- candidates
    if (isTRUE(can_confirm_fold2) && length(candidates) >= 2L) {
      cand_scores_1 <- vapply(candidates, function(c) c$score, numeric(1L))
      fin_c <- which(is.finite(cand_scores_1))
      if (length(fin_c) >= 2L) {
        ord_f1 <- fin_c[order(cand_scores_1[fin_c], decreasing = TRUE)]
        top_n <- if (is_heavy_ev) 2L else 3L
        top_idx <- ord_f1[seq_len(min(top_n, length(ord_f1)))]
        run_fold2 <- TRUE
        if (is_heavy_ev) {
          s_top1 <- cand_scores_1[ord_f1[1L]]
          s_top2 <- cand_scores_1[ord_f1[2L]]
          close_tol <- max(1e-3, 0.005 * abs(s_top1))
          run_fold2 <- (s_top1 - s_top2) <= close_tol
        }
        if (run_fold2) {
          smallest_fin <- fin_c[which.min(vapply(candidates[fin_c], function(c) c$n_cols, integer(1L)))]
          finalist_idx <- if (is_heavy_ev) top_idx else unique(c(top_idx, smallest_fin))
          max_cf <- if (!is.null(cfg$s3_confirm_folds)) as.integer(cfg$s3_confirm_folds) else 2L
          extra_offsets <- 1L
          if (!is_heavy_ev && max_cf >= 3L && length(u_vfolds) >= 4L) {
            extra_offsets <- c(1L, 2L)
          }

          if (show_msg) {
            message(sprintf(
              "  [Stage 3 Confirm] '%s': confirming %d finalist(s) (%s) across %d folds...",
              ev, length(finalist_idx), paste(names(candidates)[finalist_idx], collapse = ", "),
              1L + length(extra_offsets)
            ))
          }

          confirmed_pool <- vector("list", length(finalist_idx))
          names(confirmed_pool) <- names(candidates)[finalist_idx]
          f_cache <- list()
          for (fi_pos in seq_along(finalist_idx)) {
            ci <- candidates[[finalist_idx[fi_pos]]]
            fs_vec <- ci$score
            for (off in extra_offsets) {
              ckey <- paste0(off, "::", paste(sort(ci$cols), collapse = "\r"), "::", length(ci$seed_genes))
              if (!is.null(f_cache[[ckey]])) {
                s_k <- f_cache[[ckey]]
              } else {
                sp_k <- get_confirm_split(off)
                ev_k <- .eval_view_cols(
                  ci$cols, base_ev, ev_fast_evolve_args,
                  seed_genes_ev = ci$seed_genes, need_imp = FALSE,
                  split_obj = sp_k
                )
                s_k <- ev_k$score
                f_cache[[ckey]] <- s_k
              }
              fs_vec <- c(fs_vec, s_k)
            }
            ci$fold_scores <- fs_vec
            ci$score <- if (all(is.finite(fs_vec))) mean(fs_vec) else ci$score
            confirmed_pool[[fi_pos]] <- ci
            # Sync updated multi-fold mean score back into candidates for transparent logging
            candidates[[finalist_idx[fi_pos]]] <- ci
          }
          final_pool <- confirmed_pool
          confirm_offsets <- extra_offsets
          n_confirm_folds <- 1L + length(extra_offsets)
        }
      }
    }

    best_cand <- .pick_parsimonious_view(final_pool)
    pure_best_cand <- best_cand
    sel_detail <- if (identical(best_cand$subtype, "lofo")) "mega_lofo" else best_cand$type
    lofo_dropped_out <- if (!is.null(best_cand$lofo_dropped)) best_cand$lofo_dropped else character(0L)

    # Stage C: CV-gated cross-family OOF meta-feature probe (ridge_oof_encode for trees; lgb_oof_encode for smooth/neural)
    # Only accepted if it beats the pure winning view by a fold-SE margin with >= 60% fold consensus.
    cf_oof_accepted <- FALSE
    cf_oof_op <- NA_character_
    cf_oof_score <- NA_real_
    cf_oof_n_inputs <- 0L
    if (isTRUE(try_cross_family_oof)) {
      cf_view_sub <- .shallow_select_dt(view_dt, c(best_cand$cols, target_col))
      cf_cand_seeds <- .build_stage4_cross_family_seeds(
        train_mega_ev = cf_view_sub,
        base_ev = base_ev,
        target_col = target_col,
        task = task
      )
      existing_seed_ops <- if (!is.null(best_cand$seed_genes) && length(best_cand$seed_genes) > 0L) {
        vapply(best_cand$seed_genes, function(g) g$transformer_name, character(1L))
      } else {
        character(0L)
      }
      if (length(cf_cand_seeds) > 0L && !(cf_cand_seeds[[1L]]$transformer_name %in% existing_seed_ops)) {
        cf_op_nm <- cf_cand_seeds[[1L]]$transformer_name
        cf_oof_op <- cf_op_nm
        cf_oof_n_inputs <- length(cf_cand_seeds[[1L]]$input_cols)
        cf_seed_genes <- c(
          if (!is.null(best_cand$seed_genes) && length(best_cand$seed_genes) > 0L) best_cand$seed_genes else list(),
          cf_cand_seeds
        )
        cf_eval_1 <- .eval_view_cols(
          best_cand$cols, base_ev, ev_fast_evolve_args,
          seed_genes_ev = cf_seed_genes, need_imp = FALSE,
          split_obj = split_primary
        )
        cf_fs <- cf_eval_1$score
        if (length(confirm_offsets) > 0L) {
          for (off in confirm_offsets) {
            ev_cf_k <- .eval_view_cols(
              best_cand$cols, base_ev, ev_fast_evolve_args,
              seed_genes_ev = cf_seed_genes, need_imp = FALSE,
              split_obj = get_confirm_split(off)
            )
            cf_fs <- c(cf_fs, ev_cf_k$score)
          }
        }
        cf_mean <- if (all(is.finite(cf_fs))) mean(cf_fs) else -Inf
        cf_oof_score <- cf_mean
        pure_fs <- as.numeric(pure_best_cand$fold_scores)
        pure_mean <- pure_best_cand$score
        n_f_cf <- length(cf_fs)
        f_wins <- 0L
        if (is.finite(cf_mean) && is.finite(pure_mean) && length(pure_fs) == n_f_cf && all(is.finite(pure_fs))) {
          d_cf <- cf_fs - pure_fs
          f_wins <- sum(d_cf > 1e-12)
          req_wins_cf <- if (n_f_cf >= 2L) as.integer(ceiling(0.6 * n_f_cf)) else 1L
          se_cf <- if (n_f_cf >= 2L) stats::sd(d_cf) / sqrt(n_f_cf) else 0.0
          if (!is.finite(se_cf)) se_cf <- 0.0
          margin_cf <- max(1e-5, 0.25 * se_cf)
          if ((cf_mean > pure_mean + margin_cf) && (f_wins >= req_wins_cf)) {
            cf_oof_accepted <- TRUE
            best_cand$seed_genes <- cf_eval_1$seed_genes
            best_cand$score <- cf_mean
            best_cand$fold_scores <- cf_fs
          }
        }
        if (show_msg) {
          if (cf_oof_accepted) {
            message(sprintf(
              "  [Stage 3 Cross-Family OOF] '%s': '%s' (%d numeric inputs) improved %d-fold CV (%.5f -> %.5f, %+.5f, %d/%d folds); accepted (pure view preserved for alt-view).",
              ev, cf_op_nm, cf_oof_n_inputs, n_f_cf, pure_mean, cf_mean, cf_mean - pure_mean, f_wins, n_f_cf
            ))
          } else {
            message(sprintf(
              "  [Stage 3 Cross-Family OOF] '%s': '%s' did not beat pure view (%.5f vs %.5f, %+.5f, %d/%d folds); rejected.",
              ev, cf_op_nm, cf_mean, pure_mean, cf_mean - pure_mean, f_wins, n_f_cf
            ))
          }
        }
      }
    }

    # Identify best strictly pure runner-up view for Stage 4 multi-view diversity.
    # When cross-family OOF was accepted for primary, preserve the pure winning view as alt_view
    # so Stage 5 always receives an uncontaminated pure family model alongside the boosted one.
    alt_pool <- c(final_pool, candidates)
    alt_view <- NULL
    if (isTRUE(cf_oof_accepted) && length(pure_best_cand$cols) >= 2L && is.finite(pure_best_cand$score)) {
      alt_view <- list(
        type = paste0(sel_detail, "_pure"),
        cols = pure_best_cand$cols,
        seed_genes = pure_best_cand$seed_genes,
        score = pure_best_cand$score
      )
    } else {
      best_alt_sc <- -Inf
      for (ac in alt_pool) {
        if (is.null(ac) || is.null(ac$cols) || length(ac$cols) < 2L || !is.finite(ac$score)) next
        sym_diff <- length(setdiff(union(ac$cols, best_cand$cols), intersect(ac$cols, best_cand$cols)))
        if (sym_diff < 2L) next
        if (ac$score > best_alt_sc) {
          best_alt_sc <- ac$score
          alt_view <- list(
            type = if (identical(ac$subtype, "lofo")) "mega_lofo" else ac$type,
            cols = ac$cols,
            seed_genes = ac$seed_genes,
            score = ac$score
          )
        }
      }
    }

    views_list[[ev]] <- list(
      evaluator = ev,
      base_evaluator = base_ev,
      selected = best_cand$type,
      selected_detail = sel_detail,
      cols = best_cand$cols,
      seed_genes = best_cand$seed_genes,
      alt_view = alt_view,
      cf_oof_accepted = cf_oof_accepted,
      cf_oof_op = cf_oof_op,
      cf_oof_n_inputs = cf_oof_n_inputs,
      cf_oof_score = cf_oof_score,
      n_confirm_folds = n_confirm_folds,
      fold_scores = best_cand$fold_scores,
      lofo_dropped = lofo_dropped_out,
      scores = list(
        raw = if (!is.null(candidates$raw)) candidates$raw$score else NA_real_,
        own = candidates$own$score,
        mega = candidates$mega$score,
        mega_pruned = if (!is.null(candidates$mega_pruned)) candidates$mega_pruned$score else NA_real_,
        mega_lofo = if (!is.null(candidates$mega_lofo)) candidates$mega_lofo$score else NA_real_,
        cf_oof = cf_oof_score
      ),
      n_cols = list(
        raw = if (!is.null(candidates$raw)) candidates$raw$n_cols else NA_integer_,
        own = candidates$own$n_cols,
        mega = candidates$mega$n_cols,
        mega_pruned = if (!is.null(candidates$mega_pruned)) candidates$mega_pruned$n_cols else NA_integer_,
        mega_lofo = if (!is.null(candidates$mega_lofo)) candidates$mega_lofo$n_cols else NA_integer_
      )
    )
    view_types_vec[ev] <- best_cand$type

    if (show_msg) {
      raw_str <- if (!is.null(candidates$raw)) sprintf("raw(%d): %.5f | ", candidates$raw$n_cols, candidates$raw$score) else ""
      pr_str <- if (!is.null(candidates$mega_pruned)) sprintf(" | mega_pruned(%d): %.5f", candidates$mega_pruned$n_cols, candidates$mega_pruned$score) else ""
      lofo_str <- if (!is.null(candidates$mega_lofo)) sprintf(" | mega_lofo(%d): %.5f", candidates$mega_lofo$n_cols, candidates$mega_lofo$score) else ""
      cf_str <- if (is.finite(cf_oof_score)) sprintf(" | +%s: %.5f", cf_oof_op, cf_oof_score) else ""
      f_tag <- if (n_confirm_folds >= 2L) sprintf(" [%df]", n_confirm_folds) else ""
      sel_lbl <- if (identical(sel_detail, "mega_lofo")) "mega_pruned/lofo" else best_cand$type
      if (isTRUE(cf_oof_accepted)) sel_lbl <- paste0(sel_lbl, "+", cf_oof_op)
      message(sprintf(
        "[Stage 3 View Tournament%s] '%s': selected '%s' (%d cols) [%sown(%d): %.5f | mega(%d): %.5f%s%s%s]",
        f_tag, ev, sel_lbl, length(best_cand$cols),
        raw_str,
        candidates$own$n_cols, candidates$own$score,
        candidates$mega$n_cols, candidates$mega$score,
        pr_str, lofo_str, cf_str
      ))
    }
  }

  list(views = views_list, view_types = view_types_vec)
}

#' Capture lightweight column schema and defaults for production inference harmonization
#' @keywords internal
#' @noRd
.capture_raw_schema <- function(dt, cols) {
  if (length(cols) == 0L) return(list())
  stats::setNames(lapply(cols, function(col) {
    v <- dt[[col]]
    if (is.logical(v)) {
      list(type = "logical", levels = NULL, ordered = FALSE, default = NA)
    } else if (inherits(v, c("Date", "POSIXct", "POSIXlt"))) {
      list(type = "datetime", class_vec = class(v), levels = NULL, ordered = FALSE, default = v[1L][NA])
    } else if (is.factor(v)) {
      list(type = "factor", levels = levels(v), ordered = is.ordered(v),
           default = factor(NA_character_, levels = levels(v), ordered = is.ordered(v)))
    } else if (is.numeric(v)) {
      fin <- is.finite(v)
      med <- if (any(fin)) stats::median(v[fin]) else 0.0
      if (!is.finite(med)) med <- 0.0
      list(type = if (is.integer(v)) "integer" else "double", levels = NULL, ordered = FALSE, default = med)
    } else {
      list(type = "character", levels = NULL, ordered = FALSE, default = NA_character_)
    }
  }), cols)
}

#' Parse string/factor booleans cleanly without introducing spurious NAs
#' @keywords internal
#' @noRd
.parse_bool_col <- function(v) {
  if (is.factor(v)) {
    lv <- trimws(tolower(levels(v)))
    map <- ifelse(lv %in% c("true", "t", "1"), TRUE,
           ifelse(lv %in% c("false", "f", "0"), FALSE, NA))
    map[as.integer(v)]
  } else {
    s <- trimws(tolower(as.character(v)))
    ifelse(s %in% c("true", "t", "1"), TRUE,
    ifelse(s %in% c("false", "f", "0"), FALSE, NA))
  }
}

#' Parse string/factor numeric values cleanly
#' @keywords internal
#' @noRd
.parse_num_col <- function(v) {
  if (is.factor(v)) {
    lv_num <- suppressWarnings(as.numeric(levels(v)))
    lv_num[as.integer(v)]
  } else {
    suppressWarnings(as.numeric(as.character(v)))
  }
}

#' Align a new data.table to a captured Stage 0 raw feature schema
#' @keywords internal
#' @noRd
.apply_raw_schema <- function(new_dt, raw_col_schema) {
  if (is.null(raw_col_schema) || length(raw_col_schema) == 0L) return(new_dt)
  n_new <- nrow(new_dt)
  for (col in names(raw_col_schema)) {
    sp <- raw_col_schema[[col]]
    if (!col %in% names(new_dt)) {
      new_dt[, (col) := rep(sp$default, n_new)]
      next
    }
    v <- new_dt[[col]]
    if (identical(sp$type, "logical") && !is.logical(v)) {
      vl <- .parse_bool_col(v)
      if (sum(is.na(vl)) == sum(is.na(v))) new_dt[, (col) := vl]
    } else if (sp$type %in% c("double", "integer")) {
      if (is.character(v) || is.factor(v)) {
        vn <- .parse_num_col(v)
        if (sum(is.na(vn)) == sum(is.na(v))) new_dt[, (col) := vn]
      } else if (identical(sp$type, "double") && is.integer(v)) {
        new_dt[, (col) := as.numeric(v)]
      } else if (identical(sp$type, "integer") && is.double(v)) {
        new_dt[, (col) := as.numeric(v)]
      }
    } else if (identical(sp$type, "factor")) {
      if (!is.factor(v) || !identical(levels(v), sp$levels)) {
        new_dt[, (col) := .fast_align_cat_col(v, sp$levels)]
      }
    }
  }
  new_dt
}

#' Stage 2b: Ensemble-Residual Feature Discovery & Targeted Remediation Model
#'
#' Uses the combined Stage 5 ensemble's OOF residual error to discover top
#' unsupervised/stateless interaction genes missed by all Stage 4 models, fits a
#' fast targeted remediation model on canonical folds, and accepts it only if
#' re-stacking improves honest Stage 5 nested CV.
#' @keywords internal
#' @noRd
.run_stage2b_ensemble_residual <- function(train_mega, test_mega, ens_oof,
                                           canonical_fold_ids, target_col, task,
                                           metric, cfg, evaluator_args, group_col,
                                           time_col, target_transform, bag_folds,
                                           threads, seed, verbose) {
  if (!(task %in% c("classification", "regression"))) return(NULL)
  if (is.null(ens_oof) || length(ens_oof) != nrow(train_mega) || nrow(train_mega) < 40L) {
    return(NULL)
  }

  feat_cols <- setdiff(names(train_mega), c(target_col, group_col, time_col))
  num_cols <- feat_cols[vapply(feat_cols, function(cn) {
    v <- train_mega[[cn]]
    is.numeric(v) && !.is_datetime_col(v)
  }, logical(1L))]
  cat_cols <- feat_cols[vapply(feat_cols, function(cn) {
    v <- train_mega[[cn]]
    !is.numeric(v) && !.is_datetime_col(v)
  }, logical(1L))]
  if (length(num_cols) < 2L) return(NULL)

  ens_ind <- create_individual(
    genes = list(),
    numeric_cols = num_cols,
    categorical_cols = cat_cols,
    all_numeric_cols = num_cols,
    all_categorical_cols = cat_cols
  )
  ens_ind$val_preds <- as.numeric(ens_oof)
  ens_ind$y_val <- if (identical(task, "classification")) {
    encode_binary_target(train_mega[[target_col]])
  } else {
    as.numeric(train_mega[[target_col]])
  }

  props <- .build_residual_proposals(
    best_ind = ens_ind,
    ref_dt = train_mega,
    target_col = target_col,
    task = task,
    threads = threads,
    max_num = 24L,
    max_cat = 10L,
    top_k = 16L,
    min_score = 1e-4
  )
  if (is.null(props) || length(props) == 0L) {
    if (verbose) {
      message("[Stage 2b Ensemble-Residual] No residual interactions cleared threshold; skipped.")
    }
    return(NULL)
  }

  # Materialize up to 6 strictly unsupervised/stateless residual-explaining genes (zero target leakage)
  safe_ops <- c(
    "multiply", "subtract", "add", "divide", "normalized_difference", "log_ratio",
    "log", "signed_log", "sqrt", "reciprocal", "square", "power2",
    "groupby_diff", "groupby_mean"
  )
  existing_cols <- names(train_mega)
  fitted_genes <- list()
  tr_work <- shallow_copy_dt(train_mega)
  te_work <- shallow_copy_dt(test_mega)

  for (p in props) {
    if (length(fitted_genes) >= 6L) break
    if (!(p$op %in% safe_ops)) next
    t_name <- if (identical(p$op, "square")) {
      "multiply"
    } else if (identical(p$op, "power2")) {
      "power"
    } else {
      p$op
    }
    if (is.null(evo_transformers[[t_name]]) || is_supervised_transformer(t_name)) next
    if (!all(p$input_cols %in% names(tr_work))) next

    g <- create_gene(t_name, p$input_cols)
    if (identical(p$op, "power2")) {
      g$params$p <- 2
      g$output_col <- evo_transformers$power$name_generator(g)
    }
    if (g$output_col %in% existing_cols) next
    t_def <- evo_transformers[[t_name]]
    st <- if (!is.null(t_def$fit_func)) {
      tryCatch(t_def$fit_func(tr_work, g, target_col = NULL), error = function(e) NULL)
    } else {
      NULL
    }
    v_tr <- tryCatch(t_def$apply_func(tr_work, g, st), error = function(e) NULL)
    v_te <- tryCatch(t_def$apply_func(te_work, g, st), error = function(e) NULL)
    if (is.null(v_tr) || is.null(v_te) || length(v_tr) != nrow(tr_work) || length(v_te) != nrow(te_work)) next
    fin_tr <- v_tr[is.finite(v_tr)]
    if (length(fin_tr) < 10L || stats::sd(fin_tr) <= 1e-10) next

    g$state <- st
    data.table::set(tr_work, j = g$output_col, value = v_tr)
    data.table::set(te_work, j = g$output_col, value = v_te)
    existing_cols <- c(existing_cols, g$output_col)
    fitted_genes[[length(fitted_genes) + 1L]] <- g
  }

  if (length(fitted_genes) == 0L) {
    if (verbose) {
      message("[Stage 2b Ensemble-Residual] No new unsupervised residual features qualified; skipped.")
    }
    return(NULL)
  }
  new_cols <- vapply(fitted_genes, function(g) g$output_col, character(1L))
  if (verbose) {
    message(sprintf("[Stage 2b Ensemble-Residual] Discovered %d targeted residual feature(s): %s",
                    length(new_cols), paste(utils::head(new_cols, 4L), collapse = ", ")))
  }

  # Train one fast Stage 4 remediation model on the enriched feature matrix across canonical folds
  rem_ev <- if (has_evaluator("lightgbm") && requireNamespace("lightgbm", quietly = TRUE)) {
    "lightgbm"
  } else if (has_evaluator("lm") && requireNamespace("glmnet", quietly = TRUE)) {
    "lm"
  } else {
    "realmlp"
  }
  ev_args <- .evaluator_stage_args(rem_ev, stage = 4L, cfg = cfg, n_rows = nrow(tr_work), custom_evaluator_args = evaluator_args)
  ev_mapped <- .map_evaluator_args_for_evolve(ev_args)
  call_args <- c(
    list(
      data = tr_work,
      target_col = target_col,
      task = task,
      evaluator = rem_ev,
      metric = metric,
      generations = 1L,
      pop_size = 1L,
      evaluation_strategy = "cv",
      cv_folds = length(unique(canonical_fold_ids)),
      fold_ids = canonical_fold_ids,
      split_ratio = NULL,
      split_ids = NULL,
      sd_penalty = 0,
      bag_folds = isTRUE(bag_folds),
      fit_full_model = !isTRUE(bag_folds),
      target_transform = target_transform,
      compute_importances = FALSE,
      threads = threads,
      seed = seed,
      verbose = FALSE
    ),
    ev_mapped
  )
  rem_rec <- tryCatch(do.call(evolve_features, call_args), error = function(e) NULL)
  if (is.null(rem_rec) || is.null(rem_rec$best_individual$val_preds)) return(NULL)

  list(
    train_mega = tr_work,
    test_mega = te_work,
    genes = fitted_genes,
    new_cols = new_cols,
    recipe = rem_rec,
    recipe_name = paste0("stage2b_resid_", rem_ev)
  )
}

#' Fit transductive Stage 3 Swap-Noise DAE features on unlabeled train + test numeric columns
#' @keywords internal
#' @noRd
.fit_stage3_transductive_dae <- function(train_dt, test_dt, raw_features, use_transductive,
                                         max_fit_rows = 50000L, seed = 42L, threads = 1L) {
  num_cols <- raw_features[vapply(raw_features, function(cn) {
    v <- train_dt[[cn]]
    if (!is.numeric(v) || .is_datetime_col(v)) return(FALSE)
    fin <- v[is.finite(v)]
    length(fin) >= 10L && stats::sd(fin) > 1e-8
  }, logical(1L))]
  if (length(num_cols) < 2L || nrow(train_dt) < 20L) return(NULL)

  if (length(num_cols) > 32L) {
    sds <- vapply(num_cols, function(cn) stats::sd(train_dt[[cn]][is.finite(train_dt[[cn]])]), numeric(1L))
    num_cols <- num_cols[order(-sds, seq_along(num_cols))][seq_len(32L)]
  }

  x_tr <- .extract_numeric_matrix(train_dt, num_cols)
  x_te <- .extract_numeric_matrix(test_dt, num_cols)
  x_pool <- if (isTRUE(use_transductive) && nrow(x_te) > 0L) rbind(x_tr, x_te) else x_tr
  n_pool <- nrow(x_pool)
  cap_rows <- max(500L, as.integer(max_fit_rows))
  x_fit <- if (n_pool > cap_rows) {
    x_pool[as.integer(round(seq.int(1L, n_pool, length.out = cap_rows))), , drop = FALSE]
  } else {
    x_pool
  }

  D <- ncol(x_fit)
  latent_dim <- max(2L, min(6L, as.integer(round(log2(D))) + 1L))
  hidden_dim <- max(24L, min(96L, as.integer(4L * D)))
  n_epochs <- if (nrow(x_fit) > 20000L) 16L else 24L
  batch_size <- min(256L, max(32L, as.integer(nrow(x_fit) %/% 8L)))

  mod <- tryCatch(
    rcpp_dae_fit(
      x = x_fit,
      latent_dim = latent_dim,
      hidden_dim = hidden_dim,
      n_epochs = n_epochs,
      batch_size = batch_size,
      swap_prob = 0.15,
      lr = 0.005,
      weight_decay = 1e-4,
      seed = as.integer(seed) + 303L,
      threads = max(1L, as.integer(threads))
    ),
    error = function(e) NULL
  )
  if (is.null(mod) || !isTRUE(mod$valid)) return(NULL)

  z_tr <- rcpp_dae_transform(mod, x_tr, include_recon_error = TRUE, threads = max(1L, as.integer(threads)))
  z_te <- rcpp_dae_transform(mod, x_te, include_recon_error = TRUE, threads = max(1L, as.integer(threads)))
  out_cols <- c(paste0("dae_tr_", seq_len(latent_dim)), "dae_tr_recon")
  if (!is.matrix(z_tr) || ncol(z_tr) != length(out_cols) || !is.matrix(z_te) || ncol(z_te) != length(out_cols)) {
    return(NULL)
  }

  list(
    train_mat = z_tr,
    test_mat = z_te,
    out_cols = out_cols,
    sibling_map = stats::setNames(rep("stage3_transductive_dae", length(out_cols)), out_cols),
    spec = list(model = mod, input_cols = num_cols, out_cols = out_cols)
  )
}

#' Stage 4.5: Fold-honest soft pseudo-labeling on high-confidence test rows
#'
#' Appends pseudo-labeled test rows strictly to training folds (never validation folds)
#' and only retains pseudo-augmented models that beat the original Stage 4 model on
#' honest real-row CV with >= 60% fold consensus.
#' @keywords internal
#' @noRd
.run_stage45_pseudo_labeling <- function(train_mega, test_mega, test_preds,
                                         stage4_recipes, stage3_views,
                                         active_evaluators, sup_input_cols,
                                         canonical_fold_ids, target_col, task,
                                         metric, classes, cfg, evaluator_args,
                                         group_col, time_col, target_transform,
                                         tune_stage4, pseudo_mode, threads, seed, verbose) {
  if (!(task %in% c("classification", "regression"))) return(list())
  if (is.null(test_preds) || nrow(test_mega) < 20L || length(test_preds) != nrow(test_mega)) {
    return(list())
  }
  p_vec <- as.numeric(test_preds)
  fin_p <- which(is.finite(p_vec))
  if (length(fin_p) < 10L) {
    if (verbose) message("[Stage 4.5 Pseudo-Label] Insufficient finite test predictions; skipped.")
    return(list())
  }

  # Select confident pseudo-labeled test subset
  max_pl_rows <- min(length(fin_p), max(20L, as.integer(floor(0.5 * nrow(train_mega)))))
  if (identical(task, "classification")) {
    hi_conf <- fin_p[p_vec[fin_p] <= 0.15 | p_vec[fin_p] >= 0.85]
    if (length(hi_conf) < 10L) {
      # Fallback to top/bottom 15% confidence tails if predictions are well spread
      if ((max(p_vec[fin_p]) - min(p_vec[fin_p])) < 0.20) {
        if (verbose) message("[Stage 4.5 Pseudo-Label] Test predictions lack confidence spread; skipped.")
        return(list())
      }
      ord_c <- fin_p[order(abs(p_vec[fin_p] - 0.5), decreasing = TRUE)]
      hi_conf <- ord_c[seq_len(min(length(ord_c), max(10L, as.integer(ceiling(0.30 * length(fin_p))))))]
    }
    if (length(hi_conf) > max_pl_rows) {
      ord_c <- hi_conf[order(abs(p_vec[hi_conf] - 0.5), decreasing = TRUE)]
      hi_conf <- ord_c[seq_len(max_pl_rows)]
    }
    y_pl_bin <- as.integer(p_vec[hi_conf] >= 0.5)
    if (length(unique(y_pl_bin)) < 2L) {
      if (verbose) message("[Stage 4.5 Pseudo-Label] High-confidence test rows collapsed to one class; skipped.")
      return(list())
    }
    y_tr_ref <- train_mega[[target_col]]
    y_pl <- if (is.factor(y_tr_ref)) {
      lv <- levels(y_tr_ref)
      factor(lv[y_pl_bin + 1L], levels = lv)
    } else if (is.logical(y_tr_ref)) {
      as.logical(y_pl_bin)
    } else {
      y_pl_bin
    }
    sel_idx <- hi_conf
  } else {
    sel_idx <- if (length(fin_p) > max_pl_rows) {
      fin_p[as.integer(round(seq.int(1L, length(fin_p), length.out = max_pl_rows)))]
    } else {
      fin_p
    }
    y_pl <- p_vec[sel_idx]
  }

  if (length(sel_idx) < 10L) {
    if (verbose) message("[Stage 4.5 Pseudo-Label] Insufficient high-confidence test rows; skipped.")
    return(list())
  }
  pseudo_base <- shallow_copy_dt(test_mega[sel_idx, ])
  pseudo_base[[target_col]] <- y_pl

  u_folds <- sort(unique(canonical_fold_ids))
  k_folds <- length(u_folds)
  if (k_folds < 2L) return(list())
  req_wins <- max(2L, as.integer(ceiling(0.6 * k_folds)))

  if (verbose) {
    message(sprintf(
      "[Stage 4.5 Pseudo-Label] Selected %d high-confidence test rows; fold-honest retraining %d evaluator(s) across %d folds...",
      length(sel_idx), length(active_evaluators), k_folds
    ))
  }

  y_real_raw <- train_mega[[target_col]]
  y_real_eval <- if (identical(task, "classification")) encode_binary_target(y_real_raw) else as.numeric(y_real_raw)

  pl_recipes <- list()
  for (ev in active_evaluators) {
    orig_rec <- stage4_recipes[[ev]]
    if (is.null(orig_rec) || is.null(orig_rec$best_individual)) next
    base_ev <- get_base_evaluator(ev)
    is_heavy <- .is_tabweave_evaluator(base_ev) || .is_glt_evaluator(base_ev)
    if (is_heavy && !identical(pseudo_mode, "soft")) next

    orig_oof <- orig_rec$best_individual$val_preds
    if (is.null(orig_oof) || length(orig_oof) != nrow(train_mega)) next
    orig_sc <- compute_metric(y_real_eval, orig_oof, task = task, metric = metric, threads = threads)
    if (!is.finite(orig_sc)) next

    s4_ev <- .resolve_stage4_evaluator(ev, tune_stage4)
    ev_args <- .evaluator_stage_args(s4_ev, stage = 4L, cfg = cfg, n_rows = nrow(train_mega), custom_evaluator_args = evaluator_args)
    ev_mapped <- .map_evaluator_args_for_evolve(ev_args)
    run_ev <- base_ev
    extra_fit_args <- ev_mapped
    if (is_tuned_evaluator(s4_ev) && !is.null(orig_rec$best_individual$best_params)) {
      res_u <- resolve_tuned_evaluator(s4_ev, orig_rec$best_individual$best_params, ev_mapped, always_unwrap = TRUE)
      run_ev <- res_u$evaluator
      extra_fit_args <- .map_evaluator_args_for_evolve(res_u$extra_args)
    }

    s4_cols_ev <- unique(c(
      stage3_views[[ev]]$cols,
      intersect(sup_input_cols[[ev]], names(train_mega)),
      intersect(c(group_col, time_col), names(train_mega)),
      target_col
    ))
    tr_ev <- shallow_copy_dt(.shallow_select_dt(train_mega, s4_cols_ev))
    pl_ev <- shallow_copy_dt(.shallow_select_dt(pseudo_base, intersect(s4_cols_ev, names(pseudo_base))))
    if (!identical(names(tr_ev), names(pl_ev))) next

    base_ind <- strip_individual_state(orig_rec$best_individual, keep_unsupervised = TRUE)
    n_real <- nrow(tr_ev)
    pl_oof <- rep(NA_real_, n_real)
    fold_models <- vector("list", k_folds)
    fold_ok <- TRUE
    fold_wins <- 0L

    for (fi in seq_len(k_folds)) {
      fk <- u_folds[fi]
      tr_idx <- which(canonical_fold_ids != fk)
      va_idx <- which(canonical_fold_ids == fk)
      tr_aug <- data.table::rbindlist(list(tr_ev[tr_idx, ], pl_ev), use.names = TRUE)
      va_real <- shallow_copy_dt(tr_ev[va_idx, ])
      # Inner OOF fold IDs for any fold-local supervised seed genes on tr_aug
      inner_f <- c(canonical_fold_ids[tr_idx], rep(as.integer(max(u_folds) + 1L), nrow(pl_ev)))
      .attach_oof_folds(tr_aug, inner_f)

      app_res <- tryCatch(
        apply_individual(base_ind, tr_aug, va_real, target_col = target_col,
                         allow_prune = TRUE, global_unsupervised = FALSE),
        error = function(e) NULL
      )
      if (is.null(app_res)) { fold_ok <- FALSE; break }
      feats <- extract_individual_features(app_res$ind, target_col = target_col)
      x_tr <- .sanitize_feature_matrix(.shallow_select_dt(app_res$train, feats), threads = threads)
      cs_fi <- attr(x_tr, "cat_schema", exact = TRUE)
      x_va <- .sanitize_feature_matrix(.shallow_select_dt(app_res$val, feats), threads = threads, cat_schema = cs_fi)
      y_tr_f <- app_res$train[[target_col]]
      y_va_f <- app_res$val[[target_col]]
      if (identical(task, "classification")) {
        bp <- .encode_binary_target_pair(y_tr_f, y_va_f)
        y_tr_f <- bp$train
        y_va_f <- bp$val
      } else {
        y_tr_f <- as.numeric(y_tr_f)
        y_va_f <- as.numeric(y_va_f)
      }

      tm_args <- c(
        list(
          x_train = x_tr, y_train = y_tr_f, x_val = x_va, y_val = y_va_f,
          task = task, evaluator = run_ev, threads = threads,
          metric = metric, verbose = FALSE, compute_importances = FALSE
        ),
        extra_fit_args
      )
      tm_args$mbo_iters <- NULL
      tm_args$mbo_init_design <- NULL
      tm_args$bhbo_keep_top_k <- NULL
      res_m <- tryCatch(do.call(train_model, tm_args), error = function(e) NULL)
      if (is.null(res_m) || is.null(res_m$predictions) || length(res_m$predictions) != length(va_idx)) {
        fold_ok <- FALSE; break
      }
      pk <- as.numeric(res_m$predictions)
      if (any(!is.finite(pk))) { fold_ok <- FALSE; break }
      pl_oof[va_idx] <- pk

      sc_k_pl <- compute_metric(y_real_eval[va_idx], pk, task = task, metric = metric, threads = threads)
      sc_k_or <- compute_metric(y_real_eval[va_idx], orig_oof[va_idx], task = task, metric = metric, threads = threads)
      if (is.finite(sc_k_pl) && is.finite(sc_k_or) && sc_k_pl > sc_k_or + 1e-12) {
        fold_wins <- fold_wins + 1L
      }
      fold_models[[fi]] <- list(
        ind = strip_loo_state(app_res$ind),
        model = res_m$model,
        evaluator = unwrap_evaluator(run_ev),
        best_iteration = extract_best_iteration(res_m),
        cat_schema = cs_fi,
        target_transform_state = NULL,
        use_smearing = TRUE
      )
    }

    if (!fold_ok || any(!is.finite(pl_oof))) next
    pl_sc <- compute_metric(y_real_eval, pl_oof, task = task, metric = metric, threads = threads)
    if (is.finite(pl_sc) && pl_sc > orig_sc + 1e-6 && fold_wins >= req_wins) {
      if (verbose) {
        message(sprintf("[Stage 4.5 Pseudo-Label] '%s' improved honest CV: %.5f -> %.5f (%d/%d folds, +%d pseudo rows).",
                        ev, orig_sc, pl_sc, fold_wins, k_folds, nrow(pl_ev)))
      }
      pl_ind <- strip_loo_state(base_ind)
      pl_ind$fitness <- pl_sc
      pl_ind$raw_fitness <- pl_sc
      pl_ind$val_preds <- pl_oof
      pl_ind$y_val <- y_real_eval
      pl_ind$fold_models <- fold_models
      pl_ind$evaluator <- unwrap_evaluator(run_ev)
      pl_recipes[[paste0(ev, "__pseudo")]] <- structure(
        list(
          best_individual = pl_ind,
          island_bests = list(pl_ind),
          best_model = NULL,
          fold_models = fold_models,
          bag_folds = TRUE,
          evaluator = unwrap_evaluator(run_ev),
          task = task,
          metric = metric,
          target_col = target_col,
          classes = classes,
          fold_ids = canonical_fold_ids,
          evaluation_strategy = "cv",
          threads = threads
        ),
        class = "evo_recipe"
      )
    } else if (verbose) {
      message(sprintf("[Stage 4.5 Pseudo-Label] '%s' did not beat original CV (%.5f vs %.5f, %d/%d folds); skipped.",
                      ev, pl_sc, orig_sc, fold_wins, k_folds))
    }
  }
  pl_recipes
}

#' Build fold-honest cross-family OOF meta-feature seed genes for Stage 4
#'
#' Injects a leak-free fold-local \code{ridge_oof_encode} gene for tree learners
#' (excluding \code{glm_lgb}, which already uses a GLM offset) or a fold-local
#' \code{lgb_oof_encode} gene for smooth/neural/linear learners. Fits strictly
#' inside each outer training fold via \code{.make_oof_folds()} with zero leakage.
#' @keywords internal
#' @noRd
.build_stage4_cross_family_seeds <- function(train_mega_ev, base_ev, target_col, task,
                                             max_cols = 16L) {
  if (identical(task, "multiclass") || is.null(train_mega_ev) || nrow(train_mega_ev) < 40L) {
    return(list())
  }
  feat_cols <- setdiff(names(train_mega_ev), target_col)
  num_cols <- feat_cols[vapply(feat_cols, function(cn) {
    v <- train_mega_ev[[cn]]
    if (!is.numeric(v) || .is_datetime_col(v)) return(FALSE)
    fin <- v[is.finite(v)]
    length(fin) >= 10L && stats::sd(fin) > 1e-8
  }, logical(1L))]
  if (length(num_cols) < 2L) return(list())

  if (length(num_cols) > max_cols) {
    sds <- vapply(num_cols, function(cn) {
      v <- train_mega_ev[[cn]]
      stats::sd(v[is.finite(v)])
    }, numeric(1L))
    num_cols <- num_cols[order(-sds, seq_along(num_cols))][seq_len(max_cols)]
  }

  is_tree <- is_tree_evaluator(base_ev)
  if (is_tree && !identical(base_ev, "glm_lgb")) {
    g <- list(
      transformer_name = "ridge_oof_encode",
      input_cols = num_cols,
      params = list(lambda = 10.0, degree = 1L),
      state = NULL
    )
    g$output_col <- evo_transformers$ridge_oof_encode$name_generator(g)
    return(list(g))
  }
  if (!is_tree && requireNamespace("lightgbm", quietly = TRUE)) {
    g <- list(
      transformer_name = "lgb_oof_encode",
      input_cols = num_cols,
      params = list(max_depth = 3L, nrounds = 40L),
      state = NULL
    )
    g$output_col <- evo_transformers$lgb_oof_encode$name_generator(g)
    return(list(g))
  }
  list()
}

#' Precompute pairwise Stage 4/5 OOF correlation matrix and per-model diversity
#' @keywords internal
#' @noRd
.compute_stage4_oof_diagnostics <- function(recipes_list, max_len = 20000L) {
  if (is.null(recipes_list) || length(recipes_list) < 2L) {
    return(list(cor_matrix = NULL, diversity = NULL))
  }
  nms <- names(recipes_list)
  if (is.null(nms)) nms <- paste0("model_", seq_along(recipes_list))
  vecs <- list()
  keep_nms <- character(0)
  for (i in seq_along(recipes_list)) {
    vp <- recipes_list[[i]]$best_individual$val_preds
    if (is.null(vp)) next
    v <- as.numeric(vp)
    if (length(v) < 3L) next
    if (length(v) > max_len) {
      idx <- as.integer(round(seq.int(1L, length(v), length.out = max_len)))
      v <- v[idx]
    }
    if (any(!is.finite(v)) || stats::sd(v) <= 1e-12) next
    vecs[[length(vecs) + 1L]] <- v
    keep_nms <- c(keep_nms, nms[i])
  }
  if (length(vecs) < 2L) return(list(cor_matrix = NULL, diversity = NULL))
  lens <- vapply(vecs, length, integer(1L))
  if (length(unique(lens)) != 1L) return(list(cor_matrix = NULL, diversity = NULL))
  mat <- do.call(cbind, vecs)
  colnames(mat) <- keep_nms
  cmat <- suppressWarnings(stats::cor(mat))
  cmat[!is.finite(cmat)] <- NA_real_
  diag(cmat) <- 1.0
  k <- ncol(cmat)
  div_vec <- stats::setNames(vapply(seq_len(k), function(j) {
    others <- cmat[j, -j]
    others <- others[is.finite(others)]
    if (length(others) == 0L) NA_real_ else 1.0 - mean(others)
  }, numeric(1L)), keep_nms)
  list(cor_matrix = cmat, diversity = div_vec)
}

#' Precompute plain presentation summary of Stage 5 post-processing (residual blender + calibrator)
#' @keywords internal
#' @noRd
.summarize_post_processing <- function(final_model) {
  rb <- if (inherits(final_model, "evo_ensemble")) final_model$residual_blender else NULL
  cal <- final_model$calibrator
  cal_detail <- NULL
  if (!is.null(cal) && !is.null(cal$type)) {
    ct <- as.character(cal$type)
    cal_detail <- if (identical(ct, "ts_binary") || identical(ct, "ts_multiclass")) {
      if (!is.null(cal$beta) && is.finite(cal$beta)) sprintf("T=%.3f (beta=%.3f)", 1.0 / cal$beta, cal$beta) else ct
    } else if (identical(ct, "platt")) {
      sprintf("a=%+.3f, b=%.3f", cal$intercept, cal$beta)
    } else if (identical(ct, "isotonic")) {
      sprintf("%d knots", length(cal$x_knots))
    } else if (identical(ct, "threshold_shift")) {
      sprintf("tau*=%.4f", cal$threshold)
    } else if (identical(ct, "mc_multipliers")) {
      sprintf("%d classes [%.2f..%.2f]", length(cal$multipliers), min(cal$multipliers), max(cal$multipliers))
    } else if (identical(ct, "qwk_cutpoints")) {
      sprintf("%d cutpoints", length(cal$cutpoints))
    } else if (identical(ct, "reg_clip_affine")) {
      if (isTRUE(cal$use_affine)) {
        sprintf("affine(a=%+.3f, b=%.3f) + clip[%.3g, %.3g]", cal$a, cal$b, cal$lower, cal$upper)
      } else {
        sprintf("clip[%.3g, %.3g]", cal$lower, cal$upper)
      }
    } else if (identical(ct, "linear")) {
      sprintf("a=%+.3f, b=%.3f", cal$a, cal$b)
    } else {
      ct
    }
  }
  list(
    residual_blender_active = !is.null(rb),
    residual_blender_mode = if (!is.null(rb)) rb$mode else NULL,
    residual_blender_disagreement = if (!is.null(rb)) isTRUE(rb$use_disagreement) else FALSE,
    residual_blender_gain = if (!is.null(rb) && is.finite(rb$blender_score) && is.finite(rb$base_score)) {
      rb$blender_score - rb$base_score
    } else NULL,
    calibrator_active = !is.null(cal),
    calibrator_type = if (!is.null(cal)) as.character(cal$type) else NULL,
    calibrator_detail = cal_detail,
    calibrator_gain = if (!is.null(cal) && !is.null(cal$nested_improvement) && is.finite(cal$nested_improvement)) {
      cal$nested_improvement
    } else NULL
  )
}

#' Harmonize column data types and categorical levels between train and test
#' @keywords internal
#' @noRd
.harmonize_train_test_types <- function(train_dt, test_dt, shared_features) {
  for (col in shared_features) {
    tr_col <- train_dt[[col]]
    te_col <- test_dt[[col]]

    # 1. Logical vs Character / Factor (e.g. fread vs read.csv boolean parsing differences)
    if (is.logical(tr_col) && (is.character(te_col) || is.factor(te_col))) {
      te_log <- .parse_bool_col(te_col)
      if (sum(is.na(te_log)) == sum(is.na(te_col))) {
        test_dt[, (col) := te_log]
      }
    } else if (is.logical(te_col) && (is.character(tr_col) || is.factor(tr_col))) {
      tr_log <- .parse_bool_col(tr_col)
      if (sum(is.na(tr_log)) == sum(is.na(tr_col))) {
        train_dt[, (col) := tr_log]
      }
    } else if (is.numeric(tr_col) && (is.character(te_col) || is.factor(te_col))) {
      num_conv <- .parse_num_col(te_col)
      if (sum(is.na(num_conv)) == sum(is.na(te_col))) {
        test_dt[, (col) := num_conv]
      }
    } else if (is.numeric(te_col) && (is.character(tr_col) || is.factor(tr_col))) {
      num_conv <- .parse_num_col(tr_col)
      if (sum(is.na(num_conv)) == sum(is.na(tr_col))) {
        train_dt[, (col) := num_conv]
      }
    } else if (is.factor(tr_col) && !is.factor(te_col)) {
      test_dt[, (col) := .fast_align_cat_col(te_col, levels(tr_col))]
    } else if (is.factor(te_col) && !is.factor(tr_col)) {
      tr_ch <- as.character(tr_col)
      tr_lvls <- sort(unique(tr_ch[!is.na(tr_ch)]), method = "radix")
      train_dt[, (col) := factor(tr_ch, levels = tr_lvls)]
      test_dt[, (col) := .fast_align_cat_col(te_col, tr_lvls)]
    } else if (is.factor(tr_col) && is.factor(te_col) && !identical(levels(tr_col), levels(te_col))) {
      test_dt[, (col) := .fast_align_cat_col(te_col, levels(tr_col))]
    } else if (is.integer(tr_col) && is.double(te_col)) {
      train_dt[, (col) := as.numeric(tr_col)]
    } else if (is.double(tr_col) && is.integer(te_col)) {
      test_dt[, (col) := as.numeric(te_col)]
    }
  }
}

#' Run the Two-Phase ML Competition Pipeline End-to-End
#'
#' Executes the complete high-capacity tabular competition workflow from
#' \code{ML_STRATEGY.md} given \code{train}, \code{test}, and \code{target_col}:
#' \enumerate{
#'   \item \strong{Stage 0 (Recon & Drift Diagnostics)}: Infers task type, selects
#'     competition-grade search metrics (\code{"ts_refinement"} for probability/ranking
#'     classification, \code{"default"} RMSE for regression), auto-detects \code{"log1p"}
#'     target transformation on skewed non-negative regression targets, and runs
#'     \code{\link{compute_adversarial_weights}} between \code{train} and \code{test}.
#'   \item \strong{Phase-1 Smart Downsampling}: When \code{nrow(train) > max_search_rows},
#'     downsamples \strong{only} the feature-discovery table via
#'     \code{\link{subsample_for_discovery}} (preserving groups, temporal contiguity,
#'     rare-event counts, and test propensity weights) while keeping 100\% of \code{train}
#'     for Stage 3--5 retraining.
#'   \item \strong{Stage 2 (Unified Multi-Evaluator Discovery)}: Evolves features
#'     in a unified multi-evaluator island topology (\code{evaluation_strategy = "metacv"}
#'     when \code{nrow >= 1000}, non-time splits, and \code{islands >= 2}, else \code{"cv"})
#'     allowing cross-pollination across models and islands. When
#'     \code{supervised_stage4 = FALSE}, only unsupervised transformers run; when
#'     \code{supervised_stage4 = TRUE}, supervised transformers also participate in
#'     Stage 2 and are stripped to unfitted symbolic \code{seed_genes} before Stage 3
#'     so zero target encoding leaks into Stage 3/4.
#'   \item \strong{Stage 3 (Mega-Matrix Synthesis & View Tournament)}: Combines all
#'     unsupervised Stage 2 scout recipes via \code{ensemble_islands(..., method = "equal")},
#'     projects learned states onto 100\% of \code{train} and \code{test}, and selects the
#'     best feature view per evaluator via a fast CV View Tournament.
#'   \item \strong{Stage 4 (High-Capacity Retraining)}: Trains each model family on 100\%
#'     of its winning \code{train_mega} view with low learning rates, deep early-stopping
#'     ceilings (or \code{_mbo} / \code{_tabarena} tuning), and \code{bag_folds = TRUE},
#'     refitting any extracted \code{supervised_stage4} seed genes strictly inside each fold.
#'   \item \strong{Stage 5 (Stacking & Submission)}: Blends Stage 4 models via nested
#'     out-of-fold elastic-net stacking (\code{ensemble_islands(..., method = "stack")})
#'     and builds a ready-to-submit \code{data.table} (writing \code{submission_file} if given).
#' }
#'
#' @param train Training \code{data.frame} or \code{data.table} containing \code{target_col}.
#' @param test Test \code{data.frame} or \code{data.table}.
#' @param target_col Character string naming the target column in \code{train}.
#' @param id_col Optional character string naming an identifier column to exclude from
#'   features and prepend to \code{$submission}.
#' @param task Modeling task: \code{"auto"} (default), \code{"classification"},
#'   \code{"multiclass"}, or \code{"regression"}.
#' @param metric Optimization metric name (e.g. \code{"auto"}, \code{"ts_refinement"},
#'   \code{"auc"}, \code{"aucpr"}, \code{"f1"}, \code{"mcc"}, \code{"qwk"}, \code{"rmsle"},
#'   \code{"mae"}, \code{"smape"}) or custom metric function.
#' @param ensemble_metric Optional evaluation metric used for Stage 5 ensembling
#'   and final stacked CV fitness reporting (default \code{NULL}, inheriting
#'   \code{metric}). Set to \code{"auc"} when optimizing calibration metrics like
#'   \code{"ts_refinement"} during Stage 2 & 4 feature evolution/training, so that
#'   Stage 5 ensembling automatically uses rank averaging and reports an honest CV AUC.
#' @param preset Compute budget preset: \code{"standard"} (competition playbook defaults),
#'   \code{"fast"} (quick smoke/baseline run), or \code{"max"} (deep schedule).
#' @param preset_overrides Optional named list of hyperparameter values overriding preset
#'   defaults (e.g. \code{list(s4_mlp_epochs = 500L, s4_lgb_lr = 0.01)}). When RealMLP epochs
#'   are overridden and \code{s2_mlp_es} or \code{s4_mlp_es} is not explicitly specified,
#'   early stopping patience automatically tracks total epochs to ensure all cyclic annealing
#'   phases complete while retaining optimal validation checkpointing.
#' @param evaluators Character vector of model families to run (default
#'   \code{c("lightgbm", "xgboost", "realmlp")}). Unavailable packages are skipped with a warning.
#' @param islands_per_evaluator Optional integer specifying the number of Stage 2 discovery
#'   islands to spawn per evaluator in the shared multi-evaluator island topology. When
#'   \code{NULL} (default), uses the preset default (\code{1L} for \code{"fast"}, \code{2L}
#'   for \code{"standard"}, \code{3L} for \code{"max"}; single-evaluator runs use at least
#'   \code{cfg$islands} islands). Setting \code{islands_per_evaluator >= 2L} enables simultaneous
#'   intra-evaluator and inter-evaluator gene cross-pollination.
#' @param tune_stage4 Optional Stage 4 hyperparameter optimization strategy:
#'   \code{"none"} (default, uses high-capacity fixed schedules), \code{"tabarena"} (tunes
#'   each model family using its TabArena parameter space via \pkg{mlr3mbo} Bayesian
#'   Optimization), or \code{"mbo"} (uses standard MBO tuning spaces). Stage 2 feature
#'   discovery always uses fast base surrogates so genetic search runs at peak throughput.
#' @param evaluator_args Optional nested list of model-specific or stage-specific training
#'   arguments passed into \code{\link{evolve_features}} (e.g.
#'   \code{list(realmlp = list(n_cycles = 6L), lightgbm = list(max_depth = 8L))} or
#'   \code{list(realmlp = list(stage4 = list(early_stopping_rounds = 50L)))}).
#' @param cv_folds Number of cross-validation folds for Stage 4 retraining and stacking (default \code{5L}).
#' @param cv_strategy Cross-validation split strategy: \code{"random"},
#'   \code{"stratified_group"}, \code{"group"}, or \code{"time"}.
#' @param group_col Optional group column name when \code{cv_strategy} is grouped.
#' @param time_col Optional timestamp/order column name when \code{cv_strategy = "time"}.
#' @param target_transform Regression target transform: \code{"auto"} (selects \code{"log1p"}
#'   when skewness > 1.5 and \code{min(y) >= 0}), \code{"none"}, \code{"log1p"},
#'   \code{"yeo_johnson"}, or \code{"rank_gauss"}.
#' @param complexity_penalty Optional Stage 2 complexity penalty multiplier: \code{NULL}
#'   (default, uses \code{0.30} for all-neural runs or \code{0.25} otherwise, or
#'   \code{preset_overrides$s2_complexity_penalty}), a non-negative number, or
#'   \code{"none"} (disables complexity penalty).
#' @param complexity_mode Stage 2 complexity penalty strategy: \code{"auto"} (default,
#'   uses \code{"pac_bayes_dynamic"} when discovery rows < 10000 and
#'   \code{"bic_dynamic"} otherwise), \code{"bic_dynamic"}, \code{"bic"},
#'   \code{"pac_bayes_dynamic"}, \code{"pac_bayes"}, or \code{"none"}.
#' @param sd_penalty Optional Stage 2 fold standard-error penalty multiplier: \code{NULL}
#'   (default, uses the preset's \code{s2_sd_penalty}), a non-negative number, or
#'   \code{"none"} (disables fold SD penalty).
#' @param max_search_rows Maximum rows used in Stage 2 feature discovery (default \code{200000L};
#'   set \code{NULL} or \code{Inf} to disable Phase-1 subsampling). Stage 4 always trains on all rows.
#' @param drop_drifting Logical (default \code{FALSE}). If \code{TRUE}, drops raw columns whose
#'   single-feature train-vs-test AUC exceeds \code{drift_auc_threshold}.
#' @param drift_auc_threshold Single-feature adversarial AUC cutoff (default \code{0.85}).
#' @param supervised_stage4 Logical (default \code{FALSE}). If \code{TRUE}, enables
#'   supervised encoders directly inside Stage 2 discovery, strips supervised (and
#'   downstream) genes before Stage 3 Mega-Matrix synthesis so \code{train_mega} contains
#'   zero target leakage, and passes those \strong{unfitted} symbolic gene formulas via
#'   \code{seed_genes} into Stage 3 View Tournament and Stage 4's
#'   \code{generations = 1, pop_size = 1} deep fold-bagged refit.
#' @param bag_folds Logical (default \code{TRUE}). Retains and averages all \code{cv_folds}
#'   fold models during test prediction.
#' @param rank_average Logical, \code{"auto"}, or NULL. If \code{TRUE}, ranks predictions
#'   to uniform percentiles prior to stacking and inference. If \code{"auto"}, competes
#'   unranked and rank-transformed stacking spaces via nested CV when the ensemble metric
#'   is rank-invariant. If \code{NULL} (default), automatically defaults to \code{TRUE}
#'   if \code{metric} is rank-invariant (e.g. \code{"auc"}, \code{"aucpr"}), and
#'   \code{FALSE} otherwise.
#' @param stage5_stack_space Character string. Blending space for Stage 5 stacking:
#'   \code{"auto"} (default, competes spaces via nested CV), \code{"prob"},
#'   \code{"logit"}, or \code{"rank"}.
#' @param stage5_residual_blender Character string. Optional second-stage residual model
#'   fit on top of Stage 5 ensemble margins: \code{"none"} (default), \code{"auto"}
#'   (nested-CV gated competition between ridge and shallow depth-2 LightGBM residual
#'   models with base-model disagreement meta-features), \code{"lm"},
#'   \code{"spline_lm"}, or \code{"gbm"}.
#' @param stage5_method Character string. Stage 5 ensembling strategy: \code{"auto"}
#'   (default, nested-CV tournament across \code{"stack"}, \code{"ridge_stack"},
#'   \code{"laps"}, \code{"stack_laps"}, and \code{"equal"}), \code{"stack"},
#'   \code{"ridge_stack"}, \code{"caruana"}, \code{"laps"}, or \code{"equal"}.
#' @param stage4_portfolio_k Optional positive integer specifying how many diverse
#'   top-K BHBO configurations to retain per tuned Stage 4 evaluator for Stage 5
#'   ensembling (default \code{NULL}, using \code{3L} for tuned non-TabWeave/GLT models).
#' @param stage4_seeds Optional positive integer or named numeric vector/list
#'   specifying how many independent random seeds to bag per Stage 4 evaluator on
#'   the canonical CV folds (default \code{NULL}: \code{2L} for neural models
#'   \code{realmlp}/\code{tabm} under \code{preset = "max"}, \code{1L} otherwise).
#'   Tuned evaluators tune once on seed 1 and bag additional seeds using the winning
#'   hyperparameters.
#' @param stage4_oof_stack_features Character string. Controls CV-gated Level-1.5
#'   cross-family OOF meta-feature probing in Stage 3 (\code{ridge_oof_encode} for
#'   tree models; \code{lgb_oof_encode} for neural/linear models, fit strictly inside
#'   each outer training fold). Accepted for Stage 4 only when it beats the pure
#'   winning view across Stage 3 confirmation folds (>= 60% fold consensus and
#'   noise-adjusted margin); when accepted, the pure view is preserved as the
#'   Stage 4 multi-view runner-up to protect Stage 5 ensemble diversity:
#'   \code{"auto"} (default, follows preset: \code{FALSE} in \code{"fast"},
#'   \code{TRUE} in \code{"standard"}/\code{"max"}), \code{"all"} (probe on all
#'   presets), or \code{"none"}.
#' @param stage4_multi_view Character string. Controls Stage 4 multi-view diversity
#'   training on each evaluator's distinct Stage 3 runner-up feature view:
#'   \code{"auto"} (default, active in \code{"max"} preset), \code{"all"}, or
#'   \code{"none"}.
#' @param stage3_dae Character string. Controls transductive Stage 3 Swap-Noise
#'   Denoising Autoencoder feature synthesis (\code{dae_tr_1..C} + \code{dae_tr_recon})
#'   fitted on unlabeled \code{train + test} and vetted per evaluator by Stage 3
#'   Block-LOFO: \code{"auto"} (default, active in \code{"max"} preset), \code{"all"},
#'   or \code{"none"}.
#' @param pseudo_label Character string. Optional Stage 4.5 fold-honest soft
#'   pseudo-labeling using high-confidence Stage 5 test predictions injected strictly
#'   into training folds (never validation folds) and accepted only if outer CV improves:
#'   \code{"none"} (default), \code{"auto"} (active in \code{"max"} preset), or
#'   \code{"soft"} (force attempt on all presets).
#' @param ensemble_residual_round Character string. Optional Stage 2b targeted
#'   feature discovery against the combined Stage 5 ensemble's OOF residuals using
#'   \code{rcpp_score_residual_proposals()}, accepted only if re-stacking strictly
#'   improves honest nested CV: \code{"none"} (default), \code{"auto"} (active in
#'   \code{"max"} preset), or \code{"all"}.
#' @param transductive Character or logical. Unsupervised Stage 3 transductive feature
#'   fitting mode: \code{"auto"} (default, fits Stage 3 unsupervised transformer states
#'   on unlabeled \code{train + test} rows when \code{cv_strategy != "time"}),
#'   \code{"all"} / \code{TRUE} (always refit Stage 3 unsupervised states on
#'   \code{train + test}), or \code{"none"} / \code{FALSE} (fit Stage 3 states on
#'   discovery data only). Targets are never used during transductive refitting.
#' @param external_oof Optional named list of precomputed external out-of-fold models
#'   to stack alongside Stage 4 models in Stage 5 without retraining. Each element
#'   may be an \code{evo_recipe} created by \code{\link{as_oof_recipe}} or a
#'   \code{list(oof = ..., test = ...)}. When provided, predictions must match
#'   \code{nrow(train)} and \code{nrow(test)} aligned to the canonical fold partition.
#' @param fold_ids Optional atomic vector of length \code{nrow(train)} specifying
#'   canonical cross-validation fold assignments shared across Stage 4 models,
#'   Stage 5 nested stacking, and \code{external_oof} entries.
#' @param submission_file Optional file path to write \code{$submission} via \code{data.table::fwrite()}.
#' @param threads Integer thread count (default \code{default_threads()}).
#' @param seed Integer RNG seed for reproducibility (caller's \code{.Random.seed} is preserved).
#' @param verbose Logical or integer verbosity level.
#' @return An S3 object of class \code{"evo_competition_run"} containing:
#'   \code{predictions}, \code{submission}, \code{final_model} (\code{evo_ensemble} or
#'   \code{evo_recipe}), \code{islands_per_evaluator}, \code{stage2_island_evaluators},
#'   \code{stage2_recipes}, \code{stage3_views}, \code{stage3_view_types},
#'   \code{stage4_recipes}, \code{scout_ensemble}, \code{train_mega}, \code{test_mega},
#'   \code{adversarial}, \code{task}, \code{metric}, \code{target_transform},
#'   \code{discovery_rows}, \code{train_rows}, \code{fold_ids}, \code{transductive},
#'   and \code{stage4_fitness}.
#' @export
run_competition_pipeline <- function(
  train,
  test,
  target_col,
  id_col = NULL,
  task = c("auto", "classification", "multiclass", "regression"),
  metric = "auto",
  ensemble_metric = NULL,
  preset = c("standard", "fast", "max"),
  preset_overrides = list(),
  evaluators = c("lightgbm", "xgboost", "realmlp"),
  islands_per_evaluator = NULL,
  tune_stage4 = c("none", "tabarena", "mbo"),
  evaluator_args = list(),
  cv_folds = 5L,
  cv_strategy = c("random", "stratified_group", "group", "time"),
  group_col = NULL,
  time_col = NULL,
  target_transform = c("auto", "none", "log1p", "yeo_johnson", "rank_gauss"),
  complexity_penalty = NULL,
  complexity_mode = c("auto", "bic_dynamic", "bic", "pac_bayes_dynamic", "pac_bayes", "none"),
  sd_penalty = NULL,
  max_search_rows = 200000L,
  drop_drifting = FALSE,
  drift_auc_threshold = 0.85,
  supervised_stage4 = FALSE,
  bag_folds = TRUE,
  rank_average = NULL,
  stage5_stack_space = c("auto", "prob", "logit", "rank"),
  stage5_residual_blender = c("none", "auto", "lm", "spline_lm", "gbm"),
  stage5_method = c("auto", "stack", "ridge_stack", "caruana", "laps", "equal"),
  stage4_portfolio_k = NULL,
  stage4_seeds = NULL,
  stage4_oof_stack_features = c("auto", "none", "all"),
  stage4_multi_view = c("auto", "none", "all"),
  stage3_dae = c("auto", "none", "all"),
  pseudo_label = c("none", "auto", "soft"),
  ensemble_residual_round = c("none", "auto", "all"),
  transductive = c("auto", "all", "none"),
  external_oof = NULL,
  fold_ids = NULL,
  submission_file = NULL,
  threads = default_threads(),
  seed = 42L,
  verbose = TRUE
) {
  t_pipe_start <- proc.time()[["elapsed"]]
  t_s0_start <- t_pipe_start
  if (!is.data.frame(train) || nrow(train) < 10L) {
    stop("'train' must be a data.frame or data.table with at least 10 rows.")
  }
  if (!is.data.frame(test) || nrow(test) < 1L) {
    stop("'test' must be a data.frame or data.table with at least 1 row.")
  }
  if (!is.character(target_col) || length(target_col) != 1L || !target_col %in% names(train)) {
    stop(sprintf("Target column '%s' not found in 'train'.", as.character(target_col)[1L]))
  }
  if (anyNA(train[[target_col]])) {
    stop(sprintf("Target column '%s' contains missing (NA) values.", target_col))
  }
  if (!is.null(id_col)) {
    if (!is.character(id_col) || length(id_col) != 1L || !id_col %in% names(test)) {
      stop("'id_col' must be NULL or name an existing column in 'test'.")
    }
  }

  preset <- match.arg(preset)
  tune_stage4 <- match.arg(tune_stage4)
  complexity_mode <- match.arg(complexity_mode)
  if (!is.null(complexity_penalty) && !identical(complexity_penalty, "none")) {
    if (!is.numeric(complexity_penalty) || length(complexity_penalty) != 1L ||
        is.na(complexity_penalty) || !is.finite(complexity_penalty) || complexity_penalty < 0) {
      stop("'complexity_penalty' must be NULL, 'none', or a non-negative number.")
    }
  }
  if (!is.null(sd_penalty) && !identical(sd_penalty, "none")) {
    if (!is.numeric(sd_penalty) || length(sd_penalty) != 1L ||
        is.na(sd_penalty) || !is.finite(sd_penalty) || sd_penalty < 0) {
      stop("'sd_penalty' must be NULL, 'none', or a non-negative number.")
    }
  }
  stage5_stack_space <- match.arg(stage5_stack_space)
  stage5_residual_blender <- match.arg(stage5_residual_blender)
  stage5_method <- match.arg(stage5_method)
  stage4_oof_stack_features <- match.arg(stage4_oof_stack_features)
  stage4_multi_view <- match.arg(stage4_multi_view)
  stage3_dae <- match.arg(stage3_dae)
  pseudo_label <- match.arg(pseudo_label)
  ensemble_residual_round <- match.arg(ensemble_residual_round)
  if (!is.null(stage4_portfolio_k)) {
    if (!is.numeric(stage4_portfolio_k) || length(stage4_portfolio_k) != 1L ||
        is.na(stage4_portfolio_k) || !is.finite(stage4_portfolio_k) || stage4_portfolio_k < 1) {
      stop("'stage4_portfolio_k' must be NULL or a positive integer >= 1.")
    }
    stage4_portfolio_k <- as.integer(stage4_portfolio_k)
  }
  use_transductive <- if (is.logical(transductive) && length(transductive) == 1L && !is.na(transductive)) {
    isTRUE(transductive)
  } else {
    tr_mode <- match.arg(transductive, c("auto", "all", "none"))
    if (identical(tr_mode, "all")) {
      TRUE
    } else if (identical(tr_mode, "none")) {
      FALSE
    } else {
      !identical(cv_strategy, "time")
    }
  }
  any_tuned_input <- any(vapply(evaluators, function(e) {
    is.character(e) && length(e) == 1L && has_evaluator(e) && is_tuned_evaluator(e)
  }, logical(1L)))
  if (tune_stage4 %in% c("tabarena", "mbo") || any_tuned_input) {
    uses_mbo <- function(x) {
      if (!is.list(x)) return(FALSE)
      if (!is.null(x$tune_strategy) && identical(as.character(x$tune_strategy)[1L], "mbo")) return(TRUE)
      any(vapply(x, uses_mbo, logical(1L)))
    }
    tune_strat <- if (uses_mbo(evaluator_args)) "mbo" else "bhbo"
    req_pkgs <- .required_tuner_packages(tune_strat)
    missing_pkgs <- req_pkgs[!vapply(req_pkgs, requireNamespace, logical(1L), quietly = TRUE)]
    if (length(missing_pkgs) > 0L) {
      stop(sprintf(
        "Tuned evaluation (tune_stage4 = '%s', tune_strategy = '%s') requires packages: %s. Please install them.",
        tune_stage4, tune_strat,
        paste(missing_pkgs, collapse = ", ")
      ))
    }
  }
  cv_strategy <- match.arg(cv_strategy)
  cv_folds <- as.integer(cv_folds)
  if (is.na(cv_folds) || cv_folds < 2L) stop("'cv_folds' must be an integer >= 2.")
  if (!is.null(islands_per_evaluator)) {
    if (!is.numeric(islands_per_evaluator) || length(islands_per_evaluator) != 1L ||
        is.na(islands_per_evaluator) || !is.finite(islands_per_evaluator) ||
        islands_per_evaluator < 1) {
      stop("'islands_per_evaluator' must be NULL or a positive integer >= 1.")
    }
  }
  cfg <- .competition_preset_config(preset, overrides = preset_overrides)
  active_evaluators <- .resolve_competition_evaluators(evaluators)

  env_state <- setup_core_env(threads = threads, max_clustering_size = cfg$clust_cap, seed = seed)
  on.exit(restore_core_env(env_state), add = TRUE)

  old_red <- getOption("evoFE.redundancy_cor_threshold")
  old_imp <- getOption("evoFE.importance_threshold")
  if (is.null(old_red)) options(evoFE.redundancy_cor_threshold = 0.99)
  if (is.null(old_imp)) options(evoFE.importance_threshold = 0.002)
  on.exit(options(evoFE.redundancy_cor_threshold = old_red, evoFE.importance_threshold = old_imp), add = TRUE)

  y_vec <- train[[target_col]]
  resolved_task <- .infer_task_type(y_vec, task)
  resolved_metric <- if (identical(metric, "auto")) {
    if (resolved_task %in% c("classification", "multiclass")) "ts_refinement" else "default"
  } else {
    metric
  }
  validate_metric(resolved_metric, resolved_task)
  resolved_metric <- canonical_metric_name(resolved_metric, resolved_task)

  resolved_ens_metric <- if (!is.null(ensemble_metric)) {
    validate_metric(ensemble_metric, resolved_task)
    canonical_metric_name(ensemble_metric, resolved_task)
  } else if (isTRUE(rank_average) && !metric_is_rank_invariant(resolved_metric, resolved_task) &&
             resolved_task %in% c("classification", "multiclass")) {
    "auc"
  } else {
    resolved_metric
  }

  resolved_rank_avg <- if (identical(stage5_stack_space, "rank")) {
    TRUE
  } else if (!is.null(rank_average)) {
    if (is.character(rank_average) && length(rank_average) == 1L && identical(rank_average, "auto")) {
      "auto"
    } else if (is.logical(rank_average) && length(rank_average) == 1L) {
      rank_average
    } else {
      stop("'rank_average' must be a logical scalar (TRUE or FALSE), 'auto', or NULL.")
    }
  } else {
    metric_is_rank_invariant(resolved_ens_metric, resolved_task)
  }
  resolved_tt <- .resolve_target_transform(y_vec, resolved_task, target_transform, metric = resolved_metric)

  test_ids <- if (!is.null(id_col)) test[[id_col]] else NULL
  excl_cols <- unique(c(target_col, id_col))
  shared_features <- intersect(setdiff(names(train), excl_cols), setdiff(names(test), excl_cols))
  if (length(shared_features) == 0L) {
    stop("No shared feature columns found between 'train' and 'test'.")
  }

  # Fail-fast validation of external_oof dimensions & structure before Stage 2 discovery runs
  if (!is.null(external_oof)) {
    if (!is.list(external_oof)) {
      stop("'external_oof' must be NULL or a named list of evo_recipe objects / list(oof = ..., test = ...) entries.")
    }
    ext_nms_chk <- names(external_oof)
    if (is.null(ext_nms_chk)) ext_nms_chk <- paste0("ext_", seq_along(external_oof))
    n_tr_chk <- nrow(train)
    n_te_chk <- nrow(test)
    for (ei_chk in seq_along(external_oof)) {
      enm_chk <- if (nzchar(ext_nms_chk[ei_chk])) ext_nms_chk[ei_chk] else paste0("ext_", ei_chk)
      ent_chk <- external_oof[[ei_chk]]
      if (inherits(ent_chk, "evo_recipe")) {
        vp_chk <- ent_chk$best_individual$val_preds
        if (is.null(vp_chk) || NROW(vp_chk) != n_tr_chk) {
          stop(sprintf("external_oof[['%s']] OOF predictions have %d rows, expected nrow(train) = %d.",
                       enm_chk, if (is.null(vp_chk)) 0L else NROW(vp_chk), n_tr_chk))
        }
        tp_chk <- if (!is.null(ent_chk$best_individual$precomputed_model)) {
          ent_chk$best_individual$precomputed_model$test_preds
        } else if (is.list(ent_chk$best_model)) {
          ent_chk$best_model$test_preds
        } else {
          NULL
        }
        if (!is.null(tp_chk) && NROW(tp_chk) != n_te_chk) {
          stop(sprintf("external_oof[['%s']] test predictions have %d rows, expected nrow(test) = %d.",
                       enm_chk, NROW(tp_chk), n_te_chk))
        }
      } else if (is.list(ent_chk) && !is.null(ent_chk$oof)) {
        if (NROW(ent_chk$oof) != n_tr_chk) {
          stop(sprintf("external_oof[['%s']]$oof has %d rows, expected nrow(train) = %d.",
                       enm_chk, NROW(ent_chk$oof), n_tr_chk))
        }
        if (!is.null(ent_chk$test) && NROW(ent_chk$test) != n_te_chk) {
          stop(sprintf("external_oof[['%s']]$test has %d rows, expected nrow(test) = %d.",
                       enm_chk, NROW(ent_chk$test), n_te_chk))
        }
      } else {
        stop(sprintf("external_oof[['%s']] must be an evo_recipe or list(oof = ..., test = ...).", enm_chk))
      }
    }
  }

  train_dt <- shallow_copy_dt(.shallow_select_dt(data.table::as.data.table(train), c(shared_features, target_col)))
  test_dt <- shallow_copy_dt(.shallow_select_dt(data.table::as.data.table(test), shared_features))
  .harmonize_train_test_types(train_dt, test_dt, shared_features)

  # Stage 0 hygiene: drop strictly constant / all-NA raw columns (preserving group/time columns)
  protected_raw <- unique(c(group_col, time_col))
  dropped_const_cols <- .detect_constant_feature_cols(train_dt, shared_features, protected_cols = protected_raw)
  if (length(dropped_const_cols) > 0L) {
    keep_tr_c <- setdiff(names(train_dt), dropped_const_cols)
    keep_te_c <- setdiff(names(test_dt), dropped_const_cols)
    train_dt <- train_dt[, keep_tr_c, with = FALSE]
    test_dt <- test_dt[, keep_te_c, with = FALSE]
    shared_features <- setdiff(shared_features, dropped_const_cols)
  }

  # Stage 0: Adversarial covariate-shift check
  raw_col_schema <- .capture_raw_schema(train_dt, shared_features)
  adv_info <- compute_adversarial_weights(
    train_dt, test_dt,
    target_col = target_col,
    drift_auc_threshold = drift_auc_threshold
  )
  dropped_drift_cols <- character(0)
  if (isTRUE(drop_drifting) && length(adv_info$drifting_features) > 0L) {
    protected <- unique(c(group_col, time_col))
    cand_drop <- setdiff(adv_info$drifting_features, protected)
    if (length(cand_drop) > 0L && length(cand_drop) < length(shared_features)) {
      dropped_drift_cols <- cand_drop
      keep_tr <- setdiff(names(train_dt), dropped_drift_cols)
      keep_te <- setdiff(names(test_dt), dropped_drift_cols)
      train_dt <- train_dt[, keep_tr, with = FALSE]
      test_dt <- test_dt[, keep_te, with = FALSE]
      shared_features <- setdiff(shared_features, dropped_drift_cols)
    }
  }

  show_msg <- isTRUE(verbose) || (is.numeric(verbose) && verbose >= 1L)
  if (show_msg) {
    message(sprintf(
      "[Stage 0] Task: %s | Metric: %s | TargetTransform: %s | Adversarial AUC: %.4f",
      resolved_task,
      if (is.character(resolved_metric)) resolved_metric else "custom",
      resolved_tt,
      adv_info$adversarial_auc
    ))
    if (length(dropped_const_cols) > 0L) {
      message(sprintf(
        "[Stage 0] Dropped %d constant/all-NA raw feature(s): %s",
        length(dropped_const_cols),
        paste(utils::head(dropped_const_cols, 5L), collapse = ", ")
      ))
    }
    if (is.finite(adv_info$adversarial_auc) && adv_info$adversarial_auc >= 0.65 && length(adv_info$feature_auc) > 0L) {
      top_d <- utils::head(adv_info$feature_auc, 3L)
      top_str <- paste(sprintf("%s(%.3f)", names(top_d), as.numeric(top_d)), collapse = ", ")
      message(sprintf("[Stage 0] Covariate shift detected (AUC %.4f); top drifting features: %s",
                      adv_info$adversarial_auc, top_str))
    }
  }

  # Phase-1 Smart Downsampling (Stage 2 Discovery ONLY; Stage 3-5 use 100% of train_dt)
  eff_adv_w <- if (is.finite(adv_info$adversarial_auc) && adv_info$adversarial_auc >= 0.60) {
    adv_info$weights
  } else {
    NULL
  }
  search_dt <- subsample_for_discovery(
    data = train_dt,
    target_col = target_col,
    max_rows = max_search_rows,
    task = resolved_task,
    cv_strategy = cv_strategy,
    group_col = group_col,
    time_col = time_col,
    adv_weights = eff_adv_w,
    seed = seed
  )
  n_discovery <- nrow(search_dt)
  if (show_msg && isTRUE(attr(search_dt, "subsampled"))) {
    message(sprintf(
      "[Phase 1] Subsampled %d -> %d rows for Stage 2 feature discovery (full %d rows retained for Stage 4).",
      nrow(train_dt), n_discovery, nrow(train_dt)
    ))
  }

  # Stage 2: Unified multi-evaluator island discovery
  t_s0_sec <- proc.time()[["elapsed"]] - t_s0_start
  t_s2_start <- proc.time()[["elapsed"]]
  all_t <- names(evo_transformers)
  unsup_t <- all_t[!vapply(all_t, is_supervised_transformer, logical(1L))]
  sup_t <- all_t[vapply(all_t, is_supervised_transformer, logical(1L))]

  if (!is.null(islands_per_evaluator)) {
    eff_ipe <- as.integer(islands_per_evaluator)
    s2_island_evaluators <- rep(active_evaluators, each = eff_ipe)
  } else if ("islands_per_evaluator" %in% names(preset_overrides)) {
    eff_ipe <- max(1L, as.integer(cfg$islands_per_evaluator))
    s2_island_evaluators <- rep(active_evaluators, each = eff_ipe)
  } else if ("islands" %in% names(preset_overrides)) {
    total_req <- max(1L, as.integer(cfg$islands))
    s2_island_evaluators <- rep(active_evaluators, length.out = total_req)
    eff_ipe <- as.integer(ceiling(total_req / length(active_evaluators)))
  } else {
    eff_ipe <- max(1L, as.integer(cfg$islands_per_evaluator))
    if (length(active_evaluators) == 1L && eff_ipe < as.integer(cfg$islands)) {
      eff_ipe <- as.integer(cfg$islands)
    }
    s2_island_evaluators <- rep(active_evaluators, each = eff_ipe)
  }
  total_s2_islands <- length(s2_island_evaluators)

  base_evals <- vapply(active_evaluators, get_base_evaluator, character(1L))
  all_mlp <- all(base_evals %in% c("realmlp", "tabm", "tabweave_v0.4", "tabweave_v0.5"))

  raw_s2_comp_pen <- if (!is.null(complexity_penalty)) complexity_penalty else cfg$s2_complexity_penalty
  raw_s2_comp_mode <- if (!identical(complexity_mode, "auto")) {
    complexity_mode
  } else if (!is.null(cfg$s2_complexity_mode) && !identical(cfg$s2_complexity_mode, "auto")) {
    cfg$s2_complexity_mode
  } else {
    "auto"
  }
  raw_s2_comp_mode <- match.arg(
    raw_s2_comp_mode,
    c("auto", "bic_dynamic", "bic", "pac_bayes_dynamic", "pac_bayes", "none")
  )
  if (identical(raw_s2_comp_pen, "none") || identical(raw_s2_comp_mode, "none")) {
    s2_comp_pen <- 0
    s2_comp_mode <- "none"
  } else {
    s2_comp_pen <- if (!is.null(raw_s2_comp_pen)) {
      if (!is.numeric(raw_s2_comp_pen) || length(raw_s2_comp_pen) != 1L ||
          is.na(raw_s2_comp_pen) || !is.finite(raw_s2_comp_pen) || raw_s2_comp_pen < 0) {
        stop("'complexity_penalty' / 's2_complexity_penalty' must be NULL, 'none', or a non-negative number.")
      }
      as.numeric(raw_s2_comp_pen)
    } else if (all_mlp) {
      0.30
    } else {
      0.25
    }
    s2_comp_mode <- if (identical(raw_s2_comp_mode, "auto")) {
      if (n_discovery < 10000L) "pac_bayes_dynamic" else "bic_dynamic"
    } else {
      raw_s2_comp_mode
    }
  }

  raw_s2_sd_pen <- if (!is.null(sd_penalty)) sd_penalty else cfg$s2_sd_penalty
  if (is.null(raw_s2_sd_pen) || identical(raw_s2_sd_pen, "none")) {
    s2_sd_pen <- 0
  } else {
    if (!is.numeric(raw_s2_sd_pen) || length(raw_s2_sd_pen) != 1L ||
        is.na(raw_s2_sd_pen) || !is.finite(raw_s2_sd_pen) || raw_s2_sd_pen < 0) {
      stop("'sd_penalty' / 's2_sd_penalty' must be NULL, 'none', or a non-negative number.")
    }
    s2_sd_pen <- as.numeric(raw_s2_sd_pen)
  }

  use_metacv <- (n_discovery >= 1000L) && (cv_strategy != "time") && (total_s2_islands >= 2L)
  mig_cfg <- if (total_s2_islands >= 2L) {
    migration_config(
      topology = topology_complete(islands = total_s2_islands),
      policy = policy_gibbs_pull(stagnation_threshold = 2L, temperature = 1.0),
      payload = "gene_only"
    )
  } else {
    NULL
  }

  base_seed <- if (!is.null(seed)) as.integer(seed) else 42L
  s2_ev_args_map <- stats::setNames(lapply(active_evaluators, function(ev) {
    ev_args <- .evaluator_stage_args(ev, stage = 2L, cfg = cfg, n_rows = n_discovery, custom_evaluator_args = evaluator_args)
    .map_evaluator_args_for_evolve(ev_args)
  }), active_evaluators)

  if (show_msg) {
    message(sprintf(
      "[Stage 2] Discovering features in unified %d-island topology (%d/evaluator): %s...",
      total_s2_islands, eff_ipe, paste(s2_island_evaluators, collapse = ", ")
    ))
  }

  s2_common <- list(
    data = search_dt,
    target_col = target_col,
    task = resolved_task,
    evaluator = s2_island_evaluators,
    metric = resolved_metric,
    allowed_transformers = if (isTRUE(supervised_stage4)) all_t else unsup_t,
    evaluation_strategy = if (use_metacv) "metacv" else "cv",
    metacv_selection = if (use_metacv) "headroom" else "tournament",
    cv_folds = if (use_metacv) total_s2_islands else min(cv_folds, 5L),
    cv_strategy = cv_strategy,
    group_col = group_col,
    time_col = time_col,
    split_ratio = NULL,
    split_ids = NULL,
    holdout_frac = 0.0,
    test_data = NULL,
    sd_penalty = s2_sd_pen,
    confirm_top_k = if (length(unique(s2_island_evaluators)) == 1L && !use_metacv && cv_strategy != "time") cfg$s2_confirm_k else 0L,
    seed_genes = NULL,
    model_all_final_genes = TRUE,
    migration = mig_cfg,
    islands = total_s2_islands,
    migration_interval = 1L,
    migration_rate = 1L,
    gene_migration_prob = 0.25,
    generations = if (all_mlp) cfg$s2_mlp_gen else cfg$s2_gen,
    pop_size = if (all_mlp) cfg$s2_mlp_pop else cfg$s2_pop,
    complexity_penalty = s2_comp_pen,
    complexity_mode = s2_comp_mode,
    complexity_target = "all_features",
    target_transform = resolved_tt,
    threads = threads,
    max_clustering_size = min(cfg$clust_cap, n_discovery),
    seed = base_seed + 100L,
    evaluator_extra_args = s2_ev_args_map,
    train_final_model = FALSE,
    verbose = verbose
  )
  stage2_unified_recipe <- do.call(evolve_features, s2_common)

  stage2_recipes <- vector("list", length(active_evaluators))
  names(stage2_recipes) <- active_evaluators
  sup_seed_genes <- stats::setNames(vector("list", length(active_evaluators)), active_evaluators)
  sup_input_cols <- stats::setNames(vector("list", length(active_evaluators)), active_evaluators)
  for (ev in active_evaluators) {
    idx_j <- which(s2_island_evaluators == ev)
    ev_extra <- s2_ev_args_map[[ev]]
    if (length(active_evaluators) == 1L) {
      rec_ev <- stage2_unified_recipe
      rec_ev$evaluator <- ev
      rec_ev$extra_args <- ev_extra
      if (!is.null(rec_ev$best_individual)) {
        rec_ev$best_individual$extra_args <- ev_extra
      }
      if (!is.null(rec_ev$island_bests)) {
        for (k in seq_along(rec_ev$island_bests)) {
          rec_ev$island_bests[[k]]$extra_args <- ev_extra
        }
      }
    } else {
      ev_inds <- stage2_unified_recipe$island_bests[idx_j]
      for (k in seq_along(ev_inds)) {
        ev_inds[[k]]$extra_args <- ev_extra
      }
      ev_fits <- vapply(ev_inds, function(ind) {
        if (!is.null(ind$fitness) && is.finite(ind$fitness)) ind$fitness else -Inf
      }, numeric(1L))
      ev_hr <- if (!is.null(stage2_unified_recipe$island_headroom_closed)) {
        stage2_unified_recipe$island_headroom_closed[idx_j]
      } else NULL
      ev_im <- if (!is.null(stage2_unified_recipe$island_improvements)) {
        stage2_unified_recipe$island_improvements[idx_j]
      } else NULL
      best_ev_pos <- .pick_stage2_evaluator_champion(
        ev_inds = ev_inds,
        ev_fits = ev_fits,
        ev_headroom = ev_hr,
        ev_impr = ev_im,
        use_metacv = use_metacv
      )
      best_ev_ind <- ev_inds[[best_ev_pos]]
      u_best <- stage2_unified_recipe$best_individual
      u_matches <- !is.null(u_best) &&
        identical(u_best$evaluator, ev) &&
        is.finite(u_best$fitness) &&
        if (isTRUE(use_metacv)) {
          # In MetaCV, adopt unified best only if it was CV-pooled across folds (avoid cross-fold raw score bias)
          (!is.null(u_best$fold_metrics) && length(u_best$fold_metrics) > 1L)
        } else {
          (!is.finite(best_ev_ind$fitness) || u_best$fitness >= best_ev_ind$fitness)
        }
      if (u_matches) {
        best_ev_ind <- u_best
        best_ev_ind$extra_args <- ev_extra
      }
      rec_ev <- stage2_unified_recipe
      rec_ev$evaluator <- ev
      rec_ev$best_individual <- best_ev_ind
      rec_ev$island_bests <- ev_inds
      rec_ev$island_baselines <- stage2_unified_recipe$island_baselines[idx_j]
      rec_ev$island_best_fitness <- ev_fits
      rec_ev$island_improvements <- stage2_unified_recipe$island_improvements[idx_j]
      rec_ev$island_headroom_closed <- stage2_unified_recipe$island_headroom_closed[idx_j]
      rec_ev$oof_preds <- best_ev_ind$val_preds
      rec_ev$extra_args <- ev_extra
      rec_ev$alignment_cache <- new.env(hash = TRUE, parent = emptyenv())
      if (!u_matches) {
        rec_ev$best_model <- NULL
        rec_ev$fold_models <- NULL
      }
    }

    ev_sup_raw <- list()
    ev_req_inputs <- character(0)
    if (!is.null(rec_ev$best_individual)) {
      split_best <- .split_individual_tainted_genes(rec_ev$best_individual)
      rec_ev$best_individual <- split_best$unsup_ind
      if (length(split_best$sup_genes) > 0L) {
        ev_sup_raw <- c(ev_sup_raw, split_best$sup_genes)
        ev_req_inputs <- c(ev_req_inputs, split_best$sup_input_cols)
        rec_ev$best_model <- NULL
        rec_ev$fold_models <- NULL
      }
    }
    if (!is.null(rec_ev$island_bests) && is.list(rec_ev$island_bests)) {
      for (k in seq_along(rec_ev$island_bests)) {
        split_k <- .split_individual_tainted_genes(rec_ev$island_bests[[k]])
        rec_ev$island_bests[[k]] <- split_k$unsup_ind
        if (length(split_k$sup_genes) > 0L) {
          ev_sup_raw <- c(ev_sup_raw, split_k$sup_genes)
          ev_req_inputs <- c(ev_req_inputs, split_k$sup_input_cols)
        }
      }
    }
    sup_seed_genes[[ev]] <- if (length(ev_sup_raw) > 0L) normalize_seed_genes(ev_sup_raw, available_cols = NULL) else list()
    sup_input_cols[[ev]] <- unique(ev_req_inputs)
    stage2_recipes[[ev]] <- rec_ev
  }

  # Stage 3: Mega-Matrix Synthesis onto 100% of train_dt and test_dt
  t_s2_sec <- proc.time()[["elapsed"]] - t_s2_start
  t_s3_start <- proc.time()[["elapsed"]]
  # Preserve already-fitted stochastic manifold embeddings so Stage 4 trains on the
  # exact manifold orientation that earned Stage 2 fitness (projecting once via dedup)
  s3_preserve_stochastic <- c(
    "umap", "umap_genie", "umap_lumbermark",
    "pacmap", "pacmap_genie", "pacmap_lumbermark",
    "claris", "claris_score"
  )
  .apply_stage3_pool <- function(ind, pool_work_dt, state_cache, preds_cache) {
    stripped <- strip_individual_state(
      ind,
      keep_unsupervised = FALSE,
      preserve_transformers = s3_preserve_stochastic
    )
    needs_refit <- .individual_needs_state_fit(stripped)
    ind_in <- if (needs_refit) stripped else ind
    res_tr <- tryCatch(
      apply_individual(
        ind_in,
        shallow_copy_dt(pool_work_dt),
        val_data = NULL,
        target_col = NULL,
        allow_prune = TRUE,
        state_cache = state_cache,
        full_data = pool_work_dt,
        global_unsupervised = TRUE,
        validate_genes = FALSE,
        preds_cache_map = preds_cache
      ),
      error = function(e) NULL
    )
    if (!is.null(res_tr) && !is.null(res_tr$ind)) {
      out_pool <- if (!is.null(res_tr$full)) res_tr$full else pool_work_dt
      if (!is.null(res_tr$train)) {
        new_cols <- setdiff(names(res_tr$train), names(out_pool))
        for (nc in new_cols) {
          data.table::set(out_pool, j = nc, value = res_tr$train[[nc]])
        }
      }
      applied_ind <- strip_loo_state(res_tr$ind)
      list(
        ind = applied_ind,
        pool = out_pool,
        did_refit = needs_refit,
        features = extract_individual_features(applied_ind, target_col = target_col, unique = TRUE),
        ok = TRUE
      )
    } else {
      clean_ind <- strip_loo_state(ind)
      list(
        ind = clean_ind,
        pool = pool_work_dt,
        did_refit = FALSE,
        features = extract_individual_features(clean_ind, target_col = target_col, unique = TRUE),
        ok = FALSE
      )
    }
  }

  pool_unlabeled_dt <- NULL
  s3_refit_cache <- NULL
  s3_preds_cache <- NULL
  tr_feat_cols <- setdiff(names(train_dt), target_col)
  n_tr_rows <- nrow(train_dt)
  n_te_rows <- nrow(test_dt)
  if (isTRUE(use_transductive)) {
    x_tr_nolabel <- .shallow_select_dt(train_dt, tr_feat_cols)
    x_te_nolabel <- .shallow_select_dt(test_dt, intersect(tr_feat_cols, names(test_dt)))
    pool_unlabeled_dt <- data.table::rbindlist(list(x_tr_nolabel, x_te_nolabel), use.names = TRUE, fill = TRUE)
    rm(x_tr_nolabel, x_te_nolabel)
  } else if (isTRUE(attr(search_dt, "subsampled"))) {
    pool_unlabeled_dt <- shallow_copy_dt(.shallow_select_dt(train_dt, tr_feat_cols))
  }
  if (!is.null(pool_unlabeled_dt)) {
    s3_refit_cache <- new.env(hash = TRUE, parent = emptyenv())
    s3_preds_cache <- new.env(hash = TRUE, parent = emptyenv())
    data.table::setattr(pool_unlabeled_dt, ".global_state_cache", s3_refit_cache)
  }

  s3_pool_ok <- FALSE
  s3_all_features <- character(0L)
  if (length(stage2_recipes) >= 2L || total_s2_islands >= 2L) {
    scout_ens <- ensemble_islands(
      recipe = stage2_recipes,
      data = search_dt,
      target_col = target_col,
      method = "equal",
      threads = threads,
      train_models = FALSE,
      verbose = FALSE
    )
    if (!is.null(pool_unlabeled_dt) && length(scout_ens$active_recipes) > 0L) {
      did_trans <- FALSE
      all_ok <- TRUE
      for (nm_s3 in names(scout_ens$active_recipes)) {
        rf <- .apply_stage3_pool(scout_ens$active_recipes[[nm_s3]], pool_unlabeled_dt, s3_refit_cache, s3_preds_cache)
        scout_ens$active_recipes[[nm_s3]] <- rf$ind
        pool_unlabeled_dt <- rf$pool
        s3_all_features <- union(s3_all_features, rf$features)
        if (isTRUE(rf$did_refit)) did_trans <- TRUE
        if (!isTRUE(rf$ok)) all_ok <- FALSE
      }
      s3_pool_ok <- all_ok && length(s3_all_features) > 0L
      if (isTRUE(did_trans) && show_msg) {
        if (isTRUE(use_transductive)) {
          message(sprintf("[Stage 3] Transductively fitted unsupervised feature states on %d unlabeled train + test rows.",
                          nrow(pool_unlabeled_dt)))
        } else {
          message(sprintf("[Stage 3] Refitted unsupervised feature states on %d full training rows.",
                          nrow(pool_unlabeled_dt)))
        }
      }
    }
    if (s3_pool_ok && isTRUE(use_transductive) && nrow(pool_unlabeled_dt) == (n_tr_rows + n_te_rows)) {
      pool_filled <- .fill_missing_features(pool_unlabeled_dt, s3_all_features)
      keep_cols <- intersect(s3_all_features, names(pool_filled))
      train_mega <- pool_filled[seq_len(n_tr_rows), keep_cols, with = FALSE]
      test_mega <- pool_filled[(n_tr_rows + 1L):(n_tr_rows + n_te_rows), keep_cols, with = FALSE]
    } else if (s3_pool_ok && !isTRUE(use_transductive) && nrow(pool_unlabeled_dt) == n_tr_rows) {
      pool_filled <- .fill_missing_features(pool_unlabeled_dt, s3_all_features)
      keep_cols <- intersect(s3_all_features, names(pool_filled))
      train_mega <- pool_filled[, keep_cols, with = FALSE]
      test_mega <- stats::predict(scout_ens, newdata = test_dt)
    } else {
      train_mega <- stats::predict(scout_ens, newdata = train_dt)
      test_mega <- stats::predict(scout_ens, newdata = test_dt)
    }
  } else {
    scout_ens <- NULL
    if (!is.null(pool_unlabeled_dt) && !is.null(stage2_recipes[[1L]]$best_individual)) {
      rf <- .apply_stage3_pool(stage2_recipes[[1L]]$best_individual, pool_unlabeled_dt, s3_refit_cache, s3_preds_cache)
      stage2_recipes[[1L]]$best_individual <- rf$ind
      pool_unlabeled_dt <- rf$pool
      s3_all_features <- rf$features
      s3_pool_ok <- isTRUE(rf$ok) && length(s3_all_features) > 0L
      if (isTRUE(rf$did_refit) && show_msg) {
        if (isTRUE(use_transductive)) {
          message(sprintf("[Stage 3] Transductively fitted unsupervised feature states on %d unlabeled train + test rows.",
                          nrow(pool_unlabeled_dt)))
        } else {
          message(sprintf("[Stage 3] Refitted unsupervised feature states on %d full training rows.",
                          nrow(pool_unlabeled_dt)))
        }
      }
    }
    if (s3_pool_ok && isTRUE(use_transductive) && nrow(pool_unlabeled_dt) == (n_tr_rows + n_te_rows)) {
      pool_filled <- .fill_missing_features(pool_unlabeled_dt, s3_all_features)
      keep_cols <- intersect(s3_all_features, names(pool_filled))
      train_mega <- pool_filled[seq_len(n_tr_rows), keep_cols, with = FALSE]
      test_mega <- pool_filled[(n_tr_rows + 1L):(n_tr_rows + n_te_rows), keep_cols, with = FALSE]
    } else if (s3_pool_ok && !isTRUE(use_transductive) && nrow(pool_unlabeled_dt) == n_tr_rows) {
      pool_filled <- .fill_missing_features(pool_unlabeled_dt, s3_all_features)
      keep_cols <- intersect(s3_all_features, names(pool_filled))
      train_mega <- pool_filled[, keep_cols, with = FALSE]
      test_mega <- stats::predict(stage2_recipes[[1L]], newdata = test_dt)
    } else {
      train_mega <- stats::predict(stage2_recipes[[1L]], newdata = train_dt)
      test_mega <- stats::predict(stage2_recipes[[1L]], newdata = test_dt)
    }
  }
  pool_filled <- NULL
  stage2_unified_recipe <- NULL
  rm(pool_unlabeled_dt, pool_filled, stage2_unified_recipe, s3_refit_cache, s3_preds_cache)

  # Preserve group_col / time_col if Stage 2 active masks pruned them
  if (!data.table::is.data.table(train_mega)) train_mega <- data.table::as.data.table(train_mega)
  if (!data.table::is.data.table(test_mega)) test_mega <- data.table::as.data.table(test_mega)

  for (aux_col in unique(c(group_col, time_col))) {
    if (!is.null(aux_col) && nzchar(aux_col) && aux_col %in% names(train_dt) && !aux_col %in% names(train_mega)) {
      train_mega[[aux_col]] <- train_dt[[aux_col]]
      if (aux_col %in% names(test_dt)) {
        test_mega[[aux_col]] <- test_dt[[aux_col]]
      }
    }
  }

  # Ensure train_mega and test_mega have strictly identical feature schemas and column ordering
  mega_feat_cols <- setdiff(names(train_mega), target_col)
  missing_in_test <- setdiff(mega_feat_cols, names(test_mega))
  if (length(missing_in_test) > 0L) {
    n_te_mega <- nrow(test_mega)
    for (mfc in missing_in_test) {
      train_v <- train_mega[[mfc]]
      def_val <- if (is.numeric(train_v)) {
        m_val <- stats::median(train_v, na.rm = TRUE)
        if (is.na(m_val) || !is.finite(m_val)) 0.0 else m_val
      } else if (is.factor(train_v)) {
        factor(rep(NA_character_, n_te_mega), levels = levels(train_v), ordered = is.ordered(train_v))
      } else if (is.logical(train_v)) {
        rep(NA, n_te_mega)
      } else {
        rep(NA_character_, n_te_mega)
      }
      test_mega[, (mfc) := def_val]
    }
  }
  extra_in_test <- setdiff(names(test_mega), mega_feat_cols)
  if (length(extra_in_test) > 0L) {
    test_mega[, (extra_in_test) := NULL]
  }
  data.table::setcolorder(test_mega, mega_feat_cols)

  # Optional Stage 3 transductive Swap-Noise DAE block (vetted per evaluator by Stage 3 Block-LOFO)
  use_s3_dae <- identical(stage3_dae, "all") ||
    (identical(stage3_dae, "auto") && isTRUE(cfg$s3_dae))
  stage3_dae_spec <- NULL
  stage3_dae_sib_map <- NULL
  if (isTRUE(use_s3_dae)) {
    tr_tag <- if (isTRUE(use_transductive)) "transductively on train + test" else "on train"
    t_dae_start <- proc.time()[["elapsed"]]
    if (show_msg) {
      message(sprintf("[Stage 3 DAE] Fitting Swap-Noise DAE (%s)...", tr_tag))
    }
    dae_res <- .fit_stage3_transductive_dae(
      train_dt = train_dt,
      test_dt = test_dt,
      raw_features = shared_features,
      use_transductive = use_transductive,
      max_fit_rows = max(20000L, as.integer(cfg$clust_cap)),
      seed = base_seed,
      threads = threads
    )
    if (!is.null(dae_res)) {
      for (dj in seq_along(dae_res$out_cols)) {
        cn_d <- dae_res$out_cols[dj]
        data.table::set(train_mega, j = cn_d, value = as.numeric(dae_res$train_mat[, dj]))
        data.table::set(test_mega, j = cn_d, value = as.numeric(dae_res$test_mat[, dj]))
      }
      stage3_dae_spec <- dae_res$spec
      stage3_dae_sib_map <- dae_res$sibling_map
      if (show_msg) {
        t_dae_sec <- proc.time()[["elapsed"]] - t_dae_start
        fl <- dae_res$spec$model$final_loss
        loss_str <- if (!is.null(fl) && is.finite(fl)) sprintf(", loss: %.4f", fl) else ""
        message(sprintf("[Stage 3 DAE] Appended %d Swap-Noise DAE features (%s%s, %.2fs).",
                        length(dae_res$out_cols), tr_tag, loss_str, t_dae_sec))
      }
    } else if (show_msg) {
      message("[Stage 3 DAE] Skipped (insufficient numeric columns or rows).")
    }
  }

  # Stage 3 leak-free unsupervised Mega-Matrix hygiene (never touches target or raw/protected cols)
  hyg_res <- .prune_mega_matrix_hygiene(
    train_mega = train_mega,
    test_mega = test_mega,
    protected_cols = unique(c(shared_features, group_col, time_col, unlist(sup_input_cols, use.names = FALSE))),
    target_col = target_col
  )
  train_mega <- hyg_res$train_mega
  test_mega <- hyg_res$test_mega
  dropped_mega_cols <- c(hyg_res$dropped_const, hyg_res$dropped_collinear)

  train_mega[[target_col]] <- train_dt[[target_col]]

  if (show_msg) {
    hyg_note <- if (length(dropped_mega_cols) > 0L) {
      sprintf(" (pruned %d constant/collinear engineered cols)", length(dropped_mega_cols))
    } else ""
    message(sprintf(
      "[Stage 3] Mega-Matrix synthesized on %d full training rows: %d raw -> %d engineered features%s.",
      nrow(train_mega), length(shared_features), ncol(train_mega) - 1L, hyg_note
    ))
  }

  use_s4_oof_stack <- identical(stage4_oof_stack_features, "all") ||
    (identical(stage4_oof_stack_features, "auto") && isTRUE(cfg$s4_oof_stack_features))

  stage3_view_res <- .select_stage3_views(
    train_mega = train_mega,
    stage2_recipes = stage2_recipes,
    scout_ens = scout_ens,
    active_evaluators = active_evaluators,
    target_col = target_col,
    task = resolved_task,
    metric = resolved_metric,
    cv_folds = cv_folds,
    cv_strategy = cv_strategy,
    group_col = group_col,
    time_col = time_col,
    max_search_rows = max_search_rows,
    adv_weights = eff_adv_w,
    target_transform = resolved_tt,
    cfg = cfg,
    evaluator_args = evaluator_args,
    threads = threads,
    seed = base_seed,
    verbose = verbose,
    sup_seed_genes = sup_seed_genes,
    sup_input_cols = sup_input_cols,
    raw_cols = shared_features,
    extra_sibling_map = stage3_dae_sib_map,
    try_cross_family_oof = use_s4_oof_stack
  )
  stage3_views <- stage3_view_res$views
  stage3_view_types <- stage3_view_res$view_types

  if (nrow(train_dt) >= 10000L) {
    stage2_recipes <- .prune_stage_recipes(stage2_recipes)
    gc(verbose = FALSE)
  }

  # Supervised genes discovered directly in Stage 2 were already split to unfitted
  # symbolic seed_genes before Stage 3 Mega-Matrix synthesis (zero target leakage).
  stage3_sup_recipes <- if (isTRUE(supervised_stage4)) sup_seed_genes else NULL

  # Stage 4: High-capacity 1-Gen retraining on 100% of winning Stage 3 feature view
  t_s3_sec <- proc.time()[["elapsed"]] - t_s3_start
  t_s4_start <- proc.time()[["elapsed"]]
  stage4_recipes <- vector("list", length(active_evaluators))
  names(stage4_recipes) <- active_evaluators
  stage4_seeds_used <- stats::setNames(integer(length(active_evaluators)), active_evaluators)
  s4_seed <- base_seed + 1000L

  user_fold_ids <- fold_ids
  if (is.null(user_fold_ids) && !is.null(external_oof) && is.list(external_oof)) {
    for (ent_f in external_oof) {
      ext_fid <- if (inherits(ent_f, "evo_recipe")) ent_f$fold_ids else if (is.list(ent_f)) ent_f$fold_ids else NULL
      if (!is.null(ext_fid) && is.atomic(ext_fid) && length(ext_fid) == nrow(train_dt) &&
          !anyNA(ext_fid) && length(unique(ext_fid)) >= 2L) {
        user_fold_ids <- ext_fid
        break
      }
    }
  }
  canonical_fold_ids <- if (!is.null(user_fold_ids)) {
    if (!is.atomic(user_fold_ids) || length(user_fold_ids) != nrow(train_dt) ||
        anyNA(user_fold_ids) || length(unique(user_fold_ids)) < 2L) {
      stop(sprintf(
        "'fold_ids' must be a non-NA atomic vector of length %d with at least 2 distinct folds.",
        nrow(train_dt)
      ))
    }
    f_norm <- as.integer(factor(user_fold_ids))
    cv_folds <- length(unique(f_norm))
    f_norm
  } else {
    with_seed(s4_seed, .build_cv_folds(
      train_dt, cv_folds, cv_strategy, time_col, group_col,
      target_col = target_col, task = resolved_task
    ))
  }

  use_s4_multi_view <- identical(stage4_multi_view, "all") ||
    (identical(stage4_multi_view, "auto") && isTRUE(cfg$s4_multi_view))
  stage4_alt_recipes <- list()

  for (idx in seq_along(active_evaluators)) {
    ev <- active_evaluators[idx]
    s4_ev <- .resolve_stage4_evaluator(ev, tune_stage4)
    base_ev <- get_base_evaluator(ev)
    s4_cols_ev <- unique(c(
      stage3_views[[ev]]$cols,
      intersect(sup_input_cols[[ev]], names(train_mega)),
      intersect(c(group_col, time_col), names(train_mega)),
      target_col
    ))
    train_mega_ev <- shallow_copy_dt(.shallow_select_dt(train_mega, s4_cols_ev))
    s4_raw_seeds <- if (!is.null(stage3_views[[ev]]$seed_genes) && length(stage3_views[[ev]]$seed_genes) > 0L) {
      stage3_views[[ev]]$seed_genes
    } else if (length(sup_seed_genes[[ev]]) > 0L) {
      sup_seed_genes[[ev]]
    } else {
      NULL
    }
    s4_seed_genes <- if (!is.null(s4_raw_seeds) && length(s4_raw_seeds) > 0L) {
      normalize_seed_genes(s4_raw_seeds, setdiff(names(train_mega_ev), target_col))
    } else {
      NULL
    }

    ev_args <- .evaluator_stage_args(s4_ev, stage = 4L, cfg = cfg, n_rows = nrow(train_mega_ev), custom_evaluator_args = evaluator_args)

    n_seeds_ev <- .resolve_stage4_seeds(ev, base_ev, preset, stage4_seeds)
    stage4_seeds_used[[ev]] <- n_seeds_ev

    if (show_msg) {
      seed_tag <- if (n_seeds_ev > 1L) sprintf(", %d seeds", n_seeds_ev) else ""
      if (is_tuned_evaluator(s4_ev)) {
        mbo_trials <- if (!is.null(ev_args$mbo_iters)) ev_args$mbo_iters else cfg$mbo_iters
        tune_tag <- if (grepl("tabarena", s4_ev)) "TabArena" else "MBO"
        message(sprintf("[Stage 4] High-capacity %d-fold %s Bayesian optimization retraining for '%s' (%s view, %d cols, iters: %d%s)...",
                        cv_folds, tune_tag, s4_ev, stage3_view_types[[ev]], ncol(train_mega_ev) - 1L, mbo_trials, seed_tag))
      } else {
        message(sprintf("[Stage 4] High-capacity %d-fold retraining for '%s' (%s view, %d cols%s)...",
                        cv_folds, s4_ev, stage3_view_types[[ev]], ncol(train_mega_ev) - 1L, seed_tag))
      }
      if (isTRUE(stage3_views[[ev]]$cf_oof_accepted)) {
        message(sprintf(
          "  [Stage 4 Cross-Family OOF] '%s': using Stage 3 CV-approved '%s' (%d numeric inputs).",
          ev, stage3_views[[ev]]$cf_oof_op, as.integer(stage3_views[[ev]]$cf_oof_n_inputs)
        ))
      }
    }
    s4_common <- list(
      data = train_mega_ev,
      target_col = target_col,
      task = resolved_task,
      evaluator = s4_ev,
      metric = resolved_metric,
      generations = 1L,
      pop_size = 1L,
      seed_genes = if (length(s4_seed_genes) > 0L) s4_seed_genes else NULL,
      evaluation_strategy = "cv",
      cv_folds = cv_folds,
      cv_strategy = cv_strategy,
      group_col = group_col,
      time_col = time_col,
      fold_ids = canonical_fold_ids,
      split_ratio = NULL,
      split_ids = NULL,
      sd_penalty = 0,
      bag_folds = isTRUE(bag_folds),
      target_transform = resolved_tt,
      threads = threads,
      seed = s4_seed,
      verbose = verbose
    )
    ev_evolve_args <- .map_evaluator_args_for_evolve(ev_args)
    for (k in names(ev_evolve_args)) s4_common[[k]] <- ev_evolve_args[[k]]
    if (is.null(s4_common$compute_importances)) s4_common$compute_importances <- FALSE
    if (is.null(s4_common$fit_full_model)) s4_common$fit_full_model <- !isTRUE(bag_folds)
    eff_port_k <- if (!is.null(stage4_portfolio_k)) {
      stage4_portfolio_k
    } else if (is_tuned_evaluator(s4_ev) && !.is_tabweave_evaluator(base_ev) && !.is_glt_evaluator(base_ev)) {
      3L
    } else {
      1L
    }
    if (is_tuned_evaluator(s4_ev) && is.null(s4_common$bhbo_keep_top_k) && eff_port_k > 1L) {
      s4_common$bhbo_keep_top_k <- eff_port_k
    }
    rec_s1 <- do.call(evolve_features, s4_common)
    if (n_seeds_ev > 1L) {
      seed_recs <- vector("list", n_seeds_ev)
      seed_recs[[1L]] <- rec_s1
      # Tune once on seed 1; bag extra seeds with the winning hyperparameters & unwrapped base evaluator
      s4_extra_common <- s4_common
      if (is_tuned_evaluator(s4_ev)) {
        res_u <- resolve_tuned_evaluator(s4_ev, rec_s1$best_individual$best_params, ev_evolve_args, always_unwrap = TRUE)
        s4_extra_common$evaluator <- res_u$evaluator
        u_mapped <- .map_evaluator_args_for_evolve(res_u$extra_args)
        for (uk in names(u_mapped)) s4_extra_common[[uk]] <- u_mapped[[uk]]
        bp_mapped_keys <- names(.map_evaluator_args_for_evolve(as.list(rec_s1$best_individual$best_params)))
        s4_extra_common <- .strip_shadowed_evaluator_aliases(s4_extra_common, bp_mapped_keys)
        s4_extra_common$bhbo_keep_top_k <- NULL
        s4_extra_common$mbo_iters <- NULL
        s4_extra_common$mbo_init_design <- NULL
      }
      base_s4_seed <- if (is.numeric(s4_extra_common$seed) && length(s4_extra_common$seed) == 1L && is.finite(s4_extra_common$seed)) {
        as.integer(s4_extra_common$seed)
      } else {
        s4_seed
      }
      learner_seed_keys <- c("tabweave_seed", "realmlp_seed", "tabm_seed")
      base_learner_seeds <- list()
      for (sk in learner_seed_keys) {
        sv <- s4_extra_common[[sk]]
        if (!is.null(sv) && length(sv) == 1L && is.numeric(sv) && is.finite(sv)) {
          base_learner_seeds[[sk]] <- as.integer(sv)
        }
      }
      is_tw_s4 <- .is_tabweave_evaluator(base_ev)
      s4_extra_common$verbose <- FALSE
      for (s_i in seq.int(2L, n_seeds_ev)) {
        seed_offset <- 10000L * (s_i - 1L)
        s4_extra_common$seed <- base_s4_seed + seed_offset
        for (sk in names(base_learner_seeds)) {
          s4_extra_common[[sk]] <- base_learner_seeds[[sk]] + seed_offset
        }
        if (is_tw_s4 && is.null(base_learner_seeds$tabweave_seed)) {
          s4_extra_common$tabweave_seed <- base_s4_seed + seed_offset
        }
        seed_recs[[s_i]] <- do.call(evolve_features, s4_extra_common)
      }
      stage4_recipes[[ev]] <- .merge_multiseed_stage4_recipes(
        seed_recs = seed_recs,
        fold_ids = canonical_fold_ids,
        task = resolved_task,
        metric = resolved_metric,
        classes = rec_s1$classes,
        threads = threads
      )
      if (show_msg) {
        s1_f <- if (!is.null(rec_s1$best_individual$raw_fitness) && is.finite(rec_s1$best_individual$raw_fitness)) {
          rec_s1$best_individual$raw_fitness
        } else {
          rec_s1$best_individual$fitness
        }
        ms_f <- if (!is.null(stage4_recipes[[ev]]$best_individual$raw_fitness) && is.finite(stage4_recipes[[ev]]$best_individual$raw_fitness)) {
          stage4_recipes[[ev]]$best_individual$raw_fitness
        } else {
          stage4_recipes[[ev]]$best_individual$fitness
        }
        if (is.finite(s1_f) && is.finite(ms_f)) {
          message(sprintf("  [Stage 4 Multi-Seed] '%s': bagged %d seeds -> CV: %.5f (seed 1: %.5f, %+.5f).",
                          ev, n_seeds_ev, ms_f, s1_f, ms_f - s1_f))
        }
      }
    } else {
      stage4_recipes[[ev]] <- rec_s1
    }

    # Optional Stage 4 multi-view diversity member on distinct Stage 3 runner-up view
    is_heavy_s4 <- .is_tabweave_evaluator(base_ev) || .is_glt_evaluator(base_ev)
    alt_v <- stage3_views[[ev]]$alt_view
    if (isTRUE(use_s4_multi_view) && !is.null(alt_v) && length(alt_v$cols) >= 2L &&
        (!is_heavy_s4 || identical(stage4_multi_view, "all"))) {
      alt_cols_ev <- unique(c(
        alt_v$cols,
        intersect(sup_input_cols[[ev]], names(train_mega)),
        intersect(c(group_col, time_col), names(train_mega)),
        target_col
      ))
      train_mega_alt <- shallow_copy_dt(.shallow_select_dt(train_mega, alt_cols_ev))
      alt_raw_seeds <- if (!is.null(alt_v$seed_genes) && length(alt_v$seed_genes) > 0L) {
        alt_v$seed_genes
      } else {
        NULL
      }
      alt_seed_genes <- if (!is.null(alt_raw_seeds) && length(alt_raw_seeds) > 0L) {
        normalize_seed_genes(alt_raw_seeds, setdiff(names(train_mega_alt), target_col))
      } else {
        NULL
      }
      s4_alt_common <- s4_common
      s4_alt_common$data <- train_mega_alt
      s4_alt_common$seed_genes <- if (length(alt_seed_genes) > 0L) alt_seed_genes else NULL
      s4_alt_common$seed <- s4_seed + 5000L + idx
      s4_alt_common$verbose <- verbose
      if (show_msg) {
        if (is_tuned_evaluator(s4_ev)) {
          mbo_trials_alt <- if (!is.null(ev_args$mbo_iters)) ev_args$mbo_iters else cfg$mbo_iters
          tune_tag_alt <- if (grepl("tabarena", s4_ev)) "TabArena" else "MBO"
          message(sprintf("[Stage 4 Multi-View] Tuning runner-up '%s' view (%d cols) for '%s' (%s, iters: %d)...",
                          alt_v$type, ncol(train_mega_alt) - 1L, s4_ev, tune_tag_alt, mbo_trials_alt))
        } else {
          message(sprintf("[Stage 4 Multi-View] Training runner-up '%s' view (%d cols) for '%s'...",
                          alt_v$type, ncol(train_mega_alt) - 1L, s4_ev))
        }
      }
      rec_alt <- tryCatch(do.call(evolve_features, s4_alt_common), error = function(e) NULL)
      if (!is.null(rec_alt) && !is.null(rec_alt$best_individual$val_preds)) {
        stage4_alt_recipes[[paste0(ev, "__altview")]] <- rec_alt
      }
    }
  }

  stage4_fitness <- vapply(stage4_recipes, function(r) {
    val <- r$best_individual$raw_fitness
    if (is.null(val) || !is.finite(val)) r$best_individual$fitness else val
  }, numeric(1L))

  canonical_classes <- if (length(stage4_recipes) > 0L) stage4_recipes[[1L]]$classes else NULL
  ext_recipes <- list()
  if (!is.null(external_oof)) {
    if (!is.list(external_oof)) {
      stop("'external_oof' must be NULL or a named list of evo_recipe objects / list(oof = ..., test = ...) entries.")
    }
    ext_nms <- names(external_oof)
    if (is.null(ext_nms)) ext_nms <- paste0("ext_", seq_along(external_oof))
    for (ei in seq_along(external_oof)) {
      enm <- ext_nms[ei]
      if (!nzchar(enm)) enm <- paste0("ext_", ei)
      entry <- external_oof[[ei]]
      if (inherits(entry, "evo_recipe")) {
        if (identical(resolved_task, "multiclass") && !is.null(canonical_classes)) {
          realign_mc_mat <- function(m) {
            if (!is.matrix(m)) return(m)
            if (!is.null(colnames(m)) && all(canonical_classes %in% colnames(m))) {
              m <- m[, canonical_classes, drop = FALSE]
            }
            .normalize_multiclass_probs(m, n_rows = nrow(m), num_class = length(canonical_classes), col_names = canonical_classes)
          }
          if (!is.null(entry$best_individual$val_preds)) {
            entry$best_individual$val_preds <- realign_mc_mat(entry$best_individual$val_preds)
          }
          if (!is.null(entry$island_bests) && is.list(entry$island_bests)) {
            for (ki in seq_along(entry$island_bests)) {
              if (!is.null(entry$island_bests[[ki]]$val_preds)) {
                entry$island_bests[[ki]]$val_preds <- realign_mc_mat(entry$island_bests[[ki]]$val_preds)
              }
            }
          }
          if (!is.null(entry$best_individual$precomputed_model$test_preds)) {
            entry$best_individual$precomputed_model$test_preds <- realign_mc_mat(entry$best_individual$precomputed_model$test_preds)
          }
          if (is.list(entry$best_model) && !is.null(entry$best_model$test_preds)) {
            entry$best_model$test_preds <- realign_mc_mat(entry$best_model$test_preds)
          }
          entry$classes <- canonical_classes
        }
        ext_recipes[[enm]] <- entry
      } else if (is.list(entry) && !is.null(entry$oof)) {
        ext_recipes[[enm]] <- as_oof_recipe(
          oof_preds = entry$oof,
          y_true = train_dt[[target_col]],
          test_preds = entry$test,
          task = resolved_task,
          metric = resolved_ens_metric,
          classes = canonical_classes,
          fold_ids = canonical_fold_ids,
          name = enm,
          target_col = target_col
        )
      } else {
        stop(sprintf("external_oof[['%s']] must be an evo_recipe or list(oof = ..., test = ...).", enm))
      }
    }
  }
  stage5_recipes <- c(stage4_recipes, stage4_alt_recipes, ext_recipes)

  # Stage 5: Stacked Ensembling & Test Inference
  t_s4_sec <- proc.time()[["elapsed"]] - t_s4_start
  t_s5_start <- proc.time()[["elapsed"]]
  n_stage5_candidates <- sum(vapply(stage5_recipes, function(r) {
    if (!is.null(r$island_bests) && length(r$island_bests) > 0L) {
      sum(vapply(r$island_bests, function(ind_i) !is.null(ind_i) && !is.null(ind_i$val_preds), logical(1L)))
    } else {
      0L
    }
  }, integer(1L)))
  eff_s5_method <- if (identical(stage5_method, "auto")) "stack" else stage5_method
  eff_s5_space <- stage5_stack_space
  s5_sel_table <- NULL
  s5_nested_cv <- NULL

  if (n_stage5_candidates >= 2L) {
    if (show_msg) {
      rank_lbl <- if (isTRUE(resolved_rank_avg)) " (rank-averaged)" else ""
      ext_lbl <- if (length(ext_recipes) > 0L) sprintf(" + %d external OOF", length(ext_recipes)) else ""
      message(sprintf("[Stage 5] Ensembling %d models%s via nested OOF (%s)%s...",
                      n_stage5_candidates, ext_lbl, stage5_method, rank_lbl))
    }
    final_model <- ensemble_islands(
      recipe = stage5_recipes,
      data = train_mega,
      target_col = target_col,
      method = stage5_method,
      metric = resolved_ens_metric,
      stack_folds = cv_folds,
      stack_alpha = 0.5,
      rank_average = resolved_rank_avg,
      stack_space = stage5_stack_space,
      residual_blender = stage5_residual_blender,
      bag_folds = isTRUE(bag_folds),
      threads = threads,
      seed = s4_seed,
      verbose = show_msg
    )
    eff_s5_method <- final_model$method
    eff_s5_space <- final_model$stack_space
    resolved_rank_avg <- isTRUE(final_model$rank_average)
    s5_sel_table <- final_model$selection_table
    s5_nested_cv <- final_model$stack_cv_fitness
  } else {
    resolved_rank_avg <- isTRUE(resolved_rank_avg)
    final_model <- stage5_recipes[[1L]]
    if (!isTRUE(resolved_rank_avg) && !is.null(final_model$best_individual$val_preds) &&
        !is.null(canonical_fold_ids) && length(canonical_fold_ids) == nrow(train_dt)) {
      y_s1 <- final_model$best_individual$y_val
      if (is.null(y_s1) || length(y_s1) != nrow(train_dt) || anyNA(y_s1)) {
        y_s1 <- train_dt[[target_col]]
      }
      cal_s1 <- .fit_nested_gated_calibrator(
        y_true = y_s1,
        oof_preds = final_model$best_individual$val_preds,
        task = resolved_task,
        metric = resolved_ens_metric,
        num_class = if (!is.null(canonical_classes)) length(canonical_classes) else NULL,
        fold_partition = canonical_fold_ids,
        threads = threads
      )
      if (!is.null(cal_s1)) {
        if (!is.null(cal_s1$nested_oof) && NROW(cal_s1$nested_oof) == nrow(train_dt) && !anyNA(cal_s1$nested_oof)) {
          final_model$oof_predictions <- cal_s1$nested_oof
        }
        if (!is.null(cal_s1$nested_score) && is.finite(cal_s1$nested_score)) {
          s5_nested_cv <- cal_s1$nested_score
        }
        if (show_msg) {
          if (!is.null(cal_s1$nested_score) && is.finite(cal_s1$nested_score) &&
              !is.null(cal_s1$nested_improvement) && is.finite(cal_s1$nested_improvement)) {
            message(sprintf("  [Stage 5 Calibrator] Applied %s calibration (Honest CV: %.5f -> %.5f, %+.5f).",
                            cal_s1$type, cal_s1$nested_score - cal_s1$nested_improvement,
                            cal_s1$nested_score, cal_s1$nested_improvement))
          } else {
            message(sprintf("  [Stage 5 Calibrator] Applied %s post-calibration.", cal_s1$type))
          }
        }
        cal_s1$nested_oof <- NULL
        final_model$calibrator <- cal_s1
      }
    }
  }

  # Optional Stage 2b: Ensemble-Residual Feature Discovery & Targeted Remediation
  stage2b_genes <- list()
  use_stage2b <- identical(ensemble_residual_round, "all") ||
    (identical(ensemble_residual_round, "auto") && isTRUE(cfg$s2b_ensemble_residual) && length(active_evaluators) >= 2L)
  if (isTRUE(use_stage2b)) {
    if (show_msg) {
      message("[Stage 2b Ensemble-Residual] Scanning Stage 5 OOF residuals for missed feature interactions...")
    }
    pre_2b_oof <- if (inherits(final_model, "evo_ensemble")) {
      final_model$oof_predictions
    } else if (!is.null(final_model$oof_predictions)) {
      final_model$oof_predictions
    } else {
      final_model$best_individual$val_preds
    }
    pre_2b_cv <- if (inherits(final_model, "evo_ensemble")) {
      if (!is.null(final_model$stack_cv_fitness) && is.finite(final_model$stack_cv_fitness)) {
        final_model$stack_cv_fitness
      } else {
        final_model$ensemble_val_fitness
      }
    } else if (!is.null(s5_nested_cv) && is.finite(s5_nested_cv)) {
      s5_nested_cv
    } else {
      unname(stage4_fitness[1L])
    }
    s2b_res <- .run_stage2b_ensemble_residual(
      train_mega = train_mega,
      test_mega = test_mega,
      ens_oof = pre_2b_oof,
      canonical_fold_ids = canonical_fold_ids,
      target_col = target_col,
      task = resolved_task,
      metric = resolved_metric,
      cfg = cfg,
      evaluator_args = evaluator_args,
      group_col = group_col,
      time_col = time_col,
      target_transform = resolved_tt,
      bag_folds = isTRUE(bag_folds),
      threads = threads,
      seed = s4_seed + 8500L,
      verbose = show_msg
    )
    if (!is.null(s2b_res)) {
      stage5_2b_recipes <- c(stage5_recipes, stats::setNames(list(s2b_res$recipe), s2b_res$recipe_name))
      ens_2b <- tryCatch(
        ensemble_islands(
          recipe = stage5_2b_recipes,
          data = s2b_res$train_mega,
          target_col = target_col,
          method = stage5_method,
          metric = resolved_ens_metric,
          stack_folds = cv_folds,
          stack_alpha = 0.5,
          rank_average = if (identical(rank_average, "auto")) "auto" else resolved_rank_avg,
          stack_space = stage5_stack_space,
          residual_blender = stage5_residual_blender,
          bag_folds = isTRUE(bag_folds),
          threads = threads,
          seed = s4_seed,
          verbose = FALSE
        ),
        error = function(e) NULL
      )
      ens_2b_cv <- if (!is.null(ens_2b)) {
        if (!is.null(ens_2b$stack_cv_fitness) && is.finite(ens_2b$stack_cv_fitness)) {
          ens_2b$stack_cv_fitness
        } else {
          ens_2b$ensemble_val_fitness
        }
      } else {
        -Inf
      }
      if (!is.null(ens_2b) && is.finite(ens_2b_cv) && is.finite(pre_2b_cv) && ens_2b_cv > pre_2b_cv + 1e-6) {
        if (show_msg) {
          message(sprintf("[Stage 2b Ensemble-Residual] Upgraded Stage 5 honest CV: %.5f -> %.5f (+%d residual features).",
                          pre_2b_cv, ens_2b_cv, length(s2b_res$new_cols)))
        }
        train_mega <- s2b_res$train_mega
        test_mega <- s2b_res$test_mega
        stage2b_genes <- s2b_res$genes
        final_model <- ens_2b
        stage5_recipes <- stage5_2b_recipes
        eff_s5_method <- final_model$method
        eff_s5_space <- final_model$stack_space
        resolved_rank_avg <- isTRUE(final_model$rank_average)
        s5_sel_table <- final_model$selection_table
        s5_nested_cv <- final_model$stack_cv_fitness
      } else if (show_msg) {
        message(sprintf("[Stage 2b Ensemble-Residual] Remediation model did not improve Stage 5 CV (%.5f vs %.5f); skipped.",
                        ens_2b_cv, pre_2b_cv))
      }
    }
  }

  stage4_pseudo_recipes <- list()
  use_pseudo_label <- identical(pseudo_label, "soft") ||
    (identical(pseudo_label, "auto") && isTRUE(cfg$s4_pseudo_label))

  if (isTRUE(use_pseudo_label) && !identical(cv_strategy, "time")) {
    pre_pl_preds <- tryCatch(
      predict_model(final_model, test_mega, bag_folds = isTRUE(bag_folds), threads = threads),
      error = function(e) NULL
    )
    pre_pl_cv <- if (inherits(final_model, "evo_ensemble")) {
      if (!is.null(final_model$stack_cv_fitness) && is.finite(final_model$stack_cv_fitness)) {
        final_model$stack_cv_fitness
      } else {
        final_model$ensemble_val_fitness
      }
    } else if (!is.null(s5_nested_cv) && is.finite(s5_nested_cv)) {
      s5_nested_cv
    } else {
      unname(stage4_fitness[1L])
    }
    pl_cands <- .run_stage45_pseudo_labeling(
      train_mega = train_mega,
      test_mega = test_mega,
      test_preds = pre_pl_preds,
      stage4_recipes = stage4_recipes,
      stage3_views = stage3_views,
      active_evaluators = active_evaluators,
      sup_input_cols = sup_input_cols,
      canonical_fold_ids = canonical_fold_ids,
      target_col = target_col,
      task = resolved_task,
      metric = resolved_metric,
      classes = canonical_classes,
      cfg = cfg,
      evaluator_args = evaluator_args,
      group_col = group_col,
      time_col = time_col,
      target_transform = resolved_tt,
      tune_stage4 = tune_stage4,
      pseudo_mode = pseudo_label,
      threads = threads,
      seed = s4_seed + 7000L,
      verbose = show_msg
    )
    if (length(pl_cands) > 0L) {
      stage5_pl_recipes <- c(stage5_recipes, pl_cands)
      pl_ens <- tryCatch(
        ensemble_islands(
          recipe = stage5_pl_recipes,
          data = train_mega,
          target_col = target_col,
          method = stage5_method,
          metric = resolved_ens_metric,
          stack_folds = cv_folds,
          stack_alpha = 0.5,
          rank_average = if (identical(rank_average, "auto")) "auto" else resolved_rank_avg,
          stack_space = stage5_stack_space,
          residual_blender = stage5_residual_blender,
          bag_folds = isTRUE(bag_folds),
          threads = threads,
          seed = s4_seed,
          verbose = FALSE
        ),
        error = function(e) NULL
      )
      pl_ens_cv <- if (!is.null(pl_ens)) {
        if (!is.null(pl_ens$stack_cv_fitness) && is.finite(pl_ens$stack_cv_fitness)) {
          pl_ens$stack_cv_fitness
        } else {
          pl_ens$ensemble_val_fitness
        }
      } else {
        -Inf
      }
      if (!is.null(pl_ens) && is.finite(pl_ens_cv) && is.finite(pre_pl_cv) && pl_ens_cv > pre_pl_cv + 1e-6) {
        if (show_msg) {
          message(sprintf("[Stage 4.5 Pseudo-Label] Upgraded Stage 5 ensemble honest CV: %.5f -> %.5f (+%d pseudo model(s)).",
                          pre_pl_cv, pl_ens_cv, length(pl_cands)))
        }
        final_model <- pl_ens
        stage5_recipes <- stage5_pl_recipes
        stage4_pseudo_recipes <- pl_cands
        eff_s5_method <- final_model$method
        eff_s5_space <- final_model$stack_space
        resolved_rank_avg <- isTRUE(final_model$rank_average)
        s5_sel_table <- final_model$selection_table
        s5_nested_cv <- final_model$stack_cv_fitness
      } else if (show_msg) {
        message(sprintf("[Stage 4.5 Pseudo-Label] Re-stacked ensemble did not beat pre-pseudo CV (%.5f vs %.5f); keeping original Stage 5.",
                        pl_ens_cv, pre_pl_cv))
      }
    }
  }

  final_oof_preds <- if (inherits(final_model, "evo_ensemble")) {
    final_model$oof_predictions
  } else if (!is.null(final_model$oof_predictions)) {
    final_model$oof_predictions
  } else if (!is.null(final_model$best_individual$val_preds)) {
    final_model$best_individual$val_preds
  } else {
    NULL
  }

  oof_diag <- .compute_stage4_oof_diagnostics(stage5_recipes)
  pp_summary <- .summarize_post_processing(final_model)

  mega_final_cols <- setdiff(names(train_mega), target_col)
  mega_defaults <- stats::setNames(lapply(mega_final_cols, function(cn) {
    v <- train_mega[[cn]]
    if (is.numeric(v)) {
      fin <- is.finite(v)
      m <- if (any(fin)) stats::median(v[fin]) else 0.0
      if (!is.finite(m)) 0.0 else m
    } else if (is.factor(v)) {
      factor(NA_character_, levels = levels(v), ordered = is.ordered(v))
    } else if (is.logical(v)) {
      NA
    } else {
      NA_character_
    }
  }), mega_final_cols)
  inference_spec <- list(
    raw_features = shared_features,
    raw_col_schema = raw_col_schema[intersect(shared_features, names(raw_col_schema))],
    mega_features = mega_final_cols,
    mega_defaults = mega_defaults,
    aux_cols = unique(c(group_col, time_col)),
    stage3_transformer = if (!is.null(scout_ens)) scout_ens else stage2_recipes[[1L]],
    stage3_dae_spec = stage3_dae_spec,
    stage2b_genes = stage2b_genes,
    has_external_oof = length(ext_recipes) > 0L
  )

  preds <- predict_model(final_model, test_mega, bag_folds = isTRUE(bag_folds), threads = threads)

  if (nrow(train_dt) >= 10000L && length(stage4_recipes) >= 2L) {
    stage4_recipes <- .prune_stage_recipes(stage4_recipes)
    gc(verbose = FALSE)
  }

  if (is.matrix(preds)) {
    sub_dt <- data.table::as.data.table(preds)
    if (!is.null(id_col)) {
      id_dt <- stats::setNames(data.table::data.table(test_ids), id_col)
      sub_dt <- cbind(id_dt, sub_dt)
    }
  } else {
    pred_vec <- as.numeric(preds)
    if (!is.null(id_col)) {
      sub_dt <- data.table::data.table(id_val = test_ids, target_val = pred_vec)
      data.table::setnames(sub_dt, c("id_val", "target_val"), c(id_col, target_col))
    } else {
      sub_dt <- stats::setNames(data.table::data.table(pred_vec), target_col)
    }
  }

  if (!is.null(submission_file) && is.character(submission_file) && length(submission_file) == 1L && nzchar(submission_file)) {
    data.table::fwrite(sub_dt, submission_file)
    if (show_msg) message(sprintf("[Stage 6] Wrote submission file: %s", submission_file))
  }

  ens_fitness <- if (inherits(final_model, "evo_ensemble")) {
    if (!is.null(final_model$stack_cv_fitness) && is.finite(final_model$stack_cv_fitness)) {
      final_model$stack_cv_fitness
    } else {
      final_model$ensemble_val_fitness
    }
  } else if (!is.null(s5_nested_cv) && is.finite(s5_nested_cv)) {
    s5_nested_cv
  } else {
    unname(stage4_fitness[1L])
  }

  t_s5_sec <- proc.time()[["elapsed"]] - t_s5_start
  t_total_sec <- proc.time()[["elapsed"]] - t_pipe_start
  stage_timings <- c(
    stage0 = t_s0_sec,
    stage2 = t_s2_sec,
    stage3 = t_s3_sec,
    stage4 = t_s4_sec,
    stage5 = t_s5_sec,
    total = t_total_sec
  )

  s5_names <- names(stage5_recipes)
  resolved_weights <- if (inherits(final_model, "evo_ensemble") && !is.null(final_model$weights)) {
    w_raw <- final_model$weights
    stats::setNames(vapply(s5_names, function(ev) {
      hit <- names(w_raw) == ev | startsWith(names(w_raw), paste0(ev, "_island_"))
      if (any(hit)) sum(w_raw[hit]) else 0.0
    }, numeric(1L)), s5_names)
  } else {
    stats::setNames(1.0, s5_names[1L])
  }

  structure(
    list(
      predictions = preds,
      oof_predictions = final_oof_preds,
      submission = sub_dt,
      final_model = final_model,
      islands_per_evaluator = eff_ipe,
      stage2_island_evaluators = s2_island_evaluators,
      stage2_recipes = stage2_recipes,
      stage3_views = stage3_views,
      stage3_view_types = stage3_view_types,
      stage3_supervised_recipes = stage3_sup_recipes,
      stage4_recipes = stage4_recipes,
      stage4_alt_recipes = stage4_alt_recipes,
      stage4_pseudo_recipes = stage4_pseudo_recipes,
      stage2b_genes = stage2b_genes,
      scout_ensemble = scout_ens,
      train_mega = train_mega,
      test_mega = test_mega,
      adversarial = adv_info,
      dropped_constant_features = dropped_const_cols,
      dropped_drifting_features = dropped_drift_cols,
      dropped_mega_features = dropped_mega_cols,
      task = resolved_task,
      metric = resolved_metric,
      ensemble_metric = resolved_ens_metric,
      target_col = target_col,
      id_col = id_col,
      preset = preset,
      preset_config = cfg,
      preset_overrides = preset_overrides,
      evaluator_args = evaluator_args,
      evaluators = active_evaluators,
      cv_folds = cv_folds,
      cv_strategy = cv_strategy,
      fold_ids = canonical_fold_ids,
      transductive = isTRUE(use_transductive),
      target_transform = resolved_tt,
      bag_folds = isTRUE(bag_folds),
      rank_average = resolved_rank_avg,
      raw_feature_count = length(shared_features),
      mega_feature_count = ncol(train_mega) - 1L,
      train_rows = nrow(train_dt),
      discovery_rows = n_discovery,
      test_rows = nrow(test_dt),
      tune_stage4 = tune_stage4,
      stage4_evaluators = stats::setNames(vapply(stage4_recipes, function(r) r$evaluator, character(1L)), active_evaluators),
      stage4_best_params = stats::setNames(lapply(stage4_recipes, function(r) {
        if (!is.null(r$best_individual$best_params)) r$best_individual$best_params else NULL
      }), active_evaluators),
      stage4_fitness = stage4_fitness,
      stage4_seeds_used = stage4_seeds_used,
      stage4_diversity = oof_diag$diversity,
      oof_correlation_matrix = oof_diag$cor_matrix,
      post_processing_summary = pp_summary,
      stage_timings = stage_timings,
      inference_spec = inference_spec,
      final_cv_fitness = ens_fitness,
      weights = resolved_weights,
      stage5_method = eff_s5_method,
      stage5_stack_space = eff_s5_space,
      stage5_selection_table = s5_sel_table
    ),
    class = "evo_competition_run"
  )
}
