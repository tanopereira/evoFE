# Population-level fitness evaluation for the evolutionary search.

.KNOWN_SINGLE_FORMULA_PARAMS <- c(
  "comp_idx", "component", "Q", "base", "p", "displacement", "digits", "q", "k", "smoothing"
)

#' Compute extra gene parameter disambiguator when gene_to_formula omits secondary/custom params
#' @keywords internal
#' @noRd
.extra_gene_params_signature <- function(ind) {
  genes <- ind$genes
  if (is.null(genes) || length(genes) == 0L) return("")
  extras <- character(0)
  for (g in genes) {
    prms <- g$params
    n_p <- length(prms)
    if (n_p == 0L) next
    p_nms <- names(prms)
    if (is.null(p_nms)) p_nms <- as.character(seq_len(n_p))
    t_nm <- g$transformer_name
    fully_covered <- if (n_p == 1L && p_nms[1L] %in% .KNOWN_SINGLE_FORMULA_PARAMS) {
      TRUE
    } else if (t_nm == "fourier_basis" && all(p_nms %in% c("comp_idx", "scale", "phase"))) {
      TRUE
    } else if (t_nm == "genie_centroid_dist" && all(p_nms %in% c("comp_idx", "k", "gini_threshold"))) {
      TRUE
    } else if (t_nm == "lumbermark_centroid_dist" && all(p_nms %in% c("comp_idx", "k"))) {
      TRUE
    } else if (t_nm == "umap" && all(p_nms %in% c("comp_idx", "n_neighbors", "dens_scale"))) {
      TRUE
    } else if (t_nm == "pacmap" && all(p_nms %in% c("comp_idx", "n_neighbors", "mn_ratio", "fp_ratio"))) {
      TRUE
    } else if (t_nm == "dae_embed" && all(p_nms %in% c("comp_idx", "swap_prob"))) {
      TRUE
    } else if (t_nm == "feature_hash" && all(p_nms %in% c("comp_idx", "num_bins"))) {
      TRUE
    } else if (t_nm == "smooth_clip" && all(p_nms %in% c("low_pct", "high_pct"))) {
      TRUE
    } else if (t_nm == "ridge_oof_encode" && all(p_nms %in% c("degree", "lambda"))) {
      TRUE
    } else if (t_nm == "lgb_oof_encode" && all(p_nms %in% c("max_depth", "nrounds"))) {
      TRUE
    } else if (t_nm == "umap_genie" && all(p_nms %in% c("k", "gini_threshold", "n_neighbors", "dens_scale"))) {
      TRUE
    } else if (t_nm == "umap_lumbermark" && all(p_nms %in% c("k", "n_neighbors", "dens_scale"))) {
      TRUE
    } else if (t_nm == "pacmap_genie" && all(p_nms %in% c("k", "gini_threshold", "n_neighbors", "mn_ratio", "fp_ratio"))) {
      TRUE
    } else if (t_nm == "pacmap_lumbermark" && all(p_nms %in% c("k", "n_neighbors", "mn_ratio", "fp_ratio"))) {
      TRUE
    } else if (t_nm == "claris" && all(p_nms %in% c("k", "estimate_k", "embedder", "n_neighbors"))) {
      TRUE
    } else if (t_nm == "claris_score" && all(p_nms %in% c("comp_idx", "k", "estimate_k", "embedder", "n_neighbors"))) {
      TRUE
    } else if (t_nm == "genie" && all(p_nms %in% c("k", "gini_threshold"))) {
      TRUE
    } else if (n_p == 2L && all(p_nms %in% c("q", "smoothing"))) {
      TRUE
    } else {
      FALSE
    }
    if (!fully_covered) {
      ord <- order(p_nms)
      kv <- vapply(ord, function(idx) {
        paste0(p_nms[idx], "=", paste(format(prms[[idx]], digits = 8, trim = TRUE), collapse = ","))
      }, character(1))
      extras <- c(extras, paste0(g$output_col, "{", paste(kv, collapse = "&"), "}"))
    }
  }
  if (length(extras) == 0L) "" else paste(sort(extras), collapse = ";")
}

#' Build canonical fitness_cache MD5 key (backward-compatible with evaluator::individual_to_cache_key on defaults)
#' @keywords internal
#' @noRd
.make_fitness_cache_key <- function(ind, evaluator = "", metric = "default",
                                    target_transform = "none", rec_key = NULL) {
  if (is.null(rec_key)) rec_key <- individual_to_cache_key(ind)
  extra_sig <- .extra_gene_params_signature(ind)
  m_tag <- if (is.null(metric) || identical(metric, "default")) {
    ""
  } else if (is.character(metric) && length(metric) == 1L) {
    paste0("|m:", metric)
  } else if (is.function(metric)) {
    paste0("|m_fn:", digest::digest(body(metric), algo = "xxhash64"))
  } else {
    ""
  }
  tt_tag <- if (!is.null(target_transform) && !identical(target_transform, "none")) {
    paste0("|tt:", as.character(target_transform)[1L])
  } else {
    ""
  }
  p_tag <- if (nzchar(extra_sig)) paste0("|ep:", extra_sig) else ""
  full_rec <- paste0(rec_key, p_tag, m_tag, tt_tag)
  payload <- if (!is.null(evaluator) && nzchar(evaluator)) paste0(evaluator, "::", full_rec) else full_rec
  digest::digest(payload, algo = "md5", serialize = FALSE)
}

#' Recompute dynamic parsimony penalty on a cached individual against current running_best_fitness
#' @keywords internal
#' @noRd
.reapply_dynamic_cached_penalty <- function(ind, cached_ind, task, n_samples, data,
                                            complexity_penalty, complexity_mode,
                                            complexity_floor, complexity_target,
                                            running_best_fitness, baseline_fitness, metric) {
  is_dynamic <- (complexity_penalty %in% c("bic_dynamic", "pac_bayes_dynamic")) ||
                (complexity_mode %in% c("bic_dynamic", "pac_bayes_dynamic"))
  if (is_dynamic && !is.null(cached_ind$raw_fitness) && is.finite(cached_ind$raw_fitness)) {
    ind <- apply_complexity_penalty(
      raw_score = cached_ind$raw_fitness,
      ind = ind,
      n_samples = if (!is.null(n_samples)) n_samples else if (!is.null(cached_ind$train_size)) cached_ind$train_size else if (!is.null(data)) nrow(data) else 100L,
      task = task,
      complexity_penalty = if (is.numeric(complexity_penalty)) complexity_penalty else 1.0,
      complexity_mode = if (is.character(complexity_penalty) && complexity_penalty %in% c("bic_dynamic", "pac_bayes_dynamic")) complexity_penalty else complexity_mode,
      complexity_floor = complexity_floor,
      complexity_target = complexity_target,
      running_best_fitness = running_best_fitness,
      baseline_fitness = baseline_fitness,
      metric = metric
    )
    if (!is.null(cached_ind$sd_penalty_val) && is.finite(cached_ind$sd_penalty_val) && cached_ind$sd_penalty_val > 0) {
      ind$sd_penalty_val <- cached_ind$sd_penalty_val
      ind$fitness <- ind$fitness - cached_ind$sd_penalty_val
    }
  }
  ind
}

#' Evaluate all unevaluated individuals in a population
#' @keywords internal
evaluate_pop <- function(pop, data, target_col, task, cv_folds, evaluation_strategy,
                         split_ids, shared_splits, evaluator,
                         fold_ids, shared_folds, shared_full, state_cache,
                         fitness_cache, threads, verbose, running_best_fitness,
                         metric = "default", allow_prune = TRUE,
                         complexity_penalty = 0, complexity_mode = "bic_dynamic",
                         complexity_floor = 0.20, complexity_target = "all_features",
                         baseline_fitness = NULL, n_samples = NULL, island = NULL,
                         cv_strategy = "random", time_col = NULL,
                         group_col = NULL, ind_indices = NULL, ...) {
  extra_dots <- list(...)
  tt_eff <- if (!is.null(extra_dots$target_transform)) {
    extra_dots$target_transform
  } else {
    getOption("evoFE.target_transform", "none")
  }
  if (!identical(task, "regression")) tt_eff <- "none"

  # Initialize running_best_fitness taking into account any already evaluated individuals in pop
  existing_fits <- vapply(pop, function(ind) if (is.null(ind$fitness) || is.na(ind$fitness)) -Inf else ind$fitness, double(1))
  if (length(existing_fits) > 0 && any(!is.infinite(existing_fits))) {
    max_existing <- max(existing_fits[!is.infinite(existing_fits)])
    if (is.null(running_best_fitness) || is.na(running_best_fitness) || max_existing > running_best_fitness) {
      running_best_fitness <- max_existing
    }
  }

  has_fcache <- !is.null(fitness_cache) && is.environment(fitness_cache)

  for (i in seq_along(pop)) {
    if (!is.na(pop[[i]]$fitness)) {
      next
    }

    ind_idx <- if (!is.null(ind_indices) && length(ind_indices) >= i) ind_indices[i] else i
    collapsed <- FALSE

    rec_key <- individual_to_cache_key(pop[[i]])
    cache_key <- .make_fitness_cache_key(
      pop[[i]], evaluator = evaluator, metric = metric,
      target_transform = tt_eff, rec_key = rec_key
    )
    cached <- has_fcache && exists(cache_key, envir = fitness_cache, inherits = FALSE)

    if (cached) {
      cached_ind <- get(cache_key, envir = fitness_cache)
      pop[[i]] <- cached_ind
      pop[[i]]$raw_fitness <- cached_ind$raw_fitness
      pop[[i]]$train_size <- cached_ind$train_size
      pop[[i]] <- .reapply_dynamic_cached_penalty(
        pop[[i]], cached_ind, task = task, n_samples = n_samples, data = data,
        complexity_penalty = complexity_penalty, complexity_mode = complexity_mode,
        complexity_floor = complexity_floor, complexity_target = complexity_target,
        running_best_fitness = running_best_fitness, baseline_fitness = baseline_fitness,
        metric = metric
      )
    } else {
      pop[[i]] <- evaluate_fitness(pop[[i]], data, target_col,
        task = task, cv_folds = cv_folds,
        evaluation_strategy = evaluation_strategy,
        split_ids = split_ids, shared_splits = shared_splits,
        evaluator = evaluator, fold_ids = fold_ids,
        shared_folds = shared_folds,
        shared_full = shared_full, state_cache = state_cache,
        threads = threads, metric = metric,
        verbose = verbose,
        allow_prune = allow_prune, complexity_penalty = complexity_penalty,
        complexity_mode = complexity_mode,
        complexity_floor = complexity_floor,
        complexity_target = complexity_target,
        running_best_fitness = running_best_fitness,
        baseline_fitness = baseline_fitness,
        n_samples = n_samples,
        cv_strategy = cv_strategy, time_col = time_col, group_col = group_col,
        fitness_cache = fitness_cache, ...
      )
      collapsed <- isTRUE(attr(pop[[i]], "collapsed_to_cached"))
      attr(pop[[i]], "collapsed_to_cached") <- NULL
      if (collapsed) {
        cached <- TRUE
        pop[[i]] <- .reapply_dynamic_cached_penalty(
          pop[[i]], pop[[i]], task = task, n_samples = n_samples, data = data,
          complexity_penalty = complexity_penalty, complexity_mode = complexity_mode,
          complexity_floor = complexity_floor, complexity_target = complexity_target,
          running_best_fitness = running_best_fitness, baseline_fitness = baseline_fitness,
          metric = metric
        )
      }
      if (has_fcache) {
        post_key <- individual_to_cache_key(pop[[i]])
        assign(cache_key, pop[[i]], envir = fitness_cache)
        post_cache_key <- .make_fitness_cache_key(
          pop[[i]], evaluator = evaluator, metric = metric,
          target_transform = tt_eff, rec_key = post_key
        )
        if (!identical(post_cache_key, cache_key) &&
            !exists(post_cache_key, envir = fitness_cache, inherits = FALSE)) {
          assign(post_cache_key, pop[[i]], envir = fitness_cache)
        }
      }
    }

    improved <- !is.na(pop[[i]]$fitness) && is.finite(pop[[i]]$fitness) &&
                (is.na(running_best_fitness) || pop[[i]]$fitness > running_best_fitness)
    if (verbose) {
      green_start <- if (supports_color()) "\033[32m" else ""
      red_start <- if (supports_color()) "\033[31m" else ""
      color_reset <- if (supports_color()) "\033[0m" else ""

      new_best_str <- if (improved) " (New Best!)" else ""
      cache_str <- if (isTRUE(collapsed)) {
        " (pruned: cached)"
      } else if (cached) {
        " (cached)"
      } else {
        ""
      }

      msg_color <- if (improved) green_start else red_start

      if (!is.null(island)) {
        msg <- sprintf(
          "  [Island %d] Tested Individual %d%s -> Fitness: %.4f%s",
          island, ind_idx, new_best_str, pop[[i]]$fitness, cache_str
        )
      } else {
        msg <- sprintf(
          "  Tested Individual %d%s -> Fitness: %.4f%s",
          ind_idx, new_best_str, pop[[i]]$fitness, cache_str
        )
      }
      message(paste0(msg_color, msg, color_reset))
    }
    if (improved) {
      running_best_fitness <- pop[[i]]$fitness
    }
  }
  list(pop = pop, running_best_fitness = running_best_fitness)
}

#' Check whether a candidate individual is a duplicate or known-inferior
#' @keywords internal
is_invalid_individual <- function(c_ind, pop_list, cache, best_fit, evaluator = NULL,
                                  existing_keys = NULL) {
  rec_key <- individual_to_cache_key(c_ind)
  extra_sig <- .extra_gene_params_signature(c_ind)
  dup_key <- if (nzchar(extra_sig)) paste0(rec_key, "|ep:", extra_sig) else rec_key

  # Check 1: Duplicate in current generation (O(1) when existing_keys environment is supplied)
  if (!is.null(existing_keys) && is.environment(existing_keys)) {
    if (exists(dup_key, envir = existing_keys, inherits = FALSE)) {
      return(TRUE)
    }
  } else {
    for (existing in pop_list) {
      e_rec <- individual_to_cache_key(existing)
      if (identical(rec_key, e_rec)) {
        e_sig <- .extra_gene_params_signature(existing)
        if (identical(extra_sig, e_sig)) return(TRUE)
      }
    }
  }

  # Check 2: Taboo search — reject recipes that are clearly inferior to the best.
  # Use a meaningful epsilon so borderline recipes aren't permanently banned.
  if (!is.null(cache) && is.environment(cache)) {
    cand_eval <- if (!is.null(evaluator)) evaluator else if (!is.null(c_ind$evaluator)) c_ind$evaluator else ""
    cached_ind <- NULL
    if (nzchar(cand_eval)) {
      cache_key <- .make_fitness_cache_key(c_ind, evaluator = cand_eval, rec_key = rec_key)
      if (exists(cache_key, envir = cache, inherits = FALSE)) {
        cached_ind <- get(cache_key, envir = cache)
      }
    } else if (exists(rec_key, envir = cache, inherits = FALSE)) {
      cached_ind <- get(rec_key, envir = cache)
    }
    if (!is.null(cached_ind)) {
      known_fit <- cached_ind$fitness
      if (is.finite(best_fit)) {
        taboo_threshold <- if (abs(best_fit) <= 1) {
          max(0.00002, 0.1 * (1 - abs(best_fit)))
        } else {
          max(0.00002, 0.01 * abs(best_fit))
        }
        if (isTRUE(known_fit < best_fit - taboo_threshold)) {
          return(TRUE)
        }
      }
    }
  }

  FALSE
}

#' Tournament selection
