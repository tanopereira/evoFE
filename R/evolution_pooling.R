# Feature Pooling Operators

# Shared gene-pooling helper for final and historical gene evaluation
.evaluate_pooled_genes <- function(genes, best_ind, data, target_col, task = "classification",
                                   cv_folds = 3L, evaluation_strategy = "cv",
                                   split_ids_val = NULL, shared_splits = NULL,
                                   evaluator_main = "lightgbm", fold_ids = NULL,
                                   island_shared_splits = NULL, shared_folds = NULL,
                                   shared_full = NULL, state_cache = NULL,
                                   threads = default_threads(), metric = "default", verbose = FALSE,
                                   complexity_penalty = 0, complexity_mode = "bic_dynamic",
                                   complexity_floor = 0.20, complexity_target = "all_features",
                                   baseline_fitness = NULL, islands = 1L,
                                   record = FALSE, evolution_log = NULL, viewer = NULL,
                                   best_ind_source = "Island 1", oof_preds = NULL,
                                   fitness_cache = NULL, metacv_selection = "tournament",
                                   island_idx = NULL, mode = c("final", "historical"), ...) {
  mode <- match.arg(mode)
  is_final <- identical(mode, "final")

  if (verbose) {
    if (is_final) {
      message("\nEvaluating pooled features (all final genes)...")
    } else {
      message("\nEvaluating historical pooled features (best genes from all generations)...")
    }
  }

  deduped_genes <- list()
  if (length(genes) > 0L) {
    out_cols <- vapply(genes, function(g) g$output_col, character(1))
    keep_idx <- !duplicated(out_cols)
    deduped_genes <- lapply(genes[keep_idx], function(gene) {
      gene$state <- NULL
      gene
    })
  }

  super_ind <- NULL
  adopted <- FALSE

  if (length(deduped_genes) > 0L) {
    orig_pool_cols <- c(best_ind$all_numeric_cols, best_ind$all_categorical_cols, best_ind$all_datetime_cols)
    sorted_pool_genes <- topological_sort_genes(deduped_genes, orig_pool_cols)
    sorted_pool_genes <- .prune_tainted_unsupervised_genes(sorted_pool_genes, orig_pool_cols)
    super_ind <- create_individual(
      genes = sorted_pool_genes,
      numeric_cols = best_ind$numeric_cols,
      categorical_cols = best_ind$categorical_cols,
      datetime_cols = best_ind$datetime_cols,
      all_numeric_cols = best_ind$all_numeric_cols,
      all_categorical_cols = best_ind$all_categorical_cols,
      all_datetime_cols = best_ind$all_datetime_cols
    )

    best_eval_curr <- if (!is.null(best_ind$evaluator)) best_ind$evaluator else evaluator_main
    if (!is.null(best_ind$best_params)) {
      super_ind$best_params <- best_ind$best_params
    }
    resolved_pool <- resolve_tuned_evaluator(best_eval_curr, super_ind$best_params, list(...))

    super_key <- individual_to_cache_key(super_ind)
    best_key <- individual_to_cache_key(best_ind)
    if (is_final && identical(super_key, best_key) && !is.na(best_ind$fitness)) {
      super_ind <- best_ind
    } else {
      use_island_split <- is_final &&
        identical(evaluation_strategy, "metacv") &&
        !identical(metacv_selection, "tournament") &&
        !is.null(island_idx) && !is.null(island_shared_splits) &&
        island_idx <= length(island_shared_splits)

      if (identical(evaluation_strategy, "metacv") && !identical(metacv_selection, "tournament") && is.null(island_idx)) {
        if (is.null(best_ind$fold_metrics) || length(best_ind$fold_metrics) < islands) {
          best_full <- strip_individual_state(best_ind)
          best_full <- do.call(evaluate_fitness, .merge_call_args(
            list(
              best_full, data = data, target_col = target_col,
              task = task, cv_folds = islands, evaluation_strategy = "cv",
              split_ids = NULL, shared_splits = NULL,
              evaluator = resolved_pool$evaluator, fold_ids = fold_ids,
              shared_folds = island_shared_splits, shared_full = shared_full,
              state_cache = state_cache, threads = threads, metric = metric,
              verbose = FALSE, allow_prune = TRUE,
              complexity_penalty = complexity_penalty, complexity_mode = complexity_mode,
              complexity_floor = complexity_floor, complexity_target = complexity_target,
              baseline_fitness = baseline_fitness, running_best_fitness = best_ind$fitness,
              n_samples = if (!is.null(shared_full)) nrow(shared_full) else nrow(data),
              fitness_cache = fitness_cache
            ),
            resolved_pool$extra_args
          ))
          if (!is.na(best_full$fitness)) {
            best_ind <- best_full
            best_ind$evaluator <- best_eval_curr
          }
        }
      }

      pool_cache_key <- if (!is.null(fitness_cache) && is.environment(fitness_cache) && !use_island_split) {
        .make_fitness_cache_key(super_ind, evaluator = resolved_pool$evaluator, metric = metric, rec_key = super_key)
      } else {
        NULL
      }
      if (!is.null(pool_cache_key) && exists(pool_cache_key, envir = fitness_cache, inherits = FALSE)) {
        super_ind <- get(pool_cache_key, envir = fitness_cache, inherits = FALSE)
      } else {
        pool_eval_strat <- if (use_island_split) "split" else if (evaluation_strategy == "metacv") "cv" else evaluation_strategy
        pool_shared_splits <- if (use_island_split) island_shared_splits[[island_idx]] else if (evaluation_strategy == "metacv") NULL else shared_splits
        pool_shared_folds <- if (use_island_split) NULL else if (evaluation_strategy == "metacv") island_shared_splits else shared_folds
        super_ind <- do.call(evaluate_fitness, .merge_call_args(
          list(
            super_ind, data = data, target_col = target_col,
            task = task,
            cv_folds = if (evaluation_strategy == "metacv" && !use_island_split) islands else cv_folds,
            evaluation_strategy = pool_eval_strat,
            split_ids = if (use_island_split) NULL else split_ids_val,
            shared_splits = pool_shared_splits,
            evaluator = resolved_pool$evaluator, fold_ids = fold_ids,
            shared_folds = pool_shared_folds,
            shared_full = shared_full, state_cache = state_cache,
            threads = threads, metric = metric, verbose = verbose, allow_prune = TRUE,
            complexity_penalty = complexity_penalty,
            complexity_mode = complexity_mode,
            complexity_floor = complexity_floor,
            complexity_target = complexity_target,
            baseline_fitness = baseline_fitness,
            running_best_fitness = best_ind$fitness,
            n_samples = nrow(data),
            fitness_cache = if (!use_island_split) fitness_cache else NULL
          ),
          resolved_pool$extra_args
        ))
        if (!is.null(pool_cache_key)) {
          assign(pool_cache_key, super_ind, envir = fitness_cache)
        }
      }
    }

    if (is.null(super_ind$best_params) && !is.null(best_ind$best_params)) {
      super_ind$best_params <- best_ind$best_params
    }
    if (is.null(super_ind$best_iteration) && !is.null(best_ind$best_iteration)) {
      super_ind$best_iteration <- best_ind$best_iteration
    }
    if (is.null(super_ind$train_size) && !is.null(best_ind$train_size)) {
      super_ind$train_size <- best_ind$train_size
    }

    if (!is.na(super_ind$fitness) && (is.na(best_ind$fitness) || super_ind$fitness > best_ind$fitness)) {
      if (verbose) {
        if (is_final) {
          message(sprintf(
            "  Pooled features improved validation fitness from %.4f to %.4f. Using pooled features.",
            best_ind$fitness, super_ind$fitness
          ))
        } else {
          message(sprintf(
            "  Historical pooled features improved validation fitness from %.4f to %.4f. Using historical pooled features.",
            best_ind$fitness, super_ind$fitness
          ))
        }
      }
      best_ind <- super_ind
      best_ind$evaluator <- best_eval_curr
      best_ind_source <- if (is_final) "Adopted (Pooled)" else "Adopted (Historical)"
      adopted <- TRUE
      oof_preds <- best_ind$val_preds
    } else if (verbose) {
      if (is_final) {
        message(sprintf(
          "  Pooled features (fitness: %.4f) did not exceed best individual (fitness: %.4f). Using best individual.",
          super_ind$fitness, best_ind$fitness
        ))
      } else {
        message(sprintf(
          "  Historical pooled features (fitness: %.4f) did not exceed current best fitness (fitness: %.4f). Keeping current best individual.",
          super_ind$fitness, best_ind$fitness
        ))
      }
    }
  } else if (verbose) {
    message(if (is_final) "  No final genes found to evaluate." else "  No historical genes found to evaluate.")
  }

  if (record) {
    if (is.null(evolution_log)) evolution_log <- list()
    pooled_fit <- if (!is.null(super_ind)) super_ind$fitness else best_ind$fitness
    pooled_ind <- if (!is.null(super_ind)) super_ind else best_ind
    log_entry <- list(
      n_genes = length(deduped_genes),
      fitness = pooled_fit,
      adopted = adopted,
      recipe = individual_to_recipe_string(pooled_ind),
      baseline_fitness = baseline_fitness,
      improvement = if (!is.null(baseline_fitness) && is.finite(baseline_fitness) && is.finite(pooled_fit)) {
        pooled_fit - baseline_fitness
      } else {
        NULL
      }
    )
    log_slot <- if (is_final) "pooled" else "historical"
    evolution_log[[log_slot]] <- log_entry
    viewer_send(viewer, log_slot, log_entry)
  }

  list(
    best_ind = best_ind,
    best_ind_source = best_ind_source,
    adopted = adopted,
    oof_preds = oof_preds,
    evolution_log = evolution_log
  )
}

#' Pool and evaluate all unique genes from the final population
#'
#' @param pop Final evaluated population list
#' @param best_ind Current best individual
#' @param data Full training dataset
#' @param target_col Target column name
#' @param task Task type ("classification", "multiclass", "regression")
#' @param cv_folds Number of CV folds
#' @param evaluation_strategy Evaluation strategy
#' @param split_ids_val Split IDs vector
#' @param shared_splits Shared splits list
#' @param evaluator_main Primary evaluator name
#' @param fold_ids Fold IDs vector
#' @param island_shared_splits Island splits list
#' @param shared_folds Shared folds list
#' @param shared_full Shared full data.table
#' @param state_cache State cache environment
#' @param threads Number of threads
#' @param metric Metric name or function
#' @param verbose Logical for verbose messages
#' @param complexity_penalty Complexity penalty multiplier
#' @param complexity_mode Complexity mode
#' @param complexity_floor Complexity floor
#' @param complexity_target Complexity target
#' @param baseline_fitness Baseline fitness value
#' @param islands Number of islands
#' @param record Logical indicating whether to log
#' @param evolution_log Optional evolution log list
#' @param viewer Optional viewer server object
#' @param best_ind_source Source string of current best
#' @param oof_preds Current OOF predictions
#' @param ... Additional arguments passed to evaluate_fitness
#' @return List with updated best_ind, best_ind_source, adopted_pooled, oof_preds, evolution_log
#' @noRd
pool_final_genes <- function(pop, best_ind, data, target_col, task = "classification",
                             cv_folds = 3L, evaluation_strategy = "cv",
                             split_ids_val = NULL, shared_splits = NULL,
                             evaluator_main = "lightgbm", fold_ids = NULL,
                             island_shared_splits = NULL, shared_folds = NULL,
                             shared_full = NULL, state_cache = NULL,
                             threads = default_threads(), metric = "default", verbose = FALSE,
                             complexity_penalty = 0, complexity_mode = "bic_dynamic",
                             complexity_floor = 0.20, complexity_target = "all_features",
                             baseline_fitness = NULL, islands = 1L,
                             record = FALSE, evolution_log = NULL, viewer = NULL,
                             best_ind_source = "Island 1", oof_preds = NULL,
                             fitness_cache = NULL, metacv_selection = "tournament",
                             island_idx = NULL, ...) {
  all_genes <- unlist(lapply(pop, function(ind) ind$genes), recursive = FALSE)
  res <- .evaluate_pooled_genes(
    genes = all_genes, best_ind = best_ind, data = data, target_col = target_col,
    task = task, cv_folds = cv_folds, evaluation_strategy = evaluation_strategy,
    split_ids_val = split_ids_val, shared_splits = shared_splits,
    evaluator_main = evaluator_main, fold_ids = fold_ids,
    island_shared_splits = island_shared_splits, shared_folds = shared_folds,
    shared_full = shared_full, state_cache = state_cache, threads = threads,
    metric = metric, verbose = verbose, complexity_penalty = complexity_penalty,
    complexity_mode = complexity_mode, complexity_floor = complexity_floor,
    complexity_target = complexity_target, baseline_fitness = baseline_fitness,
    islands = islands, record = record, evolution_log = evolution_log,
    viewer = viewer, best_ind_source = best_ind_source, oof_preds = oof_preds,
    fitness_cache = fitness_cache, metacv_selection = metacv_selection,
    island_idx = island_idx, mode = "final", ...
  )
  list(
    best_ind = res$best_ind,
    best_ind_source = res$best_ind_source,
    adopted_pooled = res$adopted,
    oof_preds = res$oof_preds,
    evolution_log = res$evolution_log
  )
}

#' Pool and evaluate all unique genes evolved across all generations
#'
#' @param historical_best_genes List of historical best genes across generations
#' @param best_ind Current best individual
#' @param data Full training dataset
#' @param target_col Target column name
#' @param task Task type ("classification", "multiclass", "regression")
#' @param cv_folds Number of CV folds
#' @param evaluation_strategy Evaluation strategy
#' @param split_ids_val Split IDs vector
#' @param shared_splits Shared splits list
#' @param evaluator_main Primary evaluator name
#' @param fold_ids Fold IDs vector
#' @param island_shared_splits Island splits list
#' @param shared_folds Shared folds list
#' @param shared_full Shared full data.table
#' @param state_cache State cache environment
#' @param threads Number of threads
#' @param metric Metric name or function
#' @param verbose Logical for verbose messages
#' @param complexity_penalty Complexity penalty multiplier
#' @param complexity_mode Complexity mode
#' @param complexity_floor Complexity floor
#' @param complexity_target Complexity target
#' @param baseline_fitness Baseline fitness value
#' @param islands Number of islands
#' @param record Logical indicating whether to log
#' @param evolution_log Optional evolution log list
#' @param viewer Optional viewer server object
#' @param best_ind_source Source string of current best
#' @param oof_preds Current OOF predictions
#' @param ... Additional arguments passed to evaluate_fitness
#' @return List with updated best_ind, best_ind_source, adopted_hist, oof_preds, evolution_log
#' @noRd
pool_historical_genes <- function(historical_best_genes, best_ind, data, target_col, task = "classification",
                                  cv_folds = 3L, evaluation_strategy = "cv",
                                  split_ids_val = NULL, shared_splits = NULL,
                                  evaluator_main = "lightgbm", fold_ids = NULL,
                                  island_shared_splits = NULL, shared_folds = NULL,
                                  shared_full = NULL, state_cache = NULL,
                                  threads = default_threads(), metric = "default", verbose = FALSE,
                                  complexity_penalty = 0, complexity_mode = "bic_dynamic",
                                  complexity_floor = 0.20, complexity_target = "all_features",
                                  baseline_fitness = NULL, islands = 1L,
                                  record = FALSE, evolution_log = NULL, viewer = NULL,
                                  best_ind_source = "Island 1", oof_preds = NULL, ...) {
  if (!is.null(best_ind$genes) && length(best_ind$genes) > 0) {
    historical_best_genes <- c(historical_best_genes, best_ind$genes)
  }
  res <- .evaluate_pooled_genes(
    genes = historical_best_genes, best_ind = best_ind, data = data,
    target_col = target_col, task = task, cv_folds = cv_folds,
    evaluation_strategy = evaluation_strategy, split_ids_val = split_ids_val,
    shared_splits = shared_splits, evaluator_main = evaluator_main,
    fold_ids = fold_ids, island_shared_splits = island_shared_splits,
    shared_folds = shared_folds, shared_full = shared_full,
    state_cache = state_cache, threads = threads, metric = metric,
    verbose = verbose, complexity_penalty = complexity_penalty,
    complexity_mode = complexity_mode, complexity_floor = complexity_floor,
    complexity_target = complexity_target, baseline_fitness = baseline_fitness,
    islands = islands, record = record, evolution_log = evolution_log,
    viewer = viewer, best_ind_source = best_ind_source, oof_preds = oof_preds,
    mode = "historical", ...
  )
  list(
    best_ind = res$best_ind,
    best_ind_source = res$best_ind_source,
    adopted_hist = res$adopted,
    oof_preds = res$oof_preds,
    evolution_log = res$evolution_log
  )
}

#' Average two row-aligned OOF prediction vectors or matrices
#' @keywords internal
#' @noRd
.blend_oof_predictions <- function(p1, p2) {
  if (is.null(p1)) return(p2)
  if (is.null(p2)) return(p1)
  if (is.matrix(p1) && is.matrix(p2) && identical(dim(p1), dim(p2))) {
    both_fin <- is.finite(p1) & is.finite(p2)
    out <- p1
    out[both_fin] <- 0.5 * (p1[both_fin] + p2[both_fin])
    only2 <- !is.finite(p1) & is.finite(p2)
    out[only2] <- p2[only2]
    dimnames(out) <- dimnames(p1)
    return(out)
  }
  if (!is.matrix(p1) && !is.matrix(p2) && length(p1) == length(p2)) {
    both_fin <- is.finite(p1) & is.finite(p2)
    out <- p1
    out[both_fin] <- 0.5 * (p1[both_fin] + p2[both_fin])
    only2 <- !is.finite(p1) & is.finite(p2)
    out[only2] <- p2[only2]
    return(out)
  }
  p1
}

#' Multi-seed Top-K CV confirmation gate against selection-variance overfitting
#'
#' Re-evaluates up to \code{confirm_top_k} distinct top candidate recipes on an
#' independent K-fold partition and selects the recipe maximizing mean fitness
#' across both CV repeats while blending row-aligned 2x-OOF predictions.
#'
#' @keywords internal
#' @noRd
confirm_top_k_candidates <- function(confirm_top_k, best_ind, pop = NULL,
                                     island_best_individual = NULL,
                                     extra_candidates = NULL,
                                     data, target_col, task = "classification",
                                     cv_folds = 3L, cv_strategy = "random",
                                     time_col = NULL, group_col = NULL,
                                     evaluator_main = "lightgbm",
                                     shared_full = NULL, state_cache = NULL,
                                     threads = default_threads(),
                                     metric = "default", verbose = FALSE,
                                     complexity_penalty = 0,
                                     complexity_mode = "bic_dynamic",
                                     complexity_floor = 0.20,
                                     complexity_target = "all_features",
                                     baseline_fitness = NULL,
                                     sd_penalty = 0, seed = NULL,
                                     record = FALSE, evolution_log = NULL,
                                     viewer = NULL, best_ind_source = "Island 1",
                                     oof_preds = NULL, ...) {
  raw_pool <- c(
    list(best_ind),
    if (!is.null(extra_candidates)) extra_candidates else list(),
    if (!is.null(island_best_individual)) island_best_individual else list(),
    if (!is.null(pop)) pop else list()
  )
  valid_pool <- Filter(function(ind) {
    is.list(ind) && !is.null(ind$fitness) && length(ind$fitness) == 1L && is.finite(ind$fitness)
  }, raw_pool)

  if (length(valid_pool) == 0L) {
    return(list(
      best_ind = best_ind, best_ind_source = best_ind_source,
      oof_preds = oof_preds, evolution_log = evolution_log,
      confirm_fitness = NULL, mean_cv_fitness = NULL
    ))
  }

  ord <- order(vapply(valid_pool, function(ind) ind$fitness, numeric(1)), decreasing = TRUE)
  valid_pool <- valid_pool[ord]

  seen_keys <- character(0)
  finalists <- list()
  for (cand in valid_pool) {
    ev_c <- if (!is.null(cand$evaluator)) cand$evaluator else evaluator_main
    k_str <- paste0(ev_c, "::", individual_to_cache_key(cand))
    if (!(k_str %in% seen_keys)) {
      seen_keys <- c(seen_keys, k_str)
      finalists[[length(finalists) + 1L]] <- cand
      if (length(finalists) >= confirm_top_k) break
    }
  }

  k_actual <- length(finalists)
  if (verbose) {
    message(sprintf("\nRunning top-%d CV confirmation gate on fresh %d-fold split...", k_actual, cv_folds))
  }

  seed_confirm <- if (!is.null(seed) && is.numeric(seed) && is.finite(seed)) {
    as.integer(seed) + 10007L
  } else {
    NULL
  }

  build_split2 <- function() {
    .build_cv_folds(
      data, cv_folds, cv_strategy, time_col, group_col,
      target_col = target_col, task = task, shuffle_groups = TRUE
    )
  }
  fold_ids_confirm <- if (!is.null(seed_confirm)) {
    with_seed(seed_confirm, build_split2())
  } else {
    build_split2()
  }
  shared_folds_confirm <- .build_shared_folds(data, fold_ids_confirm)
  state_cache_confirm <- if (!is.null(state_cache)) new.env(hash = TRUE, parent = state_cache) else NULL
  fitness_cache_confirm <- new.env(hash = TRUE, parent = emptyenv())

  old_bfm <- getOption("evoFE.baseline_fold_metrics", NULL)
  options(evoFE.baseline_fold_metrics = NULL)
  on.exit(options(evoFE.baseline_fold_metrics = old_bfm), add = TRUE)

  evald_finalists <- vector("list", k_actual)
  fit_split1 <- numeric(k_actual)
  fit_split2 <- numeric(k_actual)
  mean_fits <- numeric(k_actual)
  dots_list <- list(...)

  for (j in seq_len(k_actual)) {
    cand <- finalists[[j]]
    fit_split1[j] <- cand$fitness
    cand_clean <- strip_individual_state(cand, keep_unsupervised = getOption("evoFE.global_unsupervised", TRUE))
    cand_eval <- if (!is.null(cand$evaluator)) cand$evaluator else evaluator_main
    resolved_c <- resolve_tuned_evaluator(cand_eval, cand$best_params, dots_list)
    extra_j <- resolved_c$extra_args
    if (!is.null(seed_confirm)) {
      extra_j$seed <- seed_confirm
    }

    cand_2 <- do.call(evaluate_fitness, .merge_call_args(
      list(
        cand_clean, data = data, target_col = target_col,
        task = task, cv_folds = cv_folds,
        evaluation_strategy = "cv",
        evaluator = resolved_c$evaluator,
        fold_ids = fold_ids_confirm,
        shared_folds = shared_folds_confirm,
        shared_full = shared_full,
        state_cache = state_cache_confirm,
        fitness_cache = fitness_cache_confirm,
        threads = threads, metric = metric, verbose = FALSE,
        allow_prune = FALSE,
        complexity_penalty = complexity_penalty,
        complexity_mode = complexity_mode,
        complexity_floor = complexity_floor,
        complexity_target = complexity_target,
        baseline_fitness = baseline_fitness,
        running_best_fitness = fit_split1[1L],
        n_samples = nrow(data),
        sd_penalty = sd_penalty
      ),
      extra_j
    ))
    evald_finalists[[j]] <- cand_2
    fit_split2[j] <- cand_2$fitness
    mean_fits[j] <- if (is.finite(fit_split1[j]) && is.finite(fit_split2[j])) {
      0.5 * (fit_split1[j] + fit_split2[j])
    } else {
      -Inf
    }
    if (verbose) {
      message(sprintf(
        "  [Candidate %d] Split-1: %.4f | Split-2: %.4f | Mean: %.4f  Recipe: %s",
        j, fit_split1[j], fit_split2[j], mean_fits[j], individual_to_recipe_string(cand)
      ))
    }
  }

  win_idx <- if (any(is.finite(mean_fits))) which.max(mean_fits) else 1L
  winner <- finalists[[win_idx]]
  if (is.null(winner$evaluator)) winner$evaluator <- evaluator_main
  conf_win <- evald_finalists[[win_idx]]

  winner$confirm_fitness <- fit_split2[win_idx]
  winner$mean_cv_fitness <- if (is.finite(mean_fits[win_idx])) mean_fits[win_idx] else fit_split1[win_idx]
  winner$val_preds <- .blend_oof_predictions(winner$val_preds, conf_win$val_preds)
  if (!is.null(winner$val_preds_trans) || !is.null(conf_win$val_preds_trans)) {
    winner$val_preds_trans <- .blend_oof_predictions(winner$val_preds_trans, conf_win$val_preds_trans)
  }
  if (!is.null(winner$best_iteration) && !is.null(conf_win$best_iteration) &&
        is.finite(winner$best_iteration) && is.finite(conf_win$best_iteration)) {
    winner$best_iteration <- as.integer(round(0.5 * (winner$best_iteration + conf_win$best_iteration)))
  }

  if (win_idx > 1L) {
    best_ind_source <- sprintf("Confirmed Rank %d", win_idx)
    if (verbose) {
      message(sprintf(
        "  Confirmation gate promoted Candidate %d (2-split mean %.4f vs Split-1 leader %.4f).",
        win_idx, winner$mean_cv_fitness, mean_fits[1L]
      ))
    }
  }
  oof_preds <- winner$val_preds

  if (record) {
    if (is.null(evolution_log)) evolution_log <- list()
    evolution_log$confirmation <- list(
      top_k = k_actual,
      winner_rank = win_idx,
      split1_fitness = fit_split1,
      split2_fitness = fit_split2,
      mean_fitness = mean_fits
    )
    viewer_send(viewer, "confirmation", evolution_log$confirmation)
  }

  list(
    best_ind = winner,
    best_ind_source = best_ind_source,
    oof_preds = oof_preds,
    evolution_log = evolution_log,
    confirm_fitness = winner$confirm_fitness,
    mean_cv_fitness = winner$mean_cv_fitness
  )
}

#' Tune a single winning individual with its target tuned evaluator (with caching)
#' @keywords internal
#' @noRd
.tune_single_winner <- function(ind, target_ev, curr_ev, tune_cache,
                                data, target_col, task, eval_strat, eff_folds,
                                split_ids_val, eff_shared_splits, fold_ids,
                                eff_shared_folds, shared_full, state_cache,
                                threads, metric, complexity_penalty,
                                complexity_mode, complexity_floor,
                                complexity_target, base_fit, running_best,
                                extra_args, retain_fold_models = FALSE) {
  keep_folds_eff <- isTRUE(retain_fold_models) && identical(eval_strat, "cv")
  cache_key <- paste0(target_ev, "::", individual_to_cache_key(ind))
  if (!is.null(tune_cache[[cache_key]])) {
    cached_t <- tune_cache[[cache_key]]
    if (!keep_folds_eff || (!is.null(cached_t$fold_models) && length(cached_t$fold_models) > 0L)) {
      return(cached_t)
    }
  }

  has_params <- !is.null(ind$best_params) && length(ind$best_params) > 0L
  if (identical(target_ev, curr_ev) && has_params &&
      (!keep_folds_eff || (!is.null(ind$fold_models) && length(ind$fold_models) > 0L))) {
    ind$evaluator <- target_ev
    tune_cache[[cache_key]] <- ind
    return(ind)
  }

  ind_clean <- strip_individual_state(ind, keep_unsupervised = getOption("evoFE.global_unsupervised", TRUE))
  ind_clean$best_params <- NULL
  ind_clean$best_iteration <- NULL
  ind_clean$fitness <- NA_real_
  ind_clean$raw_fitness <- NA_real_
  ind_clean$val_preds <- NULL
  ind_clean$val_preds_trans <- NULL
  ind_clean$y_val <- NULL
  ind_clean$fold_models <- NULL
  ind_clean$portfolio_inds <- NULL

  ind_tuned <- do.call(evaluate_fitness, .merge_call_args(
    list(
      ind_clean, data = data, target_col = target_col,
      task = task, cv_folds = eff_folds,
      evaluation_strategy = eval_strat,
      split_ids = split_ids_val,
      shared_splits = eff_shared_splits,
      evaluator = target_ev,
      fold_ids = fold_ids,
      shared_folds = eff_shared_folds,
      shared_full = shared_full,
      state_cache = state_cache,
      threads = threads, metric = metric, verbose = FALSE,
      allow_prune = FALSE,
      complexity_penalty = complexity_penalty,
      complexity_mode = complexity_mode,
      complexity_floor = complexity_floor,
      complexity_target = complexity_target,
      baseline_fitness = base_fit,
      running_best_fitness = running_best,
      n_samples = nrow(data),
      retain_fold_models = keep_folds_eff
    ),
    extra_args
  ))
  ind_tuned$evaluator <- target_ev
  tune_cache[[cache_key]] <- ind_tuned
  ind_tuned
}

#' Post-evolution Bayesian tuning pass over island winners
#'
#' Tunes each winning island recipe once with its \code{_mbo} or \code{_tabarena}
#' counterpart after feature discovery completes, populating tuned
#' \code{best_params} and out-of-fold predictions for downstream stacking.
#'
#' @keywords internal
#' @noRd
tune_final_island_winners <- function(tune_final, best_ind, island_best_individual = NULL,
                                      island_best_fitness = NULL, islands = 1L,
                                      island_evaluators = NULL, evaluator_main = "lightgbm",
                                      data, target_col, task = "classification",
                                      cv_folds = 3L, evaluation_strategy = "cv",
                                      split_ids_val = NULL, shared_splits = NULL,
                                      fold_ids = NULL, island_shared_splits = NULL,
                                      shared_folds = NULL, shared_full = NULL,
                                      state_cache = NULL, threads = default_threads(),
                                      metric = "default", verbose = FALSE,
                                      complexity_penalty = 0, complexity_mode = "bic_dynamic",
                                      complexity_floor = 0.20, complexity_target = "all_features",
                                      baseline_fitness = NULL, island_baseline_inds = NULL,
                                      best_ind_source = "Island 1", oof_preds = NULL,
                                      retain_fold_models = FALSE,
                                      seed = NULL, ...) {
  if (identical(tune_final, "none")) {
    return(list(
      best_ind = best_ind,
      island_best_individual = island_best_individual,
      island_best_fitness = island_best_fitness,
      best_ind_source = best_ind_source,
      oof_preds = oof_preds
    ))
  }

  if (verbose) {
    message(sprintf("\nRunning post-evolution '%s' hyperparameter tuning on winning recipe(s)...", tune_final))
  }

  eval_strat <- if (evaluation_strategy == "metacv") "cv" else evaluation_strategy
  eff_folds <- if (evaluation_strategy == "metacv") islands else cv_folds
  eff_shared_folds <- if (evaluation_strategy == "metacv") island_shared_splits else shared_folds
  eff_shared_splits <- if (evaluation_strategy == "metacv") NULL else shared_splits

  extra_args <- list(...)
  if (!is.null(seed) && !"seed" %in% names(extra_args)) {
    extra_args$seed <- seed
  }

  tune_cache <- new.env(hash = TRUE, parent = emptyenv())
  tuned_best <- NULL

  if (islands > 1L && !is.null(island_best_individual) && length(island_best_individual) == islands) {
    tuned_islands <- vector("list", islands)
    tuned_fits <- numeric(islands)
    for (j in seq_len(islands)) {
      ind_j <- island_best_individual[[j]]
      curr_ev <- if (!is.null(ind_j$evaluator)) ind_j$evaluator else island_evaluators[j]
      target_ev <- .resolve_tuned_counterpart(curr_ev, tune_final)
      base_j <- if (!is.null(island_baseline_inds) && length(island_baseline_inds) >= j &&
                    !is.null(island_baseline_inds[[j]]$fitness)) {
        island_baseline_inds[[j]]$fitness
      } else {
        baseline_fitness
      }
      ind_j_tuned <- .tune_single_winner(
        ind = ind_j, target_ev = target_ev, curr_ev = curr_ev, tune_cache = tune_cache,
        data = data, target_col = target_col, task = task, eval_strat = eval_strat,
        eff_folds = eff_folds, split_ids_val = split_ids_val,
        eff_shared_splits = eff_shared_splits, fold_ids = fold_ids,
        eff_shared_folds = eff_shared_folds, shared_full = shared_full,
        state_cache = state_cache, threads = threads, metric = metric,
        complexity_penalty = complexity_penalty, complexity_mode = complexity_mode,
        complexity_floor = complexity_floor, complexity_target = complexity_target,
        base_fit = base_j, running_best = ind_j$fitness, extra_args = extra_args,
        retain_fold_models = retain_fold_models
      )
      tuned_islands[[j]] <- ind_j_tuned
      tuned_fits[j] <- if (!is.null(ind_j_tuned$fitness) && is.finite(ind_j_tuned$fitness)) ind_j_tuned$fitness else -Inf
      if (verbose) {
        message(sprintf("  [Island %d | %s -> %s] Tuned fitness: %.4f  Recipe: %s",
                        j, curr_ev, target_ev, tuned_fits[j], individual_to_recipe_string(ind_j_tuned)))
      }
    }
    island_best_individual <- tuned_islands
    island_best_fitness <- tuned_fits

    best_curr_ev <- if (!is.null(best_ind$evaluator)) best_ind$evaluator else evaluator_main
    best_target_ev <- .resolve_tuned_counterpart(best_curr_ev, tune_final)
    tuned_global <- .tune_single_winner(
      ind = best_ind, target_ev = best_target_ev, curr_ev = best_curr_ev, tune_cache = tune_cache,
      data = data, target_col = target_col, task = task, eval_strat = eval_strat,
      eff_folds = eff_folds, split_ids_val = split_ids_val,
      eff_shared_splits = eff_shared_splits, fold_ids = fold_ids,
      eff_shared_folds = eff_shared_folds, shared_full = shared_full,
      state_cache = state_cache, threads = threads, metric = metric,
      complexity_penalty = complexity_penalty, complexity_mode = complexity_mode,
      complexity_floor = complexity_floor, complexity_target = complexity_target,
      base_fit = baseline_fitness, running_best = best_ind$fitness, extra_args = extra_args,
      retain_fold_models = retain_fold_models
    )

    win_isl_idx <- which.max(tuned_fits)
    win_isl_fit <- if (length(win_isl_idx) > 0L) tuned_fits[win_isl_idx] else -Inf
    global_fit <- if (!is.null(tuned_global$fitness) && is.finite(tuned_global$fitness)) tuned_global$fitness else -Inf
    if (win_isl_fit > global_fit) {
      tuned_best <- island_best_individual[[win_isl_idx]]
      best_ind_source <- paste0("Island ", win_isl_idx)
    } else {
      tuned_best <- tuned_global
    }
  } else {
    curr_ev <- if (!is.null(best_ind$evaluator)) best_ind$evaluator else evaluator_main
    target_ev <- .resolve_tuned_counterpart(curr_ev, tune_final)
    tuned_best <- .tune_single_winner(
      ind = best_ind, target_ev = target_ev, curr_ev = curr_ev, tune_cache = tune_cache,
      data = data, target_col = target_col, task = task, eval_strat = eval_strat,
      eff_folds = eff_folds, split_ids_val = split_ids_val,
      eff_shared_splits = eff_shared_splits, fold_ids = fold_ids,
      eff_shared_folds = eff_shared_folds, shared_full = shared_full,
      state_cache = state_cache, threads = threads, metric = metric,
      complexity_penalty = complexity_penalty, complexity_mode = complexity_mode,
      complexity_floor = complexity_floor, complexity_target = complexity_target,
      base_fit = baseline_fitness, running_best = best_ind$fitness, extra_args = extra_args,
      retain_fold_models = retain_fold_models
    )
    if (!is.null(island_best_individual) && length(island_best_individual) == 1L) {
      island_best_individual[[1L]] <- tuned_best
      island_best_fitness <- tuned_best$fitness
    }
    if (verbose) {
      message(sprintf("  [%s -> %s] Tuned fitness: %.4f  Recipe: %s",
                      curr_ev, target_ev, tuned_best$fitness, individual_to_recipe_string(tuned_best)))
    }
  }

  oof_preds <- if (!is.null(tuned_best$val_preds)) tuned_best$val_preds else oof_preds

  list(
    best_ind = tuned_best,
    island_best_individual = island_best_individual,
    island_best_fitness = island_best_fitness,
    best_ind_source = best_ind_source,
    oof_preds = oof_preds
  )
}
