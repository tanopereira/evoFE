# MetaCV Partitioning, OOF Prediction Stitching, and Champion Selection

#' Validate and normalize MetaCV configuration
#'
#' @param evaluation_strategy Evaluation strategy string
#' @param islands Number of islands
#' @param cv_folds Number of cross-validation folds
#' @param migration Optional migration config object
#' @param row_split_islands Logical indicating row-split islands
#' @param per_island_validation Logical indicating per-island validation
#' @param metacv_selection Selection mode: "fitness", "tournament", or "headroom"
#' @param metacv_mode Deprecated alias for metacv_selection
#' @return Normalized configuration list
#' @noRd
validate_metacv_config <- function(evaluation_strategy, islands, cv_folds, migration = NULL,
                                   row_split_islands = FALSE, per_island_validation = FALSE,
                                   metacv_selection = c("fitness", "tournament", "headroom"),
                                   metacv_mode = NULL,
                                   missing_islands = missing(islands),
                                   missing_cv_folds = missing(cv_folds)) {
  if (!is.null(metacv_mode)) {
    warning("Argument 'metacv_mode' is deprecated; please use 'metacv_selection' instead.")
    if (metacv_mode == "tournament") {
      metacv_selection <- "tournament"
    } else if (metacv_mode == "headroom") {
      metacv_selection <- "headroom"
    } else {
      metacv_selection <- "fitness"
    }
  }
  metacv_selection <- match.arg(metacv_selection, c("fitness", "tournament", "headroom"))

  if (is.character(evaluation_strategy) && length(evaluation_strategy) == 1) {
    if (evaluation_strategy %in% c("meta_cv", "metacv")) {
      evaluation_strategy <- "metacv"
    }
  }

  if (evaluation_strategy == "metacv") {
    if (!is.null(migration) && inherits(migration, "evo_migration_config")) {
      islands <- migration$topology$islands
      cv_folds <- islands
    } else if (missing_islands && !missing_cv_folds) {
      islands <- cv_folds
    } else if (!missing_islands && missing_cv_folds) {
      cv_folds <- islands
    } else if (missing_islands && missing_cv_folds) {
      islands <- 3L
      cv_folds <- 3L
    } else if (islands != cv_folds) {
      stop("'islands' must equal 'cv_folds' when evaluation_strategy is 'metacv'.")
    }
    if (islands < 2) {
      stop("evaluation_strategy = 'metacv' requires at least 2 islands (got 1).")
    }
    if (row_split_islands) {
      stop("row_split_islands is not supported with evaluation_strategy = 'metacv'. metacv automatically partitions folds across islands.")
    }
    if (per_island_validation) {
      stop("per_island_validation = TRUE is only supported with evaluation_strategy = 'split'.")
    }
  }

  list(
    evaluation_strategy = evaluation_strategy,
    islands = as.integer(islands),
    cv_folds = as.integer(cv_folds),
    metacv_selection = metacv_selection
  )
}

#' Build MetaCV fold partitions across islands
#'
#' @param data Full dataset data.frame/data.table
#' @param islands Number of islands (equal to cv_folds)
#' @param cv_strategy Strategy for fold splitting ("random", "time", "group")
#' @param time_col Time column name
#' @param group_col Group column name
#' @param verbose Logical indicating whether to print partition details
#' @return List with fold_ids and island_shared_splits
#' @noRd
build_metacv_partitions <- function(data, islands, cv_strategy = "random", time_col = NULL,
                                    group_col = NULL, verbose = FALSE,
                                    target_col = NULL, task = NULL) {
  fold_ids <- .build_cv_folds(data, islands, cv_strategy, time_col, group_col,
                              target_col = target_col, task = task)
  island_shared_splits <- .build_shared_folds(data, fold_ids)
  if (verbose) {
    message(sprintf("  MetaCV partitions -> %d folds mapped across %d islands", islands, islands))
    for (j in seq_len(islands)) {
      message(sprintf("    Island %d -> Train: %d rows (Folds -%d), Val: %d rows (Fold %d)",
                      j, nrow(island_shared_splits[[j]]$train), j,
                      nrow(island_shared_splits[[j]]$val), j))
    }
  }
  list(fold_ids = fold_ids, island_shared_splits = island_shared_splits)
}

#' Stitch out-of-fold predictions for MetaCV baseline
#'
#' @param island_baseline_inds List of baseline individuals per island
#' @param fold_ids Vector of fold IDs
#' @param data Full dataset
#' @param task "classification", "multiclass", or "regression"
#' @param num_class Number of classes for multiclass
#' @param evaluator_main Primary evaluator name
#' @param fitness_cache Cache environment for fitness values
#' @param baseline_ind Initial baseline individual object
#' @param islands Number of islands
#' @param verbose Logical for verbose messages
#' @return Updated baseline individual object
#' @noRd
stitch_metacv_baseline_oof <- function(island_baseline_inds, fold_ids, data, task, num_class = NULL,
                                       evaluator_main = "lightgbm", fitness_cache = NULL,
                                       baseline_ind = NULL, islands = length(island_baseline_inds),
                                       verbose = FALSE) {
  oof_base_preds <- if (task == "multiclass") {
    matrix(NA_real_, nrow = nrow(data), ncol = num_class)
  } else {
    rep(NA_real_, nrow(data))
  }
  for (j in seq_len(islands)) {
    v_idx <- which(fold_ids == j)
    vp <- island_baseline_inds[[j]]$val_preds
    if (!is.null(vp)) {
      if (task == "multiclass") {
        if (!is.matrix(vp)) vp <- matrix(vp, ncol = num_class, byrow = FALSE)
        if (nrow(vp) == length(v_idx)) oof_base_preds[v_idx, ] <- vp
      } else if (length(vp) == length(v_idx)) {
        oof_base_preds[v_idx] <- vp
      }
    }
  }
  island_base_fits <- vapply(island_baseline_inds, function(ind) {
    if (!is.null(ind$raw_fitness) && is.finite(ind$raw_fitness)) ind$raw_fitness else ind$fitness
  }, numeric(1))
  finite_base_fits <- island_base_fits[is.finite(island_base_fits)]
  mean_base_fit <- if (length(finite_base_fits) > 0) mean(finite_base_fits) else -Inf
  baseline_ind$fitness <- mean_base_fit
  baseline_ind$raw_fitness <- mean_base_fit
  baseline_ind$fold_metrics <- island_base_fits
  baseline_ind$raw_fold_sd <- if (length(finite_base_fits) >= 2L) stats::sd(finite_base_fits) else 0.0
  baseline_ind$fold_sd <- 0.0
  baseline_ind$val_preds <- oof_base_preds
  baseline_ind$evaluator <- evaluator_main
  agg_imp <- .aggregate_fold_importances(lapply(island_baseline_inds, function(ind) ind$importances))
  if (length(agg_imp) > 0L) {
    baseline_ind$importances <- .normalize_importances(agg_imp)
  }

  if (!is.null(fitness_cache) && is.environment(fitness_cache)) {
    cache_key <- .make_fitness_cache_key(baseline_ind, evaluator = evaluator_main)
    assign(cache_key, baseline_ind, envir = fitness_cache)
  }

  if (verbose) {
    message(sprintf("  Tested Individual 1 (MetaCV Baseline) -> Fitness: %.4f (mean over %d folds)", baseline_ind$fitness, islands))
  }

  baseline_ind
}

#' Stitch Out-Of-Fold predictions from island bests
#'
#' @param island_best_individual List of best individuals per island
#' @param fold_ids Vector of fold IDs
#' @param data Full dataset
#' @param target_col Target column name
#' @param task "classification", "multiclass", or "regression"
#' @param metric Metric name or function
#' @param num_class Number of classes for multiclass
#' @param classes Class levels for multiclass
#' @return List with metacv_island_oof_preds and ensemble_oof_fitness
#' @noRd
stitch_metacv_oof_predictions <- function(island_best_individual, fold_ids, data, target_col,
                                          task, metric, num_class = NULL, classes = NULL,
                                          threads = NULL) {
  islands <- length(island_best_individual)
  if (task == "multiclass") {
    stitched_preds <- matrix(NA_real_, nrow = nrow(data), ncol = num_class)
    for (j in seq_len(islands)) {
      ind_j <- island_best_individual[[j]]
      val_idx <- which(fold_ids == j)
      if (!is.null(ind_j$val_preds)) {
        vp <- ind_j$val_preds
        if (!is.matrix(vp)) vp <- matrix(vp, ncol = num_class, byrow = FALSE)
        if (nrow(vp) == length(val_idx)) stitched_preds[val_idx, ] <- vp
      }
    }
  } else {
    stitched_preds <- rep(NA_real_, nrow(data))
    for (j in seq_len(islands)) {
      ind_j <- island_best_individual[[j]]
      val_idx <- which(fold_ids == j)
      if (!is.null(ind_j$val_preds) && length(ind_j$val_preds) == length(val_idx)) {
        stitched_preds[val_idx] <- ind_j$val_preds
      }
    }
  }

  y_eval_oof <- if (task == "multiclass") {
    encode_multiclass_target(data[[target_col]], classes)
  } else if (task == "classification") {
    encode_binary_target(data[[target_col]])
  } else {
    data[[target_col]]
  }
  ensemble_oof_fitness <- if (task == "multiclass") {
    compute_metric(y_eval_oof, stitched_preds, task, metric, num_class, threads = threads)
  } else {
    compute_metric(y_eval_oof, stitched_preds, task, metric, threads = threads)
  }

  list(
    metacv_island_oof_preds = stitched_preds,
    ensemble_oof_fitness = ensemble_oof_fitness
  )
}

#' Select winning recipe after MetaCV evolution
#'
#' @param island_best_individual List of best individuals per island
#' @param metacv_selection Selection mode: "fitness", "tournament", or "headroom"
#' @param island_baseline_inds List of baseline individuals per island
#' @param baseline_ind Global baseline individual
#' @param data Full dataset
#' @param target_col Target column name
#' @param task "classification", "multiclass", or "regression"
#' @param islands Number of islands
#' @param fold_ids Vector of fold IDs
#' @param island_shared_splits List of train/val splits per island
#' @param shared_full Full dataset data.table
#' @param state_cache State cache environment
#' @param threads Thread count
#' @param metric Metric name or function
#' @param verbose Logical indicating whether to print progress
#' @param island_evaluators Vector of evaluator names per island
#' @param global_best_fitness Current best global fitness
#' @param complexity_penalty Complexity penalty factor
#' @param complexity_mode Complexity mode
#' @param complexity_floor Complexity floor
#' @param complexity_target Complexity target
#' @param metacv_island_oof_preds Pre-computed stitched OOF predictions
#' @param ensemble_oof_fitness Pre-computed ensemble OOF fitness
#' @param ... Additional arguments forwarded to evaluate_fitness
#' @return List containing selection results
#' @noRd
select_metacv_champion <- function(island_best_individual, metacv_selection,
                                   island_baseline_inds, baseline_ind, data, target_col, task,
                                   islands, fold_ids, island_shared_splits, shared_full,
                                   state_cache, threads, metric, verbose = FALSE,
                                   island_evaluators = NULL, global_best_fitness = -Inf,
                                   complexity_penalty = 0, complexity_mode = "bic_dynamic",
                                   complexity_floor = 0.20, complexity_target = "all_features",
                                   metacv_island_oof_preds = NULL, ensemble_oof_fitness = NULL,
                                   fitness_cache = NULL, ...) {
  if (metacv_selection %in% c("fitness", "headroom")) {
    # FAST SELECTION: Skip the K^2 CV tournament.
    oof_preds <- metacv_island_oof_preds
    island_best_fitness <- vapply(island_best_individual, function(ind) ind$fitness, numeric(1))

    if (metacv_selection == "fitness") {
      winner_idx <- which.max(island_best_fitness)
      if (length(winner_idx) == 0L || is.na(winner_idx)) winner_idx <- 1L
    } else {
      b_fits <- vapply(seq_len(islands), function(j) {
        if (!is.null(island_baseline_inds[[j]])) island_baseline_inds[[j]]$fitness else baseline_ind$fitness
      }, numeric(1))
      island_headrooms <- calculate_headroom(island_best_fitness, b_fits, task = task, metric = metric)$headroom_closed
      winner_idx <- which.max(island_headrooms)
      if (length(winner_idx) == 0L || is.na(winner_idx)) winner_idx <- which.max(island_best_fitness)
      if (length(winner_idx) == 0L || is.na(winner_idx)) winner_idx <- 1L
    }
    best_ind <- island_best_individual[[winner_idx]]
    best_ind_source <- paste0("Island ", winner_idx)

    if (verbose) {
      sel_desc <- if (metacv_selection == "fitness") "validation fitness" else "headroom closed"
      message(sprintf("\nFinalizing MetaCV: selected champion recipe from Island %d by %s (zero CV tournament overhead)...",
                      winner_idx, sel_desc))
      message(sprintf("  Winning Recipe Fitness: %.4f (Baseline: %.4f | Stitched OOF Fitness: %.4f)",
                      best_ind$fitness, baseline_ind$fitness, ensemble_oof_fitness))
    }
    tournament_fitness <- island_best_fitness
    candidates <- island_best_individual
  } else {
    # TOURNAMENT MODE: evaluate each island's best candidate with full CV to select the global champion
    if (verbose) {
      message(sprintf("\nRunning MetaCV tournament: evaluating full CV fitness for best individual from each of %d islands...", islands))
    }

    # Deduplicate candidate recipes using exact cache key (never truncated recipe strings)
    cand_evals <- vapply(seq_len(islands), function(j) {
      ind <- island_best_individual[[j]]
      if (!is.null(ind$evaluator)) ind$evaluator else island_evaluators[j]
    }, character(1))
    cand_keys <- vapply(seq_len(islands), function(j) {
      .make_fitness_cache_key(island_best_individual[[j]], evaluator = cand_evals[j], metric = metric)
    }, character(1))
    cv_eval_cache <- list()
    candidates <- vector("list", islands)

    for (j in seq_len(islands)) {
      cache_key <- cand_keys[j]
      if (!is.null(cv_eval_cache[[cache_key]])) {
        cand_cached <- cv_eval_cache[[cache_key]]
        cand_cached$evaluator <- cand_evals[j]
        candidates[[j]] <- cand_cached
        if (verbose) {
          message(sprintf("  [Island %d] Full CV fitness: %.4f (cached)  Recipe: %s",
                          j, candidates[[j]]$fitness, individual_to_recipe_string(candidates[[j]])))
        }
      } else {
        ind <- island_best_individual[[j]]
        ind <- strip_individual_state(ind)
        cand_eval <- cand_evals[j]
        resolved_cand <- resolve_tuned_evaluator(cand_eval, ind$best_params, list(...))
        isl_base_fit <- if (length(island_baseline_inds) >= j && !is.null(island_baseline_inds[[j]]$fitness)) {
          island_baseline_inds[[j]]$fitness
        } else {
          baseline_ind$fitness
        }
        ind <- do.call(evaluate_fitness, .merge_call_args(
          list(
            ind, data = data, target_col = target_col,
            task = task, cv_folds = islands,
            evaluation_strategy = "cv",
            split_ids = NULL, shared_splits = NULL,
            evaluator = resolved_cand$evaluator, fold_ids = fold_ids,
            shared_folds = island_shared_splits,
            shared_full = shared_full, state_cache = state_cache,
            threads = threads, metric = metric, verbose = FALSE,
            allow_prune = TRUE,
            complexity_penalty = complexity_penalty,
            complexity_mode = complexity_mode,
            complexity_floor = complexity_floor,
            complexity_target = complexity_target,
            baseline_fitness = isl_base_fit,
            running_best_fitness = isl_base_fit,
            n_samples = nrow(data),
            fitness_cache = fitness_cache
          ),
          resolved_cand$extra_args
        ))
        ind$evaluator <- cand_eval
        if (!is.null(fitness_cache) && is.environment(fitness_cache)) {
          post_f_key <- .make_fitness_cache_key(ind, evaluator = resolved_cand$evaluator, metric = metric)
          assign(post_f_key, ind, envir = fitness_cache)
        }
        cv_eval_cache[[cache_key]] <- ind
        candidates[[j]] <- ind
        if (verbose) {
          message(sprintf("  [Island %d] Full CV fitness: %.4f  Recipe: %s",
                          j, ind$fitness, individual_to_recipe_string(ind)))
        }
      }
    }
    island_best_individual <- candidates
    island_best_fitness <- vapply(candidates, function(ind) ind$fitness, numeric(1))
    tournament_fitness <- island_best_fitness
    winner_idx <- which.max(tournament_fitness)
    if (length(winner_idx) == 0L || is.na(winner_idx)) winner_idx <- 1L
    best_ind <- candidates[[winner_idx]]
    best_ind_source <- paste0("Island ", winner_idx)
    oof_preds <- best_ind$val_preds
    if (verbose) {
      message(sprintf("  MetaCV Tournament winner: Island %d (fitness %.4f)", winner_idx, best_ind$fitness))
    }
  }

  list(
    best_ind = best_ind,
    winner_idx = winner_idx,
    best_ind_source = best_ind_source,
    oof_preds = oof_preds,
    tournament_fitness = tournament_fitness,
    candidates = candidates,
    island_best_individual = island_best_individual,
    island_best_fitness = island_best_fitness
  )
}
