# Evolutionary Search Engine & Generational Stepping

#' Selects the individual with the highest fitness among a randomly chosen tournament of size \code{k}.
#'
#' @param pop List of candidate individual objects (each with a numeric \code{fitness} element).
#' @param k Integer tournament size (number of candidates drawn at random).
#' @return The winning candidate individual object from \code{pop}.
#' @keywords internal
#' @examples
#' \donttest{
#' pop <- list(
#'   list(fitness = 0.5),
#'   list(fitness = 0.8),
#'   list(fitness = 0.2)
#' )
#' best <- tournament_select(pop, k = 2)
#' }
#' @export
tournament_select <- function(pop, k = 3) {
  k <- min(k, length(pop))
  candidates <- sample(seq_along(pop), k)
  fitnesses <- sapply(candidates, function(i) {
    f <- pop[[i]]$fitness
    if (is.na(f)) -Inf else f
  })
  pop[[candidates[which.max(fitnesses)]]]
}

#' Extract scalar headroom closed using calculate_headroom()
#'
#' @noRd
.headroom_closed_scalar <- function(fitness, baseline, task, metric) {
  hr <- calculate_headroom(fitness, baseline, task, metric = metric)
  if (!is.null(hr$headroom_closed) && length(hr$headroom_closed) == 1L && is.finite(hr$headroom_closed)) {
    hr$headroom_closed
  } else {
    0.0
  }
}

# Prune dead global unsupervised gene columns accumulated on shared_full across generations
.gc_shared_full_columns <- function(shared_full, base_cols, pops, extra_inds = NULL,
                                    extra_genes = NULL, max_cached_cols = 128L) {
  if (is.null(shared_full) || !data.table::is.data.table(shared_full)) return(invisible(NULL))
  cur_names <- names(shared_full)
  if (length(cur_names) <= length(base_cols) + max_cached_cols) return(invisible(NULL))

  collect_ind_cols <- function(ind) {
    if (is.null(ind) || length(ind$genes) == 0L) return(character(0))
    unlist(lapply(ind$genes, function(g) c(g$output_col, g$input_cols)), use.names = FALSE)
  }
  active_cols <- base_cols
  for (ind in pops) {
    active_cols <- c(active_cols, collect_ind_cols(ind))
  }
  if (!is.null(extra_inds)) {
    for (ind in extra_inds) {
      active_cols <- c(active_cols, collect_ind_cols(ind))
    }
  }
  if (!is.null(extra_genes) && length(extra_genes) > 0L) {
    active_cols <- c(
      active_cols,
      unlist(lapply(extra_genes, function(g) c(g$output_col, g$input_cols)), use.names = FALSE)
    )
  }
  dead_cols <- setdiff(cur_names, unique(active_cols))
  if (length(dead_cols) > 0L) {
    for (dc in dead_cols) {
      data.table::set(shared_full, j = dc, value = NULL)
    }
  }
  invisible(NULL)
}

# Shared generational breeding step for single- and multi-island evolution
.breed_next_generation <- function(pop, pop_size, current_pop_size,
                                   stagnation_count, early_stopping_generations,
                                   dynamic_population, dynamic_population_growth_rate,
                                   dynamic_population_decay_rate,
                                   crossover_type, task, allowed_transformers,
                                   raw_toggle_prob, recalculate_mask_prob,
                                   fitness_cache, best_fitness_ref, evaluator,
                                   migrated_genes = list(), gene_migration_prob = 0.2,
                                   transformer_bandit = NULL, residual_proposals = NULL) {
  num_survivors <- min(length(pop), max(2, floor(length(pop) / 2)))
  survivors <- pop[1:num_survivors]

  tested_gene_outputs <- unique(unlist(lapply(pop, function(ind) {
    if (length(ind$genes) == 0L) return(character(0))
    vapply(ind$genes, function(g) g$output_col, character(1))
  }), use.names = FALSE))

  all_imp_feats <- unique(unlist(lapply(survivors, function(s) names(s$importances)), use.names = FALSE))
  if (length(all_imp_feats) > 0L) {
    imp_sums <- stats::setNames(numeric(length(all_imp_feats)), all_imp_feats)
    imp_cnts <- stats::setNames(integer(length(all_imp_feats)), all_imp_feats)
    for (s in survivors) {
      if (length(s$importances) > 0L) {
        nms <- names(s$importances)
        if (length(nms) > 0L) {
          imp_sums[nms] <- imp_sums[nms] + as.numeric(s$importances)
          imp_cnts[nms] <- imp_cnts[nms] + 1L
        }
      }
    }
    keep_nz <- imp_cnts > 0L
    global_importances_vec <- imp_sums[keep_nz] / imp_cnts[keep_nz]
  } else {
    global_importances_vec <- numeric(0)
  }

  resolved_allowed <- if (isTRUE(attr(allowed_transformers, "resolved", exact = TRUE))) {
    allowed_transformers
  } else {
    ra <- .resolve_allowed_transformers(allowed_transformers)
    attr(ra, "resolved") <- TRUE
    ra
  }

  stagnation_ratio <- if (!is.null(early_stopping_generations) && early_stopping_generations > 0) {
    min(1, stagnation_count / early_stopping_generations)
  } else {
    0
  }
  adaptive_mutation_rate <- 0.3 + 0.4 * stagnation_ratio
  temperature <- 0.1 + 0.9 * stagnation_ratio

  target_pop_size <- pop_size
  if (dynamic_population) {
    if (stagnation_count > 0) {
      current_pop_size <- max(current_pop_size + 1, floor(current_pop_size * dynamic_population_growth_rate))
    } else {
      current_pop_size <- max(pop_size, floor(current_pop_size * dynamic_population_decay_rate))
    }
    target_pop_size <- min(current_pop_size, pop_size * 5L)
  }

  ind_dup_key <- function(ind) {
    rk <- individual_to_cache_key(ind)
    es <- .extra_gene_params_signature(ind)
    if (nzchar(es)) paste0(rk, "|ep:", es) else rk
  }

  next_gen <- vector("list", target_pop_size)
  next_gen[[1L]] <- survivors[[1L]]
  n_gen <- 1L
  existing_keys <- new.env(hash = TRUE, parent = emptyenv())
  assign(ind_dup_key(survivors[[1L]]), TRUE, envir = existing_keys)

  while (n_gen < target_pop_size) {
    idx <- n_gen + 1L
    is_expansion <- idx > pop_size

    if (is_expansion) {
      p <- tournament_select(pop, k = 3)
      child <- mutate(
        p, verbose = FALSE, force_add = TRUE, importances = global_importances_vec,
        temperature = 100.0, task = task, tested_gene_outputs = tested_gene_outputs,
        allowed_transformers = resolved_allowed,
        migrated_genes = migrated_genes, gene_migration_prob = gene_migration_prob,
        raw_toggle_prob = raw_toggle_prob, recalculate_mask_prob = recalculate_mask_prob,
        transformer_bandit = transformer_bandit, stagnation_ratio = 1.0
      )
    } else if (stats::runif(1) < (1 - adaptive_mutation_rate)) {
      p1 <- tournament_select(pop, k = 3)
      p2 <- tournament_select(pop, k = 3)

      use_union <- FALSE
      if (crossover_type == "union") {
        use_union <- TRUE
      } else if (crossover_type == "both") {
        use_union <- stats::runif(1) < 0.5
      }

      child <- if (use_union) {
        union_crossover(p1, p2, verbose = FALSE)
      } else {
        crossover(p1, p2, verbose = FALSE)
      }

      if (stats::runif(1) < 0.2) {
        child <- mutate(
          child, verbose = FALSE, importances = global_importances_vec,
          temperature = temperature, task = task, tested_gene_outputs = tested_gene_outputs,
          allowed_transformers = resolved_allowed,
          migrated_genes = migrated_genes, gene_migration_prob = gene_migration_prob,
          raw_toggle_prob = raw_toggle_prob, recalculate_mask_prob = recalculate_mask_prob,
          transformer_bandit = transformer_bandit, stagnation_ratio = stagnation_ratio,
          residual_proposals = residual_proposals
        )
      }
    } else {
      p <- tournament_select(pop, k = 3)
      child <- mutate(
        p, verbose = FALSE, importances = global_importances_vec,
        temperature = temperature, task = task, tested_gene_outputs = tested_gene_outputs,
        allowed_transformers = resolved_allowed,
        migrated_genes = migrated_genes, gene_migration_prob = gene_migration_prob,
        raw_toggle_prob = raw_toggle_prob, recalculate_mask_prob = recalculate_mask_prob,
        transformer_bandit = transformer_bandit, stagnation_ratio = stagnation_ratio,
        residual_proposals = residual_proposals
      )
    }

    attempts <- 0L
    while (is_invalid_individual(child, next_gen[seq_len(n_gen)], fitness_cache, best_fitness_ref,
                                 evaluator = evaluator, existing_keys = existing_keys) && attempts < 15L) {
      child <- mutate(
        child, verbose = FALSE, force_add = TRUE, importances = global_importances_vec,
        temperature = if (is_expansion) 100.0 else temperature, task = task,
        tested_gene_outputs = tested_gene_outputs, allowed_transformers = resolved_allowed,
        migrated_genes = migrated_genes, gene_migration_prob = gene_migration_prob,
        raw_toggle_prob = raw_toggle_prob, recalculate_mask_prob = recalculate_mask_prob,
        transformer_bandit = transformer_bandit,
        stagnation_ratio = if (is_expansion) 1.0 else stagnation_ratio,
        residual_proposals = if (is_expansion) NULL else residual_proposals
      )
      attempts <- attempts + 1L
    }

    n_gen <- n_gen + 1L
    next_gen[[n_gen]] <- child
    assign(ind_dup_key(child), TRUE, envir = existing_keys)
  }

  list(next_gen = next_gen, current_pop_size = current_pop_size)
}

#' Single generation step for a single island
#'
#' @noRd
step_generation_single <- function(g, pop, data, target_col, task, cv_folds, evaluation_strategy,
                                   split_ids_val, shared_splits, evaluator,
                                   fold_ids, shared_folds, shared_full, state_cache,
                                   fitness_cache, threads, verbose, running_best_fitness,
                                   metric, complexity_penalty, complexity_mode,
                                   complexity_floor, complexity_target, baseline_ind,
                                   cv_strategy, time_col, group_col,
                                   record, viewer, evolution_log, global_best_fitness,
                                   generations_without_improvement, early_stopping_generations,
                                   generations, pop_size, dynamic_population,
                                   dynamic_population_growth_rate, dynamic_population_decay_rate,
                                   current_pop_size, crossover_type, allowed_transformers,
                                   raw_toggle_prob, recalculate_mask_prob, historical_best_genes,
                                   sample_ref_dt = NULL, transformer_bandit = NULL,
                                   residual_cache = NULL, ...) {
  if (verbose) {
    if (global_best_fitness > -Inf) {
      message(sprintf("\n--- Generation %d / %d (Current Best Fitness: %.4f) ---", g, generations, global_best_fitness))
    } else {
      message(sprintf("\n--- Generation %d / %d ---", g, generations))
    }
    for (i in seq_along(pop)) {
      fit_str <- if (is.na(pop[[i]]$fitness)) "Unevaluated" else sprintf("%.4f", pop[[i]]$fitness)
      message(sprintf("  Individual %d (%s): %s", i, fit_str, individual_to_recipe_string(pop[[i]])))
    }
  }

  if (record) {
    viewer_send(viewer, "status", list(island = 1, status = "evaluating", generation = g))
  }

  eval_res <- evaluate_pop(pop, data, target_col, task, cv_folds, evaluation_strategy,
    split_ids_val, shared_splits, evaluator,
    fold_ids, shared_folds, shared_full, state_cache,
    fitness_cache, threads, verbose, running_best_fitness,
    metric = metric, complexity_penalty = complexity_penalty,
    complexity_mode = complexity_mode,
    complexity_floor = complexity_floor,
    complexity_target = complexity_target,
    baseline_fitness = baseline_ind$fitness,
    n_samples = if (!is.null(shared_full)) nrow(shared_full) else nrow(data),
    cv_strategy = cv_strategy, time_col = time_col, group_col = group_col, ...
  )
  pop <- eval_res$pop
  running_best_fitness <- eval_res$running_best_fitness

  fitness_vals <- sapply(pop, function(ind) ind$fitness)
  pop <- pop[order(fitness_vals, decreasing = TRUE)]
  bandit_up <- .update_transformer_bandit(transformer_bandit, pop)
  transformer_bandit <- bandit_up$bandit
  pop <- bandit_up$pop

  historical_best_genes <- c(historical_best_genes, pop[[1]]$genes)

  best_fitness <- pop[[1]]$fitness
  if (verbose) message(sprintf("  Gen %d Best Fitness: %.4f", g, best_fitness))
  if (verbose) message(sprintf("  Gen %d Best Recipe: %s", g, individual_to_recipe_string(pop[[1]])))
  if (verbose && !is.null(transformer_bandit) && is.finite(transformer_bandit$total_pulls) &&
      transformer_bandit$total_pulls > 0) {
    message(sprintf("  [Bandit] Top families (%.1f eff. pulls): %s",
                    transformer_bandit$total_pulls, .format_bandit_top_families(transformer_bandit, 3L)))
  }

  if (g == 1 || (!is.na(best_fitness) && (is.na(global_best_fitness) || best_fitness > global_best_fitness))) {
    global_best_fitness <- best_fitness
    generations_without_improvement <- 0
  } else {
    generations_without_improvement <- generations_without_improvement + 1
  }

  if (record) {
    viewer_send(viewer, "island_evaluated", list(
      island = 1L,
      generation = g,
      best_fitness = pop[[1]]$fitness,
      stagnation = generations_without_improvement,
      all_fitness = fitness_vals
    ))

    ref_dt <- if (!is.null(sample_ref_dt)) sample_ref_dt else data
    best_list <- .build_sample_preview(pop[[1]], ref_dt)
    serialized_genes <- .serialize_genes_for_log(pop[[1]]$genes, pop[[1]]$importances)
    base_fit <- baseline_ind$fitness
    isl_h_closed <- .headroom_closed_scalar(best_fitness, base_fit, task, metric)
    glob_h_closed <- .headroom_closed_scalar(global_best_fitness, base_fit, task, metric)

    gen_snapshot <- list(
      generation = g,
      islands = list(
        list(
          island = 1L,
          best_fitness = best_fitness,
          baseline_fitness = base_fit,
          headroom_closed = isl_h_closed,
          stagnation = generations_without_improvement,
          pop_size = length(pop),
          population = lapply(utils::head(pop, 5), function(ind) {
            list(fitness = ind$fitness, n_genes = length(ind$genes))
          }),
          all_fitness = sapply(pop, function(ind) ind$fitness)
        )
      ),
      global_best_fitness = global_best_fitness,
      global_best_island = 1L,
      global_best_island_baseline = base_fit,
      global_headroom_closed = glob_h_closed,
      global_best_recipe = individual_to_recipe_string(pop[[1]]),
      global_best_n_genes = length(pop[[1]]$genes),
      global_best_importances = if (!is.null(pop[[1]]$importances)) as.list(pop[[1]]$importances) else list(),
      global_best_genes = serialized_genes,
      sample = best_list
    )
    if (is.null(evolution_log)) evolution_log <- list(generations = list())
    evolution_log$generations[[g]] <- gen_snapshot
    viewer_send(viewer, "generation", gen_snapshot)
  }

  stop_early <- FALSE
  if (!is.null(early_stopping_generations) && generations_without_improvement >= early_stopping_generations) {
    if (verbose) {
      message(sprintf("  Early stopping triggered after %d generations without improvement.", early_stopping_generations))
    }
    stop_early <- TRUE
  }

  if (g == generations || stop_early) {
    return(list(
      pop = pop,
      running_best_fitness = running_best_fitness,
      global_best_fitness = global_best_fitness,
      generations_without_improvement = generations_without_improvement,
      best_fitness = best_fitness,
      current_pop_size = current_pop_size,
      historical_best_genes = historical_best_genes,
      evolution_log = evolution_log,
      transformer_bandit = transformer_bandit,
      residual_cache = residual_cache,
      stop_early = stop_early
    ))
  }

  if (record) {
    viewer_send(viewer, "status", list(island = 1L, status = "breeding", generation = g))
  }

  # Refresh cached C++ residual proposals only when the best individual changes
  if (is.null(residual_cache)) residual_cache <- list(key = NULL, proposals = NULL)
  cur_best_key <- individual_to_cache_key(pop[[1L]])
  if (!identical(cur_best_key, residual_cache$key)) {
    res_ref_dt <- if (identical(evaluation_strategy, "cv")) {
      if (!is.null(shared_full)) shared_full else data
    } else if (!is.null(shared_splits) && !is.null(shared_splits$val)) {
      shared_splits$val
    } else {
      NULL
    }
    residual_cache <- list(
      key = cur_best_key,
      proposals = .build_residual_proposals(
        best_ind = pop[[1L]],
        ref_dt = res_ref_dt,
        target_col = target_col,
        task = task,
        importances = pop[[1L]]$importances,
        threads = threads
      )
    )
    if (verbose && length(residual_cache$proposals) > 0L) {
      message(sprintf("  [Residual Proposer] Refreshed %d proposals; top: %s",
                      length(residual_cache$proposals), .format_residual_proposals(residual_cache$proposals, 3L)))
    }
  }

  breed_res <- .breed_next_generation(
    pop = pop, pop_size = pop_size, current_pop_size = current_pop_size,
    stagnation_count = generations_without_improvement,
    early_stopping_generations = early_stopping_generations,
    dynamic_population = dynamic_population,
    dynamic_population_growth_rate = dynamic_population_growth_rate,
    dynamic_population_decay_rate = dynamic_population_decay_rate,
    crossover_type = crossover_type, task = task,
    allowed_transformers = allowed_transformers,
    raw_toggle_prob = raw_toggle_prob,
    recalculate_mask_prob = recalculate_mask_prob,
    fitness_cache = fitness_cache, best_fitness_ref = global_best_fitness,
    evaluator = evaluator,
    transformer_bandit = transformer_bandit,
    residual_proposals = residual_cache$proposals
  )
  next_gen <- breed_res$next_gen
  current_pop_size <- breed_res$current_pop_size
  .gc_shared_full_columns(shared_full, names(data), next_gen, extra_genes = historical_best_genes)

  list(
    pop = next_gen,
    running_best_fitness = running_best_fitness,
    global_best_fitness = global_best_fitness,
    generations_without_improvement = generations_without_improvement,
    best_fitness = best_fitness,
    current_pop_size = current_pop_size,
    historical_best_genes = historical_best_genes,
    evolution_log = evolution_log,
    transformer_bandit = transformer_bandit,
    residual_cache = residual_cache,
    stop_early = FALSE
  )
}

#' Single generation step across multiple islands
#'
#' @noRd
step_generation_multi <- function(g, pop_list, islands, data, target_col, task, cv_folds, evaluation_strategy,
                                  split_ids_val, shared_splits, island_shared_splits,
                                  island_evaluators, fold_ids, shared_folds, island_shared_folds,
                                  shared_full, state_cache, island_state_caches,
                                  fitness_cache, island_fitness_caches, threads, verbose,
                                  island_best_fitness, island_best_individual,
                                  island_gens_without_improvement, island_improved_by_migration,
                                  island_current_pop_size, migrated_genes_pool,
                                  metric, complexity_penalty, complexity_mode,
                                  complexity_floor, complexity_target, island_baseline_inds, baseline_ind,
                                  cv_strategy, time_col, group_col,
                                  record, viewer, evolution_log, global_best_fitness,
                                  global_best_individual, best_ind_source,
                                  generations_without_improvement, early_stopping_generations,
                                  generations, pop_size, dynamic_population,
                                  dynamic_population_growth_rate, dynamic_population_decay_rate,
                                  crossover_type, allowed_transformers, raw_toggle_prob,
                                  recalculate_mask_prob, historical_best_genes,
                                  migration, migration_interval, migration_rate,
                                  gene_migration_prob = 0.2,
                                  migration_topology, migration_temperature,
                                  pull_stagnation_threshold, row_split_islands,
                                  per_island_validation, tiers_count = NULL,
                                  policy_thresh_val = NULL, get_island_transformers,
                                  sample_ref_dt = NULL, island_bandits = NULL,
                                  island_residual_caches = NULL, ...) {
  prev_global_best_fitness <- global_best_fitness

  if (verbose) {
    if (global_best_fitness > -Inf) {
      message(sprintf("\n--- Generation %d / %d (Current Best Fitness: %.4f) ---", g, generations, global_best_fitness))
    } else {
      message(sprintf("\n--- Generation %d / %d ---", g, generations))
    }
  }

  for (j in seq_len(islands)) {
    if (verbose) {
      message(sprintf("\n  --- [Island %d] (Current Local Best Fitness: %.4f) ---", j, island_best_fitness[j]))
      for (i in seq_along(pop_list[[j]])) {
        fit_str <- if (is.na(pop_list[[j]][[i]]$fitness)) "Unevaluated" else sprintf("%.4f", pop_list[[j]][[i]]$fitness)
        message(sprintf("    [Island %d] Individual %d (%s): %s", j, i, fit_str, individual_to_recipe_string(pop_list[[j]][[i]])))
      }
    }

    if (record) {
      viewer_send(viewer, "status", list(island = j, status = "evaluating", generation = g))
    }

    use_island_data <- row_split_islands || per_island_validation || evaluation_strategy == "metacv"
    eval_res <- evaluate_pop(pop_list[[j]], data, target_col, task, cv_folds, evaluation_strategy,
      split_ids_val,
      if (use_island_data) island_shared_splits[[j]] else shared_splits,
      island_evaluators[j],
      fold_ids,
      if (row_split_islands) island_shared_folds[[j]] else shared_folds,
      shared_full,
      if (use_island_data) island_state_caches[[j]] else state_cache,
      if (use_island_data) island_fitness_caches[[j]] else fitness_cache,
      threads, verbose, island_best_fitness[j],
      metric = metric, complexity_penalty = complexity_penalty,
      complexity_mode = complexity_mode,
      complexity_floor = complexity_floor,
      complexity_target = complexity_target,
      baseline_fitness = if (!is.null(island_baseline_inds[[j]])) island_baseline_inds[[j]]$fitness else baseline_ind$fitness,
      n_samples = if (!is.null(shared_full)) nrow(shared_full) else nrow(data), island = j,
      cv_strategy = cv_strategy, time_col = time_col, group_col = group_col, ...
    )
    pop_list[[j]] <- eval_res$pop

    fitness_vals <- sapply(pop_list[[j]], function(ind) ind$fitness)
    pop_list[[j]] <- pop_list[[j]][order(fitness_vals, decreasing = TRUE)]
    if (!is.null(island_bandits) && length(island_bandits) >= j) {
      b_up_j <- .update_transformer_bandit(island_bandits[[j]], pop_list[[j]])
      island_bandits[[j]] <- b_up_j$bandit
      pop_list[[j]] <- b_up_j$pop
    }

    historical_best_genes <- c(historical_best_genes, pop_list[[j]][[1]]$genes)

    best_fitness_island <- pop_list[[j]][[1]]$fitness
    if (verbose) {
      message(sprintf("    [Island %d] Gen %d Best Fitness: %.4f", j, g, best_fitness_island))
      message(sprintf("    [Island %d] Gen %d Best Recipe: %s", j, g, individual_to_recipe_string(pop_list[[j]][[1]])))
      if (!is.null(island_bandits) && length(island_bandits) >= j &&
          is.finite(island_bandits[[j]]$total_pulls) && island_bandits[[j]]$total_pulls > 0) {
        message(sprintf("    [Island %d Bandit] Top families (%.1f eff. pulls): %s",
                        j, island_bandits[[j]]$total_pulls, .format_bandit_top_families(island_bandits[[j]], 3L)))
      }
    }

    if (!is.na(best_fitness_island) && (is.na(island_best_fitness[j]) || best_fitness_island > island_best_fitness[j])) {
      island_best_fitness[j] <- best_fitness_island
      pop_list[[j]][[1]]$evaluator <- island_evaluators[j]
      island_best_individual[[j]] <- pop_list[[j]][[1]]
      island_gens_without_improvement[j] <- 0
      island_improved_by_migration[j] <- FALSE
    } else if (island_improved_by_migration[j] && !is.na(best_fitness_island) && best_fitness_island == island_best_fitness[j]) {
      island_gens_without_improvement[j] <- 0
      island_improved_by_migration[j] <- FALSE
    } else {
      island_gens_without_improvement[j] <- island_gens_without_improvement[j] + 1
    }

    if (record) {
      viewer_send(viewer, "island_evaluated", list(
        island = j,
        generation = g,
        best_fitness = island_best_fitness[j],
        stagnation = island_gens_without_improvement[j],
        all_fitness = fitness_vals
      ))
    }

    if (!is.na(best_fitness_island) && (is.na(global_best_fitness) || best_fitness_island > global_best_fitness)) {
      global_best_fitness <- best_fitness_island
      global_best_individual <- pop_list[[j]][[1]]
      best_ind_source <- paste0("Island ", j)
    }
  }

  if (g == 1 || (!is.na(global_best_fitness) && (is.na(prev_global_best_fitness) || global_best_fitness > prev_global_best_fitness))) {
    generations_without_improvement <- 0
  } else {
    generations_without_improvement <- generations_without_improvement + 1
  }

  if (record) {
    ref_dt <- if (!is.null(sample_ref_dt)) sample_ref_dt else data
    best_list <- .build_sample_preview(global_best_individual, ref_dt)
    serialized_genes <- .serialize_genes_for_log(
      global_best_individual$genes,
      global_best_individual$importances
    )

    best_island_idx <- suppressWarnings(as.integer(sub("^Island\\s+", "", best_ind_source)))
    if (is.na(best_island_idx) || length(best_island_idx) != 1L || best_island_idx < 1L || best_island_idx > islands) {
      best_island_idx <- 1L
      for (j in seq_len(islands)) {
        if (identical(pop_list[[j]][[1]], global_best_individual)) {
          best_island_idx <- j
          break
        }
      }
    }
    best_island_baseline <- if (length(island_baseline_inds) >= best_island_idx && !is.null(island_baseline_inds[[best_island_idx]]$fitness)) {
      island_baseline_inds[[best_island_idx]]$fitness
    } else {
      baseline_ind$fitness
    }
    best_island_headroom_closed <- .headroom_closed_scalar(global_best_fitness, best_island_baseline, task, metric)

    gen_snapshot <- list(
      generation = g,
      islands = lapply(seq_len(islands), function(j) {
        pop_j <- pop_list[[j]]
        base_j <- if (length(island_baseline_inds) >= j && !is.null(island_baseline_inds[[j]]$fitness)) island_baseline_inds[[j]]$fitness else baseline_ind$fitness
        h_closed <- .headroom_closed_scalar(island_best_fitness[j], base_j, task, metric)
        list(
          island = j,
          best_fitness = island_best_fitness[j],
          baseline_fitness = base_j,
          headroom_closed = h_closed,
          stagnation = island_gens_without_improvement[j],
          pop_size = length(pop_j),
          population = lapply(utils::head(pop_j, 5), function(ind) {
            list(fitness = ind$fitness, n_genes = length(ind$genes))
          }),
          all_fitness = sapply(pop_j, function(ind) ind$fitness)
        )
      }),
      global_best_fitness = global_best_fitness,
      global_best_island = best_island_idx,
      global_best_island_baseline = best_island_baseline,
      global_headroom_closed = best_island_headroom_closed,
      global_best_recipe = individual_to_recipe_string(global_best_individual),
      global_best_n_genes = length(global_best_individual$genes),
      global_best_importances = if (!is.null(global_best_individual$importances)) as.list(global_best_individual$importances) else list(),
      global_best_genes = serialized_genes,
      sample = best_list
    )
    if (is.null(evolution_log)) evolution_log <- list(generations = list())
    evolution_log$generations[[g]] <- gen_snapshot
    viewer_send(viewer, "generation", gen_snapshot)
  }

  stop_early <- FALSE
  if (!is.null(early_stopping_generations)) {
    if (per_island_validation || evaluation_strategy == "metacv") {
      if (all(island_gens_without_improvement >= early_stopping_generations)) {
        if (verbose) {
          message(sprintf(
            "  Early stopping triggered: all %d islands stagnated for %d generations.",
            islands, early_stopping_generations
          ))
        }
        stop_early <- TRUE
      }
    } else if (generations_without_improvement >= early_stopping_generations) {
      if (verbose) {
        message(sprintf("  Early stopping triggered after %d generations without global improvement.", early_stopping_generations))
      }
      stop_early <- TRUE
    }
  }

  if (g == generations || stop_early) {
    return(list(
      pop_list = pop_list,
      island_best_fitness = island_best_fitness,
      island_best_individual = island_best_individual,
      island_gens_without_improvement = island_gens_without_improvement,
      island_improved_by_migration = island_improved_by_migration,
      island_current_pop_size = island_current_pop_size,
      migrated_genes_pool = migrated_genes_pool,
      global_best_fitness = global_best_fitness,
      global_best_individual = global_best_individual,
      best_ind_source = best_ind_source,
      generations_without_improvement = generations_without_improvement,
      historical_best_genes = historical_best_genes,
      evolution_log = evolution_log,
      island_bandits = island_bandits,
      island_residual_caches = island_residual_caches,
      stop_early = stop_early
    ))
  }

  # --- MIGRATION PHASE ---
  if (g %% migration_interval == 0) {
    if (verbose) {
      message(sprintf("\n*** [Migration Phase] Triggering migration at Generation %d (Topology: %s) ***", g, migration_topology))
    }

    old_pop_list <- pop_list
    state <- list(
      pop_list = pop_list,
      island_best_fitness = island_best_fitness,
      island_gens_without_improvement = island_gens_without_improvement
    )

    use_rel_fits <- per_island_validation || evaluation_strategy == "metacv" || length(unique(island_evaluators)) > 1L
    effective_island_fits <- compute_effective_island_fitness(island_best_fitness, island_baseline_inds, task, use_rel_fits = use_rel_fits, metric = metric)

    if (verbose && use_rel_fits) {
      headroom_pcts <- paste(sprintf("Island %d: %+.1f%%", seq_len(islands), effective_island_fits * 100), collapse = ", ")
      message(sprintf("  [Migration Headroom Closed] %s", headroom_pcts))
    }

    migration_txs <- resolve_island_migration_transactions(
      state, migration = migration, migration_topology = migration_topology,
      migration_temperature = migration_temperature,
      pull_stagnation_threshold = pull_stagnation_threshold,
      islands = islands, tiers_count = tiers_count,
      policy_thresh_val = policy_thresh_val,
      effective_island_fits = effective_island_fits
    )

    mig_res <- execute_island_migration(
      migration_txs = migration_txs, pop_list = pop_list, old_pop_list = old_pop_list,
      island_best_fitness = island_best_fitness, island_best_individual = island_best_individual,
      island_gens_without_improvement = island_gens_without_improvement,
      island_improved_by_migration = island_improved_by_migration,
      migrated_genes_pool = migrated_genes_pool, migration = migration,
      migration_rate = migration_rate, migration_topology = migration_topology,
      island_evaluators = island_evaluators, row_split_islands = row_split_islands,
      per_island_validation = per_island_validation, evaluation_strategy = evaluation_strategy,
      data = data, target_col = target_col, task = task, cv_folds = cv_folds,
      split_ids_val = split_ids_val, island_shared_splits = island_shared_splits,
      shared_splits = shared_splits, fold_ids = fold_ids,
      island_shared_folds = island_shared_folds, shared_folds = shared_folds,
      shared_full = shared_full, island_state_caches = island_state_caches,
      state_cache = state_cache, island_fitness_caches = island_fitness_caches,
      fitness_cache = fitness_cache, threads = threads, verbose = verbose,
      metric = metric, complexity_penalty = complexity_penalty,
      complexity_mode = complexity_mode, complexity_floor = complexity_floor,
      complexity_target = complexity_target, island_baseline_inds = island_baseline_inds,
      baseline_ind = baseline_ind, g = g, evolution_log = evolution_log,
      viewer = viewer, record = record, effective_island_fits = effective_island_fits,
      use_rel_fits = use_rel_fits, global_best_fitness = global_best_fitness,
      global_best_individual = global_best_individual, best_ind_source = best_ind_source, ...
    )

    pop_list <- mig_res$pop_list
    island_best_fitness <- mig_res$island_best_fitness
    island_best_individual <- mig_res$island_best_individual
    island_gens_without_improvement <- mig_res$island_gens_without_improvement
    island_improved_by_migration <- mig_res$island_improved_by_migration
    migrated_genes_pool <- mig_res$migrated_genes_pool
    global_best_fitness <- mig_res$global_best_fitness
    global_best_individual <- mig_res$global_best_individual
    best_ind_source <- mig_res$best_ind_source
    evolution_log <- mig_res$evolution_log
    if (!is.na(global_best_fitness) && (is.na(prev_global_best_fitness) || global_best_fitness > prev_global_best_fitness)) {
      generations_without_improvement <- 0
    }
  }

  # --- BREEDING PHASE ---
  use_island_data <- row_split_islands || per_island_validation || evaluation_strategy == "metacv"
  has_multi_eval <- length(unique(island_evaluators)) > 1L
  if (is.null(island_residual_caches)) {
    island_residual_caches <- lapply(seq_len(islands), function(x) list(key = NULL, proposals = NULL))
  }
  for (j in seq_len(islands)) {
    if (record) {
      viewer_send(viewer, "status", list(island = j, status = "breeding", generation = g))
    }
    cur_island_cache <- if (use_island_data) island_fitness_caches[[j]] else fitness_cache
    cur_island_best_fit <- if (use_island_data || has_multi_eval) island_best_fitness[j] else global_best_fitness

    cur_best_j <- pop_list[[j]][[1L]]
    cur_key_j <- individual_to_cache_key(cur_best_j)
    if (!identical(cur_key_j, island_residual_caches[[j]]$key)) {
      res_ref_j <- if (identical(evaluation_strategy, "cv")) {
        if (!is.null(shared_full)) shared_full else data
      } else {
        cur_sp_j <- if (use_island_data) island_shared_splits[[j]] else shared_splits
        if (!is.null(cur_sp_j) && !is.null(cur_sp_j$val)) cur_sp_j$val else NULL
      }
      island_residual_caches[[j]] <- list(
        key = cur_key_j,
        proposals = .build_residual_proposals(
          best_ind = cur_best_j,
          ref_dt = res_ref_j,
          target_col = target_col,
          task = task,
          importances = cur_best_j$importances,
          threads = threads
        )
      )
      if (verbose && length(island_residual_caches[[j]]$proposals) > 0L) {
        message(sprintf("    [Island %d Residual Proposer] Refreshed %d proposals; top: %s",
                        j, length(island_residual_caches[[j]]$proposals),
                        .format_residual_proposals(island_residual_caches[[j]]$proposals, 3L)))
      }
    }

    breed_res <- .breed_next_generation(
      pop = pop_list[[j]], pop_size = pop_size,
      current_pop_size = island_current_pop_size[j],
      stagnation_count = island_gens_without_improvement[j],
      early_stopping_generations = early_stopping_generations,
      dynamic_population = dynamic_population,
      dynamic_population_growth_rate = dynamic_population_growth_rate,
      dynamic_population_decay_rate = dynamic_population_decay_rate,
      crossover_type = crossover_type, task = task,
      allowed_transformers = get_island_transformers(j),
      raw_toggle_prob = raw_toggle_prob,
      recalculate_mask_prob = recalculate_mask_prob,
      fitness_cache = cur_island_cache, best_fitness_ref = cur_island_best_fit,
      evaluator = island_evaluators[j],
      migrated_genes = migrated_genes_pool[[j]],
      gene_migration_prob = gene_migration_prob,
      transformer_bandit = if (!is.null(island_bandits) && length(island_bandits) >= j) island_bandits[[j]] else NULL,
      residual_proposals = island_residual_caches[[j]]$proposals
    )
    island_current_pop_size[j] <- breed_res$current_pop_size
    pop_list[[j]] <- breed_res$next_gen
  }
  .gc_shared_full_columns(
    shared_full, names(data), unlist(pop_list, recursive = FALSE),
    extra_inds = c(island_best_individual, list(global_best_individual)),
    extra_genes = c(historical_best_genes, unlist(migrated_genes_pool, recursive = FALSE))
  )

  list(
    pop_list = pop_list,
    island_best_fitness = island_best_fitness,
    island_best_individual = island_best_individual,
    island_gens_without_improvement = island_gens_without_improvement,
    island_improved_by_migration = island_improved_by_migration,
    island_current_pop_size = island_current_pop_size,
    migrated_genes_pool = migrated_genes_pool,
    global_best_fitness = global_best_fitness,
    global_best_individual = global_best_individual,
    best_ind_source = best_ind_source,
    generations_without_improvement = generations_without_improvement,
    historical_best_genes = historical_best_genes,
    evolution_log = evolution_log,
    island_bandits = island_bandits,
    island_residual_caches = island_residual_caches,
    stop_early = FALSE
  )
}

#' Run full evolutionary generational loop
#'
#' @noRd
run_evolution_loop <- function(islands, pop_init, pop_list_init, generations,
                               pop_size, data, target_col, task, cv_folds, evaluation_strategy,
                               split_ids_val, shared_splits, island_shared_splits,
                               evaluator, island_evaluators, fold_ids, shared_folds, island_shared_folds,
                               shared_full, state_cache, island_state_caches,
                               fitness_cache, island_fitness_caches, threads, verbose,
                               metric, complexity_penalty, complexity_mode,
                               complexity_floor, complexity_target, island_baseline_inds, baseline_ind,
                               cv_strategy, time_col, group_col,
                               record, viewer, evolution_log,
                               early_stopping_generations, dynamic_population,
                               dynamic_population_growth_rate, dynamic_population_decay_rate,
                               crossover_type, allowed_transformers, raw_toggle_prob,
                               recalculate_mask_prob, migration, migration_interval,
                               migration_rate, gene_migration_prob = 0.2, migration_topology, migration_temperature,
                               pull_stagnation_threshold, row_split_islands,
                               per_island_validation, get_island_transformers,
                               global_best_fitness_init, global_best_individual_init,
                               best_ind_source_init, tiers_count = NULL,
                               policy_thresh_val = NULL, sample_ref_dt = NULL, ...) {
  fitness_history <- numeric(generations)
  historical_best_genes <- list()
  shared_data_profile <- .profile_data_for_priors(data, target_col)
  can_probe_priors <- isTRUE(generations >= 2L && pop_size >= 2L && nrow(data) >= 250L)

  if (islands == 1) {
    pop <- pop_init
    running_best_fitness <- baseline_ind$fitness
    global_best_fitness <- global_best_fitness_init
    generations_without_improvement <- 0
    current_pop_size <- pop_size
    probe_seed_1 <- if (can_probe_priors) {
      .probe_evaluator_family_priors(
        data = data, target_col = target_col, task = task, metric = metric,
        evaluator = evaluator, allowed_t = allowed_transformers, threads = threads,
        verbose = verbose
      )
    } else NULL
    transformer_bandit <- .init_transformer_bandit(
      data = data,
      target_col = target_col,
      evaluator = evaluator,
      allowed_t = allowed_transformers,
      data_profile = shared_data_profile,
      probe_seed = probe_seed_1
    )
    if (generations > 1L || pop_size > 1L) {
      if (isTRUE(verbose) || (is.numeric(verbose) && length(verbose) == 1L && is.finite(verbose) && verbose >= 1L)) {
        if (!isTRUE(shared_data_profile$has_na) &&
            any(c("is_na", "row_na_count") %in% names(transformer_bandit$degen_mask))) {
          message("  [Prior Gate] Dataset has 0 NAs; gating is_na/row_na_count to 0.01x.")
        }
      }
    }
    residual_cache <- list(key = NULL, proposals = NULL)

    for (g in seq_len(generations)) {
      step_res <- step_generation_single(
        g = g, pop = pop, data = data, target_col = target_col, task = task,
        cv_folds = cv_folds, evaluation_strategy = evaluation_strategy,
        split_ids_val = split_ids_val, shared_splits = shared_splits, evaluator = evaluator,
        fold_ids = fold_ids, shared_folds = shared_folds, shared_full = shared_full,
        state_cache = state_cache, fitness_cache = fitness_cache, threads = threads,
        verbose = verbose, running_best_fitness = running_best_fitness,
        metric = metric, complexity_penalty = complexity_penalty,
        complexity_mode = complexity_mode, complexity_floor = complexity_floor,
        complexity_target = complexity_target, baseline_ind = baseline_ind,
        cv_strategy = cv_strategy, time_col = time_col, group_col = group_col,
        record = record, viewer = viewer,
        evolution_log = evolution_log, global_best_fitness = global_best_fitness,
        generations_without_improvement = generations_without_improvement,
        early_stopping_generations = early_stopping_generations,
        generations = generations, pop_size = pop_size,
        dynamic_population = dynamic_population,
        dynamic_population_growth_rate = dynamic_population_growth_rate,
        dynamic_population_decay_rate = dynamic_population_decay_rate,
        current_pop_size = current_pop_size, crossover_type = crossover_type,
        allowed_transformers = allowed_transformers, raw_toggle_prob = raw_toggle_prob,
        recalculate_mask_prob = recalculate_mask_prob,
        historical_best_genes = historical_best_genes,
        sample_ref_dt = sample_ref_dt,
        transformer_bandit = transformer_bandit,
        residual_cache = residual_cache, ...
      )

      pop <- step_res$pop
      running_best_fitness <- step_res$running_best_fitness
      global_best_fitness <- step_res$global_best_fitness
      generations_without_improvement <- step_res$generations_without_improvement
      fitness_history[g] <- step_res$best_fitness
      current_pop_size <- step_res$current_pop_size
      historical_best_genes <- step_res$historical_best_genes
      evolution_log <- step_res$evolution_log
      transformer_bandit <- step_res$transformer_bandit
      residual_cache <- step_res$residual_cache

      if (step_res$stop_early) {
        fitness_history <- fitness_history[1:g]
        break
      }
    }

    # Final evaluation only when any individuals remain unevaluated (e.g. generations == 0)
    if (any(vapply(pop, function(ind) is.na(ind$fitness), logical(1)))) {
      eval_res <- evaluate_pop(pop, data, target_col, task, cv_folds, evaluation_strategy,
        split_ids_val, shared_splits, evaluator,
        fold_ids, shared_folds, shared_full, state_cache,
        fitness_cache, threads, verbose, running_best_fitness,
        metric = metric, complexity_penalty = complexity_penalty,
        complexity_mode = complexity_mode,
        complexity_floor = complexity_floor,
        complexity_target = complexity_target,
        baseline_fitness = baseline_ind$fitness,
        n_samples = if (!is.null(shared_full)) nrow(shared_full) else nrow(data),
        cv_strategy = cv_strategy, time_col = time_col, group_col = group_col, ...
      )
      pop <- eval_res$pop
      fitness_vals <- sapply(pop, function(ind) ind$fitness)
      pop <- pop[order(fitness_vals, decreasing = TRUE)]
    }
    best_ind <- pop[[1]]

    list(
      pop = pop,
      pop_list = list(pop),
      best_ind = best_ind,
      global_best_fitness = global_best_fitness,
      fitness_history = fitness_history,
      island_best_fitness = best_ind$fitness,
      island_best_individual = list(best_ind),
      island_baseline_inds = island_baseline_inds,
      historical_best_genes = historical_best_genes,
      best_ind_source = "Island 1",
      evolution_log = evolution_log
    )
  } else {
    pop_list <- pop_list_init
    island_best_fitness <- vapply(island_baseline_inds, function(ind) ind$fitness, numeric(1))
    island_best_individual <- lapply(seq_len(islands), function(j) island_baseline_inds[[j]])
    island_gens_without_improvement <- rep(0, islands)
    island_improved_by_migration <- rep(FALSE, islands)
    island_current_pop_size <- rep(pop_size, islands)
    migrated_genes_pool <- lapply(seq_len(islands), function(x) list())
    probe_cache <- list()
    island_bandits <- lapply(seq_len(islands), function(j) {
      ev_j <- island_evaluators[j]
      at_j <- get_island_transformers(j)
      p_seed_j <- NULL
      if (can_probe_priors) {
        p_key <- paste0(
          tryCatch(unwrap_evaluator(ev_j), error = function(e) as.character(ev_j)[1L]),
          "::",
          paste(sort(.resolve_allowed_transformers(at_j)), collapse = ",")
        )
        if (!(p_key %in% names(probe_cache))) {
          probe_cache[[p_key]] <<- list(
            val = .probe_evaluator_family_priors(
              data = data, target_col = target_col, task = task, metric = metric,
              evaluator = ev_j, allowed_t = at_j, threads = threads,
              verbose = verbose
            )
          )
        }
        p_seed_j <- probe_cache[[p_key]]$val
      }
      .init_transformer_bandit(
        data = data,
        target_col = target_col,
        evaluator = ev_j,
        allowed_t = at_j,
        data_profile = shared_data_profile,
        probe_seed = p_seed_j
      )
    })
    if (generations > 1L || pop_size > 1L) {
      if (isTRUE(verbose) || (is.numeric(verbose) && length(verbose) == 1L && is.finite(verbose) && verbose >= 1L)) {
        if (!isTRUE(shared_data_profile$has_na) &&
            any(vapply(island_bandits, function(b) any(c("is_na", "row_na_count") %in% names(b$degen_mask)), logical(1L)))) {
          message("  [Prior Gate] Dataset has 0 NAs; gating is_na/row_na_count to 0.01x.")
        }
      }
    }
    island_residual_caches <- lapply(seq_len(islands), function(x) list(key = NULL, proposals = NULL))

    global_best_fitness <- global_best_fitness_init
    global_best_individual <- global_best_individual_init
    best_ind_source <- best_ind_source_init
    generations_without_improvement <- 0

    for (g in seq_len(generations)) {
      step_res <- step_generation_multi(
        g = g, pop_list = pop_list, islands = islands, data = data,
        target_col = target_col, task = task, cv_folds = cv_folds,
        evaluation_strategy = evaluation_strategy, split_ids_val = split_ids_val,
        shared_splits = shared_splits, island_shared_splits = island_shared_splits,
        island_evaluators = island_evaluators, fold_ids = fold_ids,
        shared_folds = shared_folds, island_shared_folds = island_shared_folds,
        shared_full = shared_full, state_cache = state_cache,
        island_state_caches = island_state_caches, fitness_cache = fitness_cache,
        island_fitness_caches = island_fitness_caches, threads = threads,
        verbose = verbose, island_best_fitness = island_best_fitness,
        island_best_individual = island_best_individual,
        island_gens_without_improvement = island_gens_without_improvement,
        island_improved_by_migration = island_improved_by_migration,
        island_current_pop_size = island_current_pop_size,
        migrated_genes_pool = migrated_genes_pool, metric = metric,
        complexity_penalty = complexity_penalty, complexity_mode = complexity_mode,
        complexity_floor = complexity_floor, complexity_target = complexity_target,
        island_baseline_inds = island_baseline_inds, baseline_ind = baseline_ind,
        cv_strategy = cv_strategy, time_col = time_col, group_col = group_col,
        record = record, viewer = viewer,
        evolution_log = evolution_log, global_best_fitness = global_best_fitness,
        global_best_individual = global_best_individual,
        best_ind_source = best_ind_source,
        generations_without_improvement = generations_without_improvement,
        early_stopping_generations = early_stopping_generations,
        generations = generations, pop_size = pop_size,
        dynamic_population = dynamic_population,
        dynamic_population_growth_rate = dynamic_population_growth_rate,
        dynamic_population_decay_rate = dynamic_population_decay_rate,
        crossover_type = crossover_type, allowed_transformers = allowed_transformers,
        raw_toggle_prob = raw_toggle_prob, recalculate_mask_prob = recalculate_mask_prob,
        historical_best_genes = historical_best_genes, migration = migration,
        migration_interval = migration_interval, migration_rate = migration_rate,
        gene_migration_prob = gene_migration_prob,
        migration_topology = migration_topology,
        migration_temperature = migration_temperature,
        pull_stagnation_threshold = pull_stagnation_threshold,
        row_split_islands = row_split_islands,
        per_island_validation = per_island_validation,
        tiers_count = tiers_count,
        policy_thresh_val = policy_thresh_val,
        get_island_transformers = get_island_transformers,
        sample_ref_dt = sample_ref_dt,
        island_bandits = island_bandits,
        island_residual_caches = island_residual_caches, ...
      )

      pop_list <- step_res$pop_list
      island_best_fitness <- step_res$island_best_fitness
      island_best_individual <- step_res$island_best_individual
      island_gens_without_improvement <- step_res$island_gens_without_improvement
      island_improved_by_migration <- step_res$island_improved_by_migration
      island_current_pop_size <- step_res$island_current_pop_size
      migrated_genes_pool <- step_res$migrated_genes_pool
      global_best_fitness <- step_res$global_best_fitness
      global_best_individual <- step_res$global_best_individual
      best_ind_source <- step_res$best_ind_source
      generations_without_improvement <- step_res$generations_without_improvement
      historical_best_genes <- step_res$historical_best_genes
      evolution_log <- step_res$evolution_log
      island_bandits <- step_res$island_bandits
      island_residual_caches <- step_res$island_residual_caches

      fitness_history[g] <- global_best_fitness

      if (step_res$stop_early) {
        fitness_history <- fitness_history[1:g]
        break
      }
    }

    # Final evaluation on an island only when any individuals remain unevaluated
    use_island_data <- row_split_islands || per_island_validation || evaluation_strategy == "metacv"
    for (j in seq_len(islands)) {
      if (any(vapply(pop_list[[j]], function(ind) is.na(ind$fitness), logical(1)))) {
        eval_res <- evaluate_pop(pop_list[[j]], data, target_col, task, cv_folds, evaluation_strategy,
          split_ids_val,
          if (use_island_data) island_shared_splits[[j]] else shared_splits,
          island_evaluators[j],
          fold_ids,
          if (row_split_islands) island_shared_folds[[j]] else shared_folds,
          shared_full,
          if (use_island_data) island_state_caches[[j]] else state_cache,
          if (use_island_data) island_fitness_caches[[j]] else fitness_cache,
          threads, verbose, island_best_fitness[j],
          metric = metric, complexity_penalty = complexity_penalty,
          complexity_mode = complexity_mode,
          complexity_floor = complexity_floor,
          complexity_target = complexity_target,
          baseline_fitness = if (!is.null(island_baseline_inds[[j]])) island_baseline_inds[[j]]$fitness else baseline_ind$fitness,
          n_samples = if (!is.null(shared_full)) nrow(shared_full) else nrow(data), island = j,
          cv_strategy = cv_strategy, time_col = time_col, group_col = group_col, ...
        )
        pop_list[[j]] <- eval_res$pop
        fitness_vals <- sapply(pop_list[[j]], function(ind) ind$fitness)
        pop_list[[j]] <- pop_list[[j]][order(fitness_vals, decreasing = TRUE)]
      }

      if (!is.null(pop_list[[j]][[1]]$fitness) && !is.na(pop_list[[j]][[1]]$fitness) &&
          (is.na(island_best_fitness[j]) || pop_list[[j]][[1]]$fitness > island_best_fitness[j])) {
        island_best_fitness[j] <- pop_list[[j]][[1]]$fitness
        pop_list[[j]][[1]]$evaluator <- island_evaluators[j]
        island_best_individual[[j]] <- pop_list[[j]][[1]]
      }

      if (!is.null(pop_list[[j]][[1]]$fitness) && !is.na(pop_list[[j]][[1]]$fitness) &&
          (is.na(global_best_fitness) || pop_list[[j]][[1]]$fitness > global_best_fitness)) {
        global_best_fitness <- pop_list[[j]][[1]]$fitness
        global_best_individual <- pop_list[[j]][[1]]
        best_ind_source <- paste0("Island ", j)
      }
    }

    # Combine all island populations for final selection
    pop <- unlist(pop_list, recursive = FALSE)
    fitness_vals <- sapply(pop, function(ind) ind$fitness)
    pop <- pop[order(fitness_vals, decreasing = TRUE)]
    best_ind <- global_best_individual

    list(
      pop = pop,
      pop_list = pop_list,
      best_ind = best_ind,
      global_best_fitness = global_best_fitness,
      fitness_history = fitness_history,
      island_best_fitness = island_best_fitness,
      island_best_individual = island_best_individual,
      island_baseline_inds = island_baseline_inds,
      historical_best_genes = historical_best_genes,
      best_ind_source = best_ind_source,
      evolution_log = evolution_log
    )
  }
}
