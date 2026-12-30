.format_metric_label <- function(m) {
  if (is.null(m)) {
    "default"
  } else if (is.function(m)) {
    "<custom function>"
  } else {
    as.character(m)
  }
}

#' Print an evo_recipe object
#'
#' Prints a human-readable summary of the evolutionary feature engineering recipe.
#'
#' @param x An \code{evo_recipe} object.
#' @param ... Additional arguments (currently unused).
#' @return Invisible \code{x}. Called for its side effect of printing the recipe overview.
#' @importFrom stats predict
#' @export
print.evo_recipe <- function(x, ...) {
  cat("An evoFE Recipe\n")
  cat(sprintf("  Evaluator:    %s\n", x$evaluator))
  cat(sprintf("  Task:         %s\n", x$task))
  if (!is.null(x$metric)) {
    cat(sprintf("  Metric:       %s\n", .format_metric_label(x$metric)))
  }
  raw_fit <- x$best_individual$raw_fitness
  pen_val <- x$best_individual$penalty
  if (!is.null(raw_fit) && !is.na(raw_fit)) {
    if (!is.null(pen_val) && is.finite(pen_val) && pen_val > 0) {
      cat(sprintf("  Validation Score: %.4f (Penalized Selection Fitness: %.4f)\n", raw_fit, x$best_individual$fitness))
    } else {
      cat(sprintf("  Validation Score: %.4f\n", raw_fit))
    }
  } else {
    cat(sprintf("  Best Fitness:     %.4f\n", x$best_individual$fitness))
  }
  if (!is.null(x$confirm_fitness) && is.finite(x$confirm_fitness)) {
    cat(sprintf("  Confirmed Score:  %.4f  (2-Repeat Mean: %.4f)\n",
                x$confirm_fitness,
                if (!is.null(x$mean_cv_fitness) && is.finite(x$mean_cv_fitness)) x$mean_cv_fitness else x$confirm_fitness))
  }
  if (!is.null(x$baseline_fitness) && is.finite(x$baseline_fitness)) {
    gain_str <- if (!is.null(x$improvement) && is.finite(x$improvement)) {
      sprintf("%+.4f", x$improvement)
    } else {
      "-"
    }
    headroom_str <- if (!is.null(x$headroom_closed) && is.finite(x$headroom_closed)) {
      sprintf("%+.1f%%", x$headroom_closed * 100)
    } else {
      "-"
    }
    cat(sprintf("  Baseline Score:   %.4f  (Gain: %s | Headroom Closed: %s)\n",
                x$baseline_fitness, gain_str, headroom_str))
  }
  
  gene_count <- length(x$best_individual$genes)
  cat(sprintf("  Evolved Features: %d\n", gene_count))
  if (gene_count > 0) {
    cat("  Winning Recipe:\n")
    formulas <- vapply(x$best_individual$genes, gene_to_formula, character(1))
    for (i in seq_along(formulas)) {
      cat(sprintf("    [%d] %s -> %s\n", i, formulas[i], x$best_individual$genes[[i]]$output_col))
    }
  } else {
    cat("  Winning Recipe: [Original features only]\n")
  }
  invisible(x)
}

#' Summary of an evo_recipe object
#'
#' Computes and formats a detailed summary of the evolutionary feature engineering recipe.
#'
#' @param object An \code{evo_recipe} object.
#' @param ... Additional arguments (currently unused).
#' @return An object of class \code{summary_evo_recipe} containing detailed recipe statistics.
#' @examples
#' \donttest{
#' data(mtcars)
#' df <- mtcars
#' df$am <- as.integer(df$am)
#'
#' recipe <- evolve_features(
#'   data = df,
#'   target_col = "am",
#'   task = "classification",
#'   evaluator = "xgboost",
#'   generations = 2,
#'   pop_size = 2,
#'   cv_folds = 2,
#'   seed = 42,
#'   verbose = FALSE
#' )
#'
#' # Print the recipe overview
#' print(recipe)
#'
#' # Inspect a detailed summary
#' recipe_summary <- summary(recipe)
#' print(recipe_summary)
#' }
#' @export
summary.evo_recipe <- function(object, ...) {
  res <- list(
    evaluator = object$evaluator,
    task = object$task,
    metric = object$metric,
    raw_fitness = object$best_individual$raw_fitness,
    penalty = object$best_individual$penalty,
    best_fitness = object$best_individual$fitness,
    baseline_fitness = object$baseline_fitness,
    improvement = object$improvement,
    headroom_closed = object$headroom_closed,
    island_baselines = object$island_baselines,
    island_best_fitness = object$island_best_fitness,
    island_improvements = object$island_improvements,
    island_headroom_closed = object$island_headroom_closed,
    holdout_fitness = object$best_individual$holdout_fitness,
    confirm_fitness = object$confirm_fitness,
    mean_cv_fitness = object$mean_cv_fitness,
    search_gap = object$search_gap,
    num_genes = length(object$best_individual$genes),
    genes_summary = data.frame(
      Transformer = character(),
      Inputs = character(),
      Output = character(),
      stringsAsFactors = FALSE
    )
  )
  
  if (length(object$best_individual$genes) > 0) {
    res$genes_summary <- data.frame(
      Transformer = vapply(object$best_individual$genes, function(g) g$transformer_name, character(1)),
      Inputs = vapply(object$best_individual$genes, function(g) paste(g$input_cols, collapse = ", "), character(1)),
      Output = vapply(object$best_individual$genes, function(g) g$output_col, character(1)),
      stringsAsFactors = FALSE
    )
  }
  
  class(res) <- "summary_evo_recipe"
  res
}

#' Print summary of an evo_recipe object
#'
#' Prints the summary details of the evolutionary feature engineering recipe.
#'
#' @param x A \code{summary_evo_recipe} object.
#' @param ... Additional arguments (currently unused).
#' @return Invisible \code{x}. Called for its side effect of printing the recipe summary.
#' @export
print.summary_evo_recipe <- function(x, ...) {
  cat("=== Evolutionary Feature Engineering Summary ===\n")
  cat(sprintf("ML Evaluator:             %s\n", x$evaluator))
  cat(sprintf("Task type:                %s\n", x$task))
  if (!is.null(x$metric)) {
    cat(sprintf("Optimization Metric:      %s\n", .format_metric_label(x$metric)))
  }
  if (!is.null(x$baseline_fitness) && is.finite(x$baseline_fitness)) {
    cat(sprintf("Baseline Metric Score:    %.6f\n", x$baseline_fitness))
  }
  if (!is.null(x$raw_fitness) && !is.na(x$raw_fitness)) {
    cat(sprintf("Validation Metric Score:  %.6f\n", x$raw_fitness))
    if (!is.null(x$penalty) && is.finite(x$penalty) && x$penalty > 0) {
      cat(sprintf("Complexity Penalty:       %.6f\n", x$penalty))
      cat(sprintf("Selection Fitness:        %.6f\n", x$best_fitness))
    }
  } else {
    cat(sprintf("Best CV/Split Fitness:    %.6f\n", x$best_fitness))
  }
  if (!is.null(x$baseline_fitness) && is.finite(x$baseline_fitness)) {
    gain_str <- if (!is.null(x$improvement) && is.finite(x$improvement)) {
      sprintf("%+.6f", x$improvement)
    } else {
      "-"
    }
    headroom_str <- if (!is.null(x$headroom_closed) && is.finite(x$headroom_closed)) {
      sprintf("%+.1f%%", x$headroom_closed * 100)
    } else {
      "-"
    }
    cat(sprintf("Gain over Baseline:       %s (Headroom Closed: %s)\n", gain_str, headroom_str))
  }
  if (!is.null(x$confirm_fitness) && is.finite(x$confirm_fitness)) {
    cat(sprintf("Confirmed Split-2 Score:  %.6f\n", x$confirm_fitness))
    if (!is.null(x$mean_cv_fitness) && is.finite(x$mean_cv_fitness)) {
      cat(sprintf("Mean 2-Repeat CV Score:   %.6f\n", x$mean_cv_fitness))
    }
  }
  if (!is.null(x$holdout_fitness) && !is.na(x$holdout_fitness)) {
    cat(sprintf("Best Holdout Fitness:     %.6f\n", x$holdout_fitness))
    if (!is.null(x$search_gap) && is.finite(x$search_gap)) {
      cat(sprintf("Search Gap (Holdout-Val): %+.6f\n", x$search_gap))
    }
  }
  if (!is.null(x$island_baselines) && length(x$island_baselines) > 1) {
    cat("\nIsland Baseline & Headroom Breakdown (Migration Drivers):\n")
    best_vals <- if (!is.null(x$island_best_fitness)) {
      sprintf("%.4f", x$island_best_fitness)
    } else {
      rep("-", length(x$island_baselines))
    }
    gain_vals <- if (!is.null(x$island_improvements)) sprintf("%+.4f", x$island_improvements) else rep("-", length(x$island_baselines))
    hd_vals <- if (!is.null(x$island_headroom_closed)) sprintf("%+.1f%%", x$island_headroom_closed * 100) else rep("-", length(x$island_baselines))
    df_islands <- data.frame(
      Island = seq_along(x$island_baselines),
      Baseline = sprintf("%.4f", x$island_baselines),
      Best = best_vals,
      Gain = gain_vals,
      Headroom_Closed = hd_vals,
      stringsAsFactors = FALSE
    )
    print(df_islands, row.names = FALSE)
  }
  cat(sprintf("\nNumber of Evolved Features: %d\n\n", x$num_genes))
  
  if (x$num_genes > 0) {
    cat("Feature Transformation Details:\n")
    print(x$genes_summary, row.names = FALSE)
  } else {
    cat("No feature transformations evolved. The model uses original features.\n")
  }
  invisible(x)
}

#' Plot an evo_recipe object
#'
#' Plots either the fitness trajectory over generations or the feature importances of the best individual.
#'
#' @param x An \code{evo_recipe} object.
#' @param type Character string, either \code{"fitness"} (default) to plot the fitness trajectory,
#'   or \code{"importance"} to plot a bar chart of the top feature importances of the winning model.
#' @param ... Additional arguments passed to \code{plot} or \code{barplot}.
#' @return Invisible NULL. Called for its side effect of plotting the fitness curve or feature importances.
#' @examples
#' \donttest{
#' data(mtcars)
#' df <- mtcars
#' df$am <- as.integer(df$am)
#'
#' recipe <- evolve_features(
#'   data = df,
#'   target_col = "am",
#'   task = "classification",
#'   evaluator = "xgboost",
#'   generations = 2,
#'   pop_size = 2,
#'   cv_folds = 2,
#'   seed = 42,
#'   verbose = FALSE
#' )
#'
#' # Plot the fitness curve
#' plot(recipe, type = "fitness")
#'
#' # Plot feature importances
#' plot(recipe, type = "importance")
#' }
#' @export
plot.evo_recipe <- function(x, type = "fitness", ...) {
  type <- match.arg(type, c("fitness", "importance"))
  
  if (type == "fitness") {
    if (is.null(x$fitness_history) || length(x$fitness_history) == 0) {
      stop("No fitness history available in this recipe.")
    }
    y_vals  <- x$fitness_history
    x_vals  <- seq_along(y_vals)
    best_g  <- which.max(y_vals)
    baseline <- if (!is.null(x$baseline_fitness) && is.finite(x$baseline_fitness)) x$baseline_fitness else y_vals[1]
    gain_lbl <- if (!is.null(x$baseline_fitness) && is.finite(x$baseline_fitness)) "Gain vs Base" else "Gain vs Gen 1"
    gain_str <- if (!is.null(x$improvement) && is.finite(x$improvement)) {
      sprintf("%+.4f", x$improvement)
    } else {
      "-"
    }
    headroom_str <- if (!is.null(x$headroom_closed) && is.finite(x$headroom_closed)) {
      sprintf("%+.1f%%", x$headroom_closed * 100)
    } else {
      "-"
    }
    subtitle <- sprintf("Generations: %d  |  Best: %.4f  |  %s: %s (Headroom: %s)",
                        length(y_vals), y_vals[best_g], gain_lbl, gain_str, headroom_str)

    y_range <- range(c(y_vals, baseline), na.rm = TRUE)
    y_pad   <- max(0.002, diff(y_range) * 0.12)
    ylim    <- c(y_range[1] - y_pad, y_range[2] + y_pad)

    graphics::plot(
      x_vals, y_vals,
      type = "n",
      xlab = "Generation", ylab = "Best Fitness",
      main = "Evolutionary Feature Engineering \u2014 Fitness Curve",
      sub  = subtitle,
      ylim = ylim,
      xaxt = "n",
      ...
    )
    # Integer x-axis ticks
    graphics::axis(1, at = x_vals, labels = x_vals)
    graphics::grid(nx = NA, ny = NULL, lty = 2, col = "#cccccc")

    # Shaded improvement polygon (between baseline and curve)
    poly_x <- c(x_vals, rev(x_vals))
    poly_y <- c(y_vals, rep(baseline, length(x_vals)))
    graphics::polygon(poly_x, poly_y, col = "#cce5ff", border = NA)

    # Baseline dashed line
    graphics::abline(h = baseline, lty = 2, col = "#888888", lwd = 1.2)

    # Fitness line
    graphics::lines(x_vals, y_vals, col = "#1a6fcc", lwd = 2)
    graphics::points(x_vals, y_vals, pch = 19, col = "#1a6fcc", cex = 0.9)

    # Highlight best generation
    graphics::points(best_g, y_vals[best_g], pch = 18, col = "#e6a817", cex = 1.8)
    graphics::text(
      best_g, y_vals[best_g],
      labels = sprintf(" Gen %d\n %.4f", best_g, y_vals[best_g]),
      pos = if (best_g > length(y_vals) / 2) 2 else 4,
      col = "#7a4400", cex = 0.78
    )
  } else if (type == "importance") {
    imp <- x$best_individual$importances
    if (is.null(imp) || length(imp) == 0) {
      message("No feature importances available.")
      return(invisible(NULL))
    }
    
    imp_sorted <- sort(imp, decreasing = TRUE)
    if (length(imp_sorted) > 15) {
      imp_sorted <- imp_sorted[1:15]
    }
    
    old_mar <- graphics::par()$mar
    on.exit(graphics::par(mar = old_mar))
    graphics::par(mar = c(5, 12, 4, 2) + 0.1)
    
    graphics::barplot(
      rev(imp_sorted), horiz = TRUE, las = 1, col = "#2ca02c",
      xlab = "Importance (Gain)",
      main = "Top Feature Importances",
      ...
    )
  }
  invisible(NULL)
}

#' Print an evo_ensemble object
#'
#' Prints a human-readable summary of the island ensemble (Caruana, Stacked, or MetaCV).
#'
#' @param x An \code{evo_ensemble} object.
#' @param ... Additional arguments (currently unused).
#' @return Invisible \code{x}. Called for its side effect of printing the ensemble overview.
#' @export
print.evo_ensemble <- function(x, ...) {
  method <- if (!is.null(x$method)) x$method else "caruana"
  method_str <- if (method == "stack") {
    "Stacked"
  } else if (method == "ridge_stack") {
    "Ridge-Stacked"
  } else if (method == "stack_laps") {
    "Hybrid D1+LAPS"
  } else if (method == "laps") {
    "LAPS"
  } else if (method %in% c("equal", "uniform", "average")) {
    "Equal Weights"
  } else if (method == "metacv") {
    "MetaCV"
  } else {
    "Caruana"
  }
  rank_tag <- if (isTRUE(x$rank_average)) " (Rank Averaged)" else ""
  cat(sprintf("An evoFE Island Ensemble (%s)%s\n", method_str, rank_tag))
  cat(sprintf("  Evaluator:            %s\n", x$evaluator))
  cat(sprintf("  Task:                 %s\n", x$task))
  if (!is.null(x$metric)) {
    cat(sprintf("  Metric:               %s\n", .format_metric_label(x$metric)))
  }
  cat(sprintf("  Single Best Fitness:  %.4f\n", x$single_best_fitness))
  cat(sprintf("  Ensemble Fitness:     %.4f\n", x$ensemble_val_fitness))
  if (method %in% c("stack", "ridge_stack", "stack_laps") && !is.null(x$stack_cv_fitness)) {
    cat(sprintf("  Stack CV Fitness:     %.4f  (honest nested estimate)\n", x$stack_cv_fitness))
  }

  active_names <- names(x$weights[abs(x$weights) > 1e-12])
  cat(sprintf("  Active Islands:       %d / %d\n", length(active_names), length(x$weights)))
  if (!is.null(x$pruned_candidates) && length(x$pruned_candidates) > 0L) {
    cat(sprintf("  LOMO Pruned:          %d (%s)\n", length(x$pruned_candidates), paste(x$pruned_candidates, collapse = ", ")))
  }

  if (!is.null(x$baseline_fitness) && is.finite(x$baseline_fitness)) {
    cat(sprintf("  Baseline Score:       %.4f\n", x$baseline_fitness))
    hr <- if (!is.null(x$headroom_closed)) x$headroom_closed else x$ensemble_headroom_closed
    if (!is.null(hr) && is.finite(hr)) {
      cat(sprintf("  Headroom Closed:      %5.1f%%\n", hr * 100))
    }
  }

  if (length(active_names) > 0) {
    cat("  Selected Island Weights:\n")
    for (name in active_names) {
      w <- x$weights[[name]]
      rec <- x$active_recipes[[name]]
      n_genes <- if (!is.null(rec$genes)) length(rec$genes) else 0
      cat(sprintf("    [%s] Weight: %5.1f%% | Evolved Features: %d\n", name, w * 100, n_genes))
    }
  }
  invisible(x)
}

#' Summary of an evo_ensemble object
#'
#' Computes and formats a detailed summary of the island ensemble (Caruana, Stacked, or MetaCV).
#'
#' @param object An \code{evo_ensemble} object.
#' @param ... Additional arguments (currently unused).
#' @return An object of class \code{summary_evo_ensemble} containing detailed ensemble statistics.
#' @export
summary.evo_ensemble <- function(object, ...) {
  active_names <- names(object$weights[abs(object$weights) > 1e-12])

  weights_df <- data.frame(
    Island = active_names,
    Weight = as.numeric(object$weights[active_names]),
    Num_Genes = vapply(active_names, function(name) {
      rec <- object$active_recipes[[name]]
      if (!is.null(rec$genes)) length(rec$genes) else 0
    }, integer(1)),
    stringsAsFactors = FALSE
  )

  hr <- if (!is.null(object$headroom_closed)) object$headroom_closed else object$ensemble_headroom_closed

  res <- list(
    evaluator = object$evaluator,
    task = object$task,
    metric = object$metric,
    method = if (!is.null(object$method)) object$method else "caruana",
    rank_average = object$rank_average,
    stack_cv_fitness = object$stack_cv_fitness,
    single_best_fitness = object$single_best_fitness,
    ensemble_val_fitness = object$ensemble_val_fitness,
    baseline_fitness = object$baseline_fitness,
    improvement = object$improvement,
    headroom_closed = hr,
    ensemble_headroom_closed = hr,
    island_baselines = object$island_baselines,
    island_improvements = object$island_improvements,
    island_headroom_closed = object$island_headroom_closed,
    active_count = length(active_names),
    total_islands = length(object$weights),
    weights_summary = weights_df
  )

  class(res) <- "summary_evo_ensemble"
  res
}

#' Print summary of an evo_ensemble object
#'
#' Prints summary details of the island ensemble (Caruana, Stacked, or MetaCV).
#'
#' @param x A \code{summary_evo_ensemble} object.
#' @param ... Additional arguments (currently unused).
#' @return Invisible \code{x}. Called for its side effect of printing the ensemble summary.
#' @export
print.summary_evo_ensemble <- function(x, ...) {
  method <- if (is.null(x$method)) "caruana" else x$method
  method_str <- if (method == "stack") {
    "Stacked"
  } else if (method == "ridge_stack") {
    "Ridge-Stacked"
  } else if (method == "stack_laps") {
    "Hybrid D1+LAPS"
  } else if (method == "laps") {
    "LAPS"
  } else if (method %in% c("equal", "uniform", "average")) {
    "Equal Weights"
  } else if (method == "metacv") {
    "MetaCV"
  } else {
    "Caruana"
  }
  rank_tag <- if (isTRUE(x$rank_average)) " (Rank Averaged)" else ""
  cat(sprintf("Summary of evoFE %s Ensemble%s\n", method_str, rank_tag))
  cat(sprintf("Evaluator: %s | Task: %s | Metric: %s\n", x$evaluator, x$task, .format_metric_label(x$metric)))
  cat(sprintf("Single Best Fitness: %.4f --> Ensemble Fitness: %.4f\n", x$single_best_fitness, x$ensemble_val_fitness))
  if (!is.null(x$stack_cv_fitness)) {
    cat(sprintf("Honest Nested CV Fitness: %.4f\n", x$stack_cv_fitness))
  }
  if (!is.null(x$baseline_fitness)) {
    cat(sprintf("Baseline Metric Score:  %.4f\n", x$baseline_fitness))
  }
  hr <- if (!is.null(x$headroom_closed)) x$headroom_closed else x$ensemble_headroom_closed
  if (!is.null(hr) && is.finite(hr)) {
    cat(sprintf("Headroom Closed:        %5.1f%%\n", hr * 100))
  }
  if (!is.null(x$island_headroom_closed)) {
    cat("\nHeadroom Breakdown by Island:\n")
    for (i in seq_along(x$island_headroom_closed)) {
      base_val <- if (!is.null(x$island_baselines) && length(x$island_baselines) >= i) x$island_baselines[i] else NA_real_
      base_str <- if (!is.na(base_val)) sprintf(" (baseline: %.4f)", base_val) else ""
      cat(sprintf("  Island %d: %5.1f%% headroom closed%s\n", i, x$island_headroom_closed[i] * 100, base_str))
    }
  }
  cat(sprintf("\nActive Islands: %d of %d\n\n", x$active_count, x$total_islands))
  print(x$weights_summary)
  invisible(x)
}

#' Print an evo_competition_run object
#'
#' @param x An \code{evo_competition_run} object produced by \code{\link{run_competition_pipeline}}.
#' @param ... Additional arguments (currently unused).
#' @return Invisible \code{x}.
#' @export
print.evo_competition_run <- function(x, ...) {
  cat(sprintf("evoFE Competition Pipeline (%s preset)\n", x$preset))
  cat(sprintf(
    "Task: %s | Metric: %s | Folds: %d (%s)%s\n",
    x$task,
    .format_metric_label(x$metric),
    x$cv_folds,
    x$cv_strategy,
    if (!identical(x$target_transform, "none")) sprintf(" | TargetTransform: %s", x$target_transform) else ""
  ))
  cat(sprintf(
    "Rows: %d train (%d Phase-1 discovery) | %d test\n",
    x$train_rows, x$discovery_rows, x$test_rows
  ))
  tuning_str <- if (!is.null(x$tune_stage4) && x$tune_stage4 != "none") sprintf(" | Stage4 Tuning: %s", x$tune_stage4) else ""
  cat(sprintf(
    "Features: %d raw --> %d Mega-Matrix | Evaluators: %s%s\n",
    x$raw_feature_count, x$mega_feature_count, paste(x$evaluators, collapse = ", "), tuning_str
  ))
  if (!is.null(x$stage5_method) && nzchar(x$stage5_method)) {
    sp_str <- if (!is.null(x$stage5_stack_space) && nzchar(x$stage5_stack_space)) sprintf("/%s", x$stage5_stack_space) else ""
    pp_parts <- character(0)
    pp <- x$post_processing_summary
    if (!is.null(pp) && isTRUE(pp$residual_blender_active)) {
      pp_parts <- c(pp_parts, sprintf("residual:%s", pp$residual_blender_mode))
    }
    if (!is.null(pp) && isTRUE(pp$calibrator_active)) {
      pp_parts <- c(pp_parts, sprintf("cal:%s", pp$calibrator_type))
    }
    pp_str <- if (length(pp_parts) > 0L) sprintf(" | Post: %s", paste(pp_parts, collapse = ", ")) else ""
    cat(sprintf("Stage 5: %s%s%s\n", x$stage5_method, sp_str, pp_str))
  }
  if (!is.null(x$final_cv_fitness) && is.finite(x$final_cv_fitness)) {
    ens_met_lbl <- if (!is.null(x$ensemble_metric)) .format_metric_label(x$ensemble_metric) else .format_metric_label(x$metric)
    cat(sprintf("Final Stacked CV Fitness (%s): %.5f\n", ens_met_lbl, x$final_cv_fitness))
  }
  if (!is.null(x$stage_timings) && is.finite(x$stage_timings[["total"]])) {
    cat(sprintf("Elapsed: %.1fs\n", x$stage_timings[["total"]]))
  }
  invisible(x)
}

#' Summarize an evo_competition_run object
#'
#' @param object An \code{evo_competition_run} object.
#' @param ... Additional arguments (currently unused).
#' @return A \code{summary_evo_competition_run} object.
#' @export
summary.evo_competition_run <- function(object, ...) {
  ev_keys <- names(object$stage4_fitness)
  eval_labels <- if (!is.null(object$stage4_evaluators)) {
    lbls <- unname(object$stage4_evaluators[ev_keys])
    ifelse(is.na(lbls) | !nzchar(lbls), ev_keys, lbls)
  } else {
    ev_keys
  }
  view_labels <- if (!is.null(object$stage3_views)) {
    vapply(ev_keys, function(ev) {
      v <- object$stage3_views[[ev]]
      if (!is.null(v) && !is.null(v$selected)) {
        sprintf("%s(%d)", v$selected, length(v$cols))
      } else "-"
    }, character(1L))
  } else NULL
  s4_df <- data.frame(
    Evaluator = eval_labels,
    OOF_Fitness = as.numeric(object$stage4_fitness),
    Stack_Weight = as.numeric(object$weights[ev_keys]),
    stringsAsFactors = FALSE
  )
  if (!is.null(view_labels)) {
    s4_df$View <- view_labels
    s4_df <- s4_df[, c("Evaluator", "View", "OOF_Fitness", "Stack_Weight"), drop = FALSE]
  }
  if (!is.null(object$stage4_diversity)) {
    div_vals <- as.numeric(object$stage4_diversity[ev_keys])
    if (any(is.finite(div_vals))) {
      s4_df$Diversity <- round(div_vals, 4L)
    }
  }
  structure(
    list(
      preset = object$preset,
      tune_stage4 = object$tune_stage4,
      task = object$task,
      metric = object$metric,
      ensemble_metric = object$ensemble_metric,
      cv_folds = object$cv_folds,
      cv_strategy = object$cv_strategy,
      target_transform = object$target_transform,
      bag_folds = object$bag_folds,
      train_rows = object$train_rows,
      discovery_rows = object$discovery_rows,
      test_rows = object$test_rows,
      raw_feature_count = object$raw_feature_count,
      mega_feature_count = object$mega_feature_count,
      adversarial_auc = if (!is.null(object$adversarial)) object$adversarial$adversarial_auc else NA_real_,
      dropped_constant_features = object$dropped_constant_features,
      dropped_drifting_features = object$dropped_drifting_features,
      dropped_mega_features = object$dropped_mega_features,
      stage4_table = s4_df,
      stage5_method = object$stage5_method,
      stage5_stack_space = object$stage5_stack_space,
      post_processing_summary = object$post_processing_summary,
      stage_timings = object$stage_timings,
      final_cv_fitness = object$final_cv_fitness
    ),
    class = "summary_evo_competition_run"
  )
}

#' Print summary of an evo_competition_run object
#'
#' @param x A \code{summary_evo_competition_run} object.
#' @param ... Additional arguments (currently unused).
#' @return Invisible \code{x}.
#' @export
print.summary_evo_competition_run <- function(x, ...) {
  cat(sprintf("Summary of evoFE Competition Pipeline (%s preset)\n", x$preset))
  tuning_str <- if (!is.null(x$tune_stage4) && x$tune_stage4 != "none") sprintf(" | Tuning: %s", x$tune_stage4) else ""
  cat(sprintf(
    "Task: %s | Metric: %s | CV: %d-fold %s | BagFolds: %s%s\n",
    x$task, .format_metric_label(x$metric), x$cv_folds, x$cv_strategy,
    if (isTRUE(x$bag_folds)) "TRUE" else "FALSE",
    tuning_str
  ))
  cat(sprintf(
    "Data: %d train rows (%d discovery rows), %d test rows\n",
    x$train_rows, x$discovery_rows, x$test_rows
  ))
  cat(sprintf(
    "Mega-Matrix: %d raw features --> %d engineered features\n",
    x$raw_feature_count, x$mega_feature_count
  ))
  if (is.finite(x$adversarial_auc)) {
    cat(sprintf("Adversarial Train-vs-Test AUC: %.4f\n", x$adversarial_auc))
  }
  if (length(x$dropped_constant_features) > 0L) {
    cat(sprintf("Dropped Constant Features: %d\n", length(x$dropped_constant_features)))
  }
  if (length(x$dropped_drifting_features) > 0L) {
    cat(sprintf("Dropped Drifting Features: %s\n", paste(x$dropped_drifting_features, collapse = ", ")))
  }
  if (length(x$dropped_mega_features) > 0L) {
    cat(sprintf("Pruned Collinear/Constant Mega Features: %d\n", length(x$dropped_mega_features)))
  }
  cat("\nStage 4 Model OOF Fitness & Stack Weights:\n")
  print(x$stage4_table, row.names = FALSE)
  if (!is.null(x$stage5_method) && nzchar(x$stage5_method)) {
    sp_str <- if (!is.null(x$stage5_stack_space) && nzchar(x$stage5_stack_space)) sprintf(" (space: %s)", x$stage5_stack_space) else ""
    cat(sprintf("\nStage 5 Ensembling: %s%s\n", x$stage5_method, sp_str))
  }
  pp <- x$post_processing_summary
  if (!is.null(pp) && isTRUE(pp$residual_blender_active)) {
    g_str <- if (!is.null(pp$residual_blender_gain) && is.finite(pp$residual_blender_gain)) sprintf(" (%+.5f OOF)", pp$residual_blender_gain) else ""
    cat(sprintf("  Residual Blender: %s%s\n", pp$residual_blender_mode, g_str))
  }
  if (!is.null(pp) && isTRUE(pp$calibrator_active)) {
    g_str <- if (!is.null(pp$calibrator_gain) && is.finite(pp$calibrator_gain)) sprintf(" (%+.5f nested OOF)", pp$calibrator_gain) else ""
    cat(sprintf("  Post-Calibrator:  %s [%s]%s\n", pp$calibrator_type, pp$calibrator_detail, g_str))
  }
  if (!is.null(x$final_cv_fitness) && is.finite(x$final_cv_fitness)) {
    ens_met_lbl <- if (!is.null(x$ensemble_metric)) .format_metric_label(x$ensemble_metric) else .format_metric_label(x$metric)
    cat(sprintf("\nFinal Stacked CV Fitness (%s): %.5f\n", ens_met_lbl, x$final_cv_fitness))
  }
  if (!is.null(x$stage_timings) && length(x$stage_timings) > 0L) {
    tm <- x$stage_timings
    cat(sprintf(
      "Timings: S0=%.1fs | S2=%.1fs | S3=%.1fs | S4=%.1fs | S5=%.1fs | Total=%.1fs\n",
      tm[["stage0"]], tm[["stage2"]], tm[["stage3"]], tm[["stage4"]], tm[["stage5"]], tm[["total"]]
    ))
  }
  invisible(x)
}
