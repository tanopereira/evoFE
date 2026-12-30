#' Create a single gene
#'
#' @param transformer_name Name of the transformer
#' @param input_cols Vector of input column names
#' @return A gene list with elements \code{transformer_name}, \code{input_cols},
#'   \code{params} (transformer-specific parameters), \code{state} (\code{NULL}
#'   until fitted), and \code{output_col} (auto-generated column name).
#' @export
create_gene <- function(transformer_name, input_cols) {
  if (!transformer_name %in% names(evo_transformers)) {
    stop(sprintf(
      "Unknown transformer '%s'. Registered transformers are: %s",
      transformer_name, paste(names(evo_transformers), collapse = ", ")
    ))
  }
  transformer <- evo_transformers[[transformer_name]]
  params <- sample_transformer_params(transformer_name, input_cols)
  gene <- list(
    transformer_name = transformer_name,
    input_cols = input_cols,
    params = params,
    state = NULL # Populated during fitness evaluation if stateful
  )
  gene$output_col <- transformer$name_generator(gene)
  gene
}

#' Synchronize raw feature masks and enforce minimum active feature floor
#' @keywords internal
#' @noRd
.ensure_min_active_mask <- function(ind) {
  if (is.null(ind)) return(ind)
  if (!is.null(ind$numeric_cols) && anyDuplicated(ind$numeric_cols) > 0L) ind$numeric_cols <- unique(ind$numeric_cols)
  if (!is.null(ind$categorical_cols) && anyDuplicated(ind$categorical_cols) > 0L) ind$categorical_cols <- unique(ind$categorical_cols)
  if (!is.null(ind$datetime_cols) && anyDuplicated(ind$datetime_cols) > 0L) ind$datetime_cols <- unique(ind$datetime_cols)

  if (is.null(ind$all_numeric_cols)) ind$all_numeric_cols <- ind$numeric_cols
  if (is.null(ind$all_categorical_cols)) ind$all_categorical_cols <- ind$categorical_cols
  if (is.null(ind$all_datetime_cols)) ind$all_datetime_cols <- ind$datetime_cols

  if (!all(ind$numeric_cols %in% ind$all_numeric_cols)) {
    ind$all_numeric_cols <- unique(c(ind$all_numeric_cols, ind$numeric_cols))
  }
  if (!all(ind$categorical_cols %in% ind$all_categorical_cols)) {
    ind$all_categorical_cols <- unique(c(ind$all_categorical_cols, ind$categorical_cols))
  }
  if (!all(ind$datetime_cols %in% ind$all_datetime_cols)) {
    ind$all_datetime_cols <- unique(c(ind$all_datetime_cols, ind$datetime_cols))
  }

  all_num <- ind$all_numeric_cols
  all_cat <- ind$all_categorical_cols
  all_date <- ind$all_datetime_cols
  total_avail <- length(all_num) + length(all_cat) + length(all_date)
  if (total_avail > 0L) {
    total_active <- length(ind$numeric_cols) + length(ind$categorical_cols) + length(ind$datetime_cols) + length(ind$genes)
    min_active <- if (total_avail >= 2L) 2L else 1L
    if (total_active < min_active) {
      all_cols <- c(all_num, all_cat, all_date)
      active_cols <- c(ind$numeric_cols, ind$categorical_cols, ind$datetime_cols)
      inactive_cols <- setdiff(all_cols, active_cols)
      needed <- min_active - total_active
      if (length(inactive_cols) > 0L) {
        n_pick <- min(length(inactive_cols), needed)
        to_activate <- if (length(inactive_cols) == 1L) inactive_cols else sample(inactive_cols, n_pick)
        for (col in to_activate) {
          if (col %in% all_num) ind$numeric_cols <- unique(c(ind$numeric_cols, col))
          else if (col %in% all_cat) ind$categorical_cols <- unique(c(ind$categorical_cols, col))
          else if (col %in% all_date) ind$datetime_cols <- unique(c(ind$datetime_cols, col))
        }
      }
    }
  }
  ind
}

#' Clear cached evaluation scores, OOF vectors, and retained models on a mutated child
#' @keywords internal
#' @noRd
.clear_eval_artifacts <- function(ind) {
  ind$fitness <- NA_real_
  ind$raw_fitness <- NA_real_
  ind$penalty <- 0.0
  ind$val_preds <- NULL
  ind$val_preds_trans <- NULL
  ind$y_val <- NULL
  ind$fold_metrics <- NULL
  ind$fold_sd <- NULL
  ind$raw_fold_sd <- NULL
  ind$sd_penalty_val <- NULL
  ind$holdout_fitness <- NULL
  ind$fold_models <- NULL
  ind$portfolio_inds <- NULL
  ind
}

#' Create an individual
#'
#' @param genes List of genes
#' @param numeric_cols Vector of active numeric column names visible to this individual.
#' @param categorical_cols Vector of active categorical column names visible to this individual.
#' @param datetime_cols Vector of active datetime column names visible to this individual.
#' @param all_numeric_cols Vector of all numeric column names in the dataset
#'   (superset of \code{numeric_cols}).  Used to initialize the full feature
#'   pool for mask toggling.  Defaults to \code{numeric_cols} when \code{NULL}.
#' @param all_categorical_cols Vector of all categorical column names in the
#'   dataset.  Defaults to \code{categorical_cols} when \code{NULL}.
#' @param all_datetime_cols Vector of all datetime column names in the dataset.
#'   Defaults to \code{datetime_cols} when \code{NULL}.
#' @return An \code{evo_individual} S3 object:
#'   a list with elements \code{genes} (topologically sorted),
#'   \code{numeric_cols}, \code{categorical_cols}, and \code{fitness}
#'   (initialised to \code{NA_real_}).
#' @examples
#' \donttest{
#' ind <- create_individual(
#'   genes = list(),
#'   numeric_cols = c("a", "b"),
#'   categorical_cols = c("c")
#' )
#' print(ind)
#' }
#' @export
create_individual <- function(genes = list(), numeric_cols = character(0), categorical_cols = character(0), datetime_cols = character(0),
                              all_numeric_cols = NULL, all_categorical_cols = NULL, all_datetime_cols = NULL) {
  if (anyDuplicated(numeric_cols) > 0L) numeric_cols <- unique(numeric_cols)
  if (anyDuplicated(categorical_cols) > 0L) categorical_cols <- unique(categorical_cols)
  if (anyDuplicated(datetime_cols) > 0L) datetime_cols <- unique(datetime_cols)

  if (is.null(all_numeric_cols)) {
    all_numeric_cols <- numeric_cols
  } else if (!all(numeric_cols %in% all_numeric_cols)) {
    all_numeric_cols <- unique(c(all_numeric_cols, numeric_cols))
  } else if (anyDuplicated(all_numeric_cols) > 0L) {
    all_numeric_cols <- unique(all_numeric_cols)
  }
  if (is.null(all_categorical_cols)) {
    all_categorical_cols <- categorical_cols
  } else if (!all(categorical_cols %in% all_categorical_cols)) {
    all_categorical_cols <- unique(c(all_categorical_cols, categorical_cols))
  } else if (anyDuplicated(all_categorical_cols) > 0L) {
    all_categorical_cols <- unique(all_categorical_cols)
  }
  if (is.null(all_datetime_cols)) {
    all_datetime_cols <- datetime_cols
  } else if (!all(datetime_cols %in% all_datetime_cols)) {
    all_datetime_cols <- unique(c(all_datetime_cols, datetime_cols))
  } else if (anyDuplicated(all_datetime_cols) > 0L) {
    all_datetime_cols <- unique(all_datetime_cols)
  }

  original_cols <- c(all_numeric_cols, all_categorical_cols, all_datetime_cols)
  sorted_genes <- topological_sort_genes(genes, original_cols)
  structure(
    list(
      genes = sorted_genes,
      numeric_cols = numeric_cols,
      categorical_cols = categorical_cols,
      datetime_cols = datetime_cols,
      all_numeric_cols = all_numeric_cols,
      all_categorical_cols = all_categorical_cols,
      all_datetime_cols = all_datetime_cols,
      raw_fitness = NA_real_,
      penalty = 0.0,
      fitness = NA_real_
    ),
    class = "evo_individual"
  )
}

#' Identify supervised and transitively downstream (tainted) genes
#'
#' @param genes List of gene objects (in topological evaluation order).
#' @return List with logical vector \code{tainted} and character vector \code{tainted_cols}.
#' @keywords internal
#' @noRd
.classify_tainted_genes <- function(genes) {
  n_g <- length(genes)
  if (n_g == 0L) {
    return(list(tainted = logical(0), tainted_cols = character(0)))
  }
  tainted <- logical(n_g)
  tainted_cols <- character(0)
  for (i in seq_len(n_g)) {
    g <- genes[[i]]
    is_tainted <- is_supervised_transformer(g) || any(g$input_cols %in% tainted_cols)
    tainted[i] <- is_tainted
    if (is_tainted && !is.null(g$output_col) && nzchar(g$output_col)) {
      tainted_cols <- c(tainted_cols, g$output_col)
    }
  }
  list(tainted = tainted, tainted_cols = unique(tainted_cols))
}

#' Check whether an individual contains any stateful gene lacking a fitted state
#'
#' @param ind An \code{evo_individual} object.
#' @return Logical scalar.
#' @keywords internal
#' @noRd
.individual_needs_state_fit <- function(ind) {
  if (is.null(ind) || length(ind$genes) == 0L) return(FALSE)
  for (g in ind$genes) {
    t_def <- evo_transformers[[g$transformer_name]]
    if (!is.null(t_def) && !is.null(t_def$fit_func) && is.null(g$state)) {
      return(TRUE)
    }
  }
  FALSE
}

#' Strip fitted transformer state and fitness from an individual
#'
#' Resets fitness, raw_fitness, predictions, and clears fitted states
#' from supervised genes (or all genes if keep_unsupervised is FALSE)
#' so that the individual can be evaluated cleanly on a new data split
#' or fold without data leakage. Unsupervised transformer states (e.g. PCA,
#' UMAP, clustering) carry no target leakage and are preserved when
#' keep_unsupervised = TRUE.
#'
#' @param ind An \code{evo_individual} object.
#' @param keep_unsupervised Logical. If TRUE (default), fitted states of
#'   unsupervised transformers are preserved since they contain no target
#'   information and do not cause data leakage across splits.
#' @param preserve_transformers Optional character vector of untainted unsupervised
#'   transformer names (e.g. \code{c("umap", "umap_genie", "umap_lumbermark")}) whose
#'   already-fitted states are preserved even when \code{keep_unsupervised = FALSE},
#'   provided none of their upstream inputs were stripped.
#' @return The modified \code{evo_individual}.
#' @export
strip_individual_state <- function(ind, keep_unsupervised = getOption("evoFE.global_unsupervised", TRUE),
                                   preserve_transformers = NULL) {
  ind <- .clear_eval_artifacts(ind)
  if (length(ind$genes) > 0) {
    clf <- .classify_tainted_genes(ind$genes)
    stripped_cols <- character(0L)
    for (i in seq_along(ind$genes)) {
      g_i <- ind$genes[[i]]
      keep_this <- !clf$tainted[i] && (
        isTRUE(keep_unsupervised) ||
          (!is.null(preserve_transformers) &&
           !is.null(g_i$state) &&
           isTRUE(g_i$transformer_name %in% preserve_transformers) &&
           !any(g_i$input_cols %in% stripped_cols))
      )
      if (!keep_this) {
        ind$genes[[i]]$state <- NULL
        if (!is.null(g_i$output_col)) {
          stripped_cols <- c(stripped_cols, g_i$output_col)
        }
      } else if (is.list(g_i$state)) {
        g_i$state$loo_train <- NULL
        g_i$state$loo_train_list <- NULL
        g_i$state$preds_cache <- NULL
        ind$genes[[i]]$state <- g_i$state
      }
    }
  }
  ind
}

#' Normalize and Strip State from Seed Genes for Warm-Started or 1-Gen Refits
#'
#' Extracts symbolic gene formulas from a gene list, \code{evo_individual},
#' \code{evo_recipe}, or list of recipes/individuals, clearing all fitted
#' \code{$state} entries so supervised encoders are always refit strictly
#' inside cross-validation folds without target leakage.
#'
#' @param seed_genes \code{NULL}, a gene list, an \code{evo_individual}, an
#'   \code{evo_recipe}, or a list thereof.
#' @param available_cols Optional character vector of columns present in \code{data}.
#'   When provided, skips genes whose \code{output_col} is already materialized in
#'   \code{available_cols} and topologically sorts reachable genes.
#' @return A list of unfitted gene objects (\code{state = NULL}).
#' @export
normalize_seed_genes <- function(seed_genes, available_cols = NULL) {
  if (is.null(seed_genes) || length(seed_genes) == 0L) return(list())

  extract_raw <- function(x) {
    if (is.null(x)) return(list())
    if (inherits(x, "evo_recipe")) {
      return(if (!is.null(x$best_individual)) x$best_individual$genes else list())
    }
    if (inherits(x, "evo_individual")) {
      return(if (!is.null(x$genes)) x$genes else list())
    }
    if (is.list(x) && !is.null(x$transformer_name)) {
      return(list(x))
    }
    if (is.list(x)) {
      out <- list()
      for (el in x) {
        out <- c(out, extract_raw(el))
      }
      return(out)
    }
    list()
  }

  raw_genes <- extract_raw(seed_genes)
  if (length(raw_genes) == 0L) return(list())

  seen_out <- character(0)
  cleaned <- list()
  for (g in raw_genes) {
    if (!is.list(g) || is.null(g$transformer_name) || !g$transformer_name %in% names(evo_transformers)) {
      next
    }
    g$state <- NULL
    if (is.null(g$output_col) || !nzchar(g$output_col)) {
      g$output_col <- evo_transformers[[g$transformer_name]]$name_generator(g)
    }
    if (g$output_col %in% seen_out) next
    if (!is.null(available_cols) && g$output_col %in% available_cols) next
    seen_out <- c(seen_out, g$output_col)
    cleaned <- c(cleaned, list(g))
  }

  if (!is.null(available_cols) && length(cleaned) > 0L) {
    cleaned <- topological_sort_genes(cleaned, available_cols)
  }
  cleaned
}

#' Strip training-only leave-one-out vectors from fitted gene states
#' @keywords internal
#' @noRd
strip_loo_state <- function(ind) {
  if (length(ind$genes) > 0) {
    for (i in seq_along(ind$genes)) {
      st <- ind$genes[[i]]$state
      if (is.list(st)) {
        st$loo_train <- NULL
        st$loo_train_list <- NULL
        st$preds_cache <- NULL
        ind$genes[[i]]$state <- st
      }
    }
  }
  ind
}

#' Initialize a population
#'
#' @param pop_size Population size.
#' @param numeric_cols Vector of numeric column names.
#' @param categorical_cols Vector of categorical column names.
#' @param datetime_cols Vector of datetime column names.
#' @param initial_genes Number of initial genes per individual.
#' @param task Task type ("classification", "regression", or "multiclass").
#' @param importances Optional numeric vector of feature importances.
#' @param allowed_transformers A character vector of allowed transformer names,
#'   or NULL/"all" to allow all.
#' @param mask_temp_factor Numeric > 0. Temperature scaling factor applied to
#'   feature importances during active mask initialization when \code{mask_raw_at_init = TRUE}.
#'   Higher values flatten the importance distribution (more uniform sampling); lower values
#'   concentrate sampling on the highest-importance features. Default \code{0.5}.
#' @param mask_raw_at_init Logical. If TRUE, samples active raw feature masks during population
#'   initialization based on baseline importances. Default \code{FALSE} (every individual starts with
#'   100\% of raw features active so candidate genes are tested fairly on the full feature set).
#' @param seed_genes Optional list of unfitted gene objects with which to seed initial individuals.
#' @return A list of \code{evo_individual} objects of length \code{pop_size}.
#'   The first individual is a baseline with no genes; the remaining
#'   individuals each carry \code{initial_genes} randomly generated genes.
#' @export
initialize_population <- function(pop_size, numeric_cols, categorical_cols, datetime_cols = character(0),
                                  initial_genes = 2, task = "classification", importances = NULL,
                                  allowed_transformers = NULL, mask_temp_factor = 0.5,
                                  mask_raw_at_init = FALSE, seed_genes = list()) {
  pop <- vector("list", pop_size)
  resolved_allowed <- .resolve_allowed_transformers(allowed_transformers)
  attr(resolved_allowed, "resolved") <- TRUE
  base_gene_count <- length(seed_genes)
  for (i in 1:pop_size) {
    if (i == 1 || !isTRUE(mask_raw_at_init)) {
      ind <- create_individual(
        genes = seed_genes,
        numeric_cols = numeric_cols,
        categorical_cols = categorical_cols,
        datetime_cols = datetime_cols,
        all_numeric_cols = numeric_cols,
        all_categorical_cols = categorical_cols,
        all_datetime_cols = datetime_cols
      )
    } else {
      n_cols <- length(numeric_cols) + length(categorical_cols) + length(datetime_cols)
      threshold <- 1.0 / max(1.0, n_cols)
      temperature <- mask_temp_factor * threshold
      
      init_num <- sample_active_mask(numeric_cols, importances, temperature)
      init_cat <- sample_active_mask(categorical_cols, importances, temperature)
      init_date <- sample_active_mask(datetime_cols, importances, temperature)
      
      total_active <- length(init_num) + length(init_cat) + length(init_date)
      total_avail <- length(numeric_cols) + length(categorical_cols) + length(datetime_cols)
      min_active <- if (total_avail >= 2) 2 else 1
      
      if (total_active < min_active) {
        all_cols <- c(numeric_cols, categorical_cols, datetime_cols)
        active_cols <- c(init_num, init_cat, init_date)
        inactive_cols <- setdiff(all_cols, active_cols)
        if (length(inactive_cols) > 0) {
          to_activate <- sample(inactive_cols, min(length(inactive_cols), min_active - total_active))
          for (col in to_activate) {
            if (col %in% numeric_cols) init_num <- c(init_num, col)
            else if (col %in% categorical_cols) init_cat <- c(init_cat, col)
            else if (col %in% datetime_cols) init_date <- c(init_date, col)
          }
        }
      }
      
      ind <- create_individual(
        genes = seed_genes,
        numeric_cols = init_num,
        categorical_cols = init_cat,
        datetime_cols = init_date,
        all_numeric_cols = numeric_cols,
        all_categorical_cols = categorical_cols,
        all_datetime_cols = datetime_cols
      )
    }
    # Reserve the first individual as a baseline (original features + seed_genes only)
    if (i > 1) {
      attempts <- 0
      target_len <- base_gene_count + initial_genes
      while (length(ind$genes) < target_len && attempts < initial_genes * 10) {
        ind <- mutate(ind, force_add = TRUE, importances = importances, task = task, tested_gene_outputs = character(0), allowed_transformers = resolved_allowed)
        attempts <- attempts + 1
      }
    }
    pop[[i]] <- ind
  }
  pop
}
