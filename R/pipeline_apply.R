.state_id_env <- new.env(parent = emptyenv())
.state_id_env$counter <- 0L
.state_id_env$prefix <- paste0("s", Sys.getpid(), "_")

.next_state_id <- function() {
  .state_id_env$counter <- .state_id_env$counter + 1L
  paste0(.state_id_env$prefix, .state_id_env$counter)
}

.stamp_state_id <- function(state) {
  if (is.list(state) && is.null(state$.state_id)) {
    state$.state_id <- .next_state_id()
  }
  state
}

.attach_transient_preds_cache <- function(state, gene, preds_cache_map) {
  if (!is.list(state) || !is.null(state$preds_cache) || is.null(preds_cache_map)) {
    return(state)
  }
  shared_env <- if (is.list(preds_cache_map)) preds_cache_map$shared else preds_cache_map
  local_env <- if (is.list(preds_cache_map)) preds_cache_map$local else preds_cache_map
  sf <- gene_to_state_formula(gene)
  if (!is.null(state$.state_id) && !is.null(shared_env)) {
    target_env <- shared_env
    pc_key <- paste0(sf, "::", as.character(state$.state_id))
  } else if (!is.null(local_env)) {
    target_env <- local_env
    pc_key <- sf
  } else {
    return(state)
  }
  if (exists(pc_key, envir = target_env, inherits = FALSE)) {
    pc <- get(pc_key, envir = target_env, inherits = FALSE)
  } else {
    pc <- new.env(hash = TRUE, parent = emptyenv())
    attr(pc, "call_scoped") <- TRUE
    assign(pc_key, pc, envir = target_env)
  }
  apply_state <- state
  apply_state$preds_cache <- pc
  apply_state
}

.set_dt_col <- function(dt, col, val) {
  if (data.table::is.data.table(dt)) {
    if (col %in% names(dt) || data.table::truelength(dt) > ncol(dt)) {
      data.table::set(dt, j = col, value = val)
    } else {
      dt[, (col) := val]
    }
  } else {
    dt[[col]] <- val
  }
  dt
}

.valid_row_id <- function(idx, max_len) {
  if (is.null(idx)) return(FALSE)
  n_idx <- length(idx)
  if (n_idx == 0L) return(TRUE)
  !anyNA(idx) && min(idx) >= 1L && max_len >= max(idx)
}

#' Apply a single gene to a dataset
#'
#' @param gene A gene list representing a feature transformation.
#' @param train_data A data.frame or data.table representing the training data.
#' @param val_data Optional validation data.frame or data.table.
#' @param target_col Name of the target column.
#' @param state_cache Optional environment to cache full-dataset fitted states of stateful transformers.
#' @param data_hash Optional pre-computed xxhash64 digest of the target column, to avoid redundant hashing when applying multiple genes.
#' @param full_data Optional full dataset (all rows of X) for global fitting of unsupervised stateful transformers.
#' @param global_unsupervised Logical. If TRUE, unsupervised stateful transformers fit globally on full_data (default TRUE).
#' @param validate_genes Logical. If TRUE (default), checks numeric genes for zero variance and near-perfect collinearity when \code{target_col} is non-NULL. Set to FALSE during post-evolution refits so accepted genes are never pruned by full-data correlation drift.
#' @param preds_cache_map Optional call-scoped environment (or list with \code{shared} and \code{local} environments) used to share transient multi-component predictions (e.g. UMAP/PCA embeddings) without retaining \code{preds_cache} on \code{gene$state}.
#' @return A list with three elements: \code{train} (the modified training
#'   \code{data.table} with the new gene column appended), \code{val} (the
#'   modified validation \code{data.table} or \code{NULL}), \code{full} (the
#'   modified full \code{data.table} or \code{NULL}), and \code{gene}
#'   (the gene list, with its \code{state} element populated if the transformer
#'   is stateful).
#' @export
apply_gene <- function(gene, train_data, val_data = NULL, target_col = NULL, state_cache = NULL, data_hash = NULL,
                       full_data = NULL, global_unsupervised = getOption("evoFE.global_unsupervised", TRUE),
                       validate_genes = TRUE, preds_cache_map = NULL) {
  t_def <- evo_transformers[[gene$transformer_name]]
  is_supervised <- is_supervised_transformer(gene, t_def)
  use_global_fit <- !is_supervised && !is.null(full_data) && isTRUE(global_unsupervised) &&
    all(gene$input_cols %in% names(full_data))

  col_exists_train <- gene$output_col %in% names(train_data)
  col_exists_val <- if (!is.null(val_data)) gene$output_col %in% names(val_data) else TRUE
  col_exists_full <- if (use_global_fit) gene$output_col %in% names(full_data) else TRUE

  if (col_exists_train && col_exists_val && col_exists_full && (!is.null(gene$state) || is.null(t_def$fit_func))) {
    return(list(train = train_data, val = val_data, full = full_data, gene = gene))
  }

  eff_global_cache <- if (!is.null(full_data)) attr(full_data, ".global_state_cache") else NULL
  if (is.null(eff_global_cache)) eff_global_cache <- state_cache

  state <- NULL
  has_cached_state <- FALSE
  cache_key <- NULL

  if (use_global_fit) {
    cache_key <- digest::digest(paste0(gene_to_state_formula(gene), "_global"), algo = "md5", serialize = FALSE)
    target_cache <- if (!is.null(eff_global_cache)) eff_global_cache else state_cache
    if (!is.null(gene$state)) {
      state <- .stamp_state_id(gene$state)
      gene$state <- state
      has_cached_state <- TRUE
      if (!is.null(target_cache) && !exists(cache_key, envir = target_cache, inherits = TRUE)) {
        assign(cache_key, state, envir = target_cache)
      }
    } else if (!is.null(target_cache) && exists(cache_key, envir = target_cache, inherits = TRUE)) {
      state <- get(cache_key, envir = target_cache, inherits = TRUE)
      gene$state <- state
      has_cached_state <- TRUE
    }
  } else if (is.null(target_col)) {
    # Predicting without target_col: reuse fitted state from training time
    if (!is.null(gene$state)) {
      state <- gene$state
      has_cached_state <- TRUE
    }
  } else if (!is.null(state_cache)) {
    if (is.null(data_hash)) {
      data_hash <- digest::digest(train_data[[target_col]], algo = "xxhash64")
    }
    cache_key <- digest::digest(paste0(gene_to_state_formula(gene), "_", data_hash), algo = "md5", serialize = FALSE)
    if (exists(cache_key, envir = state_cache, inherits = TRUE)) {
      state <- get(cache_key, envir = state_cache, inherits = TRUE)
      gene$state <- state
      has_cached_state <- TRUE
    }
  }

  # If we are fitting and it's stateful
  if (!has_cached_state && !is.null(t_def$fit_func)) {
    if (use_global_fit) {
      if (all(gene$input_cols %in% names(full_data))) {
        state <- .stamp_state_id(t_def$fit_func(full_data, gene, target_col = NULL))
        gene$state <- state
        target_cache <- if (!is.null(eff_global_cache)) eff_global_cache else state_cache
        if (!is.null(cache_key) && !is.null(target_cache)) {
          assign(cache_key, state, envir = target_cache)
        }
      } else if (!is.null(target_col)) {
        state <- .stamp_state_id(t_def$fit_func(train_data, gene, target_col))
        gene$state <- state
      }
    } else if (!is.null(target_col)) {
      # Skip fitting in CV folds if columns already exist
      if (is.null(state_cache) && col_exists_train && col_exists_val) {
        # Skip fitting, state remains NULL
      } else {
        state <- .stamp_state_id(t_def$fit_func(train_data, gene, target_col))
        gene$state <- state
        if (!is.null(cache_key) && !is.null(state_cache)) {
          assign(cache_key, state, envir = state_cache)
        }
      }
    }
  }

  out_type <- if (!is.null(t_def$output_type)) t_def$output_type else "numeric"
  can_use_global <- use_global_fit && all(gene$input_cols %in% names(full_data))
  new_col_full <- NULL
  apply_state <- .attach_transient_preds_cache(state, gene, preds_cache_map)

  # Apply to train
  if (!col_exists_train) {
    if (can_use_global) {
      if (col_exists_full) {
        new_col_full <- full_data[[gene$output_col]]
      } else {
        new_col_full <- t_def$apply_func(full_data, gene, apply_state)
        if (out_type == "categorical") {
          new_col_full <- as.factor(new_col_full)
        } else if (is.double(new_col_full)) {
          new_col_full <- rcpp_sanitize_numeric_vec(new_col_full)
        }
      }
      tr_idx <- attr(train_data, ".row_id")
      if (.valid_row_id(tr_idx, length(new_col_full))) {
        new_col_train <- new_col_full[tr_idx]
      } else if (is.null(tr_idx) && length(new_col_full) == nrow(train_data)) {
        new_col_train <- new_col_full
      } else {
        new_col_train <- t_def$apply_func(train_data, gene, apply_state)
        if (is.double(new_col_train)) {
          new_col_train <- rcpp_sanitize_numeric_vec(new_col_train)
        }
      }
    } else {
      new_col_train <- NULL
      if (!is.null(target_col) && is_supervised && !is.null(state)) {
        if (!is.null(state$loo_train_list)) {
          comp_idx <- if (!is.null(gene$params$comp_idx)) gene$params$comp_idx else 1L
          if (comp_idx <= length(state$loo_train_list) && length(state$loo_train_list[[comp_idx]]) == nrow(train_data)) {
            new_col_train <- state$loo_train_list[[comp_idx]]
          }
        } else if (!is.null(state$loo_train) && length(state$loo_train) == nrow(train_data)) {
          new_col_train <- state$loo_train
        }
      }
      if (is.null(new_col_train)) {
        new_col_train <- t_def$apply_func(train_data, gene, apply_state)
      }
      if (is.double(new_col_train)) {
        new_col_train <- rcpp_sanitize_numeric_vec(new_col_train)
      }
    }

    # Reject constant columns (0 variance) and near-perfect duplicates of existing features.
    # Guard with !is.null(target_col) && isTRUE(validate_genes): during inference or final refit we
    # must apply every gene that was accepted at training time — correlation on
    # a different data split must never prune a gene the model depends on.
    if (!is.null(target_col) && isTRUE(validate_genes)) {
      if (is.numeric(new_col_train)) {
        cor_threshold <- getOption("evoFE.redundancy_cor_threshold", 0.99)
        exclude_cols <- if (gene$transformer_name %in% c("robust_scale", "smooth_clip", "box_cox", "yeo_johnson", "rank_transform", "round_transform")) {
          as.character(c(gene$output_col, target_col, gene$input_cols))
        } else {
          as.character(c(gene$output_col, target_col))
        }
        v_status <- rcpp_validate_numeric_gene(new_col_train, train_data, exclude_cols, cor_threshold, 8192L)
        if (v_status == 1L) stop("Constant column generated")
        if (v_status == 2L) stop("Redundant column")
      } else if (length(unique(new_col_train[!is.na(new_col_train)])) <= 1L) {
        stop("Constant column generated")
      }
    }

    if (out_type == "categorical") {
      if (is.null(target_col) && is.list(state) && !is.null(state$levels)) {
        if (!is.factor(new_col_train) || !identical(levels(new_col_train), state$levels)) {
          new_col_train <- factor(new_col_train, levels = state$levels)
        }
      } else {
        if (!is.factor(new_col_train)) {
          new_col_train <- as.factor(new_col_train)
        }
        if (!is.null(target_col) && is.list(gene$state) && !identical(gene$state$levels, levels(new_col_train))) {
          gene$state$levels <- levels(new_col_train)
          state <- gene$state
          if (!is.null(cache_key)) {
            target_cache <- if (use_global_fit && !is.null(eff_global_cache)) eff_global_cache else state_cache
            if (!is.null(target_cache)) {
              assign(cache_key, state, envir = target_cache)
            }
          }
        }
      }
    }

    train_data <- .set_dt_col(train_data, gene$output_col, new_col_train)

    # Commit globally computed column to full_data after train passes validation
    if (can_use_global && !col_exists_full && !is.null(new_col_full)) {
      full_data <- .set_dt_col(full_data, gene$output_col, new_col_full)
      col_exists_full <- TRUE
    }
  }

  # Apply to val
  if (!is.null(val_data) && !col_exists_val) {
    if (can_use_global) {
      if (is.null(new_col_full)) {
        new_col_full <- if (col_exists_full) full_data[[gene$output_col]] else t_def$apply_func(full_data, gene, apply_state)
        if (out_type == "categorical") {
          new_col_full <- as.factor(new_col_full)
        } else if (is.double(new_col_full)) {
          new_col_full <- rcpp_sanitize_numeric_vec(new_col_full)
        }
      }
      va_idx <- attr(val_data, ".row_id")
      if (.valid_row_id(va_idx, length(new_col_full))) {
        new_col_val <- new_col_full[va_idx]
      } else {
        new_col_val <- t_def$apply_func(val_data, gene, apply_state)
        if (is.double(new_col_val)) {
          new_col_val <- rcpp_sanitize_numeric_vec(new_col_val)
        }
      }
    } else {
      new_col_val <- t_def$apply_func(val_data, gene, apply_state)
      if (is.double(new_col_val)) {
        new_col_val <- rcpp_sanitize_numeric_vec(new_col_val)
      }
    }

    if (out_type == "categorical") {
      # Fallback level alignment in case train_data has already been converted to factor
      train_factor <- train_data[[gene$output_col]]
      train_levels <- if (is.factor(train_factor)) {
        levels(train_factor)
      } else {
        tf_char <- as.character(train_factor)
        sort(unique(tf_char[!is.na(tf_char)]), method = "radix")
      }
      if (!is.factor(new_col_val) || !identical(levels(new_col_val), train_levels)) {
        new_col_val <- factor(new_col_val, levels = train_levels)
      }
    }
    val_data <- .set_dt_col(val_data, gene$output_col, new_col_val)
  }

  # Apply to full_data only when global unsupervised fitting is active
  if (can_use_global && !col_exists_full) {
    if (is.null(new_col_full)) {
      new_col_full <- t_def$apply_func(full_data, gene, apply_state)
      if (out_type == "categorical") {
        train_factor <- train_data[[gene$output_col]]
        train_levels <- if (is.factor(train_factor)) {
          levels(train_factor)
        } else {
          tf_char <- as.character(train_factor)
          sort(unique(tf_char[!is.na(tf_char)]), method = "radix")
        }
        if (!is.factor(new_col_full) || !identical(levels(new_col_full), train_levels)) {
          new_col_full <- factor(new_col_full, levels = train_levels)
        }
      } else if (is.double(new_col_full)) {
        new_col_full <- rcpp_sanitize_numeric_vec(new_col_full)
      }
    }
    full_data <- .set_dt_col(full_data, gene$output_col, new_col_full)
  }

  list(train = train_data, val = val_data, full = full_data, gene = gene)
}

#' Apply an entire individual's recipe to data
#'
#' @param ind An evo_individual object.
#' @param train_data A data.frame or data.table representing the training data.
#' @param val_data Optional validation data.frame or data.table.
#' @param target_col Name of the target column.
#' @param state_cache Optional environment to cache full-dataset fitted states of stateful transformers.
#' @param allow_prune Logical. If TRUE, genes that fail application are skipped instead of failing the entire individual.
#' @param full_data Optional full dataset (all rows of X) for global fitting of unsupervised stateful transformers.
#' @param global_unsupervised Logical. If TRUE, unsupervised stateful transformers fit globally on full_data (default TRUE).
#' @param validate_genes Logical. If TRUE (default), checks numeric genes for zero variance and near-perfect collinearity when \code{target_col} is non-NULL. Set to FALSE during post-evolution refits so accepted genes are never pruned by full-data correlation drift.
#' @param preds_cache_map Optional call-scoped environment (or list with \code{shared} and \code{local} environments) used to share transient multi-component predictions across sibling genes and callers without retaining \code{preds_cache} on \code{gene$state}.
#' @return A list with elements: \code{train} (the transformed training
#'   \code{data.table} with all gene columns applied), \code{val} (the
#'   transformed validation \code{data.table} or \code{NULL}), \code{full} (the
#'   transformed full \code{data.table} or \code{NULL}), and \code{ind}
#'   (the updated \code{evo_individual} whose genes now carry fitted states).
#' @export
apply_individual <- function(ind, train_data, val_data = NULL, target_col = NULL, state_cache = NULL, allow_prune = TRUE,
                             full_data = NULL, global_unsupervised = getOption("evoFE.global_unsupervised", TRUE),
                             validate_genes = TRUE, preds_cache_map = NULL) {
  dt_train <- if (data.table::is.data.table(train_data)) train_data else data.table::as.data.table(train_data)
  dt_val <- if (!is.null(val_data)) {
    if (data.table::is.data.table(val_data)) val_data else data.table::as.data.table(val_data)
  } else {
    NULL
  }
  dt_full <- if (!is.null(full_data) && isTRUE(global_unsupervised)) {
    if (data.table::is.data.table(full_data)) full_data else data.table::as.data.table(full_data)
  } else {
    NULL
  }

  if (!is.null(target_col) && is.null(state_cache)) {
    state_cache <- new.env(hash = TRUE, parent = emptyenv())
  }
  pre_hash <- NULL

  local_preds_cache <- new.env(hash = TRUE, parent = emptyenv())
  eff_preds_cache <- if (is.null(preds_cache_map)) {
    local_preds_cache
  } else {
    list(shared = preds_cache_map, local = local_preds_cache)
  }

  new_genes <- list()
  for (gene in ind$genes) {
    if (is.null(pre_hash) && !is.null(state_cache) && !is.null(target_col)) {
      t_def_h <- evo_transformers[[gene$transformer_name]]
      if (!is.null(t_def_h) && !is.null(t_def_h$fit_func)) {
        is_sup_h <- is_supervised_transformer(gene, t_def_h)
        use_glob_h <- !is_sup_h && !is.null(dt_full) && isTRUE(global_unsupervised) &&
          all(gene$input_cols %in% names(dt_full))
        if (!use_glob_h) {
          pre_hash <- digest::digest(dt_train[[target_col]], algo = "xxhash64")
        }
      }
    }
    res <- tryCatch(
      {
        if (!all(gene$input_cols %in% names(dt_train))) {
          stop("Input column missing")
        }
        apply_gene(gene, dt_train, dt_val, target_col, state_cache = state_cache, data_hash = pre_hash,
                   full_data = dt_full, global_unsupervised = global_unsupervised,
                   validate_genes = validate_genes, preds_cache_map = eff_preds_cache)
      },
      error = function(e) {
        NULL
      }
    )

    if (is.null(res) || !is.null(res$skip)) {
      if (is.null(target_col)) {
        # At inference/prediction time, an already trained feature schema must NEVER be pruned.
        # Fallback to a neutral vector matching output_type so matrix dimensions and column schemas remain intact.
        t_def_fb <- evo_transformers[[gene$transformer_name]]
        is_cat_fb <- !is.null(t_def_fb) && identical(t_def_fb$output_type, "categorical")
        if (is_cat_fb) {
          lvls_fb <- if (!is.null(gene$state) && !is.null(gene$state$levels)) gene$state$levels else character(0)
          def_tr <- factor(rep(NA_character_, nrow(dt_train)), levels = lvls_fb)
          dt_train <- .set_dt_col(dt_train, gene$output_col, def_tr)
          if (!is.null(dt_val)) {
            def_va <- factor(rep(NA_character_, nrow(dt_val)), levels = lvls_fb)
            dt_val <- .set_dt_col(dt_val, gene$output_col, def_va)
          }
        } else {
          def_val <- 0.0
          if (!is.null(gene$state) && !is.null(gene$state$default_val) && is.numeric(gene$state$default_val)) {
            def_val <- gene$state$default_val
          }
          dt_train <- .set_dt_col(dt_train, gene$output_col, def_val)
          if (!is.null(dt_val)) {
            dt_val <- .set_dt_col(dt_val, gene$output_col, def_val)
          }
        }
        new_genes[[length(new_genes) + 1L]] <- gene
        next
      }
      if (allow_prune) {
        next
      } else {
        return(NULL)
      }
    }

    dt_train <- res$train
    dt_val <- res$val
    if (!is.null(res$full)) dt_full <- res$full
    new_genes[[length(new_genes) + 1L]] <- res$gene
  }

  ind$genes <- new_genes

  # Safety check: if genes were pruned and total active columns fell below the safety floor,
  # restore raw columns. During training (!is.null(target_col)) or if an individual collapsed
  # to 0 active features altogether, restore up to min_active (2 when >=2 cols exist).
  # During inference (is.null(target_col)) on a valid >=1-feature trained recipe, never add
  # extra columns (which would mismatch trained model ncol) or advance .Random.seed.
  all_num <- ind$all_numeric_cols
  all_cat <- ind$all_categorical_cols
  all_date <- ind$all_datetime_cols
  total_avail <- length(all_num) + length(all_cat) + length(all_date)
  if (total_avail > 0) {
    total_active <- length(ind$numeric_cols) + length(ind$categorical_cols) + length(ind$datetime_cols) + length(ind$genes)
    min_active <- if (total_avail >= 2) 2 else 1
    trigger_floor <- if (!is.null(target_col)) min_active else 1L
    if (total_active < trigger_floor) {
      all_cols <- c(all_num, all_cat, all_date)
      active_cols <- c(ind$numeric_cols, ind$categorical_cols, ind$datetime_cols)
      inactive_cols <- setdiff(all_cols, active_cols)
      needed <- min_active - total_active
      if (length(inactive_cols) > 0) {
        to_activate <- .sample_one_or_k(inactive_cols, min(length(inactive_cols), needed))
        for (col in to_activate) {
          if (col %in% all_num) {
            ind$numeric_cols <- unique(c(ind$numeric_cols, col))
          } else if (col %in% all_cat) {
            ind$categorical_cols <- unique(c(ind$categorical_cols, col))
          } else if (col %in% all_date) {
            ind$datetime_cols <- unique(c(ind$datetime_cols, col))
          }
        }
      }
    }
  }

  list(train = dt_train, val = dt_val, full = dt_full, ind = ind)
}

.sample_one_or_k <- function(x, k) {
  n <- length(x)
  if (n == 0L || k <= 0L) return(character(0))
  if (n == 1L) return(x)
  x[sample.int(n, min(n, as.integer(k)))]
}
