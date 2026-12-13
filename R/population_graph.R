#' Topological sort of genes based on available columns
#'
#' @param genes A list of genes
#' @param original_cols Vector of original column names
#' @return A list of topologically sorted genes
#' @noRd
topological_sort_genes <- function(genes, original_cols) {
  n_g <- length(genes)
  if (n_g == 0L) return(list())

  # Deduplicate duplicate output_col entries (preserving first occurrence)
  out_cols <- vapply(genes, function(g) g$output_col, character(1))
  if (anyDuplicated(out_cols) > 0L) {
    keep_u <- !duplicated(out_cols)
    genes <- genes[keep_u]
    out_cols <- out_cols[keep_u]
    n_g <- length(genes)
  }

  # Fast O(G) verification pass when genes are already in valid topological order
  avail_fast <- original_cols
  already_sorted <- TRUE
  for (i in seq_len(n_g)) {
    if (!all(genes[[i]]$input_cols %in% avail_fast)) {
      already_sorted <- FALSE
      break
    }
    avail_fast <- c(avail_fast, out_cols[i])
  }
  if (already_sorted) return(genes)

  available <- original_cols
  sorted_genes <- vector("list", n_g)
  n_sorted <- 0L
  rem_idx <- seq_len(n_g)

  while (length(rem_idx) > 0L) {
    made_progress <- FALSE
    keep_mask <- logical(length(rem_idx))
    for (k in seq_along(rem_idx)) {
      idx <- rem_idx[k]
      gene <- genes[[idx]]
      if (all(gene$input_cols %in% available)) {
        n_sorted <- n_sorted + 1L
        sorted_genes[[n_sorted]] <- gene
        available <- c(available, out_cols[idx])
        made_progress <- TRUE
      } else {
        keep_mask[k] <- TRUE
      }
    }
    if (!made_progress) break
    rem_idx <- rem_idx[keep_mask]
  }

  if (n_sorted == 0L) list() else sorted_genes[seq_len(n_sorted)]
}

#' Prune Any Global-Unsupervised-Input Genes Tainted by Supervised Ancestors
#'
#' Ensures crossover or gene pooling never feeds a supervised/tainted derived
#' column into a transformer requiring strictly untainted inputs, dropping any
#' orphaned downstream dependents as well.
#'
#' @param genes Topologically sorted list of gene objects.
#' @param original_cols Character vector of base dataset columns.
#' @return Filtered, topologically valid list of gene objects.
#' @noRd
.prune_tainted_unsupervised_genes <- function(genes, original_cols) {
  if (length(genes) == 0L) return(genes)
  tainted_cols <- character(0)
  kept <- vector("list", length(genes))
  n_kept <- 0L
  dropped_any <- FALSE
  for (i in seq_along(genes)) {
    g <- genes[[i]]
    in_tainted <- any(g$input_cols %in% tainted_cols)
    if (in_tainted && .requires_unsupervised_inputs(g$transformer_name)) {
      dropped_any <- TRUE
      next
    }
    n_kept <- n_kept + 1L
    kept[[n_kept]] <- g
    if ((is_supervised_transformer(g) || in_tainted) && !is.null(g$output_col) && nzchar(g$output_col)) {
      tainted_cols <- c(tainted_cols, g$output_col)
    }
  }
  if (!dropped_any) return(genes)
  if (n_kept == 0L) return(list())
  topological_sort_genes(kept[seq_len(n_kept)], original_cols)
}

#' Compute Shared Sibling Key for Multi-Component Genes
#'
#' @param gene A gene object.
#' @return Character scalar key shared across sibling components of the same multi-component fit.
#' @noRd
.gene_sibling_key <- function(gene) {
  if (is.null(gene) || is.null(gene$params) || is.null(gene$params$comp_idx)) {
    return(gene$output_col)
  }
  if (identical(gene$transformer_name, "fourier_basis")) {
    return(sprintf(
      "fourier_basis_s%s_p%s(%s)",
      as.character(gene$params$scale),
      as.character(gene$params$phase),
      paste(gene$input_cols, collapse = ", ")
    ))
  }
  if (identical(gene$transformer_name, "feature_hash")) {
    return(sprintf(
      "feature_hash_b%s(%s)",
      as.character(gene$params$num_bins),
      paste(gene$input_cols, collapse = ", ")
    ))
  }
  gene_to_state_formula(gene)
}

#' Find All Transitive Downstream Dependent Gene Output Columns
#'
#' @param target_out_cols Character vector of seed gene output column names.
#' @param all_genes List of gene objects.
#' @return Character vector of dependent output column names (excluding seeds).
#' @noRd
.gene_dependents <- function(target_out_cols, all_genes) {
  if (length(target_out_cols) == 0L || length(all_genes) == 0L) return(character(0))
  tracked <- unique(as.character(target_out_cols))
  repeat {
    added <- character(0)
    for (g in all_genes) {
      if (!(g$output_col %in% tracked) && any(g$input_cols %in% tracked)) {
        added <- c(added, g$output_col)
      }
    }
    if (length(added) == 0L) break
    tracked <- c(tracked, added)
  }
  setdiff(tracked, target_out_cols)
}

#' Collect Topologically Sorted Ancestor Closure for Target Genes
#'
#' @param target_out_cols Character vector of desired gene output columns.
#' @param all_genes List of candidate genes containing targets and any parent dependencies.
#' @param available_cols Character vector of base/already-present columns.
#' @return Topologically sorted list of required genes, or NULL if unsatisfied/cyclic.
#' @noRd
.gene_dependency_closure <- function(target_out_cols, all_genes, available_cols) {
  if (length(target_out_cols) == 0L || length(all_genes) == 0L) return(list())
  out_cols <- vapply(all_genes, function(g) g$output_col, character(1))
  needed <- unique(as.character(target_out_cols))
  if (!all(needed %in% out_cols)) return(NULL)
  seen_idx <- integer(0)
  repeat {
    prev_len <- length(needed)
    progressed <- FALSE
    for (i in seq_along(all_genes)) {
      if (out_cols[i] %in% needed && !(out_cols[i] %in% out_cols[seen_idx])) {
        seen_idx <- c(seen_idx, i)
        progressed <- TRUE
        inp <- all_genes[[i]]$input_cols
        missing_avail <- setdiff(inp, available_cols)
        if (any(!(missing_avail %in% out_cols))) {
          return(NULL)
        }
        needed <- union(needed, missing_avail)
      }
    }
    if (!progressed && length(needed) == prev_len) break
  }
  sub_genes <- all_genes[seen_idx]
  sorted <- topological_sort_genes(sub_genes, available_cols)
  if (length(sorted) < length(sub_genes)) return(NULL)
  sorted
}
