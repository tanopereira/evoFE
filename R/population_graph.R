#' Topological sort of genes based on available columns
#'
#' @param genes A list of genes
#' @param original_cols Vector of original column names
#' @return A list of topologically sorted genes
#' @noRd
topological_sort_genes <- function(genes, original_cols) {
  if (length(genes) == 0) return(list())
  
  available <- original_cols
  sorted_genes <- list()
  remaining_genes <- genes
  
  made_progress <- TRUE
  while (length(remaining_genes) > 0 && made_progress) {
    made_progress <- FALSE
    keep_indices <- c()
    for (i in seq_along(remaining_genes)) {
      gene <- remaining_genes[[i]]
      if (all(gene$input_cols %in% available)) {
        sorted_genes <- c(sorted_genes, list(gene))
        available <- c(available, gene$output_col)
        made_progress <- TRUE
      } else {
        keep_indices <- c(keep_indices, i)
      }
    }
    remaining_genes <- remaining_genes[keep_indices]
  }
  
  sorted_genes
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
