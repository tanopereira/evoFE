#' Crossover two individuals
#'
#' @param ind1 Parent 1
#' @param ind2 Parent 2
#' @param verbose Logical. Whether to print crossover details.
#' @return An \code{evo_individual} child created by randomly sampling genes
#'   from both parents with duplicate gene outputs removed.
#' @examples
#' \donttest{
#' ind1 <- create_individual(numeric_cols = c("a", "b"))
#' ind1 <- mutate(ind1, force_add = TRUE)
#' ind2 <- create_individual(numeric_cols = c("a", "b"))
#' ind2 <- mutate(ind2, force_add = TRUE)
#' child <- crossover(ind1, ind2)
#' }
#' @export
crossover <- function(ind1, ind2, verbose = FALSE) {
  genes1 <- ind1$genes
  genes2 <- ind2$genes

  len1_before <- length(genes1)
  len2_before <- length(genes2)

  all_num <- unique(c(ind1$all_numeric_cols, ind2$all_numeric_cols, ind1$numeric_cols, ind2$numeric_cols))
  all_cat <- unique(c(ind1$all_categorical_cols, ind2$all_categorical_cols, ind1$categorical_cols, ind2$categorical_cols))
  all_date <- unique(c(ind1$all_datetime_cols, ind2$all_datetime_cols, ind1$datetime_cols, ind2$datetime_cols))
  orig_cols <- c(all_num, all_cat, all_date)

  sample_parent_genes <- function(parent_genes) {
    if (length(parent_genes) == 0L) return(list())
    skeys <- vapply(parent_genes, .gene_sibling_key, character(1))
    u_keys <- unique(skeys)
    keep_keys <- u_keys[stats::runif(length(u_keys)) < 0.5]
    if (length(keep_keys) == 0L) return(list())
    kept_outs <- vapply(parent_genes[skeys %in% keep_keys], function(g) g$output_col, character(1))
    closure <- .gene_dependency_closure(kept_outs, parent_genes, orig_cols)
    if (is.null(closure)) parent_genes[skeys %in% keep_keys] else closure
  }

  genes1 <- sample_parent_genes(genes1)
  genes2 <- sample_parent_genes(genes2)

  child_genes <- c(genes1, genes2)

  # Deduplicate by output_col, topologically sort, and enforce untainted-input DAG rule
  if (length(child_genes) > 0L) {
    out_cols <- vapply(child_genes, function(g) g$output_col, character(1))
    child_genes <- child_genes[!duplicated(out_cols)]
    child_genes <- topological_sort_genes(child_genes, orig_cols)
    child_genes <- .prune_tainted_unsupervised_genes(child_genes, orig_cols)
  }

  if (verbose) {
    child_genes_str <- if (length(child_genes) > 0L) {
      paste(vapply(child_genes, gene_to_formula, character(1)), collapse = ", ")
    } else {
      "None"
    }
    message(sprintf("    [Crossover] Parent 1 (%d genes) x Parent 2 (%d genes) -> Child genes: [%s]",
                    len1_before, len2_before, child_genes_str))
  }

  crossover_mask <- function(active1, active2, all_cols) {
    if (length(all_cols) == 0L) return(character(0))
    choose_from_1 <- stats::runif(length(all_cols)) < 0.5
    keep <- ifelse(choose_from_1, all_cols %in% active1, all_cols %in% active2)
    all_cols[keep]
  }

  child_num <- crossover_mask(ind1$numeric_cols, ind2$numeric_cols, all_num)
  child_cat <- crossover_mask(ind1$categorical_cols, ind2$categorical_cols, all_cat)
  child_date <- crossover_mask(ind1$datetime_cols, ind2$datetime_cols, all_date)

  total_active <- length(child_num) + length(child_cat) + length(child_date) + length(child_genes)
  total_avail <- length(all_num) + length(all_cat) + length(all_date)
  min_active <- if (total_avail >= 2L) 2L else 1L

  if (total_active < min_active) {
    active_p1 <- c(ind1$numeric_cols, ind1$categorical_cols, ind1$datetime_cols)
    active_p2 <- c(ind2$numeric_cols, ind2$categorical_cols, ind2$datetime_cols)
    pool <- union(active_p1, active_p2)
    if (length(pool) < min_active) pool <- orig_cols

    needed <- min_active - total_active
    if (length(pool) > 0L) {
      inactive_pool <- setdiff(pool, c(child_num, child_cat, child_date))
      if (length(inactive_pool) < needed) inactive_pool <- pool

      n_pick <- min(length(inactive_pool), needed)
      force_active <- if (length(inactive_pool) == 1L) inactive_pool else sample(inactive_pool, n_pick)
      for (col in force_active) {
        if (col %in% all_num) child_num <- unique(c(child_num, col))
        else if (col %in% all_cat) child_cat <- unique(c(child_cat, col))
        else if (col %in% all_date) child_date <- unique(c(child_date, col))
      }
    }
  }

  child <- create_individual(
    genes = child_genes,
    numeric_cols = child_num,
    categorical_cols = child_cat,
    datetime_cols = child_date,
    all_numeric_cols = all_num,
    all_categorical_cols = all_cat,
    all_datetime_cols = all_date
  )
  strip_loo_state(.ensure_min_active_mask(child))
}

#' Union Crossover of two individuals
#'
#' @param ind1 Parent 1
#' @param ind2 Parent 2
#' @param verbose Logical. Whether to print crossover details.
#' @return An \code{evo_individual} child created by taking the union of all
#'   genes from both parents with duplicate gene outputs removed.
#' @export
union_crossover <- function(ind1, ind2, verbose = FALSE) {
  genes1 <- ind1$genes
  genes2 <- ind2$genes

  len1_before <- length(genes1)
  len2_before <- length(genes2)

  all_num <- unique(c(ind1$all_numeric_cols, ind2$all_numeric_cols, ind1$numeric_cols, ind2$numeric_cols))
  all_cat <- unique(c(ind1$all_categorical_cols, ind2$all_categorical_cols, ind1$categorical_cols, ind2$categorical_cols))
  all_date <- unique(c(ind1$all_datetime_cols, ind2$all_datetime_cols, ind1$datetime_cols, ind2$datetime_cols))
  orig_cols <- c(all_num, all_cat, all_date)

  child_genes <- c(genes1, genes2)

  # Deduplicate by output_col, topologically sort, and enforce untainted-input DAG rule
  if (length(child_genes) > 0L) {
    out_cols <- vapply(child_genes, function(g) g$output_col, character(1))
    child_genes <- child_genes[!duplicated(out_cols)]
    child_genes <- topological_sort_genes(child_genes, orig_cols)
    child_genes <- .prune_tainted_unsupervised_genes(child_genes, orig_cols)
  }

  if (verbose) {
    child_genes_str <- if (length(child_genes) > 0L) {
      paste(vapply(child_genes, gene_to_formula, character(1)), collapse = ", ")
    } else {
      "None"
    }
    message(sprintf("    [Union Crossover] Parent 1 (%d genes) x Parent 2 (%d genes) -> Child genes: [%s]",
                    len1_before, len2_before, child_genes_str))
  }

  child_num <- union(ind1$numeric_cols, ind2$numeric_cols)
  child_cat <- union(ind1$categorical_cols, ind2$categorical_cols)
  child_date <- union(ind1$datetime_cols, ind2$datetime_cols)

  child <- create_individual(
    genes = child_genes,
    numeric_cols = child_num,
    categorical_cols = child_cat,
    datetime_cols = child_date,
    all_numeric_cols = all_num,
    all_categorical_cols = all_cat,
    all_datetime_cols = all_date
  )
  strip_loo_state(.ensure_min_active_mask(child))
}
