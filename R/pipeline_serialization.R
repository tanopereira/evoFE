#' Convert a gene to a formula string
#'
#' @param gene A gene list
#' @param truncate Logical. If TRUE (default), long list of input columns is
#'   truncated for display.
#' @return A character string representing the gene as a human-readable
#'   formula, e.g. \code{"log(col1)"} or \code{"pca2(col1, col2)"}.
#' @export
gene_to_formula <- function(gene, truncate = TRUE) {
  cols <- gene$input_cols
  if (truncate && length(cols) > 3) {
    cols_str <- paste0(paste(cols[1:3], collapse = ", "), ", ... + ", length(cols) - 3, " more")
  } else {
    cols_str <- paste(cols, collapse = ", ")
  }
  
  if (gene$transformer_name == "one_hot_encode") {
    comp_str <- if (gene$params$comp_idx == 6) "other" else as.character(gene$params$comp_idx)
    sprintf("ohe_%s(%s)", comp_str, cols_str)
  } else if (gene$transformer_name == "fourier_basis") {
    comp_str <- if (!is.null(gene$params[["comp_idx"]])) as.character(gene$params[["comp_idx"]]) else "1"
    scale_val <- if (!is.null(gene$params[["scale"]])) gene$params[["scale"]] else 1.0
    phase_val <- if (!is.null(gene$params[["phase"]])) gene$params[["phase"]] else 0.0
    sprintf("fourier_basis%s_s%.4g_p%.4g(%s)", comp_str, scale_val, phase_val, cols_str)
  } else if (!is.null(gene$params$component)) {
    sprintf("%s_%s(%s)", gene$transformer_name, gene$params$component, cols_str)
  } else if (!is.null(gene$params$comp_idx)) {
    if (gene$transformer_name == "genie_centroid_dist") {
      sprintf("genie_cdist%d_k%d_t%.2f(%s)", gene$params$comp_idx, gene$params$k, gene$params$gini_threshold, cols_str)
    } else if (gene$transformer_name == "lumbermark_centroid_dist") {
      sprintf("lumb_cdist%d_k%d(%s)", gene$params$comp_idx, gene$params$k, cols_str)
    } else if (gene$transformer_name == "umap") {
      nn_str <- if (!is.null(gene$params$n_neighbors)) paste0("_nn", gene$params$n_neighbors) else ""
      dens_str <- if (!is.null(gene$params$dens_scale)) paste0("_d", gene$params$dens_scale) else ""
      sprintf("umap%d%s%s(%s)", gene$params$comp_idx, nn_str, dens_str, cols_str)
    } else if (gene$transformer_name == "pacmap") {
      nn_str <- if (!is.null(gene$params$n_neighbors)) paste0("_nn", gene$params$n_neighbors) else ""
      mn_str <- if (!is.null(gene$params$mn_ratio)) sprintf("_mn%.2g", gene$params$mn_ratio) else ""
      fp_str <- if (!is.null(gene$params$fp_ratio)) sprintf("_fp%.2g", gene$params$fp_ratio) else ""
      sprintf("pacmap%d%s%s%s(%s)", gene$params$comp_idx, nn_str, mn_str, fp_str, cols_str)
    } else if (gene$transformer_name == "dae_embed") {
      sw_str <- if (!is.null(gene$params$swap_prob)) sprintf("_sw%.2g", gene$params$swap_prob) else ""
      sprintf("dae%d%s(%s)", gene$params$comp_idx, sw_str, cols_str)
    } else if (gene$transformer_name == "claris_score") {
      k_val <- if (!is.null(gene$params$k)) as.integer(gene$params$k) else 5L
      k_tag <- if (isTRUE(gene$params$estimate_k)) sprintf("auto%d", k_val) else sprintf("k%d", k_val)
      emb_str <- if (!is.null(gene$params$embedder)) as.character(gene$params$embedder)[1L] else "pacmap"
      nn_str <- if (!is.null(gene$params$n_neighbors)) paste0("_nn", gene$params$n_neighbors) else ""
      comp <- as.integer(gene$params$comp_idx)
      comp_nm <- if (comp >= 1L && comp <= length(.CLARIS_SCORE_NAMES)) .CLARIS_SCORE_NAMES[comp] else paste0("c", comp)
      sprintf("claris_%s_%s_%s%s(%s)", comp_nm, k_tag, emb_str, nn_str, cols_str)
    } else if (gene$transformer_name == "feature_hash") {
      sprintf("fh%d_bin%d(%s)", gene$params$comp_idx, gene$params$num_bins, cols_str)
    } else if (gene$transformer_name == "between_group_pca") {
      num_cols_str <- if (truncate && length(cols) - 1 > 3) {
        paste0(paste(cols[2:4], collapse = ", "), ", ... + ", length(cols) - 4, " more")
      } else {
        paste(cols[-1], collapse = ", ")
      }
      sprintf("bgpca%d(%s | %s)", gene$params$comp_idx, num_cols_str, cols[1])
    } else {
      sprintf("%s%d(%s)", gene$transformer_name, gene$params$comp_idx, cols_str)
    }
  } else if (gene$transformer_name == "smooth_clip") {
    sprintf("smooth_clip_l%.2g_h%.2g(%s)", gene$params[["low_pct"]], gene$params[["high_pct"]], cols_str)
  } else if (gene$transformer_name == "ridge_oof_encode") {
    deg <- if (!is.null(gene$params[["degree"]])) as.integer(gene$params[["degree"]]) else 1L
    lam <- if (!is.null(gene$params[["lambda"]])) as.numeric(gene$params[["lambda"]]) else 1.0
    sprintf("ridge_oof_d%d_l%.4g(%s)", deg, lam, cols_str)
  } else if (gene$transformer_name == "lgb_oof_encode") {
    md <- if (!is.null(gene$params[["max_depth"]])) as.integer(gene$params[["max_depth"]]) else 3L
    nr <- if (!is.null(gene$params[["nrounds"]])) as.integer(gene$params[["nrounds"]]) else 40L
    sprintf("lgb_oof_d%d_r%d(%s)", md, nr, cols_str)
  } else if (!is.null(gene$params[["Q"]])) {
    sprintf("%s%d(%s)", gene$transformer_name, gene$params[["Q"]], cols_str)
  } else if (!is.null(gene$params[["base"]])) {
    sprintf("%s%d(%s)", gene$transformer_name, gene$params[["base"]], cols_str)
  } else if (!is.null(gene$params[["p"]])) {
    sprintf("pow%.4g(%s)", gene$params[["p"]], cols_str)
  } else if (!is.null(gene$params[["displacement"]])) {
    sprintf("dlog%.2f(%s)", gene$params[["displacement"]], cols_str)
  } else if (!is.null(gene$params[["digits"]])) {
    sprintf("%s_d%d(%s)", gene$transformer_name, gene$params[["digits"]], cols_str)
  } else if (!is.null(gene$params[["q"]])) {
    s_tag <- if (!is.null(gene$params$smoothing) &&
                 !isTRUE(all.equal(as.numeric(gene$params$smoothing), 10))) {
      sprintf("_s%g", as.numeric(gene$params$smoothing))
    } else {
      ""
    }
    sprintf("%s_q%.2f%s(%s)", gene$transformer_name, gene$params[["q"]], s_tag, cols_str)
  } else if (gene$transformer_name == "umap_genie") {
    nn_str <- if (!is.null(gene$params$n_neighbors)) paste0("_nn", gene$params$n_neighbors) else ""
    dens_str <- if (!is.null(gene$params$dens_scale)) paste0("_d", gene$params$dens_scale) else ""
    sprintf("umap_genie_k%d_t%.2f%s%s(%s)", gene$params$k, gene$params$gini_threshold, nn_str, dens_str, cols_str)
  } else if (gene$transformer_name == "umap_lumbermark") {
    nn_str <- if (!is.null(gene$params$n_neighbors)) paste0("_nn", gene$params$n_neighbors) else ""
    dens_str <- if (!is.null(gene$params$dens_scale)) paste0("_d", gene$params$dens_scale) else ""
    sprintf("umap_lumbermark_k%d%s%s(%s)", gene$params$k, nn_str, dens_str, cols_str)
  } else if (gene$transformer_name == "pacmap_genie") {
    nn_str <- if (!is.null(gene$params$n_neighbors)) paste0("_nn", gene$params$n_neighbors) else ""
    mn_str <- if (!is.null(gene$params$mn_ratio)) sprintf("_mn%.2g", gene$params$mn_ratio) else ""
    fp_str <- if (!is.null(gene$params$fp_ratio)) sprintf("_fp%.2g", gene$params$fp_ratio) else ""
    sprintf("pacmap_genie_k%d_t%.2f%s%s%s(%s)", gene$params$k, gene$params$gini_threshold, nn_str, mn_str, fp_str, cols_str)
  } else if (gene$transformer_name == "pacmap_lumbermark") {
    nn_str <- if (!is.null(gene$params$n_neighbors)) paste0("_nn", gene$params$n_neighbors) else ""
    mn_str <- if (!is.null(gene$params$mn_ratio)) sprintf("_mn%.2g", gene$params$mn_ratio) else ""
    fp_str <- if (!is.null(gene$params$fp_ratio)) sprintf("_fp%.2g", gene$params$fp_ratio) else ""
    sprintf("pacmap_lumbermark_k%d%s%s%s(%s)", gene$params$k, nn_str, mn_str, fp_str, cols_str)
  } else if (gene$transformer_name == "claris") {
    k_val <- if (!is.null(gene$params$k)) as.integer(gene$params$k) else 5L
    k_tag <- if (isTRUE(gene$params$estimate_k)) sprintf("auto%d", k_val) else sprintf("k%d", k_val)
    emb_str <- if (!is.null(gene$params$embedder)) as.character(gene$params$embedder)[1L] else "pacmap"
    nn_str <- if (!is.null(gene$params$n_neighbors)) paste0("_nn", gene$params$n_neighbors) else ""
    sprintf("claris_%s_%s%s(%s)", k_tag, emb_str, nn_str, cols_str)
  } else if (!is.null(gene$params$k)) {
    if (gene$transformer_name == "genie" && !is.null(gene$params$gini_threshold)) {
      sprintf("genie_k%d_t%.2f(%s)", gene$params$k, gene$params$gini_threshold, cols_str)
    } else {
      sprintf("%s_k%d(%s)", gene$transformer_name, gene$params$k, cols_str)
    }
  } else if (!is.null(gene$params$smoothing) &&
             !isTRUE(all.equal(as.numeric(gene$params$smoothing), 10))) {
    sprintf("%s_s%g(%s)", gene$transformer_name, as.numeric(gene$params$smoothing), cols_str)
  } else {
    sprintf("%s(%s)", gene$transformer_name, cols_str)
  }
}

#' Convert a gene to a formula string for state caching (ignoring component index)
#'
#' @param gene A gene list
#' @return A character string representing the gene formula suitable for
#'   state caching.  For multi-component transformers (PCA, SVD, UMAP) the
#'   component index is omitted so that all components share one cache key.
#' @export
gene_to_state_formula <- function(gene) {
  if (gene$transformer_name %in% c(
    "pca", "truncated_svd", "mca", "famd", "between_group_pca", "fourier_basis",
    "supervised_bgpca", "supervised_mca", "supervised_famd",
    "similarity_encode", "minhash_encode", "gap_encode",
    "one_hot_encode", "target_encode_multiclass"
  )) {
    sprintf("%s(%s)", gene$transformer_name, paste(gene$input_cols, collapse = ", "))
  } else if (gene$transformer_name == "umap") {
    nn <- if (!is.null(gene$params$n_neighbors)) gene$params$n_neighbors else 15
    ds <- if (!is.null(gene$params$dens_scale)) gene$params$dens_scale else 0
    sprintf("umap_nn%d_d%.2f(%s)", nn, ds, paste(gene$input_cols, collapse = ", "))
  } else if (gene$transformer_name == "pacmap") {
    nn <- if (!is.null(gene$params$n_neighbors)) gene$params$n_neighbors else 10
    mn <- if (!is.null(gene$params$mn_ratio)) gene$params$mn_ratio else 0.5
    fp <- if (!is.null(gene$params$fp_ratio)) gene$params$fp_ratio else 2.0
    sprintf("pacmap_nn%d_mn%.2g_fp%.2g(%s)", nn, mn, fp, paste(gene$input_cols, collapse = ", "))
  } else if (gene$transformer_name == "dae_embed") {
    sw <- if (!is.null(gene$params$swap_prob)) gene$params$swap_prob else 0.15
    sprintf("dae_sw%.2g(%s)", sw, paste(gene$input_cols, collapse = ", "))
  } else if (gene$transformer_name == "genie_centroid_dist") {
    k_val <- if (!is.null(gene$params$k)) gene$params$k else 2
    gini_val <- if (!is.null(gene$params$gini_threshold)) gene$params$gini_threshold else 0.3
    sprintf("genie_cdist_k%d_t%.2f(%s)", k_val, gini_val, paste(gene$input_cols, collapse = ", "))
  } else if (gene$transformer_name == "lumbermark_centroid_dist") {
    k_val <- if (!is.null(gene$params$k)) gene$params$k else 2
    sprintf("lumb_cdist_k%d(%s)", k_val, paste(gene$input_cols, collapse = ", "))
  } else if (gene$transformer_name == "umap_genie") {
    nn <- if (!is.null(gene$params$n_neighbors)) gene$params$n_neighbors else 15
    ds <- if (!is.null(gene$params$dens_scale)) gene$params$dens_scale else 0
    k_val <- if (!is.null(gene$params$k)) gene$params$k else 2
    gini_val <- if (!is.null(gene$params$gini_threshold)) gene$params$gini_threshold else 0.3
    sprintf("umap_genie_k%d_t%.2f_nn%d_d%.2f(%s)", k_val, gini_val, nn, ds, paste(gene$input_cols, collapse = ", "))
  } else if (gene$transformer_name %in% c("claris", "claris_score")) {
    k_val <- if (!is.null(gene$params$k)) as.integer(gene$params$k) else 5L
    k_tag <- if (isTRUE(gene$params$estimate_k)) sprintf("auto%d", k_val) else sprintf("k%d", k_val)
    emb_str <- if (!is.null(gene$params$embedder)) as.character(gene$params$embedder)[1L] else "pacmap"
    nn_str <- if (!is.null(gene$params$n_neighbors)) paste0("_nn", gene$params$n_neighbors) else ""
    sprintf("claris_%s_%s%s(%s)", k_tag, emb_str, nn_str, paste(gene$input_cols, collapse = ", "))
  } else if (gene$transformer_name == "umap_lumbermark") {
    nn <- if (!is.null(gene$params$n_neighbors)) gene$params$n_neighbors else 15
    ds <- if (!is.null(gene$params$dens_scale)) gene$params$dens_scale else 0
    k_val <- if (!is.null(gene$params$k)) gene$params$k else 2
    sprintf("umap_lumb_k%d_nn%d_d%.2f(%s)", k_val, nn, ds, paste(gene$input_cols, collapse = ", "))
  } else if (gene$transformer_name == "pacmap_genie") {
    nn <- if (!is.null(gene$params$n_neighbors)) gene$params$n_neighbors else 10
    mn <- if (!is.null(gene$params$mn_ratio)) gene$params$mn_ratio else 0.5
    fp <- if (!is.null(gene$params$fp_ratio)) gene$params$fp_ratio else 2.0
    k_val <- if (!is.null(gene$params$k)) gene$params$k else 2
    gini_val <- if (!is.null(gene$params$gini_threshold)) gene$params$gini_threshold else 0.3
    sprintf("pacmap_genie_k%d_t%.2f_nn%d_mn%.2g_fp%.2g(%s)", k_val, gini_val, nn, mn, fp, paste(gene$input_cols, collapse = ", "))
  } else if (gene$transformer_name == "pacmap_lumbermark") {
    nn <- if (!is.null(gene$params$n_neighbors)) gene$params$n_neighbors else 10
    mn <- if (!is.null(gene$params$mn_ratio)) gene$params$mn_ratio else 0.5
    fp <- if (!is.null(gene$params$fp_ratio)) gene$params$fp_ratio else 2.0
    k_val <- if (!is.null(gene$params$k)) gene$params$k else 2
    sprintf("pacmap_lumb_k%d_nn%d_mn%.2g_fp%.2g(%s)", k_val, nn, mn, fp, paste(gene$input_cols, collapse = ", "))
  } else {
    gene_to_formula(gene, truncate = FALSE)
  }
}

#' Convert an individual to a recipe string of formulas
#'
#' @param ind An evo_individual
#' @return A character string listing all gene formulas in bracket notation,
#'   e.g. \code{"[log(x), sqrt(y)]"}, or \code{"[Original features only]"}
#'   when the individual has no genes.
#' @export
individual_to_recipe_string <- function(ind) {
  n_active_raw <- length(ind$numeric_cols) + length(ind$categorical_cols) + length(ind$datetime_cols)
  
  all_num <- if (!is.null(ind$all_numeric_cols)) ind$all_numeric_cols else ind$numeric_cols
  all_cat <- if (!is.null(ind$all_categorical_cols)) ind$all_categorical_cols else ind$categorical_cols
  all_date <- if (!is.null(ind$all_datetime_cols)) ind$all_datetime_cols else ind$datetime_cols
  n_all_raw <- length(all_num) + length(all_cat) + length(all_date)
  
  n_genes <- length(ind$genes)
  
  features_str <- if (n_genes == 0) {
    "[Original features only]"
  } else {
    formulas <- vapply(ind$genes, gene_to_formula, character(1))
    paste0("[", paste(formulas, collapse = ", "), "]")
  }
  
  stats_str <- sprintf(" (active: %d/%d raw, %d gene%s)", 
                       n_active_raw, n_all_raw, n_genes, if (n_genes == 1) "" else "s")
  
  paste0(features_str, stats_str)
}

#' Generate an exact, untruncated cache key for an individual
#'
#' @param ind An evo_individual
#' @return A character string representing the individual for fitness caching.
#' @noRd
individual_to_cache_key <- function(ind) {
  raw_cols <- sort(c(ind$numeric_cols, ind$categorical_cols, ind$datetime_cols))
  raw_part <- paste(raw_cols, collapse = ",")
  gene_part <- if (length(ind$genes) == 0L) {
    ""
  } else {
    paste(sort(vapply(ind$genes, gene_to_formula, character(1), truncate = FALSE)), collapse = ";")
  }
  paste0("raw:", raw_part, "|genes:", gene_part)
}
