.CLUSTERING_MANIFOLD_TRANSFORMERS <- c(
  "genie", "genie_centroid_dist", "lumbermark", "lumbermark_centroid_dist",
  "mst_score", "deadwood", "umap", "pacmap", "random_projection", "truncated_svd",
  "pca", "umap_genie", "umap_lumbermark", "pacmap_genie", "pacmap_lumbermark",
  "claris", "claris_score", "mca", "famd", "between_group_pca"
)

#' Check whether a transformer requires untainted (unsupervised) inputs
#'
#' Global clustering, manifold, and projection transformers fit once on full
#' input features under \code{global_unsupervised = TRUE} and must never
#' consume target-encoded or downstream tainted columns.
#'
#' @param t_name Character scalar transformer name.
#' @return Logical scalar.
#' @keywords internal
#' @noRd
.requires_unsupervised_inputs <- function(t_name) {
  is.character(t_name) && length(t_name) == 1L &&
    t_name %in% c(.CLUSTERING_MANIFOLD_TRANSFORMERS, "similarity_encode", "minhash_encode", "gap_encode")
}

#' Resolve allowed transformers against registry
#'
#' @param at Vector of transformer names or preset keyword ("all", "basic", "clustering", "robust")
#' @param all_t Vector of all registered transformer names, defaults to names(evo_transformers)
#' @return Character vector of validated transformer names
#' @noRd
resolve_allowed_transformers <- function(at, all_t = names(evo_transformers)) {
  if (is.null(at)) at <- "all"
  if (length(at) == 1) {
    if (at == "all") {
      at <- all_t
    } else if (at == "basic") {
      at <- intersect(all_t, c(
        "add", "subtract", "multiply", "divide",
        "log", "signed_log", "sqrt", "reciprocal", "power", "displaced_log", "fourier_basis",
        "normalized_difference", "frequency_encode", "numeric_freq", "pair_freq_encode",
        "row_min", "row_max", "row_sd", "row_na_count", "is_na",
        "relative_rating", "geometric_mean", "harmonic_mean", "pythagorean_imbalance",
        "one_hot_encode", "target_encode", "pooled_target_encode", "target_sd_encode", "target_encode_multiclass",
        "numeric_target_encode", "pair_target_encode",
        "knn_target_encode", "ridge_oof_encode", "feature_hash",
        "rank_transform", "robust_scale", "smooth_clip", "yeo_johnson", "box_cox",
        "round_transform", "decimal_digit", "frac_part",
        "datetime_extract", "datetime_cyclic", "date_diff",
        "groupby_mean", "groupby_min", "groupby_max", "groupby_diff", "groupby_nunique", "groupby_count", "concat"
      ))
    } else if (at == "clustering") {
      at <- intersect(all_t, .CLUSTERING_MANIFOLD_TRANSFORMERS)
    } else if (at == "robust") {
      at <- intersect(all_t, c(
        "log", "signed_log", "sqrt", "reciprocal", "power", "displaced_log", "rank_transform",
        "robust_scale", "smooth_clip", "yeo_johnson", "box_cox", "fourier_basis",
        "add", "subtract", "multiply", "divide",
        "normalized_difference", "log_ratio",
        "row_min", "row_max", "row_sd", "row_na_count", "is_na",
        "relative_rating", "geometric_mean", "harmonic_mean", "pythagorean_imbalance",
        "target_encode", "pooled_target_encode", "target_sd_encode", "target_encode_multiclass", "woe_encode",
        "frequency_encode", "numeric_freq", "pair_freq_encode",
        "numeric_target_encode", "pair_target_encode",
        "knn_target_encode", "ridge_oof_encode", "round_transform", "decimal_digit", "frac_part",
        "feature_hash",
        "datetime_extract", "datetime_cyclic", "date_diff",
        "groupby_mean", "groupby_median", "groupby_sd",
        "groupby_zscore", "groupby_ratio", "groupby_quantile",
        "groupby_min", "groupby_max", "groupby_signed_log",
        "groupby_diff", "groupby_median_diff", "groupby_range_pos", "groupby_rank", "groupby_nunique", "groupby_count",
        "quantile_binning", "pca", "concat", "mca", "famd", "between_group_pca"
      ))
    }
  }
  at <- intersect(at, all_t)
  if (length(at) == 0) {
    warning("No valid transformers found in 'allowed_transformers'. Falling back to 'all'.")
    at <- all_t
  }
  at
}

.resolve_allowed_transformers <- resolve_allowed_transformers
