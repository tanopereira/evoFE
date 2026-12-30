#' Create a transformer definition
#'
#' @param name Transformer name
#' @param type Type: "unary", "binary", "supervised_unary"
#' @param input_type Type of input: "numeric" or "categorical"
#' @param output_type Type of output: "numeric" or "categorical"
#' @param fit_func function(data, gene, target_col = NULL) returning state
#' @param apply_func function(data, gene, state = NULL) returning new column vector
#' @param name_generator function(gene) returning output column name
#' @param allow_replace Logical. Whether column sampling allows replacement.
#' @return An \code{evo_transformer} S3 object:
#'   a list with elements
#'   \code{name}, \code{type}, \code{input_type}, \code{output_type},
#'   \code{fit_func}, \code{apply_func}, \code{name_generator}, and
#'   \code{allow_replace}.
#' @import data.table
#' @examples
#' # Define a transformer that adds a constant value of 10 to a variable
#' add_ten_trans <- create_transformer(
#'   name = "add_ten",
#'   type = "unary",
#'   input_type = "numeric",
#'   apply_func = function(data, gene, state = NULL) {
#'     data[[gene$input_cols[1]]] + 10
#'   },
#'   name_generator = function(gene) paste0("add10_", gene$input_cols[1])
#' )
#' print(add_ten_trans)
#' @export
create_transformer <- function(name, type, input_type = "numeric", output_type = "numeric", fit_func = NULL, apply_func, name_generator, allow_replace = FALSE) {
  structure(
    list(
      name = name,
      type = type,
      input_type = input_type,
      output_type = output_type,
      fit_func = fit_func,
      apply_func = apply_func,
      name_generator = name_generator,
      allow_replace = allow_replace
    ),
    class = "evo_transformer"
  )
}

#' Check whether a transformer is supervised
#'
#' @param gene A gene list, transformer name character string, or \code{evo_transformer}.
#' @param t_def Optional \code{evo_transformer} definition.
#' @return Logical indicating whether the transformer requires supervision (uses target).
#' @export
is_supervised_transformer <- function(gene, t_def = NULL) {
  if (is.null(t_def)) {
    t_name <- if (inherits(gene, "evo_transformer")) {
      gene$name
    } else if (is.character(gene)) {
      gene
    } else if (is.list(gene) && !is.null(gene$transformer_name)) {
      gene$transformer_name
    } else {
      NULL
    }
    if (is.null(t_name)) return(FALSE)
    t_def <- evo_transformers[[t_name]]
  }
  if (is.null(t_def)) return(FALSE)
  if (!is.null(t_def$type) && grepl("^supervised", t_def$type)) return(TRUE)
  t_name <- if (is.character(gene)) gene else if (is.list(gene) && !is.null(gene$transformer_name)) gene$transformer_name else t_def$name
  t_name %in% c(
    "target_encode", "pooled_target_encode", "target_encode_multiclass",
    "woe_encode", "target_quantile_encode", "cat_interaction_target_encode",
    "target_sd_encode", "knn_target_encode", "ridge_oof_encode", "lgb_oof_encode",
    "numeric_target_encode", "pair_target_encode",
    "supervised_bgpca", "supervised_mca", "supervised_famd"
  )
}
#' Built-in feature transformers
#'
#' An environment containing all built-in transformer definitions available
#' for the evolutionary feature-engineering search.  Every entry is an
#' \code{evo_transformer} object produced by \code{\link{create_transformer}}.
#'
#' \strong{Arithmetic (numeric -> numeric)}
#' \describe{
#'   \item{\code{log}}{Safe natural logarithm: \code{log1p(|x|)}.}
#'   \item{\code{sqrt}}{Safe square root: \code{sqrt(|x|)}.}
#'   \item{\code{reciprocal}}{Reciprocal: \code{1/x} (0 where \code{x == 0}).}
#'   \item{\code{power}}{Signed exponentiation: \code{sign(x) * |x|^p} where
#'     \code{p} is sampled from \{0.5, 1/3, 2, 3\}.}
#'   \item{\code{displaced_log}}{Displaced log: \code{log1p(|x + displacement|)} where
#'     \code{displacement} is sampled from \code{[10, 1000]}.}
#'   \item{\code{add}}{Element-wise sum of 2+ numeric columns.}
#'   \item{\code{subtract}}{Element-wise difference of two numeric columns.}
#'   \item{\code{multiply}}{Element-wise product of 2+ numeric columns.}
#'   \item{\code{divide}}{Element-wise ratio (0 where denominator is 0).}
#'   \item{\code{normalized_difference}}{\code{(a - b) / (|a| + |b| + 1e-6)}.}
#'   \item{\code{log_ratio}}{\code{log1p(|a|) - log1p(|b|)}.}
#'   \item{\code{fourier_basis}}{Multi-component Fourier harmonic basis with data-adaptive robust normalization: paired sine and cosine dyadic harmonics (\code{comp_idx} 1--4, 1--6, or 1--8; orders 1, 2, 4, 8) across octave frequency scales and non-redundant phases.}
#'   \item{\code{row_min}}{Row-wise minimum across 2+ numeric columns (dealbreaker metric).}
#'   \item{\code{row_max}}{Row-wise maximum across 2+ numeric columns.}
#'   \item{\code{row_sd}}{Row-wise standard deviation across 2+ numeric columns.}
#'   \item{\code{row_na_count}}{Row-wise count of missing or non-finite values across 2+ numeric columns.}
#'   \item{\code{row_zero_count}}{Row-wise count of exact/near-zero values across 2+ numeric columns.}
#'   \item{\code{row_skew}}{Row-wise sample skewness across 3+ numeric columns (clamped to \code{[-10, 10]}).}
#'   \item{\code{relative_rating}}{Difference between primary numeric column and mean of other columns (rater debiasing).}
#'   \item{\code{geometric_mean}}{Geometric mean across 2+ numeric columns with positive clamping.}
#'   \item{\code{harmonic_mean}}{Harmonic mean across 2+ numeric columns with positive clamping (soft bottleneck / rate mean).}
#'   \item{\code{pythagorean_imbalance}}{Difference between arithmetic mean and harmonic mean (\code{AM - HM}) measuring rating imbalance.}
#' }

#'
#' \strong{Rank / distribution (numeric -> numeric, stateful)}
#' \describe{
#'   \item{\code{rank_transform}}{ECDF-based percentile rank mapped to
#'     \eqn{[0, 1]}.  Fit on training data; robust to outliers.}
#'   \item{\code{robust_scale}}{Robust median/IQR scaling: \code{(x - median) / IQR}. Fit on training data.}
#'   \item{\code{smooth_clip}}{Smooth outlier dampening via soft hyperbolic tangent roll-off beyond percentiles. Fit on training data.}
#'   \item{\code{yeo_johnson}}{Yeo-Johnson power transformation (\eqn{\lambda \in [-2, 2]} fit via maximum likelihood on training data) with zero-mean unit-variance standardization; supports positive, zero, and negative inputs.}
#'   \item{\code{box_cox}}{Shifted Box-Cox power transformation (\eqn{\lambda \in [-2, 2]} and positivity shift fit via maximum likelihood on training data) with zero-mean unit-variance standardization.}
#' }
#'
#' \strong{Group-by aggregations (mixed cat x num -> numeric, stateful)}
#' \describe{
#'   \item{\code{groupby_mean}}{Per-group mean.}
#'   \item{\code{groupby_sd}}{Per-group standard deviation.}
#'   \item{\code{groupby_max}}{Per-group maximum.}
#'   \item{\code{groupby_min}}{Per-group minimum.}
#'   \item{\code{groupby_ratio}}{\code{value / group_mean}.}
#'   \item{\code{groupby_zscore}}{\code{(value - group_mean) / group_sd}.}
#'   \item{\code{groupby_median}}{Per-group median (robust to outliers).}
#'   \item{\code{groupby_quantile}}{Per-group Q1 or Q3 (\code{q} sampled from
#'     \{0.25, 0.75\}).}
#'   \item{\code{groupby_signed_log}}{\code{sign(value - group_mean) * log1p(|value - group_mean|)}.}
#'   \item{\code{groupby_diff}}{Centered group residual: \code{value - group_mean}.}
#'   \item{\code{groupby_median_diff}}{Robust centered group residual: \code{value - group_median}.}
#'   \item{\code{groupby_range_pos}}{Within-group min-max position: \code{(value - group_min) / (group_max - group_min)} in \eqn{[0, 1]}.}
#'   \item{\code{groupby_rank}}{Within-group empirical percentile rank in \eqn{[0, 1]}.}
#'   \item{\code{groupby_nunique}}{Per-group count of distinct levels of a second categorical feature (\code{cat x cat -> numeric}).}
#' }
#'
#' \strong{Supervised categorical encodings (categorical -> numeric, stateful)}
#' \describe{
#'   \item{\code{target_encode}}{Smoothed mean-target encoding for binary /
#'     regression tasks.}
#'   \item{\code{pooled_target_encode}}{Empirical Bayes pooled target encoding
#'     for binary / regression tasks using dynamic shrinkage based on target variance.}
#'   \item{\code{target_encode_multiclass}}{Class-wise smoothed target encoding
#'     for multiclass tasks.}
#'   \item{\code{target_quantile_encode}}{Category target encoding using smoothed target
#'     quantiles (\code{q} sampled from \{0.25, 0.50, 0.75\}).}
#'   \item{\code{target_sd_encode}}{Smoothed within-category target standard deviation encoding with Leave-One-Out training jackknife.}
#'   \item{\code{knn_target_encode}}{Out-of-fold k-nearest-neighbors target encoding across 1--3 standardized numeric features (\code{k} sampled from \{3, 5, 10, 25\}).}
#'   \item{\code{ridge_oof_encode}}{Exact closed-form hat-matrix leave-one-out Ridge target encoding across 2--5 standardized numeric features (\code{lambda} sampled from \{0.1, 1, 10, 100\}, polynomial \code{degree} sampled from \{1, 2\}).}
#'   \item{\code{lgb_oof_encode}}{Shallow fold-local inner-K-fold out-of-fold LightGBM target encoding across numeric features (zero outer-fold leakage; cross-family tree meta-feature for neural/linear learners).}
#'   \item{\code{cat_interaction_target_encode}}{Smoothed mean-target encoding for joint
#'     Cartesian interaction of two categorical columns.}
#'   \item{\code{numeric_target_encode}}{Hierarchical exact-value + quantile-bin empirical-Bayes
#'     target encoding with Leave-One-Out training values for numeric features.}
#'   \item{\code{pair_target_encode}}{Smoothed mean-target encoding for joint pairs of any
#'     two numeric or categorical columns (with automatic numeric quantile discretization).}
#'   \item{\code{woe_encode}}{Weight of Evidence encoding for binary
#'     classification: \code{ln(P(event|cat) / P(non-event|cat))} with Laplace
#'     smoothing.  Falls back to 0 for non-binary targets.}
#' }
#'
#' \strong{Unsupervised categorical / text / datetime}
#' \describe{
#'   \item{\code{concat}}{Concatenates 2 or 3 categorical columns row-wise using an underscore separator.}
#'   \item{\code{frequency_encode}}{Count of each category level in training data.}
#'   \item{\code{numeric_freq}}{Count of each unique numerical value in training data (frequency proxy for spiky/clustered numerics).}
#'   \item{\code{pair_freq_encode}}{Joint occurrence count for pairs of any two numeric or categorical columns (with automatic numeric quantile discretization).}
#'   \item{\code{one_hot_encode}}{Binary indicator for up to 5 top categories plus
#'     an "other" bucket (\code{comp_idx} 1-6).}
#'   \item{\code{similarity_encode}}{Character 3-gram Jaccard similarity between string
#'     levels and top-K prototype categories (inspired by \pkg{skrub}).}
#'   \item{\code{minhash_encode}}{Fast sub-string MinHash hashing for high-cardinality strings
#'     (inspired by \pkg{skrub}).}
#'   \item{\code{gap_encode}}{Character 3-gram TF-IDF projection via SVD to extract latent
#'     sub-string topics (inspired by \pkg{skrub}).}
#'   \item{\code{quantile_binning}}{Assigns quantile-based bin index (numeric output).}
#'   \item{\code{quantile_binning_cat}}{Same, with categorical output.}
#'   \item{\code{log_binning}}{Log-scale bin index (numeric output).}
#'   \item{\code{log_binning_cat}}{Same, with categorical output.}
#'   \item{\code{round_transform}}{Rounds continuous numeric feature to \code{digits} decimal places (\code{digits} sampled from \{0, 1, 2, 3\}).}
#'   \item{\code{decimal_digit}}{Extracts the \code{digits}-th decimal place digit (0--9) of a continuous numeric feature (\code{digits} sampled from \{1, 2, 3, 4\}).}
#'   \item{\code{frac_part}}{Extracts continuous fractional remainder \code{|x| - floor(|x|)} in \eqn{[0, 1)}, preserving \code{NA}.}
#'   \item{\code{datetime_extract}}{Extracts year, month, day, hour, day-of-week,
#'     or weekend indicator from date/datetime columns.}
#'   \item{\code{datetime_cyclic}}{Sine and cosine cyclic encoding for periodic date/time
#'     components (hour, day of week, month, day of year).}
#'   \item{\code{date_diff}}{Signed difference in days between two datetime columns.}
#' }
#'
#' \strong{Dimensionality reduction (numeric -> numeric, stateful)}
#' \describe{
#'   \item{\code{pca}}{Selected principal component from \code{prcomp}.}
#'   \item{\code{truncated_svd}}{Selected component from truncated SVD.}
#'   \item{\code{random_projection}}{Random unit-vector linear combination.}
#'   \item{\code{umap}}{UMAP projection component (requires \pkg{uwot}).}
#'   \item{\code{pacmap}}{PaCMAP projection component using native C++17 pair selection,
#'     3-phase Adam optimization, and fixed-basis inductive transform.}
#'   \item{\code{dae_embed}}{Native C++17 Swap-Noise Denoising Autoencoder bottleneck
#'     embedding plus log reconstruction anomaly score (transductive on \code{train + test}
#'     in Stage 3; zero external dependencies).}
#'   \item{\code{mahalanobis_dist}}{Regularized shrinkage-covariance Mahalanobis anomaly
#'     distance (\code{log1p(d^2 / D)}; transductive on \code{train + test} in Stage 3).}
#' }
#'
#' \strong{Manifold / graph learning (numeric -> numeric or categorical, stateful)}
#' \describe{
#'   \item{\code{genie}}{Genie hierarchical cluster label (requires
#'     \pkg{genieclust}).}
#'   \item{\code{genie_centroid_dist}}{Distance to each Genie cluster centroid.}
#'   \item{\code{umap_genie}}{Genie cluster label computed on low-dimensional UMAP embedding (requires \pkg{uwot} and \pkg{genieclust}).}
#'   \item{\code{umap_lumbermark}}{Lumbermark cluster label computed on a
#'     low-dimensional UMAP embedding.  Combines the non-linear structure
#'     discovery of UMAP with the minimum-spanning-tree-based hierarchical
#'     clustering of Lumbermark (requires \pkg{uwot} and \pkg{lumbermark}).}
#'   \item{\code{pacmap_genie}}{Genie cluster label computed on low-dimensional
#'     native C++17 PaCMAP embedding (requires \pkg{genieclust}).}
#'   \item{\code{pacmap_lumbermark}}{Lumbermark cluster label computed on a
#'     low-dimensional native C++17 PaCMAP embedding (requires \pkg{lumbermark}).}
#'   \item{\code{claris}}{Multi-metric consensus cluster label with inductive
#'     NN-Descent projection (requires \pkg{claris}).}
#'   \item{\code{claris_score}}{Multi-component continuous CLARIS manifold &
#'     stability scores (\code{margin}, \code{stability}, \code{vote_margin},
#'     \code{vote_entropy}, \code{log_core_dist}, \code{bridge_score}) sharing
#'     the cached \code{claris} fit and inductive query (requires \pkg{claris}).}
#'   \item{\code{lumbermark}}{Lumbermark hierarchical cluster label (requires
#'     \pkg{lumbermark}).}
#'   \item{\code{lumbermark_centroid_dist}}{Distance to each Lumbermark cluster
#'     centroid.}
#'   \item{\code{mst_score}}{MST-based anomaly score (requires
#'     \pkg{quitefastmst}).}
#'   \item{\code{deadwood}}{Deadwood outlier indicator (requires \pkg{deadwood}).}
#' }
#'
#' @return An \code{environment} containing registered feature transformers.
#' @seealso \code{\link{create_transformer}}, \code{\link{register_transformer}}
#' @export
evo_transformers <- new.env(parent = emptyenv())

#' Register a custom feature transformer
#'
#' Adds a user-defined feature transformer to the available pool for feature evolution.
#'
#' @param name Unique character string naming the transformer.
#' @param transformer An object of class \code{evo_transformer} created
#'   via \code{create_transformer}.
#' @return Invisible \code{transformer}, the registered transformer object.
#' @examples
#' # Create a custom transformer
#' add_ten_trans <- create_transformer(
#'   name = "add_ten",
#'   type = "unary",
#'   input_type = "numeric",
#'   apply_func = function(data, gene, state = NULL) {
#'     data[[gene$input_cols[1]]] + 10
#'   },
#'   name_generator = function(gene) paste0("add10_", gene$input_cols[1])
#' )
#'
#' # Register it
#' register_transformer("add_ten", add_ten_trans)
#'
#' # Verify it is registered
#' exists("add_ten", envir = evo_transformers)
#' @export
register_transformer <- function(name, transformer) {
  if (!inherits(transformer, "evo_transformer")) {
    stop("transformer must be an object of class 'evo_transformer' (created via create_transformer).")
  }
  if (!is.character(name) || length(name) != 1 || is.na(name) || !nzchar(name)) {
    stop("name must be a single non-empty character string.")
  }
  if (name %in% names(evo_transformers)) {
    warning(sprintf("Overwriting existing transformer '%s'.", name))
  }
  evo_transformers[[name]] <- transformer
  invisible(transformer)
}

is_verbose <- function() {
  val <- getOption("evoFE.verbose", 0)
  isTRUE(val) || val >= 2
}

.safe_sd <- function(x, na.rm = TRUE) {
  if (is.null(x)) return(0)
  x_clean <- if (na.rm) x[!is.na(x) & is.finite(x)] else x
  if (length(x_clean) <= 1) return(0)
  s <- suppressWarnings(stats::sd(x_clean, na.rm = na.rm))
  if (is.na(s) || !is.finite(s)) 0 else s
}

# Produce a short, stable column name for a gene: "{prefix}_{6-char hash}".
# The hash covers transformer name + input columns + params, so identical
# genes always get identical names (deduplication) and different genes
# almost certainly get different names (collision probability ~1/16M).
# Full human-readable details are available via gene_to_formula().
.gene_col_name <- function(gene, prefix) {
  h <- substr(
    digest::digest(list(gene$transformer_name, gene$input_cols, gene$params),
                   algo = "xxhash32"),
    1, 6
  )
  paste0(prefix, "_", h)
}

.to_numeric <- function(x) {
  if (is.null(x)) return(numeric(0))
  if (is.numeric(x)) return(as.numeric(x))
  suppressWarnings(as.numeric(as.character(x)))
}

.extract_numeric_matrix <- function(data, cols) {
  n_rows <- nrow(data)
  p <- length(cols)
  if (p == 0L) {
    return(matrix(numeric(0), nrow = n_rows, ncol = 0L))
  }
  out <- matrix(0.0, nrow = n_rows, ncol = p, dimnames = list(NULL, cols))
  if (n_rows == 0L) return(out)
  for (j in seq_len(p)) {
    raw_v <- data[[cols[j]]]
    if (is.double(raw_v) && !is.object(raw_v)) {
      out[, j] <- raw_v
    } else if (is.factor(raw_v) || is.integer(raw_v) || is.logical(raw_v)) {
      out[, j] <- as.double(raw_v)
    } else {
      out[, j] <- suppressWarnings(as.double(raw_v))
    }
  }
  out
}

# Single-allocation fused extraction, finite mean/SD calculation, mean imputation, and z-score scaling.
# Algebraically identical to matrix_impute_and_scale(.extract_numeric_matrix(data, cols), stats)
# while avoiding 6-8 intermediate N x P matrix allocations on 100k-1M row tables.
.fast_extract_and_scale <- function(data, cols, stats = NULL) {
  n_rows <- nrow(data)
  p <- length(cols)
  Z <- matrix(0.0, nrow = n_rows, ncol = p, dimnames = list(NULL, if (p > 0L) cols else NULL))
  if (p == 0L || n_rows == 0L) {
    return(list(X = Z, stats = stats, mu = numeric(0), sigma = numeric(0)))
  }

  if (!is.null(stats)) {
    mu <- if (!is.null(stats$mu)) stats$mu else stats$center
    sigma <- if (!is.null(stats$sigma)) stats$sigma else stats$scale
    if (!is.null(names(mu)) && all(cols %in% names(mu))) {
      mu <- mu[cols]
      sigma <- sigma[cols]
    }
    for (j in seq_len(p)) {
      raw_v <- data[[cols[j]]]
      v <- if (is.double(raw_v) && !is.object(raw_v)) {
        raw_v
      } else if (is.factor(raw_v) || is.integer(raw_v) || is.logical(raw_v)) {
        as.double(raw_v)
      } else {
        suppressWarnings(as.double(raw_v))
      }
      mu_j <- mu[j]
      if (is.na(mu_j) || !is.finite(mu_j)) mu_j <- 0.0
      sd_j <- sigma[j]
      if (is.na(sd_j) || !is.finite(sd_j) || sd_j == 0.0) sd_j <- 1.0
      inv_sd <- 1.0 / sd_j
      fin <- is.finite(v)
      if (all(fin)) {
        Z[, j] <- (v - mu_j) * inv_sd
      } else if (any(fin)) {
        Z[fin, j] <- (v[fin] - mu_j) * inv_sd
      }
    }
    return(list(X = Z, stats = stats, mu = mu, sigma = sigma))
  }

  mu <- numeric(p)
  sigma <- rep.int(1.0, p)
  names(mu) <- cols
  names(sigma) <- cols

  for (j in seq_len(p)) {
    raw_v <- data[[cols[j]]]
    v <- if (is.double(raw_v) && !is.object(raw_v)) {
      raw_v
    } else if (is.factor(raw_v) || is.integer(raw_v) || is.logical(raw_v)) {
      as.double(raw_v)
    } else {
      suppressWarnings(as.double(raw_v))
    }
    fin <- is.finite(v)
    if (all(fin)) {
      mu_j <- sum(v) / n_rows
      if (!is.finite(mu_j)) mu_j <- 0.0
      d <- v - mu_j
      sd_j <- if (n_rows > 1L) sqrt(sum(d * d) / (n_rows - 1.0)) else 1.0
      if (!is.finite(sd_j) || sd_j == 0.0) sd_j <- 1.0
      mu[j] <- mu_j
      sigma[j] <- sd_j
      Z[, j] <- d * (1.0 / sd_j)
    } else {
      n_fin <- sum(fin)
      if (n_fin > 0L) {
        vf <- v[fin]
        mu_j <- sum(vf) / n_fin
        if (!is.finite(mu_j)) mu_j <- 0.0
        d <- vf - mu_j
        sd_j <- if (n_fin > 1L) sqrt(sum(d * d) / (n_fin - 1.0)) else 1.0
        if (!is.finite(sd_j) || sd_j == 0.0) sd_j <- 1.0
        mu[j] <- mu_j
        sigma[j] <- sd_j
        Z[fin, j] <- d * (1.0 / sd_j)
      }
    }
  }

  computed_stats <- list(mu = mu, sigma = sigma)
  list(X = Z, stats = computed_stats, mu = mu, sigma = sigma)
}

# Fast multi-component prediction cache lookup:
# - On transient call-scoped caches (`apply_individual` / `predict`), uses O(1) column-pointer
#   addresses while pinning live SEXP references inside the cache entry so GC can never recycle
#   an address during the call. Skips matrix extraction, imputation, scaling, and XDR serialization.
# - On direct persistent `state$preds_cache` calls, hashes raw input columns before extraction/scaling.
.cached_multi_preds <- function(data, cols, state, compute_fn, extra_key = "", on_hit_fn = NULL) {
  pc <- if (is.list(state)) state$preds_cache else NULL
  if (is.null(pc) || !is.environment(pc)) {
    return(compute_fn())
  }
  raw_cols <- lapply(cols, function(cn) data[[cn]])
  if (isTRUE(attr(pc, "call_scoped", exact = TRUE))) {
    addrs <- vapply(raw_cols, data.table::address, character(1L))
    key <- paste0("ptr:", extra_key, nrow(data), ":", paste(addrs, collapse = ","))
    if (exists(key, envir = pc, inherits = FALSE)) {
      if (!is.null(on_hit_fn)) on_hit_fn(pc, key)
      return(get(key, envir = pc, inherits = FALSE)$preds)
    }
    preds <- compute_fn()
    assign(key, list(cols = raw_cols, preds = preds), envir = pc)
    return(preds)
  }
  key <- paste0("val:", extra_key, digest::digest(raw_cols, algo = "xxhash64"))
  if (exists(key, envir = pc, inherits = FALSE)) {
    if (!is.null(on_hit_fn)) on_hit_fn(pc, key)
    return(get(key, envir = pc, inherits = FALSE))
  }
  preds <- compute_fn()
  assign(key, preds, envir = pc)
  preds
}

.matrices_identical_values <- function(a, b) {
  !is.null(a) && !is.null(b) &&
    identical(dim(a), dim(b)) &&
    !anyNA(a) && !anyNA(b) &&
    identical(as.vector(a), as.vector(b))
}

.is_datetime_col <- function(x) {
  if (inherits(x, c("POSIXt", "Date"))) {
    return(TRUE)
  }
  if (is.character(x) || is.factor(x)) {
    vals <- as.character(x)
    vals <- vals[!is.na(vals) & vals != ""]
    if (length(vals) == 0) return(FALSE)
    sample_vals <- if (length(vals) > 100) with_seed(42L, sample(vals, 100)) else vals
    parsed <- tryCatch({
      as.POSIXct(sample_vals, tryFormats = c("%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%m/%d/%Y %H:%M", "%m/%d/%Y", "%Y/%m/%d %H:%M:%S", "%Y/%m/%d"))
    }, error = function(e) NULL)
    if (!is.null(parsed) && !all(is.na(parsed))) {
      return(mean(!is.na(parsed)) >= 0.7)
    }
  }
  FALSE
}

# --- CLUSTERING SCAFFOLD HELPERS ---

# Deduplicate finite numeric matrix rows and compute exact row-to-unique mapping.
.dedup_matrix_rows <- function(x) {
  n <- nrow(x)
  if (n <= 1L || ncol(x) == 0L) {
    return(list(x_unique = x, inv_idx = seq_len(n), has_dups = FALSE))
  }
  dt_x <- data.table::as.data.table(x)
  cols <- paste0("c", seq_len(ncol(dt_x)))
  data.table::setnames(dt_x, cols)
  dup <- duplicated(dt_x)
  if (!any(dup)) {
    return(list(x_unique = x, inv_idx = seq_len(n), has_dups = FALSE))
  }
  u_idx <- which(!dup)
  u_dt <- dt_x[u_idx]
  inv_idx <- u_dt[dt_x, on = cols, which = TRUE]
  if (length(inv_idx) != n || anyNA(inv_idx)) {
    return(list(x_unique = x, inv_idx = seq_len(n), has_dups = FALSE))
  }
  list(x_unique = x[u_idx, , drop = FALSE], inv_idx = inv_idx, has_dups = TRUE)
}

# Deduplicate rows and optionally downsample to max_clustering_size.
# Returns the processed matrix, or NULL if there are too few rows.
# When no downsampling occurs, attaches attr(..., "fit_inv_idx") mapping each
# original row of `x` to its row index in the returned unique matrix.
# `min_rows` is checked *after* deduplication AND after downsampling.
.cluster_prep_x <- function(x, min_rows = 6, verbose = FALSE, tag = "Fit") {
  t0 <- Sys.time()
  dd <- .dedup_matrix_rows(x)
  x_unique <- dd$x_unique
  fit_inv_idx <- dd$inv_idx
  if (verbose)
    message(sprintf("  [%s] Dedup: %d unique / %d rows. %.3f s",
                    tag, nrow(x_unique), nrow(x), as.numeric(difftime(Sys.time(), t0, units = "secs"))))

  if (nrow(x_unique) < min_rows) return(NULL)

  max_size <- getOption("evoFE.max_clustering_size", 5000)
  if (length(max_size) > 1) max_size <- max_size[1]
  if (!is.numeric(max_size) || is.null(max_size)) max_size <- 0
  if (max_size > 0 && nrow(x_unique) > max_size) {
    # Preserve the caller's RNG state
    old_seed <- if (exists(".Random.seed", envir = .GlobalEnv))
      get(".Random.seed", envir = .GlobalEnv) else NULL
    on.exit({
      if (!is.null(old_seed)) assign(".Random.seed", old_seed, envir = .GlobalEnv)
      else if (exists(".Random.seed", envir = .GlobalEnv)) rm(".Random.seed", envir = .GlobalEnv)
    }, add = TRUE)
    x_unique <- x_unique[sample(seq_len(nrow(x_unique)), max_size), , drop = FALSE]
    fit_inv_idx <- NULL
    if (verbose)
      message(sprintf("  [%s] Downsampled to %d rows. %.3f s",
                      tag, nrow(x_unique), as.numeric(difftime(Sys.time(), t0, units = "secs"))))
  }

  if (nrow(x_unique) < min_rows) return(NULL)
  if (!is.null(fit_inv_idx)) {
    attr(x_unique, "fit_inv_idx") <- fit_inv_idx
  }
  x_unique
}

# Shared dedup-aware manifold apply helper (used by UMAP, PaCMAP, CLARIS):
# 1. Exact fit-matrix fast path (including duplicate rows via state$fit_inv_idx)
# 2. Exact unique-matrix fast path
# 3. Deduplicated test-row transform (only unique rows passed to transform_fn)
.manifold_apply_dedup <- function(x, state, transform_fn, train_preds,
                                  verbose = FALSE, tag = "Manifold Apply") {
  index_preds <- function(p, idx) {
    if (is.matrix(p)) p[idx, , drop = FALSE] else p[idx]
  }
  pc <- state$preds_cache
  use_val_cache <- !is.null(pc) && is.environment(pc) && !isTRUE(attr(pc, "call_scoped", exact = TRUE))
  need_x_key <- use_val_cache || (!is.null(state$fit_x_key) && !is.null(state$fit_inv_idx) && nrow(x) == length(state$fit_inv_idx))
  x_key <- if (need_x_key) digest::digest(x, algo = "xxhash64") else NULL

  if (use_val_cache && exists(x_key, envir = pc, inherits = FALSE)) {
    return(get(x_key, envir = pc, inherits = FALSE))
  }

  preds <- NULL
  if (!is.null(x_key) && !is.null(state$fit_x_key) && !is.null(state$fit_inv_idx) &&
      nrow(x) == length(state$fit_inv_idx) && identical(x_key, state$fit_x_key)) {
    if (verbose) {
      message(sprintf("  [%s] (Fast Path): using cached training predictions (%d rows). 0.000 s", tag, nrow(x)))
    }
    preds <- index_preds(train_preds, state$fit_inv_idx)
  } else if (.matrices_identical_values(x, state$x_train)) {
    if (verbose) {
      message(sprintf("  [%s] (Fast Path): using cached training predictions. 0.000 s", tag))
    }
    preds <- train_preds
  } else {
    dd <- .dedup_matrix_rows(x)
    if (.matrices_identical_values(dd$x_unique, state$x_train)) {
      if (verbose) {
        message(sprintf("  [%s] (Fast Path): matched %d unique training rows for %d rows. 0.000 s",
                        tag, nrow(dd$x_unique), nrow(x)))
      }
      preds <- index_preds(train_preds, dd$inv_idx)
    } else {
      t0 <- Sys.time()
      u_preds <- transform_fn(dd$x_unique)
      preds <- if (isTRUE(dd$has_dups)) index_preds(u_preds, dd$inv_idx) else u_preds
      if (verbose) {
        if (isTRUE(dd$has_dups)) {
          message(sprintf("  [%s] Transform: %d unique / %d rows. %.3f s",
                          tag, nrow(dd$x_unique), nrow(x), as.numeric(difftime(Sys.time(), t0, units = "secs"))))
        } else {
          message(sprintf("  [%s] Transform: %d test rows. %.3f s",
                          tag, nrow(x), as.numeric(difftime(Sys.time(), t0, units = "secs"))))
        }
      }
    }
  }

  if (use_val_cache) {
    assign(x_key, preds, envir = pc)
  }
  preds
}

# Backward-compatible alias for existing callers/tests
.umap_apply_dedup <- .manifold_apply_dedup

# Cache-aware and dedup-aware KNN apply for clustering transformers.
# `get_preds(nearest_indices, state)` maps neighbour indices -> prediction vector.
# When x_test is identical to the training set, indices are the identity permutation.
.cluster_knn_apply <- function(x_test, state, get_preds, verbose = FALSE, tag = "Apply") {
  if (is.null(state) || !isTRUE(state$valid))
    return(rep(0, nrow(x_test)))

  x_train <- state$x_train
  pc <- state$preds_cache
  use_val_cache <- !is.null(pc) && is.environment(pc) && !isTRUE(attr(pc, "call_scoped", exact = TRUE))
  need_key <- use_val_cache || (!is.null(state$fit_x_key) && !is.null(state$fit_inv_idx) && nrow(x_test) == length(state$fit_inv_idx))
  key <- if (need_key) digest::digest(x_test, algo = "xxhash64") else NULL

  if (use_val_cache && exists(key, envir = pc, inherits = FALSE)) {
    return(get(key, envir = pc, inherits = FALSE))
  }

  run_knn_idx <- function(xq) {
    if (nrow(xq) == 0L) return(integer(0))
    idx <- tryCatch(
      quitefastmst::knn_euclid(x_train, k = 1L, Y = xq)$nn.index[, 1],
      error = function(e) {
        x_train_mat <- as.matrix(x_train)
        x_test_mat <- as.matrix(xq)
        if (!is.numeric(x_train_mat)) storage.mode(x_train_mat) <- "numeric"
        if (!is.numeric(x_test_mat)) storage.mode(x_test_mat) <- "numeric"

        if (nrow(x_test_mat) == 0L) return(integer(0))

        train_norms_sq <- rowSums(x_train_mat^2)
        n_test_m <- nrow(x_test_mat)
        block_sz <- 1024L
        if (n_test_m == 1L) {
          D_row <- as.vector(-2 * tcrossprod(x_test_mat, x_train_mat)) + train_norms_sq
          res <- which.min(D_row)
          if (length(res) == 0L) 1L else res
        } else {
          out_idx <- integer(n_test_m)
          for (s in seq.int(1L, n_test_m, by = block_sz)) {
            e <- min(n_test_m, s + block_sz - 1L)
            D_blk <- sweep(-2 * tcrossprod(x_test_mat[s:e, , drop = FALSE], x_train_mat), 2, train_norms_sq, "+")
            bad_r <- rowSums(!is.finite(D_blk)) == ncol(D_blk)
            if (any(!is.finite(D_blk))) D_blk[!is.finite(D_blk)] <- Inf
            idx_blk <- max.col(-D_blk, ties.method = "first")
            if (any(bad_r)) idx_blk[bad_r] <- 1L
            out_idx[s:e] <- idx_blk
          }
          out_idx
        }
      }
    )
    if (anyNA(idx)) idx[is.na(idx)] <- 1L
    idx
  }

  compute <- function() {
    if (!is.null(key) && !is.null(state$fit_x_key) && !is.null(state$fit_inv_idx) &&
        nrow(x_test) == length(state$fit_inv_idx) && identical(key, state$fit_x_key)) {
      if (verbose)
        message(sprintf("  [%s] KNN (Fast Path): using cached training predictions (%d rows). 0.000 s", tag, nrow(x_test)))
      get_preds(state$fit_inv_idx, state)
    } else if (.matrices_identical_values(x_test, x_train)) {
      if (verbose)
        message(sprintf("  [%s] KNN (Fast Path): using cached training predictions. 0.000 s", tag))
      get_preds(seq_len(nrow(x_train)), state)
    } else if (nrow(x_test) >= 64L) {
      t0 <- Sys.time()
      dd <- .dedup_matrix_rows(x_test)
      if (.matrices_identical_values(dd$x_unique, x_train)) {
        if (verbose)
          message(sprintf("  [%s] KNN (Fast Path): matched %d unique training rows. 0.000 s", tag, nrow(dd$x_unique)))
        get_preds(dd$inv_idx, state)
      } else {
        u_idx <- run_knn_idx(dd$x_unique)
        u_preds <- get_preds(u_idx, state)
        if (verbose)
          message(sprintf("  [%s] KNN: %d unique (%d total) test -> %d train rows. %.3f s",
                          tag, nrow(dd$x_unique), nrow(x_test), nrow(x_train),
                          as.numeric(difftime(Sys.time(), t0, units = "secs"))))
        if (isTRUE(dd$has_dups)) u_preds[dd$inv_idx] else u_preds
      }
    } else {
      t0 <- Sys.time()
      idx <- run_knn_idx(x_test)
      if (verbose)
        message(sprintf("  [%s] KNN: %d test -> %d train rows. %.3f s",
                        tag, nrow(x_test), nrow(x_train),
                        as.numeric(difftime(Sys.time(), t0, units = "secs"))))
      get_preds(idx, state)
    }
  }

  preds <- compute()
  if (use_val_cache) {
    assign(key, preds, envir = pc)
  }
  preds
}

#' Return discrete candidate grid for a transformer parameter
#' @keywords internal
#' @noRd
.transformer_discrete_param_space <- function(transformer_name, param_name) {
  switch(param_name,
    k = if (identical(transformer_name, "knn_target_encode")) c(3L, 5L, 10L, 25L) else 2:5,
    digits = if (identical(transformer_name, "round_transform")) c(0L, 1L, 2L, 3L) else c(1L, 2L, 3L, 4L),
    Q = 3:10,
    base = 2:10,
    num_bins = c(4L, 8L, 16L, 32L),
    component = if (identical(transformer_name, "datetime_cyclic")) {
      c("hour_sin", "hour_cos", "wday_sin", "wday_cos", "month_sin", "month_cos", "yday_sin", "yday_cos")
    } else {
      c("year", "month", "day", "hour", "day_of_week", "weekend")
    },
    p = c(0.5, 1 / 3, 2, 3),
    q = if (identical(transformer_name, "target_quantile_encode")) c(0.25, 0.5, 0.75) else c(0.25, 0.75),
    scale = c(0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0),
    phase = c(0, round(pi / 6, 4), round(pi / 4, 4), round(pi / 3, 4)),
    low_pct = c(0.01, 0.02, 0.05),
    high_pct = c(0.95, 0.98, 0.99),
    lambda = c(0.1, 1.0, 10.0, 100.0),
    degree = c(1L, 2L),
    smoothing = c(2, 5, 10, 25, 50, 200),
    mn_ratio = c(0.25, 0.5, 1.0),
    fp_ratio = c(1.0, 2.0, 4.0),
    embedder = c("pacmap", "umap", "hybrid"),
    estimate_k = c(FALSE, TRUE),
    swap_prob = c(0.10, 0.15, 0.25),
    NULL
  )
}

#' Sample initial parameters for a transformer
#' @keywords internal
#' @noRd
sample_transformer_params <- function(transformer_name, input_cols = character(0), num_class = NULL, data = NULL) {
  params <- list()
  if (transformer_name %in% c("pca", "truncated_svd", "umap", "pacmap")) {
    C <- max(2L, as.integer(round(log2(length(input_cols)))))
    params$comp_idx <- .sample_one(seq_len(C))
    if (transformer_name == "umap") {
      params$n_neighbors <- max(2L, stats::rpois(1, 15))
      params$dens_scale <- round(stats::runif(1, 0, 1), 2)
    } else if (transformer_name == "pacmap") {
      params$n_neighbors <- max(2L, stats::rpois(1, 10))
      params$mn_ratio <- .sample_one(.transformer_discrete_param_space("pacmap", "mn_ratio"))
      params$fp_ratio <- .sample_one(.transformer_discrete_param_space("pacmap", "fp_ratio"))
    }
  } else if (transformer_name == "dae_embed") {
    C <- max(2L, min(6L, as.integer(round(log2(max(2L, length(input_cols))))) + 1L)) + 1L
    params$comp_idx <- .sample_one(seq_len(C))
    params$swap_prob <- .sample_one(.transformer_discrete_param_space("dae_embed", "swap_prob"))
  } else if (transformer_name == "supervised_bgpca") {
    C <- max(1L, min(4L, as.integer(round(log2(max(2L, length(input_cols)))))))
    if (!is.null(num_class) && is.numeric(num_class) && num_class >= 2L) {
      C <- min(C, max(1L, as.integer(num_class) - 1L))
    }
    params$comp_idx <- .sample_one(seq_len(C))
  } else if (transformer_name %in% c("similarity_encode", "mca", "famd", "between_group_pca", "supervised_mca", "supervised_famd")) {
    params$comp_idx <- .sample_one(1:5)
  } else if (transformer_name == "minhash_encode") {
    params$comp_idx <- .sample_one(1:8)
  } else if (transformer_name == "gap_encode") {
    params$comp_idx <- .sample_one(1:4)
  } else if (transformer_name %in% c("datetime_cyclic", "datetime_extract")) {
    params$component <- .sample_one(.transformer_discrete_param_space(transformer_name, "component"))
  } else if (transformer_name %in% c("target_quantile_encode", "groupby_quantile")) {
    params$q <- .sample_one(.transformer_discrete_param_space(transformer_name, "q"))
    if (transformer_name == "target_quantile_encode") {
      params$smoothing <- 10
    }
  } else if (transformer_name == "feature_hash") {
    params$num_bins <- .sample_one(.transformer_discrete_param_space(transformer_name, "num_bins"))
    params$comp_idx <- .sample_one(seq_len(params$num_bins))
  } else if (transformer_name %in% c("genie_centroid_dist", "lumbermark_centroid_dist")) {
    params$k <- .sample_one(.transformer_discrete_param_space(transformer_name, "k"))
    params$comp_idx <- .sample_one(seq_len(params$k))
    if (transformer_name == "genie_centroid_dist") {
      params$gini_threshold <- round(stats::runif(1, 0.1, 0.9), 2)
    }
  } else if (transformer_name == "one_hot_encode") {
    if (!is.null(data) && length(input_cols) >= 1L && input_cols[1L] %in% names(data)) {
      k_obs <- length(unique(stats::na.omit(data[[input_cols[1L]]])))
      cands <- if (k_obs <= 2L) seq_len(max(1L, k_obs)) else c(seq_len(min(5L, k_obs)), 6L)
      params$comp_idx <- .sample_one(cands)
    } else {
      params$comp_idx <- .sample_one(1:6)
    }
  } else if (transformer_name == "genie") {
    params$k <- .sample_one(.transformer_discrete_param_space(transformer_name, "k"))
    params$gini_threshold <- round(stats::runif(1, 0.1, 0.9), 2)
  } else if (transformer_name == "umap_genie") {
    params$n_neighbors <- max(2L, stats::rpois(1, 15))
    params$dens_scale <- round(stats::runif(1, 0, 1), 2)
    params$k <- .sample_one(.transformer_discrete_param_space(transformer_name, "k"))
    params$gini_threshold <- round(stats::runif(1, 0.1, 0.9), 2)
  } else if (transformer_name == "umap_lumbermark") {
    params$n_neighbors <- max(2L, stats::rpois(1, 15))
    params$dens_scale <- round(stats::runif(1, 0, 1), 2)
    params$k <- .sample_one(.transformer_discrete_param_space(transformer_name, "k"))
  } else if (transformer_name == "pacmap_genie") {
    params$n_neighbors <- max(2L, stats::rpois(1, 10))
    params$mn_ratio <- .sample_one(.transformer_discrete_param_space(transformer_name, "mn_ratio"))
    params$fp_ratio <- .sample_one(.transformer_discrete_param_space(transformer_name, "fp_ratio"))
    params$k <- .sample_one(.transformer_discrete_param_space(transformer_name, "k"))
    params$gini_threshold <- round(stats::runif(1, 0.1, 0.9), 2)
  } else if (transformer_name == "pacmap_lumbermark") {
    params$n_neighbors <- max(2L, stats::rpois(1, 10))
    params$mn_ratio <- .sample_one(.transformer_discrete_param_space(transformer_name, "mn_ratio"))
    params$fp_ratio <- .sample_one(.transformer_discrete_param_space(transformer_name, "fp_ratio"))
    params$k <- .sample_one(.transformer_discrete_param_space(transformer_name, "k"))
  } else if (transformer_name %in% c("claris", "claris_score")) {
    params$k <- .sample_one(.transformer_discrete_param_space(transformer_name, "k"))
    params$estimate_k <- .sample_one(.transformer_discrete_param_space(transformer_name, "estimate_k"))
    params$embedder <- .sample_one(.transformer_discrete_param_space(transformer_name, "embedder"))
    params$n_neighbors <- max(5L, stats::rpois(1, 15))
    if (transformer_name == "claris_score") {
      params$comp_idx <- .sample_one(1:6)
    }
  } else if (transformer_name %in% c("lumbermark", "knn_target_encode")) {
    params$k <- .sample_one(.transformer_discrete_param_space(transformer_name, "k"))
  } else if (transformer_name %in% c("quantile_binning", "quantile_binning_cat")) {
    params$Q <- .sample_one(.transformer_discrete_param_space(transformer_name, "Q"))
  } else if (transformer_name %in% c("log_binning", "log_binning_cat")) {
    params$base <- .sample_one(.transformer_discrete_param_space(transformer_name, "base"))
  } else if (transformer_name %in% c("round_transform", "decimal_digit")) {
    params$digits <- .sample_one(.transformer_discrete_param_space(transformer_name, "digits"))
  } else if (transformer_name == "target_encode_multiclass") {
    if (!is.null(num_class) && is.numeric(num_class) && num_class >= 2L) {
      params$comp_idx <- .sample_one(seq_len(as.integer(num_class)))
    } else {
      params$comp_idx <- .sample_one(1:5)
    }
  } else if (transformer_name == "power") {
    params$p <- .sample_one(.transformer_discrete_param_space(transformer_name, "p"))
  } else if (transformer_name == "displaced_log") {
    params$displacement <- round(stats::runif(1, 10, 1000), 2)
  } else if (transformer_name == "fourier_basis") {
    params$comp_idx <- .sample_one(1:8)
    params$scale <- .sample_one(.transformer_discrete_param_space(transformer_name, "scale"))
    params$phase <- .sample_one(.transformer_discrete_param_space(transformer_name, "phase"))
  } else if (transformer_name == "smooth_clip") {
    params$low_pct <- .sample_one(.transformer_discrete_param_space(transformer_name, "low_pct"))
    params$high_pct <- .sample_one(.transformer_discrete_param_space(transformer_name, "high_pct"))
  } else if (transformer_name == "ridge_oof_encode") {
    params$lambda <- .sample_one(.transformer_discrete_param_space(transformer_name, "lambda"))
    params$degree <- .sample_one(.transformer_discrete_param_space(transformer_name, "degree"))
  } else if (transformer_name == "lgb_oof_encode") {
    params$max_depth <- 3L
    params$nrounds <- 40L
  } else if (transformer_name %in% c(
    "target_encode",
    "cat_interaction_target_encode",
    "numeric_target_encode",
    "pair_target_encode"
  )) {
    params$smoothing <- 10
  }
  params
}

#' Mutate a single parameter value for a gene
#' @keywords internal
#' @noRd
mutate_transformer_param <- function(gene, param_name) {
  old_val <- gene$params[[param_name]]
  t_name <- if (!is.null(gene$transformer_name)) gene$transformer_name else gene$op
  if (param_name == "comp_idx") {
    return(old_val)
  }
  if (param_name == "gini_threshold") {
    return(round(stats::runif(1, 0.1, 0.9), 2))
  }
  if (param_name == "displacement") {
    return(round(stats::runif(1, 10, 1000), 2))
  }
  if (param_name == "dens_scale") {
    return(round(stats::runif(1, 0, 1), 2))
  }
  if (param_name == "n_neighbors") {
    is_pacmap <- !is.null(t_name) && grepl("^pacmap", t_name)
    is_claris <- !is.null(t_name) && t_name %in% c("claris", "claris_score")
    lambda_nn <- if (is_pacmap) 10 else 15
    min_nn <- if (is_claris) 5L else 2L
    new_val <- max(min_nn, stats::rpois(1, lambda_nn))
    attempts <- 0L
    while (identical(new_val, old_val) && attempts < 5L) {
      new_val <- max(min_nn, stats::rpois(1, lambda_nn))
      attempts <- attempts + 1L
    }
    return(new_val)
  }
  grid <- .transformer_discrete_param_space(t_name, param_name)
  if (!is.null(grid)) {
    candidates <- setdiff(grid, old_val)
    return(if (length(candidates) > 0L) .sample_one(candidates) else old_val)
  }
  old_val
}

#' Compute maximum input column count for a transformer
#' @keywords internal
#' @noRd
transformer_max_cols <- function(transformer_name, n_avail, is_multi = TRUE, current_len = 1L, mode = c("add", "modify")) {
  mode <- match.arg(mode)
  if (!is_multi) return(current_len)
  if (transformer_name %in% c("add", "multiply", "row_min", "row_max", "row_sd", "row_na_count", "row_zero_count", "row_skew", "relative_rating", "geometric_mean", "harmonic_mean", "pythagorean_imbalance", "ridge_oof_encode", "lgb_oof_encode")) {
    min(5L, n_avail)
  } else if (transformer_name %in% c("concat", "knn_target_encode")) {
    min(3L, n_avail)
  } else if (transformer_name %in% c("famd", "supervised_famd")) {
    min(8L, n_avail)
  } else if (transformer_name == "between_group_pca") {
    min(6L, n_avail)
  } else {
    max(2L, as.integer(floor((1 - exp(-1)) * n_avail)))
  }
}

#' Filter candidate transformer names for task compatibility
#' @keywords internal
#' @noRd
filter_transformers_for_task <- function(allowed_t, task = "classification") {
  if (task == "multiclass") {
    allowed_t <- setdiff(
      allowed_t,
      c(
        "target_encode", "pooled_target_encode", "target_quantile_encode",
        "cat_interaction_target_encode", "numeric_target_encode", "pair_target_encode",
        "target_sd_encode", "knn_target_encode", "ridge_oof_encode", "lgb_oof_encode", "woe_encode"
      )
    )
  } else if (task == "regression") {
    allowed_t <- setdiff(allowed_t, c("target_encode_multiclass", "woe_encode"))
  } else {
    allowed_t <- setdiff(allowed_t, "target_encode_multiclass")
  }
  allowed_t
}
