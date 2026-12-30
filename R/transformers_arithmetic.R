# Arithmetic transformers: safe logs, powers, ratios of numeric columns.
# Split out of transformers.R; loaded after it (alphabetical file order).

.as_double_col <- function(v) {
  if (is.double(v) && !is.object(v)) v else as.double(v)
}

evo_transformers$log <- create_transformer(
  name = "log",
  type = "unary",
  input_type = "numeric",
  apply_func = function(data, gene, state = NULL) {
    input_cols <- gene$input_cols
    x <- data[[input_cols[1]]]
    # Use log1p of absolute value to handle zero and negative numbers
    log1p(abs(x))
  },
  name_generator = function(gene) .gene_col_name(gene, "log")
)

evo_transformers$sqrt <- create_transformer(
  name = "sqrt",
  type = "unary",
  input_type = "numeric",
  apply_func = function(data, gene, state = NULL) {
    input_cols <- gene$input_cols
    x <- data[[input_cols[1]]]
    sqrt(abs(x))
  },
  name_generator = function(gene) .gene_col_name(gene, "sqrt")
)

evo_transformers$reciprocal <- create_transformer(
  name = "reciprocal",
  type = "unary",
  input_type = "numeric",
  apply_func = function(data, gene, state = NULL) {
    x <- .as_double_col(data[[gene$input_cols[1]]])
    res <- 1.0 / x
    zero <- !is.na(x) & (x == 0.0)
    if (any(zero)) res[zero] <- 0.0
    res
  },
  name_generator = function(gene) .gene_col_name(gene, "rec")
)

# --- STATELESS BINARY TRANSFORMERS ---

evo_transformers$add <- create_transformer(
  name = "add",
  type = "multivariate",
  input_type = "numeric",
  apply_func = function(data, gene, state = NULL) {
    input_cols <- gene$input_cols
    Reduce(`+`, lapply(input_cols, function(c) .as_double_col(data[[c]])))
  },
  name_generator = function(gene) .gene_col_name(gene, "add"),
  allow_replace = TRUE
)

evo_transformers$subtract <- create_transformer(
  name = "subtract",
  type = "binary",
  input_type = "numeric",
  apply_func = function(data, gene, state = NULL) {
    input_cols <- gene$input_cols
    .as_double_col(data[[input_cols[1]]]) - .as_double_col(data[[input_cols[2]]])
  },
  name_generator = function(gene) .gene_col_name(gene, "sub")
)

evo_transformers$multiply <- create_transformer(
  name = "multiply",
  type = "multivariate",
  input_type = "numeric",
  apply_func = function(data, gene, state = NULL) {
    input_cols <- gene$input_cols
    Reduce(`*`, lapply(input_cols, function(c) .as_double_col(data[[c]])))
  },
  name_generator = function(gene) .gene_col_name(gene, "mul"),
  allow_replace = TRUE
)

evo_transformers$divide <- create_transformer(
  name = "divide",
  type = "binary",
  input_type = "numeric",
  apply_func = function(data, gene, state = NULL) {
    input_cols <- gene$input_cols
    x <- .as_double_col(data[[input_cols[1]]])
    y <- .as_double_col(data[[input_cols[2]]])
    res <- x / y
    zero <- !is.na(y) & (y == 0.0)
    if (any(zero)) res[zero] <- 0.0
    res
  },
  name_generator = function(gene) .gene_col_name(gene, "div")
)

# Normalized Difference
evo_transformers$normalized_difference <- create_transformer(
  name = "normalized_difference",
  type = "binary",
  input_type = "numeric",
  apply_func = function(data, gene, state = NULL) {
    input_cols <- gene$input_cols
    a <- data[[input_cols[1]]]
    b <- data[[input_cols[2]]]
    res <- (a - b) / (abs(a) + abs(b) + 1e-8)
    res[!is.finite(res)] <- 0
    res
  },
  name_generator = function(gene) .gene_col_name(gene, "nd")
)

# Log Ratio
evo_transformers$log_ratio <- create_transformer(
  name = "log_ratio",
  type = "binary",
  input_type = "numeric",
  apply_func = function(data, gene, state = NULL) {
    input_cols <- gene$input_cols
    a <- data[[input_cols[1]]]
    b <- data[[input_cols[2]]]
    log1p(abs(a)) - log1p(abs(b))
  },
  name_generator = function(gene) .gene_col_name(gene, "lr")
)

# Power
evo_transformers$power <- create_transformer(
  name = "power",
  type = "unary",
  input_type = "numeric",
  apply_func = function(data, gene, state = NULL) {
    x <- data[[gene$input_cols[1]]]
    p <- if (!is.null(gene$params$p)) gene$params$p else 2
    # Use signed power to handle negatives: sign(x) * |x|^p
    res <- sign(x) * abs(x)^p
    res[!is.finite(res)] <- 0
    res
  },
  name_generator = function(gene) .gene_col_name(gene, "pow")
)

# Displaced Log Transform
evo_transformers$displaced_log <- create_transformer(
  name = "displaced_log",
  type = "unary",
  input_type = "numeric",
  apply_func = function(data, gene, state = NULL) {
    x <- data[[gene$input_cols[1]]]
    displacement <- if (!is.null(gene$params$displacement)) gene$params$displacement else 100
    res <- log1p(abs(x + displacement))
    res[!is.finite(res)] <- 0
    res
  },
  name_generator = function(gene) .gene_col_name(gene, "dlog")
)

# Internal helpers for median/IQR standardization and smooth quantile clip bounds
.fit_robust_center_scale <- function(x) {
  x_clean <- x[!is.na(x) & is.finite(x)]
  if (length(x_clean) == 0L) return(list(center = 0.0, scale = 1.0))
  med <- stats::median(x_clean)
  qs <- stats::quantile(x_clean, probs = c(0.25, 0.75), names = FALSE, na.rm = TRUE)
  iqr_val <- qs[2] - qs[1]
  scale_val <- if (is.finite(iqr_val) && iqr_val > 1e-8) {
    iqr_val
  } else {
    sd_val <- stats::sd(x_clean)
    if (is.finite(sd_val) && sd_val > 1e-8) sd_val else 1.0
  }
  list(center = med, scale = scale_val)
}

.fit_smooth_clip_bounds <- function(x, low_p = 0.01, high_p = 0.99) {
  x_clean <- x[!is.na(x) & is.finite(x)]
  if (length(x_clean) == 0L) return(list(q_low = 0.0, q_high = 0.0, margin = 1.0))
  qs <- stats::quantile(x_clean, probs = c(low_p, high_p), names = FALSE, na.rm = TRUE)
  q_low <- qs[1]
  q_high <- qs[2]
  margin <- if (q_high > q_low) (q_high - q_low) * 0.1 else 1.0
  if (!is.finite(margin) || margin < 1e-8) margin <- 1.0
  list(q_low = q_low, q_high = q_high, margin = margin)
}

# Fourier Basis (Multi-component harmonic expansion with data-adaptive scale and phase)
evo_transformers$fourier_basis <- create_transformer(
  name = "fourier_basis",
  type = "unary",
  input_type = "numeric",
  fit_func = function(data, gene, target_col = NULL) {
    .fit_robust_center_scale(as.numeric(data[[gene$input_cols[1]]]))
  },
  apply_func = function(data, gene, state = NULL) {
    x <- as.numeric(data[[gene$input_cols[1]]])
    scale <- if (!is.null(gene$params[["scale"]])) gene$params[["scale"]] else 1.0
    phase <- if (!is.null(gene$params[["phase"]])) gene$params[["phase"]] else 0.0
    comp_idx <- if (!is.null(gene$params[["comp_idx"]])) as.integer(gene$params[["comp_idx"]]) else 1L

    # Dyadic harmonic order k = 2^(h - 1) where h = 1, 2, ... (1, 2, 4, 8, ...)
    h <- (comp_idx + 1L) %/% 2L
    k <- as.numeric(2L^(h - 1L))
    is_cos <- (comp_idx %% 2L == 0L)

    # Normalize x using state if fitted (data-adaptive); otherwise use raw x
    arg <- if (!is.null(state) && !is.null(state$scale) && is.finite(state$scale) && state$scale > 1e-8) {
      center <- if (!is.null(state$center) && is.finite(state$center)) state$center else 0.0
      2 * pi * k * scale * ((x - center) / state$scale) + phase
    } else {
      k * scale * x + phase
    }
    res <- if (is_cos) {
      suppressWarnings(cos(arg))
    } else {
      suppressWarnings(sin(arg))
    }
    res[!is.finite(res)] <- 0
    res
  },
  name_generator = function(gene) .gene_col_name(gene, "fbr")
)

# Robust Scale (Median/IQR standardization)
evo_transformers$robust_scale <- create_transformer(
  name = "robust_scale",
  type = "unary",
  input_type = "numeric",
  fit_func = function(data, gene, target_col = NULL) {
    .fit_robust_center_scale(as.numeric(data[[gene$input_cols[1]]]))
  },
  apply_func = function(data, gene, state = NULL) {
    x <- as.numeric(data[[gene$input_cols[1]]])
    if (is.null(state) || is.null(state$center) || is.null(state$scale)) {
      state <- .fit_robust_center_scale(x)
    }
    res <- (x - state$center) / state$scale
    res[!is.finite(res)] <- 0
    res
  },
  name_generator = function(gene) .gene_col_name(gene, "rsc")
)

# Smooth Clip (Soft outlier dampening via hyperbolic tangent)
evo_transformers$smooth_clip <- create_transformer(
  name = "smooth_clip",
  type = "unary",
  input_type = "numeric",
  fit_func = function(data, gene, target_col = NULL) {
    low_p <- if (!is.null(gene$params$low_pct)) gene$params$low_pct else 0.01
    high_p <- if (!is.null(gene$params$high_pct)) gene$params$high_pct else 0.99
    .fit_smooth_clip_bounds(as.numeric(data[[gene$input_cols[1]]]), low_p = low_p, high_p = high_p)
  },
  apply_func = function(data, gene, state = NULL) {
    x <- as.numeric(data[[gene$input_cols[1]]])
    if (is.null(state) || is.null(state$q_low) || is.null(state$q_high) || is.null(state$margin)) {
      low_p <- if (!is.null(gene$params$low_pct)) gene$params$low_pct else 0.01
      high_p <- if (!is.null(gene$params$high_pct)) gene$params$high_pct else 0.99
      state <- .fit_smooth_clip_bounds(x, low_p = low_p, high_p = high_p)
    }
    q_low <- state$q_low
    q_high <- state$q_high
    margin <- state$margin
    res <- x
    above <- !is.na(x) & x > q_high
    below <- !is.na(x) & x < q_low
    if (any(above)) {
      res[above] <- q_high + margin * tanh((x[above] - q_high) / margin)
    }
    if (any(below)) {
      res[below] <- q_low + margin * tanh((x[below] - q_low) / margin)
    }
    res[!is.finite(res)] <- 0
    res
  },
  name_generator = function(gene) .gene_col_name(gene, "scl")
)

# Yeo-Johnson Power Transformation (C++ Brent MLE fit + standardized single-pass apply)
evo_transformers$yeo_johnson <- create_transformer(
  name = "yeo_johnson",
  type = "unary",
  input_type = "numeric",
  fit_func = function(data, gene, target_col = NULL) {
    x <- as.numeric(data[[gene$input_cols[1]]])
    rcpp_fit_yeo_johnson(x)
  },
  apply_func = function(data, gene, state = NULL) {
    x <- as.numeric(data[[gene$input_cols[1]]])
    if (is.null(state) || is.null(state$lambda)) {
      state <- rcpp_fit_yeo_johnson(x)
    }
    rcpp_apply_yeo_johnson(x, state$lambda, state$mean, state$sd, threads = default_threads())
  },
  name_generator = function(gene) .gene_col_name(gene, "yj")
)

# Shifted Box-Cox Power Transformation (C++ Brent MLE fit + standardized single-pass apply)
evo_transformers$box_cox <- create_transformer(
  name = "box_cox",
  type = "unary",
  input_type = "numeric",
  fit_func = function(data, gene, target_col = NULL) {
    x <- as.numeric(data[[gene$input_cols[1]]])
    rcpp_fit_box_cox(x)
  },
  apply_func = function(data, gene, state = NULL) {
    x <- as.numeric(data[[gene$input_cols[1]]])
    if (is.null(state) || is.null(state$lambda)) {
      state <- rcpp_fit_box_cox(x)
    }
    rcpp_apply_box_cox(x, state$lambda, state$shift, state$mean, state$sd, threads = default_threads())
  },
  name_generator = function(gene) .gene_col_name(gene, "bc")
)

# --- FUSED MULTIVARIATE PYTHAGOREAN & ROW-WISE TRANSFORMERS ---

evo_transformers$row_min <- create_transformer(
  name = "row_min",
  type = "multivariate",
  input_type = "numeric",
  apply_func = function(data, gene, state = NULL) {
    cols_list <- lapply(gene$input_cols, function(c) .as_double_col(data[[c]]))
    rcpp_fused_row_min(cols_list, threads = default_threads())
  },
  name_generator = function(gene) .gene_col_name(gene, "rmin"),
  allow_replace = FALSE
)

evo_transformers$row_max <- create_transformer(
  name = "row_max",
  type = "multivariate",
  input_type = "numeric",
  apply_func = function(data, gene, state = NULL) {
    cols_list <- lapply(gene$input_cols, function(c) .as_double_col(data[[c]]))
    rcpp_fused_row_max(cols_list, threads = default_threads())
  },
  name_generator = function(gene) .gene_col_name(gene, "rmax"),
  allow_replace = FALSE
)

evo_transformers$row_zero_count <- create_transformer(
  name = "row_zero_count",
  type = "multivariate",
  input_type = "numeric",
  apply_func = function(data, gene, state = NULL) {
    cols_list <- lapply(gene$input_cols, function(c) .as_double_col(data[[c]]))
    rcpp_fused_row_zero_count(cols_list, threads = default_threads())
  },
  name_generator = function(gene) .gene_col_name(gene, "rzero"),
  allow_replace = FALSE
)

evo_transformers$row_skew <- create_transformer(
  name = "row_skew",
  type = "multivariate",
  input_type = "numeric",
  apply_func = function(data, gene, state = NULL) {
    cols_list <- lapply(gene$input_cols, function(c) .as_double_col(data[[c]]))
    rcpp_fused_row_skew(cols_list, threads = default_threads())
  },
  name_generator = function(gene) .gene_col_name(gene, "rskew"),
  allow_replace = FALSE
)

evo_transformers$relative_rating <- create_transformer(
  name = "relative_rating",
  type = "multivariate",
  input_type = "numeric",
  apply_func = function(data, gene, state = NULL) {
    cols_list <- lapply(gene$input_cols, function(c) .as_double_col(data[[c]]))
    rcpp_fused_relative_rating(cols_list, threads = default_threads())
  },
  name_generator = function(gene) .gene_col_name(gene, "rel"),
  allow_replace = FALSE
)

evo_transformers$geometric_mean <- create_transformer(
  name = "geometric_mean",
  type = "multivariate",
  input_type = "numeric",
  apply_func = function(data, gene, state = NULL) {
    cols_list <- lapply(gene$input_cols, function(c) .as_double_col(data[[c]]))
    rcpp_fused_geometric_mean(cols_list, eps = 1e-6, threads = default_threads())
  },
  name_generator = function(gene) .gene_col_name(gene, "gmean"),
  allow_replace = FALSE
)

evo_transformers$harmonic_mean <- create_transformer(
  name = "harmonic_mean",
  type = "multivariate",
  input_type = "numeric",
  apply_func = function(data, gene, state = NULL) {
    cols_list <- lapply(gene$input_cols, function(c) .as_double_col(data[[c]]))
    rcpp_fused_harmonic_mean(cols_list, eps = 1e-6, threads = default_threads())
  },
  name_generator = function(gene) .gene_col_name(gene, "hmean"),
  allow_replace = FALSE
)

evo_transformers$pythagorean_imbalance <- create_transformer(
  name = "pythagorean_imbalance",
  type = "multivariate",
  input_type = "numeric",
  apply_func = function(data, gene, state = NULL) {
    cols_list <- lapply(gene$input_cols, function(c) .as_double_col(data[[c]]))
    rcpp_fused_pythagorean_imbalance(cols_list, eps = 1e-6, threads = default_threads())
  },
  name_generator = function(gene) .gene_col_name(gene, "pimb"),
  allow_replace = FALSE
)

evo_transformers$row_sd <- create_transformer(
  name = "row_sd",
  type = "multivariate",
  input_type = "numeric",
  apply_func = function(data, gene, state = NULL) {
    n_rows <- nrow(data)
    if (n_rows == 0L) return(numeric(0))
    if (length(gene$input_cols) < 2L) return(rep(0.0, n_rows))
    cols_list <- lapply(gene$input_cols, function(c) .as_double_col(data[[c]]))
    rcpp_fused_row_sd(cols_list, threads = default_threads())
  },
  name_generator = function(gene) .gene_col_name(gene, "rsd"),
  allow_replace = FALSE
)

evo_transformers$row_na_count <- create_transformer(
  name = "row_na_count",
  type = "multivariate",
  input_type = "numeric",
  apply_func = function(data, gene, state = NULL) {
    n_rows <- nrow(data)
    if (n_rows == 0L || length(gene$input_cols) == 0L) return(rep(0.0, n_rows))
    res <- integer(n_rows)
    for (c in gene$input_cols) {
      raw_v <- data[[c]]
      if (is.double(raw_v)) {
        res <- res + !is.finite(raw_v)
      } else if (is.integer(raw_v) || is.logical(raw_v)) {
        res <- res + is.na(raw_v)
      } else {
        v <- suppressWarnings(as.double(raw_v))
        res <- res + !is.finite(v)
      }
    }
    as.double(res)
  },
  name_generator = function(gene) .gene_col_name(gene, "rnac"),
  allow_replace = FALSE
)

evo_transformers$signed_log <- create_transformer(
  name = "signed_log",
  type = "unary",
  input_type = "numeric",
  apply_func = function(data, gene, state = NULL) {
    x <- as.numeric(data[[gene$input_cols[1]]])
    sign(x) * log1p(abs(x))
  },
  name_generator = function(gene) .gene_col_name(gene, "slog")
)

evo_transformers$is_na <- create_transformer(
  name = "is_na",
  type = "unary",
  input_type = "any",
  output_type = "numeric",
  apply_func = function(data, gene, state = NULL) {
    v <- data[[gene$input_cols[1]]]
    as.numeric(if (is.numeric(v)) !is.finite(v) else is.na(v))
  },
  name_generator = function(gene) .gene_col_name(gene, "isna")
)

