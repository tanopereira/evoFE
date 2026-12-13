# Binning & rank transformers: quantile/log binning, ECDF ranks.
# Split out of transformers.R; loaded after it (alphabetical file order).

.fit_quantile_boundaries <- function(raw_x, Q) {
  x_num <- suppressWarnings(as.numeric(raw_x))
  x_fin <- x_num[is.finite(x_num)]
  if (length(x_fin) == 0L) return(numeric(0))
  boundaries <- tryCatch({
    stats::quantile(x_fin, probs = seq(0, 1, length.out = Q + 1), na.rm = TRUE, names = FALSE)
  }, error = function(e) {
    numeric(0)
  })
  unique(boundaries[is.finite(boundaries)])
}

.apply_quantile_boundaries <- function(raw_x, boundaries) {
  n <- length(raw_x)
  if (n == 0L) return(integer(0))
  if (length(boundaries) <= 1L) return(rep.int(1L, n))
  x_num <- if (is.numeric(raw_x)) as.numeric(raw_x) else suppressWarnings(as.numeric(raw_x))
  res <- integer(n)
  fin <- is.finite(x_num)
  if (any(fin)) {
    res[fin] <- findInterval(x_num[fin], boundaries, all.inside = TRUE)
  }
  as.integer(res)
}

evo_transformers$quantile_binning <- create_transformer(
  name = "quantile_binning",
  type = "unary",
  input_type = "numeric",
  fit_func = function(data, gene, target_col = NULL) {
    Q <- if (!is.null(gene$params$Q)) gene$params$Q else 5
    list(boundaries = .fit_quantile_boundaries(data[[gene$input_cols[1]]], Q))
  },
  apply_func = function(data, gene, state = NULL) {
    if (is.null(state) || is.null(state$boundaries)) return(rep(0L, nrow(data)))
    .apply_quantile_boundaries(data[[gene$input_cols[1]]], state$boundaries)
  },
  name_generator = function(gene) .gene_col_name(gene, "qb")
)

# Log Binning
evo_transformers$log_binning <- create_transformer(
  name = "log_binning",
  type = "unary",
  input_type = "numeric",
  apply_func = function(data, gene, state = NULL) {
    x <- as.numeric(data[[gene$input_cols[1]]])
    base <- if (!is.null(gene$params$base)) gene$params$base else 2
    res <- floor(log1p(abs(x)) / log(base))
    res[!is.finite(res)] <- 0
    as.integer(res)
  },
  name_generator = function(gene) .gene_col_name(gene, "lb")
)

# Quantile Binning (Categorical)
evo_transformers$quantile_binning_cat <- create_transformer(
  name = "quantile_binning_cat",
  type = "unary",
  input_type = "numeric",
  output_type = "categorical",
  fit_func = function(data, gene, target_col = NULL) {
    Q <- if (!is.null(gene$params$Q)) gene$params$Q else 5
    list(boundaries = .fit_quantile_boundaries(data[[gene$input_cols[1]]], Q))
  },
  apply_func = function(data, gene, state = NULL) {
    if (is.null(state) || is.null(state$boundaries)) return(rep(1L, nrow(data)))
    .apply_quantile_boundaries(data[[gene$input_cols[1]]], state$boundaries)
  },
  name_generator = function(gene) .gene_col_name(gene, "qbc")
)

# Log Binning (Categorical)
evo_transformers$log_binning_cat <- create_transformer(
  name = "log_binning_cat",
  type = "unary",
  input_type = "numeric",
  output_type = "categorical",
  apply_func = function(data, gene, state = NULL) {
    x <- as.numeric(data[[gene$input_cols[1]]])
    base <- if (!is.null(gene$params$base)) gene$params$base else 2
    res <- floor(log1p(abs(x)) / log(base))
    res[!is.finite(res)] <- 0
    as.integer(res)
  },
  name_generator = function(gene) .gene_col_name(gene, "lbc")
)

# Rank Transform
evo_transformers$rank_transform <- create_transformer(
  name = "rank_transform",
  type = "unary",
  input_type = "numeric",
  fit_func = function(data, gene, target_col = NULL) {
    x <- data[[gene$input_cols[1]]]
    knots <- .extract_sorted_knots(as.numeric(x), max_knots = 4096L)
    if (length(knots) == 0L) return(list(knots = numeric(0)))
    list(knots = knots)
  },
  apply_func = function(data, gene, state = NULL) {
    x <- as.numeric(data[[gene$input_cols[1]]])
    if (!is.null(state) && !is.null(state$knots) && length(state$knots) > 0L) {
      return(.eval_midrank_knots(x, state$knots))
    }
    if (!is.null(state) && !is.null(state$ecdf_fn)) {
      res <- state$ecdf_fn(x)
      res[!is.finite(res)] <- 0.5
      return(res)
    }
    # Fallback: within-batch rank scaled to [0, 1]
    n <- length(x)
    if (n == 0L) return(numeric(0))
    r <- rank(x, ties.method = "average", na.last = "keep")
    r[is.na(r)] <- 0.5 * n
    r / n
  },
  name_generator = function(gene) .gene_col_name(gene, "rnk")
)

# Round Transform (discretization onto decimal grid)
evo_transformers$round_transform <- create_transformer(
  name = "round_transform",
  type = "unary",
  input_type = "numeric",
  output_type = "numeric",
  apply_func = function(data, gene, state = NULL) {
    x <- as.numeric(data[[gene$input_cols[1]]])
    d <- if (!is.null(gene$params$digits)) as.integer(gene$params$digits) else 1L
    round(x, digits = d)
  },
  name_generator = function(gene) .gene_col_name(gene, "rnd")
)

# Decimal Digit Extraction (extracts d-th digit after decimal point)
evo_transformers$decimal_digit <- create_transformer(
  name = "decimal_digit",
  type = "unary",
  input_type = "numeric",
  output_type = "numeric",
  apply_func = function(data, gene, state = NULL) {
    ax <- abs(as.numeric(data[[gene$input_cols[1]]]))
    d <- if (!is.null(gene$params$digits)) as.integer(gene$params$digits) else 1L
    mult <- 10^d
    fin <- is.finite(ax)
    res <- rep(NA_real_, length(ax))
    if (any(fin)) {
      af <- ax[fin]
      frac <- af - floor(af)
      tol <- pmin(1e-4, pmax(1e-12, af * 1e-14) * mult)
      res[fin] <- floor(frac * mult + tol) %% 10
    }
    res
  },
  name_generator = function(gene) .gene_col_name(gene, "ddig")
)

# Fractional Part Extraction (|x| - floor(|x|), preserving NA)
evo_transformers$frac_part <- create_transformer(
  name = "frac_part",
  type = "unary",
  input_type = "numeric",
  output_type = "numeric",
  apply_func = function(data, gene, state = NULL) {
    x <- as.numeric(data[[gene$input_cols[1]]])
    fin <- is.finite(x)
    res <- rep(NA_real_, length(x))
    if (any(fin)) {
      ax <- abs(x[fin])
      res[fin] <- ax - floor(ax)
    }
    res
  },
  name_generator = function(gene) .gene_col_name(gene, "frac")
)
