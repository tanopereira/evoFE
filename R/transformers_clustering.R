# Graph & clustering transformers: MST scores, Genie/Lumbermark/deadwood.
# Split out of transformers.R; loaded after it (alphabetical file order).

.extract_cluster_test_matrix <- function(data, cols, state = NULL) {
  if (!is.null(state) && !is.null(state$mu) && !is.null(state$sigma)) {
    return(.fast_extract_and_scale(data, cols, stats = state)$X)
  }
  x_test <- .extract_numeric_matrix(data, cols)
  x_test[!is.finite(x_test)] <- 0
  x_test
}

# Fast matrix-multiply Euclidean centroid distance calculation (1 N x k allocation instead of k N x P sweeps)
.compute_centroid_dists_fast <- function(x_test, centroids) {
  n_rows <- nrow(x_test)
  k <- length(centroids)
  if (n_rows == 0L) return(replicate(k, numeric(0), simplify = FALSE))
  C_mat <- do.call(cbind, centroids)
  storage.mode(C_mat) <- "double"
  x_sq <- rowSums(x_test * x_test)
  c_sq <- colSums(C_mat * C_mat)
  # D2[i, j] = ||x_i - c_j||^2 = ||x_i||^2 + ||c_j||^2 - 2 <x_i, c_j>
  D2 <- -2.0 * (x_test %*% C_mat) + x_sq + rep(c_sq, each = n_rows)
  # Exact numerical fallback near 0 where catastrophic cancellation could occur
  near_zero <- D2 < 1e-10
  if (any(near_zero)) {
    D2[D2 < 0.0] <- 0.0
  }
  D <- sqrt(D2)
  lapply(seq_len(k), function(j) as.numeric(D[, j]))
}

evo_transformers$mst_score <- create_transformer(
  name = "mst_score",
  type = "multivariate",
  input_type = "numeric",
  fit_func = function(data, gene, target_col = NULL) {
    if (length(gene$input_cols) < 2) return(list(x_train = NULL, scores = NULL, valid = FALSE))
    sc <- .fast_extract_and_scale(data, gene$input_cols)
    x <- sc$X
    verbose <- is_verbose()
    tryCatch({
      if (!requireNamespace("quitefastmst", quietly = TRUE)) stop("quitefastmst package is not available")
      x_s <- .cluster_prep_x(x, min_rows = 6, verbose = verbose, tag = "MST Fit")
      if (is.null(x_s)) return(list(x_train = NULL, scores = NULL, valid = FALSE))
      fit_inv_idx <- attr(x_s, "fit_inv_idx", exact = TRUE)
      attr(x_s, "fit_inv_idx") <- NULL
      fit_x_key <- if (!is.null(fit_inv_idx)) digest::digest(x, algo = "xxhash64") else NULL
      t0 <- Sys.time()
      res_mst <- quitefastmst::mst_euclid(x_s)
      if (verbose) message(sprintf("  [MST Fit] mst_euclid on %d rows. %.3f s", nrow(x_s), as.numeric(difftime(Sys.time(), t0, units = "secs"))))
      dt_edges <- data.table::data.table(
        node = c(res_mst$mst.index[, 1], res_mst$mst.index[, 2]),
        dist = c(res_mst$mst.dist, res_mst$mst.dist)
      )
      scores <- dt_edges[, .(score = max(dist)), by = node][order(node)]$score
      list(
        x_train = x_s,
        scores = as.numeric(scores),
        mu = sc$mu,
        sigma = sc$sigma,
        valid = TRUE,
        fit_x_key = fit_x_key,
        fit_inv_idx = fit_inv_idx,
        preds_cache = new.env(hash = TRUE, parent = emptyenv())
      )
    }, error = function(e) list(x_train = NULL, scores = NULL, valid = FALSE))
  },
  apply_func = function(data, gene, state = NULL) {
    if (nrow(data) == 0L) return(numeric(0))
    if (is.null(state) || !isTRUE(state$valid)) return(rep(0, nrow(data)))
    .cached_multi_preds(data, gene$input_cols, state, function() {
      x_test <- .extract_cluster_test_matrix(data, gene$input_cols, state)
      inner_state <- state
      inner_state$preds_cache <- NULL
      .cluster_knn_apply(x_test, inner_state, function(idx, s) s$scores[idx],
                         verbose = is_verbose(), tag = "MST Apply")
    })
  },
  name_generator = function(gene) .gene_col_name(gene, "mst")
)

# Genie Clustering
evo_transformers$genie <- create_transformer(
  name = "genie",
  type = "multivariate",
  input_type = "numeric",
  output_type = "categorical",
  fit_func = function(data, gene, target_col = NULL) {
    if (length(gene$input_cols) < 2) return(list(x_train = NULL, labels = NULL, valid = FALSE))
    sc <- .fast_extract_and_scale(data, gene$input_cols)
    x <- sc$X
    k <- if (!is.null(gene$params$k)) gene$params$k else 2
    gini_threshold <- if (!is.null(gene$params$gini_threshold)) gene$params$gini_threshold else 0.3
    verbose <- is_verbose()
    tryCatch({
      if (!requireNamespace("genieclust", quietly = TRUE)) stop("genieclust package is not available")
      x_s <- .cluster_prep_x(x, min_rows = max(6L, k), verbose = verbose, tag = "Genie Fit")
      if (is.null(x_s)) return(list(x_train = NULL, labels = NULL, valid = FALSE))
      fit_inv_idx <- attr(x_s, "fit_inv_idx", exact = TRUE)
      attr(x_s, "fit_inv_idx") <- NULL
      fit_x_key <- if (!is.null(fit_inv_idx)) digest::digest(x, algo = "xxhash64") else NULL
      t0 <- Sys.time()
      labels <- genieclust::genie(x_s, k = k, gini_threshold = gini_threshold)
      if (verbose) message(sprintf("  [Genie Fit] genie on %d rows. %.3f s", nrow(x_s), as.numeric(difftime(Sys.time(), t0, units = "secs"))))
      list(
        x_train = x_s,
        labels = as.integer(labels),
        mu = sc$mu,
        sigma = sc$sigma,
        valid = TRUE,
        fit_x_key = fit_x_key,
        fit_inv_idx = fit_inv_idx,
        preds_cache = new.env(hash = TRUE, parent = emptyenv())
      )
    }, error = function(e) list(x_train = NULL, labels = NULL, valid = FALSE))
  },
  apply_func = function(data, gene, state = NULL) {
    if (nrow(data) == 0L) return(integer(0))
    if (is.null(state) || !isTRUE(state$valid)) return(rep(1L, nrow(data)))
    .cached_multi_preds(data, gene$input_cols, state, function() {
      x_test <- .extract_cluster_test_matrix(data, gene$input_cols, state)
      inner_state <- state
      inner_state$preds_cache <- NULL
      .cluster_knn_apply(x_test, inner_state, function(idx, s) s$labels[idx],
                         verbose = is_verbose(), tag = "Genie Apply")
    })
  },
  name_generator = function(gene) .gene_col_name(gene, "gnie")
)

# UMAP-Genie Combo
evo_transformers$umap_genie <- create_transformer(
  name = "umap_genie",
  type = "multivariate",
  input_type = "numeric",
  output_type = "categorical",
  fit_func = function(data, gene, target_col = NULL) {
    if (length(gene$input_cols) < 2) return(list(x_train = NULL, labels = NULL, valid = FALSE))
    sc <- .fast_extract_and_scale(data, gene$input_cols)
    x <- sc$X

    k <- if (!is.null(gene$params$k)) gene$params$k else 2
    gini_threshold <- if (!is.null(gene$params$gini_threshold)) gene$params$gini_threshold else 0.3
    n_neighbors <- if (!is.null(gene$params$n_neighbors)) gene$params$n_neighbors else 15
    dens_scale <- if (!is.null(gene$params$dens_scale)) gene$params$dens_scale else 0

    verbose <- is_verbose()
    x_s <- .cluster_prep_x(x, min_rows = max(15L, k), verbose = verbose, tag = "UMAP-Genie Fit")
    if (is.null(x_s)) return(list(x_train = NULL, labels = NULL, valid = FALSE))
    fit_inv_idx <- attr(x_s, "fit_inv_idx", exact = TRUE)
    attr(x_s, "fit_inv_idx") <- NULL
    fit_x_key <- if (!is.null(fit_inv_idx)) digest::digest(x, algo = "xxhash64") else NULL

    if (nrow(x_s) < n_neighbors) {
      n_neighbors <- max(2, nrow(x_s) - 1)
    }

    t0 <- Sys.time()
    tryCatch({
      if (!requireNamespace("uwot", quietly = TRUE)) stop("uwot package is not available")
      if (!requireNamespace("genieclust", quietly = TRUE)) stop("genieclust package is not available")

      threads <- max(1L, as.integer(getOption("evoFE.threads", 1L)))
      C <- max(2L, as.integer(round(log2(ncol(x_s)))))

      umap_model <- uwot::umap(x_s, n_neighbors = n_neighbors, n_components = C,
                              dens_scale = dens_scale, ret_model = TRUE,
                              n_threads = threads, n_sgd_threads = threads,
                              batch = (threads > 1L),
                              verbose = FALSE, init = "random")
      x_s_umap <- umap_model$embedding

      labels <- genieclust::genie(x_s_umap, k = k, gini_threshold = gini_threshold)

      if (verbose) {
        message(sprintf("  [UMAP-Genie Fit] umap + genie on %d rows. %d components, %d clusters. %.3f s",
                        nrow(x_s), C, k, as.numeric(difftime(Sys.time(), t0, units = "secs"))))
      }

      preds_cache <- new.env(hash = TRUE, parent = emptyenv())
      list(
        umap_model = umap_model,
        x_train = x_s,
        x_train_umap = x_s_umap,
        labels = as.integer(labels),
        mu = sc$mu,
        sigma = sc$sigma,
        valid = TRUE,
        fit_x_key = fit_x_key,
        fit_inv_idx = fit_inv_idx,
        preds_cache = preds_cache
      )
    }, error = function(e) {
      if (verbose) {
        message(sprintf("  [UMAP-Genie Fit] Failed: %s", conditionMessage(e)))
      }
      list(umap_model = NULL, x_train = NULL, x_train_umap = NULL, labels = NULL, valid = FALSE)
    })
  },
  apply_func = function(data, gene, state = NULL) {
    if (nrow(data) == 0L) return(integer(0))
    if (is.null(state) || !isTRUE(state$valid)) return(rep(1L, nrow(data)))

    input_cols <- gene$input_cols
    verbose <- is_verbose()

    .cached_multi_preds(data, input_cols, state, function() {
      x_test <- .extract_cluster_test_matrix(data, input_cols, state)
      inner_state <- state
      inner_state$preds_cache <- NULL
      .umap_apply_dedup(
        x = x_test,
        state = inner_state,
        transform_fn = function(x_u) {
          threads <- max(1L, as.integer(getOption("evoFE.threads", 1L)))
          x_u_umap <- uwot::umap_transform(x_u, model = state$umap_model, n_threads = threads,
                                           n_sgd_threads = threads, batch = (threads > 1L),
                                           verbose = FALSE)
          dummy_state <- list(
            x_train = state$x_train_umap,
            labels = state$labels,
            valid = TRUE,
            preds_cache = NULL
          )
          as.integer(.cluster_knn_apply(x_u_umap, dummy_state, function(idx, s) s$labels[idx],
                                        verbose = FALSE, tag = "UMAP-Genie Apply Internal"))
        },
        train_preds = state$labels,
        verbose = verbose,
        tag = "UMAP-Genie Apply"
      )
    })
  },
  name_generator = function(gene) .gene_col_name(gene, "ug")
)

# UMAP-Lumbermark Combo
evo_transformers$umap_lumbermark <- create_transformer(
  name = "umap_lumbermark",
  type = "multivariate",
  input_type = "numeric",
  output_type = "categorical",
  fit_func = function(data, gene, target_col = NULL) {
    if (length(gene$input_cols) < 2) return(list(x_train = NULL, labels = NULL, valid = FALSE))
    sc <- .fast_extract_and_scale(data, gene$input_cols)
    x <- sc$X

    k <- if (!is.null(gene$params$k)) gene$params$k else 2
    n_neighbors <- if (!is.null(gene$params$n_neighbors)) gene$params$n_neighbors else 15
    dens_scale <- if (!is.null(gene$params$dens_scale)) gene$params$dens_scale else 0

    verbose <- is_verbose()
    x_s <- .cluster_prep_x(x, min_rows = max(15L, 2L * k), verbose = verbose, tag = "UMAP-Lumbermark Fit")
    if (is.null(x_s)) return(list(x_train = NULL, labels = NULL, valid = FALSE))
    fit_inv_idx <- attr(x_s, "fit_inv_idx", exact = TRUE)
    attr(x_s, "fit_inv_idx") <- NULL
    fit_x_key <- if (!is.null(fit_inv_idx)) digest::digest(x, algo = "xxhash64") else NULL

    if (nrow(x_s) < n_neighbors) {
      n_neighbors <- max(2, nrow(x_s) - 1)
    }

    t0 <- Sys.time()
    tryCatch({
      if (!requireNamespace("uwot", quietly = TRUE)) stop("uwot package is not available")
      if (!requireNamespace("lumbermark", quietly = TRUE)) stop("lumbermark package is not available")

      threads <- max(1L, as.integer(getOption("evoFE.threads", 1L)))
      C <- max(2L, as.integer(round(log2(ncol(x_s)))))

      umap_model <- uwot::umap(x_s, n_neighbors = n_neighbors, n_components = C,
                              dens_scale = dens_scale, ret_model = TRUE,
                              n_threads = threads, n_sgd_threads = threads,
                              batch = (threads > 1L),
                              verbose = FALSE, init = "random")
      x_s_umap <- umap_model$embedding

      labels <- lumbermark::lumbermark(x_s_umap, k = k, min_cluster_size = 2)

      if (verbose) {
        message(sprintf("  [UMAP-Lumb Fit] umap + lumbermark on %d rows. %d components, %d clusters. %.3f s",
                        nrow(x_s), C, k, as.numeric(difftime(Sys.time(), t0, units = "secs"))))
      }

      preds_cache <- new.env(hash = TRUE, parent = emptyenv())
      list(
        umap_model = umap_model,
        x_train = x_s,
        x_train_umap = x_s_umap,
        labels = as.integer(labels),
        mu = sc$mu,
        sigma = sc$sigma,
        valid = TRUE,
        fit_x_key = fit_x_key,
        fit_inv_idx = fit_inv_idx,
        preds_cache = preds_cache
      )
    }, error = function(e) {
      if (verbose) {
        message(sprintf("  [UMAP-Lumb Fit] Failed: %s", conditionMessage(e)))
      }
      list(umap_model = NULL, x_train = NULL, x_train_umap = NULL, labels = NULL, valid = FALSE)
    })
  },
  apply_func = function(data, gene, state = NULL) {
    if (nrow(data) == 0L) return(integer(0))
    if (is.null(state) || !isTRUE(state$valid)) return(rep(1L, nrow(data)))

    input_cols <- gene$input_cols
    verbose <- is_verbose()

    .cached_multi_preds(data, input_cols, state, function() {
      x_test <- .extract_cluster_test_matrix(data, input_cols, state)
      inner_state <- state
      inner_state$preds_cache <- NULL
      .umap_apply_dedup(
        x = x_test,
        state = inner_state,
        transform_fn = function(x_u) {
          threads <- max(1L, as.integer(getOption("evoFE.threads", 1L)))
          x_u_umap <- uwot::umap_transform(x_u, model = state$umap_model, n_threads = threads,
                                           n_sgd_threads = threads, batch = (threads > 1L),
                                           verbose = FALSE)
          dummy_state <- list(
            x_train = state$x_train_umap,
            labels = state$labels,
            valid = TRUE,
            preds_cache = NULL
          )
          as.integer(.cluster_knn_apply(x_u_umap, dummy_state, function(idx, s) s$labels[idx],
                                        verbose = FALSE, tag = "UMAP-Lumb Apply Internal"))
        },
        train_preds = state$labels,
        verbose = verbose,
        tag = "UMAP-Lumb Apply"
      )
    })
  },
  name_generator = function(gene) .gene_col_name(gene, "ulm")
)

# Lumbermark Clustering
evo_transformers$lumbermark <- create_transformer(
  name = "lumbermark",
  type = "multivariate",
  input_type = "numeric",
  output_type = "categorical",
  fit_func = function(data, gene, target_col = NULL) {
    if (length(gene$input_cols) < 2) return(list(x_train = NULL, labels = NULL, valid = FALSE))
    sc <- .fast_extract_and_scale(data, gene$input_cols)
    x <- sc$X
    k <- if (!is.null(gene$params$k)) gene$params$k else 2
    verbose <- is_verbose()
    tryCatch({
      if (!requireNamespace("lumbermark", quietly = TRUE)) stop("lumbermark package is not available")
      x_s <- .cluster_prep_x(x, min_rows = max(6L, 2L * k), verbose = verbose, tag = "Lumbermark Fit")
      if (is.null(x_s)) return(list(x_train = NULL, labels = NULL, valid = FALSE))
      fit_inv_idx <- attr(x_s, "fit_inv_idx", exact = TRUE)
      attr(x_s, "fit_inv_idx") <- NULL
      fit_x_key <- if (!is.null(fit_inv_idx)) digest::digest(x, algo = "xxhash64") else NULL
      t0 <- Sys.time()
      labels <- lumbermark::lumbermark(x_s, k = k, min_cluster_size = 2)
      if (verbose) message(sprintf("  [Lumbermark Fit] lumbermark on %d rows. %.3f s", nrow(x_s), as.numeric(difftime(Sys.time(), t0, units = "secs"))))
      list(
        x_train = x_s,
        labels = as.integer(labels),
        mu = sc$mu,
        sigma = sc$sigma,
        valid = TRUE,
        fit_x_key = fit_x_key,
        fit_inv_idx = fit_inv_idx,
        preds_cache = new.env(hash = TRUE, parent = emptyenv())
      )
    }, error = function(e) list(x_train = NULL, labels = NULL, valid = FALSE))
  },
  apply_func = function(data, gene, state = NULL) {
    if (nrow(data) == 0L) return(integer(0))
    if (is.null(state) || !isTRUE(state$valid)) return(rep(1L, nrow(data)))
    .cached_multi_preds(data, gene$input_cols, state, function() {
      x_test <- .extract_cluster_test_matrix(data, gene$input_cols, state)
      inner_state <- state
      inner_state$preds_cache <- NULL
      .cluster_knn_apply(x_test, inner_state, function(idx, s) s$labels[idx],
                         verbose = is_verbose(), tag = "Lumbermark Apply")
    })
  },
  name_generator = function(gene) .gene_col_name(gene, "lmb")
)

# Deadwood Anomaly Detection
evo_transformers$deadwood <- create_transformer(
  name = "deadwood",
  type = "multivariate",
  input_type = "numeric",
  output_type = "categorical",
  fit_func = function(data, gene, target_col = NULL) {
    if (length(gene$input_cols) < 2) return(list(x_train = NULL, labels = NULL, valid = FALSE))
    sc <- .fast_extract_and_scale(data, gene$input_cols)
    x <- sc$X
    verbose <- is_verbose()
    tryCatch({
      if (!requireNamespace("deadwood", quietly = TRUE)) stop("deadwood package is not available")
      x_s <- .cluster_prep_x(x, min_rows = 6, verbose = verbose, tag = "Deadwood Fit")
      if (is.null(x_s)) return(list(x_train = NULL, labels = NULL, valid = FALSE))
      fit_inv_idx <- attr(x_s, "fit_inv_idx", exact = TRUE)
      attr(x_s, "fit_inv_idx") <- NULL
      fit_x_key <- if (!is.null(fit_inv_idx)) digest::digest(x, algo = "xxhash64") else NULL
      t0 <- Sys.time()
      outliers <- deadwood::deadwood(x_s)
      if (verbose) message(sprintf("  [Deadwood Fit] deadwood on %d rows. %.3f s", nrow(x_s), as.numeric(difftime(Sys.time(), t0, units = "secs"))))
      list(
        x_train = x_s,
        labels = as.numeric(outliers),
        mu = sc$mu,
        sigma = sc$sigma,
        valid = TRUE,
        fit_x_key = fit_x_key,
        fit_inv_idx = fit_inv_idx,
        preds_cache = new.env(hash = TRUE, parent = emptyenv())
      )
    }, error = function(e) list(x_train = NULL, labels = NULL, valid = FALSE))
  },
  apply_func = function(data, gene, state = NULL) {
    if (nrow(data) == 0L) return(numeric(0))
    if (is.null(state) || !isTRUE(state$valid)) return(rep(0, nrow(data)))
    .cached_multi_preds(data, gene$input_cols, state, function() {
      x_test <- .extract_cluster_test_matrix(data, gene$input_cols, state)
      inner_state <- state
      inner_state$preds_cache <- NULL
      .cluster_knn_apply(x_test, inner_state, function(idx, s) s$labels[idx],
                         verbose = is_verbose(), tag = "Deadwood Apply")
    })
  },
  name_generator = function(gene) .gene_col_name(gene, "dwd")
)

# Genie Centroid Distance
evo_transformers$genie_centroid_dist <- create_transformer(
  name = "genie_centroid_dist",
  type = "multivariate",
  input_type = "numeric",
  fit_func = function(data, gene, target_col = NULL) {
    if (length(gene$input_cols) < 2) return(list(centroids = NULL, valid = FALSE))
    sc <- .fast_extract_and_scale(data, gene$input_cols)
    x <- sc$X
    k <- if (!is.null(gene$params$k)) gene$params$k else 2
    gini_threshold <- if (!is.null(gene$params$gini_threshold)) gene$params$gini_threshold else 0.3
    verbose <- is_verbose()
    tryCatch({
      if (!requireNamespace("genieclust", quietly = TRUE)) stop("genieclust package is not available")
      x_s <- .cluster_prep_x(x, min_rows = max(6L, k), verbose = verbose, tag = "GenieCDist Fit")
      if (is.null(x_s)) return(list(centroids = NULL, valid = FALSE))
      attr(x_s, "fit_inv_idx") <- NULL
      t0 <- Sys.time()
      labels <- genieclust::genie(x_s, k = k, gini_threshold = gini_threshold)
      if (verbose) message(sprintf("  [GenieCDist Fit] genie on %d rows. %.3f s", nrow(x_s), as.numeric(difftime(Sys.time(), t0, units = "secs"))))
      centroids <- lapply(seq_len(k), function(j) {
        pts <- x_s[labels == j, , drop = FALSE]
        colMeans(if (nrow(pts) == 0) x_s else pts)
      })
      list(
        centroids = centroids,
        mu = sc$mu,
        sigma = sc$sigma,
        valid = TRUE,
        preds_cache = new.env(hash = TRUE, parent = emptyenv())
      )
    }, error = function(e) list(centroids = NULL, valid = FALSE))
  },
  apply_func = function(data, gene, state = NULL) {
    if (nrow(data) == 0L) return(numeric(0))
    if (is.null(state) || !isTRUE(state$valid) || is.null(state$centroids))
      return(rep(0, nrow(data)))
    comp_idx <- if (!is.null(gene$params$comp_idx)) gene$params$comp_idx else 1L
    if (comp_idx > length(state$centroids)) comp_idx <- length(state$centroids)
    verbose <- is_verbose()

    dists <- .cached_multi_preds(
      data, gene$input_cols, state,
      compute_fn = function() {
        t0 <- Sys.time()
        x_test <- .extract_cluster_test_matrix(data, gene$input_cols, state)
        res <- .compute_centroid_dists_fast(x_test, state$centroids)
        if (verbose) {
          message(sprintf("  [GenieCDist Apply] computed distances on %d rows. %.3f s",
                          nrow(x_test), as.numeric(difftime(Sys.time(), t0, units = "secs"))))
        }
        res
      },
      on_hit_fn = if (verbose) {
        function(pc, key) {
          printed_key <- paste0(key, "_printed")
          if (!exists(printed_key, envir = pc, inherits = FALSE)) {
            message("  [GenieCDist Apply] (Cache Hit): returning cached distances. 0.000 s")
            assign(printed_key, TRUE, envir = pc)
          }
        }
      } else NULL
    )
    dists[[comp_idx]]
  },
  name_generator = function(gene) .gene_col_name(gene, "gncd")
)

# Lumbermark Centroid Distance
evo_transformers$lumbermark_centroid_dist <- create_transformer(
  name = "lumbermark_centroid_dist",
  type = "multivariate",
  input_type = "numeric",
  fit_func = function(data, gene, target_col = NULL) {
    if (length(gene$input_cols) < 2) return(list(centroids = NULL, valid = FALSE))
    sc <- .fast_extract_and_scale(data, gene$input_cols)
    x <- sc$X
    k <- if (!is.null(gene$params$k)) gene$params$k else 2
    verbose <- is_verbose()
    tryCatch({
      if (!requireNamespace("lumbermark", quietly = TRUE)) stop("lumbermark package is not available")
      x_s <- .cluster_prep_x(x, min_rows = max(6L, 2L * k), verbose = verbose, tag = "LumbCDist Fit")
      if (is.null(x_s)) return(list(centroids = NULL, valid = FALSE))
      attr(x_s, "fit_inv_idx") <- NULL
      t0 <- Sys.time()
      labels <- lumbermark::lumbermark(x_s, k = k, min_cluster_size = 2)
      if (verbose) message(sprintf("  [LumbCDist Fit] lumbermark on %d rows. %.3f s", nrow(x_s), as.numeric(difftime(Sys.time(), t0, units = "secs"))))
      centroids <- lapply(seq_len(k), function(j) {
        pts <- x_s[labels == j, , drop = FALSE]
        colMeans(if (nrow(pts) == 0) x_s else pts)
      })
      list(
        centroids = centroids,
        mu = sc$mu,
        sigma = sc$sigma,
        valid = TRUE,
        preds_cache = new.env(hash = TRUE, parent = emptyenv())
      )
    }, error = function(e) list(centroids = NULL, valid = FALSE))
  },
  apply_func = function(data, gene, state = NULL) {
    if (nrow(data) == 0L) return(numeric(0))
    if (is.null(state) || !isTRUE(state$valid) || is.null(state$centroids))
      return(rep(0, nrow(data)))
    comp_idx <- if (!is.null(gene$params$comp_idx)) gene$params$comp_idx else 1L
    if (comp_idx > length(state$centroids)) comp_idx <- length(state$centroids)
    verbose <- is_verbose()

    dists <- .cached_multi_preds(
      data, gene$input_cols, state,
      compute_fn = function() {
        t0 <- Sys.time()
        x_test <- .extract_cluster_test_matrix(data, gene$input_cols, state)
        res <- .compute_centroid_dists_fast(x_test, state$centroids)
        if (verbose) {
          message(sprintf("  [LumbCDist Apply] computed distances on %d rows. %.3f s",
                          nrow(x_test), as.numeric(difftime(Sys.time(), t0, units = "secs"))))
        }
        res
      },
      on_hit_fn = if (verbose) {
        function(pc, key) {
          printed_key <- paste0(key, "_printed")
          if (!exists(printed_key, envir = pc, inherits = FALSE)) {
            message("  [LumbCDist Apply] (Cache Hit): returning cached distances. 0.000 s")
            assign(printed_key, TRUE, envir = pc)
          }
        }
      } else NULL
    )
    dists[[comp_idx]]
  },
  name_generator = function(gene) .gene_col_name(gene, "lmcd")
)
