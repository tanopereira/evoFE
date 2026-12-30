# Dimension-reduction transformers: PCA, SVD, UMAP, PaCMAP, MCA, FAMD, BG-PCA (+ supervised variants).
# Split out of transformers.R; loaded after it (alphabetical file order).

.cat_cols_to_sparse_ohe <- function(data, cat_cols, max_levels = 256L) {
  N <- nrow(data)
  if (N == 0L || length(cat_cols) == 0L) {
    return(list(Z_sp = NULL, training_levels = list(), C_col = numeric(0)))
  }
  training_levels <- vector("list", length(cat_cols))
  names(training_levels) <- cat_cols
  i_list <- list()
  j_list <- list()
  offset <- 0L

  for (col in cat_cols) {
    raw_col <- data[[col]]
    if (is.factor(raw_col)) {
      f_lvls <- levels(raw_col)
      f_codes <- as.integer(raw_col)
      valid <- !is.na(f_codes) & f_codes >= 1L & f_codes <= length(f_lvls)
      cnt <- tabulate(f_codes[valid], nbins = length(f_lvls))
      present_idx <- which(cnt > 0L)
      if (length(present_idx) > 0L) {
        if (length(present_idx) > max_levels) {
          ord <- order(-cnt[present_idx], f_lvls[present_idx])
          present_idx <- present_idx[ord[seq_len(max_levels)]]
        }
        lvls <- sort(f_lvls[present_idx], method = "radix")
        col_idx <- match(f_lvls, lvls)[f_codes]
      } else {
        lvls <- character(0)
        col_idx <- rep(NA_integer_, N)
      }
    } else {
      x <- as.character(raw_col)
      valid <- !is.na(x)
      if (any(valid)) {
        xv <- x[valid]
        u <- unique(xv)
        if (length(u) > max_levels) {
          cnt <- tabulate(match(xv, u), nbins = length(u))
          ord <- order(-cnt, u)
          u <- u[ord[seq_len(max_levels)]]
        }
        lvls <- sort(u, method = "radix")
        col_idx <- match(x, lvls)
      } else {
        lvls <- character(0)
        col_idx <- rep(NA_integer_, N)
      }
    }

    ok <- which(!is.na(col_idx))
    if (length(ok) > 0L && length(lvls) > 0L) {
      i_list[[length(i_list) + 1L]] <- ok
      j_list[[length(j_list) + 1L]] <- col_idx[ok] + offset
      offset <- offset + length(lvls)
      training_levels[[col]] <- lvls
    } else {
      training_levels[[col]] <- character(0)
    }
  }

  if (offset == 0L) {
    return(list(Z_sp = NULL, training_levels = training_levels, C_col = numeric(0)))
  }

  ii <- unlist(i_list, use.names = FALSE)
  jj <- unlist(j_list, use.names = FALSE)
  if (requireNamespace("Matrix", quietly = TRUE)) {
    Z_sp <- Matrix::sparseMatrix(i = ii, j = jj, x = 1.0, dims = c(N, offset))
    C_col <- as.numeric(Matrix::colSums(Z_sp))
  } else {
    Z_sp <- matrix(0.0, nrow = N, ncol = offset)
    if (length(ii) > 0L) {
      Z_sp[cbind(ii, jj)] <- 1.0
    }
    C_col <- colSums(Z_sp)
  }

  list(Z_sp = Z_sp, training_levels = training_levels, C_col = C_col)
}

.precompute_cat_proj <- function(V_cat, scale_vec, p_vec) {
  W_cat <- sweep(V_cat, 1L, sqrt(scale_vec), "/")
  offset <- as.numeric(crossprod(p_vec, W_cat))
  list(W_cat = W_cat, offset = offset)
}

.project_cat_lookup <- function(data, cat_cols, training_levels, W_cat, offset) {
  N_new <- nrow(data)
  nv <- ncol(W_cat)
  if (N_new == 0L || nv == 0L) {
    return(matrix(0.0, nrow = N_new, ncol = nv))
  }
  out <- matrix(rep(-offset, each = N_new), nrow = N_new, ncol = nv)
  col_off <- 0L
  for (col in cat_cols) {
    lvls <- training_levels[[col]]
    n_lvls <- length(lvls)
    if (n_lvls == 0L) next
    raw_col <- data[[col]]
    idx <- if (is.factor(raw_col)) {
      match(levels(raw_col), lvls)[as.integer(raw_col)]
    } else {
      match(as.character(raw_col), lvls)
    }
    ok <- which(!is.na(idx))
    if (length(ok) > 0L) {
      out[ok, ] <- out[ok, , drop = FALSE] + W_cat[col_off + idx[ok], , drop = FALSE]
    }
    col_off <- col_off + n_lvls
  }
  out
}

.svd_ranked_basis <- function(W, C, G) {
  if (is.null(W) || nrow(W) < 2L || ncol(W) < 1L || G < 2L) return(NULL)
  nv_req <- min(as.integer(C), as.integer(G) - 1L, ncol(W))
  if (nv_req < 1L) return(NULL)
  res <- svd(W, nu = 0, nv = nv_req)
  d <- res$d
  if (length(d) == 0L || !is.finite(d[1L]) || d[1L] <= 1e-12 || is.null(res$v) || ncol(res$v) < 1L) {
    return(NULL)
  }
  num_rank <- sum(d > 1e-8 * d[1L])
  nv_eff <- min(nv_req, num_rank, ncol(res$v))
  if (nv_eff < 1L) return(NULL)
  res$v[, seq_len(nv_eff), drop = FALSE]
}

.align_svd_signs <- function(V_full, V_sub, active_idx = seq_len(nrow(V_full))) {
  k_align <- min(ncol(V_full), ncol(V_sub))
  for (m in seq_len(k_align)) {
    dp <- sum(V_full[active_idx, m] * V_sub[, m])
    if (is.finite(dp) && dp < 0) V_sub[, m] <- -V_sub[, m]
  }
  V_sub
}

.group_sum_sparse <- function(Z_sp, grp_f, g_idx, G) {
  n_rows <- nrow(Z_sp)
  if (inherits(Z_sp, "Matrix")) {
    H_sp <- Matrix::sparseMatrix(i = seq_len(n_rows), j = g_idx, x = 1.0, dims = c(n_rows, G))
    as.matrix(Matrix::crossprod(H_sp, Z_sp))
  } else {
    rowsum(Z_sp, group = grp_f, reorder = TRUE)
  }
}

evo_transformers$pca <- create_transformer(
  name = "pca",
  type = "multivariate",
  input_type = "numeric",
  fit_func = function(data, gene, target_col = NULL) {
    input_cols <- gene$input_cols
    if (nrow(data) == 0L || length(input_cols) == 0L) {
      return(list(model = NULL, valid = FALSE))
    }
    tryCatch({
      sc <- .fast_extract_and_scale(data, input_cols)
      keep <- which(colSums(sc$X^2) > 1e-12)
      if (length(keep) == 0L) return(list(model = NULL, valid = FALSE))
      pca_model <- stats::prcomp(sc$X[, keep, drop = FALSE], center = FALSE, scale. = FALSE, retx = FALSE)
      list(
        model = pca_model,
        mu = sc$mu,
        sigma = sc$sigma,
        keep_cols = keep,
        valid = TRUE,
        preds_cache = new.env(hash = TRUE, parent = emptyenv())
      )
    }, error = function(e) {
      list(model = NULL, valid = FALSE)
    })
  },
  apply_func = function(data, gene, state = NULL) {
    if (nrow(data) == 0L) return(numeric(0))
    input_cols <- gene$input_cols
    comp_idx <- if (!is.null(gene$params$comp_idx)) gene$params$comp_idx else 1L
    if (is.null(state) || !isTRUE(state$valid)) return(rep(0, nrow(data)))

    preds <- .cached_multi_preds(data, input_cols, state, function() {
      if (!is.null(state$mu) && !is.null(state$sigma)) {
        x_use <- .fast_extract_and_scale(data, input_cols, stats = state)$X
        if (!is.null(state$keep_cols)) x_use <- x_use[, state$keep_cols, drop = FALSE]
      } else {
        x_use <- .extract_numeric_matrix(data, input_cols)
        x_use[!is.finite(x_use)] <- 0
      }
      if (!is.null(state$model$rotation) && is.matrix(state$model$rotation) &&
          !isTRUE(state$model$center) && !isTRUE(state$model$scale)) {
        x_use %*% state$model$rotation
      } else {
        stats::predict(state$model, x_use)
      }
    })

    if (comp_idx > ncol(preds)) comp_idx <- ncol(preds)
    as.vector(preds[, comp_idx])
  },
  name_generator = function(gene) .gene_col_name(gene, "pca")
)

# Truncated SVD
evo_transformers$truncated_svd <- create_transformer(
  name = "truncated_svd",
  type = "multivariate",
  input_type = "numeric",
  fit_func = function(data, gene, target_col = NULL) {
    input_cols <- gene$input_cols
    if (nrow(data) == 0L || length(input_cols) == 0L) {
      return(list(v = NULL, valid = FALSE))
    }
    tryCatch({
      sc <- .fast_extract_and_scale(data, input_cols)
      C <- max(2L, as.integer(round(log2(ncol(sc$X)))))
      res <- svd(sc$X, nu = 0, nv = min(C, ncol(sc$X)))
      list(
        v = res$v,
        mu = sc$mu,
        sigma = sc$sigma,
        valid = TRUE,
        preds_cache = new.env(hash = TRUE, parent = emptyenv())
      )
    }, error = function(e) {
      list(v = NULL, valid = FALSE)
    })
  },
  apply_func = function(data, gene, state = NULL) {
    if (nrow(data) == 0L) return(numeric(0))
    input_cols <- gene$input_cols
    comp_idx <- if (!is.null(gene$params$comp_idx)) gene$params$comp_idx else 1L
    if (is.null(state) || !isTRUE(state$valid)) return(rep(0, nrow(data)))

    preds <- .cached_multi_preds(data, input_cols, state, function() {
      if (!is.null(state$mu) && !is.null(state$sigma)) {
        x <- .fast_extract_and_scale(data, input_cols, stats = state)$X
      } else {
        x <- .extract_numeric_matrix(data, input_cols)
        x[!is.finite(x)] <- 0
      }
      x %*% state$v
    })

    if (comp_idx > ncol(preds)) comp_idx <- ncol(preds)
    as.vector(preds[, comp_idx])
  },
  name_generator = function(gene) .gene_col_name(gene, "svd")
)

# UMAP Dimension Reduction
evo_transformers$umap <- create_transformer(
  name = "umap",
  type = "multivariate",
  input_type = "numeric",
  fit_func = function(data, gene, target_col = NULL) {
    input_cols <- gene$input_cols
    if (nrow(data) == 0L || length(input_cols) == 0L) {
      return(list(model = NULL, valid = FALSE))
    }
    sc <- .fast_extract_and_scale(data, input_cols)
    x <- sc$X

    verbose <- is_verbose()
    if (!requireNamespace("uwot", quietly = TRUE)) {
      if (verbose) message("  [UMAP Fit] Failed: uwot package is not available")
      return(list(model = NULL, valid = FALSE))
    }
    x_s <- .cluster_prep_x(x, min_rows = 15, verbose = verbose, tag = "UMAP Fit")
    if (is.null(x_s)) {
      x_s <- x
      fit_inv_idx <- seq_len(nrow(x))
    } else {
      fit_inv_idx <- attr(x_s, "fit_inv_idx", exact = TRUE)
      attr(x_s, "fit_inv_idx") <- NULL
    }
    fit_x_key <- if (!is.null(fit_inv_idx)) digest::digest(x, algo = "xxhash64") else NULL

    n_neighbors <- if (!is.null(gene$params$n_neighbors)) gene$params$n_neighbors else 15
    if (nrow(x_s) < n_neighbors) {
      n_neighbors <- max(2, nrow(x_s) - 1)
    }

    dens_scale <- if (!is.null(gene$params$dens_scale)) gene$params$dens_scale else 0

    t0 <- Sys.time()
    tryCatch({
      threads <- max(1L, as.integer(getOption("evoFE.threads", 1L)))
      C <- max(2L, as.integer(round(log2(ncol(x_s)))))
      model <- uwot::umap(x_s, n_neighbors = n_neighbors, n_components = C,
                          dens_scale = dens_scale, ret_model = TRUE,
                          n_threads = threads, n_sgd_threads = threads,
                          batch = (threads > 1L),
                          verbose = FALSE, init = "random")
      if (verbose) {
        message(sprintf("  [UMAP Fit] umap on %d rows. %d neighbors (dens_scale = %.2f). %.3f s",
                        nrow(x_s), n_neighbors, dens_scale, as.numeric(difftime(Sys.time(), t0, units = "secs"))))
      }

      preds_cache <- new.env(hash = TRUE, parent = emptyenv())
      list(
        model = model,
        mu = sc$mu,
        sigma = sc$sigma,
        valid = TRUE,
        x_train = x_s,
        training_embedding = model$embedding,
        fit_x_key = fit_x_key,
        fit_inv_idx = fit_inv_idx,
        preds_cache = preds_cache
      )
    }, error = function(e) {
      if (verbose) {
        message(sprintf("  [UMAP Fit] Failed: %s", conditionMessage(e)))
      }
      list(model = NULL, valid = FALSE)
    })
  },
  apply_func = function(data, gene, state = NULL) {
    if (nrow(data) == 0L) return(numeric(0))
    input_cols <- gene$input_cols
    comp_idx <- if (!is.null(gene$params$comp_idx)) gene$params$comp_idx else 1L
    verbose <- is_verbose()
    if (is.null(state) || !isTRUE(state$valid) || is.null(state$x_train)) {
      if (verbose) {
        message("  [UMAP Apply] Skipped because fitted state is invalid or NULL.")
      }
      return(rep(0, nrow(data)))
    }
    if (!requireNamespace("uwot", quietly = TRUE)) {
      if (verbose) message("  [UMAP Apply] uwot package is not available.")
      return(rep(0, nrow(data)))
    }

    preds <- .cached_multi_preds(data, input_cols, state, function() {
      if (!is.null(state$mu) && !is.null(state$sigma)) {
        x <- .fast_extract_and_scale(data, input_cols, stats = state)$X
      } else {
        x <- .extract_numeric_matrix(data, input_cols)
        x[!is.finite(x)] <- 0
      }
      inner_state <- state
      inner_state$preds_cache <- NULL
      .umap_apply_dedup(
        x = x,
        state = inner_state,
        transform_fn = function(x_u) {
          threads <- max(1L, as.integer(getOption("evoFE.threads", 1L)))
          uwot::umap_transform(x_u, model = state$model, n_threads = threads,
                               n_sgd_threads = threads, batch = (threads > 1L),
                               verbose = FALSE)
        },
        train_preds = state$training_embedding,
        verbose = verbose,
        tag = "UMAP Apply"
      )
    })

    if (comp_idx > ncol(preds)) comp_idx <- ncol(preds)
    preds[, comp_idx]
  },
  name_generator = function(gene) .gene_col_name(gene, "ump")
)

# Shared Euclidean kNN helper for PaCMAP fit & inductive transform (exact fallback if quitefastmst fails)
.pacmap_knn_euclid <- function(x_ref, k, y_query = NULL) {
  n_ref <- nrow(x_ref)
  is_self <- is.null(y_query)
  k_eff <- max(1L, min(as.integer(k), if (is_self) n_ref - 1L else n_ref))
  res <- tryCatch({
    if (is_self) {
      quitefastmst::knn_euclid(x_ref, k = k_eff)
    } else {
      quitefastmst::knn_euclid(x_ref, k = k_eff, Y = y_query)
    }
  }, error = function(e) NULL)

  if (!is.null(res) && !is.null(res$nn.index) && !is.null(res$nn.dist)) {
    idx <- res$nn.index
    dst <- res$nn.dist
    if (!is.matrix(idx)) idx <- matrix(idx, ncol = k_eff)
    if (!is.matrix(dst)) dst <- matrix(dst, ncol = k_eff)
    storage.mode(idx) <- "integer"
    storage.mode(dst) <- "double"
    return(list(idx = idx, dist = dst))
  }

  # Exact Euclidean kNN fallback in row blocks
  xq <- if (is_self) x_ref else y_query
  nq <- nrow(xq)
  ref_sq <- rowSums(x_ref * x_ref)
  idx_out <- matrix(1L, nrow = nq, ncol = k_eff)
  dst_out <- matrix(0.0, nrow = nq, ncol = k_eff)
  block_sz <- 512L
  for (s in seq.int(1L, nq, by = block_sz)) {
    e <- min(nq, s + block_sz - 1L)
    xb <- xq[s:e, , drop = FALSE]
    q_sq <- rowSums(xb * xb)
    D2 <- -2.0 * tcrossprod(xb, x_ref) + q_sq + rep(ref_sq, each = nrow(xb))
    D2[D2 < 0.0] <- 0.0
    D2[!is.finite(D2)] <- Inf
    for (r in seq_len(nrow(xb))) {
      row_d2 <- D2[r, ]
      if (is_self) row_d2[s + r - 1L] <- Inf
      ord <- order(row_d2)[seq_len(k_eff)]
      idx_out[s + r - 1L, ] <- as.integer(ord)
      dst_out[s + r - 1L, ] <- sqrt(pmax(0.0, row_d2[ord]))
    }
  }
  list(idx = idx_out, dist = dst_out)
}

# Shared native C++17 PaCMAP fit core (used by pacmap, pacmap_genie, pacmap_lumbermark)
.pacmap_fit_core <- function(x_s, n_components = NULL, n_neighbors = 10L,
                             mn_ratio = 0.5, fp_ratio = 2.0,
                             n_iters = c(100L, 100L, 250L), lr = 1.0,
                             seed = 42L) {
  N <- nrow(x_s)
  P <- ncol(x_s)
  if (N < 6L || P < 2L) {
    stop("PaCMAP requires at least 6 rows and 2 columns.")
  }
  storage.mode(x_s) <- "double"

  n_comp <- if (is.null(n_components)) {
    max(2L, as.integer(round(log2(P))))
  } else {
    max(2L, as.integer(n_components))
  }
  n_nb <- max(2L, min(as.integer(n_neighbors), N - 2L))
  n_mn <- max(1L, as.integer(round(n_nb * as.numeric(mn_ratio))))
  n_fp <- max(2L, as.integer(round(n_nb * as.numeric(fp_ratio))))
  k_search <- min(N - 1L, max(n_nb + 15L, 30L))

  # Compact coordinate basis for fast mid-near distance sweeps & PCA initialization
  max_dim <- max(50L, n_comp + 2L)
  if (P <= max_dim) {
    coords <- x_s
    proj_center <- NULL
    proj_rot <- NULL
  } else {
    nv <- max(2L, min(max_dim, N - 2L, P - 1L))
    cm <- colMeans(x_s)
    xc <- sweep(x_s, 2L, cm, "-")
    sv <- svd(xc, nu = nv, nv = nv)
    coords <- sweep(sv$u[, seq_len(nv), drop = FALSE], 2L, sv$d[seq_len(nv)], "*")
    storage.mode(coords) <- "double"
    proj_center <- cm
    proj_rot <- sv$v[, seq_len(nv), drop = FALSE]
  }

  nn <- .pacmap_knn_euclid(x_s, k = k_search)
  pairs <- rcpp_pacmap_select_pairs(
    X_coords = coords,
    knn_idx = nn$idx,
    knn_dist = nn$dist,
    n_nb = n_nb,
    n_mn = n_mn,
    n_fp = n_fp,
    seed = as.integer(seed)
  )

  # Deterministic PCA-style initialization scaled to 1e-4 (preserving caller's RNG state)
  had_seed <- exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
  old_seed <- if (had_seed) get(".Random.seed", envir = .GlobalEnv, inherits = FALSE) else NULL
  on.exit({
    if (had_seed) {
      assign(".Random.seed", old_seed, envir = .GlobalEnv)
    } else if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) {
      rm(".Random.seed", envir = .GlobalEnv)
    }
  }, add = TRUE)
  set.seed(as.integer(seed))

  Y_init <- matrix(stats::rnorm(N * n_comp, mean = 0, sd = 1e-4), nrow = N, ncol = n_comp)
  c_copy <- min(n_comp, ncol(coords))
  init_basis <- tryCatch({
    if (is.null(proj_rot) && ncol(coords) >= 2L) {
      sv_init <- svd(sweep(coords, 2L, colMeans(coords), "-"), nu = c_copy, nv = 0L)
      sweep(sv_init$u[, seq_len(c_copy), drop = FALSE], 2L, sv_init$d[seq_len(c_copy)], "*")
    } else {
      coords[, seq_len(c_copy), drop = FALSE]
    }
  }, error = function(e) coords[, seq_len(c_copy), drop = FALSE])

  for (j in seq_len(c_copy)) {
    v <- init_basis[, j]
    s <- stats::sd(v)
    if (is.finite(s) && s > 1e-12) {
      Y_init[, j] <- ((v - mean(v)) / s) * 1e-4
    }
  }

  emb <- rcpp_pacmap_optimize(
    Y_init = Y_init,
    pair_nb = pairs$pair_nb,
    pair_mn = pairs$pair_mn,
    pair_fp = pairs$pair_fp,
    n_p1 = as.integer(n_iters[1L]),
    n_p2 = as.integer(n_iters[2L]),
    n_p3 = as.integer(n_iters[3L]),
    lr = as.numeric(lr)
  )
  if (!all(is.finite(emb))) {
    stop("PaCMAP optimization produced non-finite embedding values.")
  }

  list(
    embedding = emb,
    x_train = x_s,
    x_train_coords = coords,
    sigma = pairs$sigma,
    proj_center = proj_center,
    proj_rot = proj_rot,
    n_nb = n_nb,
    n_mn = n_mn,
    n_fp = n_fp,
    k_search = k_search,
    n_components = n_comp,
    n_iters = as.integer(n_iters),
    lr = as.numeric(lr),
    seed = as.integer(seed)
  )
}

# Shared fixed-basis inductive PaCMAP transform (OpenMP-parallelized in C++)
.pacmap_transform_core <- function(x_u, model, threads = 1L) {
  if (nrow(x_u) == 0L) {
    return(matrix(numeric(0), nrow = 0L, ncol = model$n_components))
  }
  storage.mode(x_u) <- "double"
  x_u_coords <- if (!is.null(model$proj_rot)) {
    sweep(x_u, 2L, model$proj_center, "-") %*% model$proj_rot
  } else {
    x_u
  }
  storage.mode(x_u_coords) <- "double"
  k_q <- min(nrow(model$x_train), model$k_search)
  nn <- .pacmap_knn_euclid(model$x_train, k = k_q, y_query = x_u)

  rcpp_pacmap_transform(
    Y_train = model$embedding,
    sigma_train = model$sigma,
    X_train_coords = model$x_train_coords,
    X_new_coords = x_u_coords,
    knn_idx = nn$idx,
    knn_dist = nn$dist,
    n_nb = model$n_nb,
    n_mn = model$n_mn,
    n_fp = model$n_fp,
    n_p1 = model$n_iters[1L],
    n_p2 = model$n_iters[2L],
    n_p3 = model$n_iters[3L],
    lr = model$lr,
    seed = model$seed,
    threads = max(1L, as.integer(threads))
  )
}

# PaCMAP Dimension Reduction (Native C++17)
evo_transformers$pacmap <- create_transformer(
  name = "pacmap",
  type = "multivariate",
  input_type = "numeric",
  fit_func = function(data, gene, target_col = NULL) {
    input_cols <- gene$input_cols
    if (nrow(data) == 0L || length(input_cols) < 2L) {
      return(list(model = NULL, valid = FALSE))
    }
    sc <- .fast_extract_and_scale(data, input_cols)
    x <- sc$X

    verbose <- is_verbose()
    x_s <- .cluster_prep_x(x, min_rows = 15, verbose = verbose, tag = "PaCMAP Fit")
    if (is.null(x_s)) {
      return(list(model = NULL, valid = FALSE))
    }
    fit_inv_idx <- attr(x_s, "fit_inv_idx", exact = TRUE)
    attr(x_s, "fit_inv_idx") <- NULL
    fit_x_key <- if (!is.null(fit_inv_idx)) digest::digest(x, algo = "xxhash64") else NULL

    n_neighbors <- if (!is.null(gene$params$n_neighbors)) as.integer(gene$params$n_neighbors) else 10L
    if (nrow(x_s) <= n_neighbors + 1L) {
      n_neighbors <- max(2L, nrow(x_s) - 2L)
    }
    mn_ratio <- if (!is.null(gene$params$mn_ratio)) as.numeric(gene$params$mn_ratio) else 0.5
    fp_ratio <- if (!is.null(gene$params$fp_ratio)) as.numeric(gene$params$fp_ratio) else 2.0

    t0 <- Sys.time()
    tryCatch({
      C <- max(2L, as.integer(round(log2(ncol(x_s)))))
      model <- .pacmap_fit_core(
        x_s,
        n_components = C,
        n_neighbors = n_neighbors,
        mn_ratio = mn_ratio,
        fp_ratio = fp_ratio
      )
      if (verbose) {
        message(sprintf("  [PaCMAP Fit] pacmap on %d rows. %d neighbors (mn = %.2f, fp = %.2f). %.3f s",
                        nrow(x_s), n_neighbors, mn_ratio, fp_ratio,
                        as.numeric(difftime(Sys.time(), t0, units = "secs"))))
      }

      preds_cache <- new.env(hash = TRUE, parent = emptyenv())
      list(
        model = model,
        mu = sc$mu,
        sigma = sc$sigma,
        valid = TRUE,
        x_train = x_s,
        training_embedding = model$embedding,
        fit_x_key = fit_x_key,
        fit_inv_idx = fit_inv_idx,
        preds_cache = preds_cache
      )
    }, error = function(e) {
      if (verbose) {
        message(sprintf("  [PaCMAP Fit] Failed: %s", conditionMessage(e)))
      }
      list(model = NULL, valid = FALSE)
    })
  },
  apply_func = function(data, gene, state = NULL) {
    if (nrow(data) == 0L) return(numeric(0))
    input_cols <- gene$input_cols
    comp_idx <- if (!is.null(gene$params$comp_idx)) gene$params$comp_idx else 1L
    verbose <- is_verbose()
    if (is.null(state) || !isTRUE(state$valid) || is.null(state$x_train) || is.null(state$model)) {
      if (verbose) {
        message("  [PaCMAP Apply] Skipped because fitted state is invalid or NULL.")
      }
      return(rep(0, nrow(data)))
    }

    preds <- .cached_multi_preds(data, input_cols, state, function() {
      if (!is.null(state$mu) && !is.null(state$sigma)) {
        x <- .fast_extract_and_scale(data, input_cols, stats = state)$X
      } else {
        x <- .extract_numeric_matrix(data, input_cols)
        x[!is.finite(x)] <- 0
      }
      inner_state <- state
      inner_state$preds_cache <- NULL
      .manifold_apply_dedup(
        x = x,
        state = inner_state,
        transform_fn = function(x_u) {
          threads <- max(1L, as.integer(getOption("evoFE.threads", 1L)))
          .pacmap_transform_core(x_u, model = state$model, threads = threads)
        },
        train_preds = state$training_embedding,
        verbose = verbose,
        tag = "PaCMAP Apply"
      )
    })

    if (comp_idx > ncol(preds)) comp_idx <- ncol(preds)
    preds[, comp_idx]
  },
  name_generator = function(gene) .gene_col_name(gene, "pmp")
)

# Random Projection
evo_transformers$random_projection <- create_transformer(
  name = "random_projection",
  type = "multivariate",
  input_type = "numeric",
  fit_func = function(data, gene, target_col = NULL) {
    input_cols <- gene$input_cols
    P <- length(input_cols)
    if (P == 0L) return(list(w = NULL))
    sc <- if (nrow(data) > 0L) .fast_extract_and_scale(data, input_cols) else NULL
    w <- stats::rnorm(P)
    w_norm <- sqrt(sum(w^2))
    w <- if (w_norm == 0) rep(1 / sqrt(P), P) else w / w_norm
    list(w = w, mu = if (!is.null(sc)) sc$mu else NULL, sigma = if (!is.null(sc)) sc$sigma else NULL)
  },
  apply_func = function(data, gene, state = NULL) {
    if (nrow(data) == 0L) return(numeric(0))
    input_cols <- gene$input_cols
    if (is.null(state) || is.null(state$w)) return(rep(0, nrow(data)))
    if (!is.null(state$mu) && !is.null(state$sigma)) {
      x <- .fast_extract_and_scale(data, input_cols, stats = state)$X
    } else {
      x <- .extract_numeric_matrix(data, input_cols)
      x[!is.finite(x)] <- 0
    }
    as.vector(x %*% state$w)
  },
  name_generator = function(gene) .gene_col_name(gene, "rp")
)

# Multiple Correspondence Analysis (MCA)
evo_transformers$mca <- create_transformer(
  name = "mca",
  type = "multivariate",
  input_type = "categorical",
  output_type = "numeric",
  fit_func = function(data, gene, target_col = NULL) {
    input_cols <- gene$input_cols
    D <- length(input_cols)
    N <- nrow(data)
    if (N == 0L || D == 0L) return(list(valid = FALSE))

    ohe <- .cat_cols_to_sparse_ohe(data, input_cols, max_levels = 256L)
    if (is.null(ohe$Z_sp)) return(list(valid = FALSE))

    Z_sp <- ohe$Z_sp
    C_col <- ohe$C_col
    K <- length(C_col)
    if (K == 0L || any(C_col <= 0)) return(list(valid = FALSE))

    tryCatch({
      ZtZ <- if (inherits(Z_sp, "Matrix")) as.matrix(Matrix::crossprod(Z_sp)) else crossprod(Z_sp)
      inv_sqrt_c <- 1.0 / sqrt(C_col)
      G <- (ZtZ - tcrossprod(C_col) / N) * tcrossprod(inv_sqrt_c)
      G <- 0.5 * (G + t(G))

      C <- max(2L, as.integer(round(log2(K))))
      nv <- min(C, K - D)
      if (nv < 2L) nv <- 2L
      nv <- min(nv, N, K)
      if (nv < 1L) return(list(valid = FALSE))

      eig <- eigen(G, symmetric = TRUE)
      V <- eig$vectors[, seq_len(nv), drop = FALSE]
      cat_proj <- .precompute_cat_proj(V, C_col, C_col / N)

      list(
        v = V,
        cat_proj = cat_proj,
        training_levels = ohe$training_levels,
        C_col = C_col,
        N = N,
        D = D,
        valid = TRUE,
        preds_cache = new.env(hash = TRUE, parent = emptyenv())
      )
    }, error = function(e) {
      list(valid = FALSE)
    })
  },
  apply_func = function(data, gene, state = NULL) {
    if (nrow(data) == 0L) return(numeric(0))
    input_cols <- gene$input_cols
    comp_idx <- if (!is.null(gene$params$comp_idx)) gene$params$comp_idx else 1L
    if (is.null(state) || !isTRUE(state$valid)) return(rep(0, nrow(data)))

    preds <- .cached_multi_preds(data, input_cols, state, function() {
      cat_proj <- if (!is.null(state$cat_proj)) {
        state$cat_proj
      } else {
        .precompute_cat_proj(state$v, state$C_col, state$C_col / state$N)
      }
      (1 / sqrt(state$D)) * .project_cat_lookup(
        data, input_cols, state$training_levels, cat_proj$W_cat, cat_proj$offset
      )
    })

    if (comp_idx > ncol(preds)) comp_idx <- ncol(preds)
    as.vector(preds[, comp_idx])
  },
  name_generator = function(gene) .gene_col_name(gene, "mca")
)

# Factor Analysis of Mixed Data (FAMD)
evo_transformers$famd <- create_transformer(
  name = "famd",
  type = "multivariate",
  input_type = "mixed",
  output_type = "numeric",
  fit_func = function(data, gene, target_col = NULL) {
    input_cols <- gene$input_cols
    N <- nrow(data)
    if (N == 0L || length(input_cols) == 0L) return(list(valid = FALSE))

    is_num <- vapply(input_cols, function(col) is.numeric(data[[col]]), logical(1L))
    num_cols <- input_cols[is_num]
    cat_cols <- input_cols[!is_num]
    if (length(num_cols) == 0L && length(cat_cols) == 0L) {
      return(list(valid = FALSE))
    }

    mu <- numeric(0)
    sigma <- numeric(0)
    P_num <- length(num_cols)
    Z_num <- NULL
    if (P_num > 0L) {
      scaled_res <- .fast_extract_and_scale(data, num_cols)
      mu <- scaled_res$mu
      sigma <- scaled_res$sigma
      Z_num <- scaled_res$X
    }

    training_levels <- list()
    Z_sp <- NULL
    C_col <- numeric(0)
    p_col <- numeric(0)
    if (length(cat_cols) > 0L) {
      ohe <- .cat_cols_to_sparse_ohe(data, cat_cols, max_levels = 256L)
      training_levels <- ohe$training_levels
      Z_sp <- ohe$Z_sp
      C_col <- ohe$C_col
      if (length(C_col) > 0L) p_col <- C_col / N
    }

    K <- length(p_col)
    P_tot <- P_num + K
    if (P_tot == 0L) return(list(valid = FALSE))

    tryCatch({
      G_nn <- if (P_num > 0L) crossprod(Z_num) else NULL
      G_cc <- if (K > 0L) {
        ZtZ <- if (inherits(Z_sp, "Matrix")) as.matrix(Matrix::crossprod(Z_sp)) else crossprod(Z_sp)
        inv_sqrt_p <- 1.0 / sqrt(p_col)
        (ZtZ - tcrossprod(C_col) / N) * tcrossprod(inv_sqrt_p)
      } else {
        NULL
      }

      if (P_num > 0L && K > 0L) {
        ZnZc <- if (inherits(Z_sp, "Matrix")) as.matrix(Matrix::crossprod(Z_num, Z_sp)) else crossprod(Z_num, Z_sp)
        G_nc <- sweep(ZnZc - tcrossprod(colSums(Z_num), p_col), 2L, sqrt(p_col), "/")
        G <- rbind(cbind(G_nn, G_nc), cbind(t(G_nc), G_cc))
      } else if (P_num > 0L) {
        G <- G_nn
      } else {
        G <- G_cc
      }

      G <- 0.5 * (G + t(G))
      C <- max(2L, as.integer(round(log2(P_tot))))
      nv <- min(C, N, P_tot)
      if (nv < 1L) return(list(valid = FALSE))

      eig <- eigen(G, symmetric = TRUE)
      V <- eig$vectors[, seq_len(nv), drop = FALSE]
      V_num <- if (P_num > 0L) V[seq_len(P_num), , drop = FALSE] else matrix(0.0, nrow = 0L, ncol = nv)
      V_cat <- if (K > 0L) V[P_num + seq_len(K), , drop = FALSE] else matrix(0.0, nrow = 0L, ncol = nv)
      cat_proj <- if (K > 0L) .precompute_cat_proj(V_cat, p_col, p_col) else NULL

      list(
        v = V,
        V_num = V_num,
        cat_proj = cat_proj,
        mu = mu,
        sigma = sigma,
        training_levels = training_levels,
        p_col = p_col,
        num_cols = num_cols,
        cat_cols = cat_cols,
        valid = TRUE,
        preds_cache = new.env(hash = TRUE, parent = emptyenv())
      )
    }, error = function(e) {
      list(valid = FALSE)
    })
  },
  apply_func = function(data, gene, state = NULL) {
    if (nrow(data) == 0L) return(numeric(0))
    comp_idx <- if (!is.null(gene$params$comp_idx)) gene$params$comp_idx else 1L
    if (is.null(state) || !isTRUE(state$valid)) return(rep(0, nrow(data)))

    N_new <- nrow(data)
    preds <- .cached_multi_preds(data, c(state$num_cols, state$cat_cols), state, function() {
      nv <- ncol(state$v)
      p_out <- matrix(0.0, nrow = N_new, ncol = nv)
      if (length(state$num_cols) > 0L) {
        Z_num <- .fast_extract_and_scale(data, state$num_cols, stats = state)$X
        V_num <- if (!is.null(state$V_num)) {
          state$V_num
        } else {
          state$v[seq_len(length(state$num_cols)), , drop = FALSE]
        }
        p_out <- p_out + Z_num %*% V_num
      }
      if (length(state$cat_cols) > 0L && length(state$p_col) > 0L) {
        cat_proj <- if (!is.null(state$cat_proj)) {
          state$cat_proj
        } else {
          V_cat <- state$v[length(state$num_cols) + seq_len(length(state$p_col)), , drop = FALSE]
          .precompute_cat_proj(V_cat, state$p_col, state$p_col)
        }
        p_out <- p_out + .project_cat_lookup(
          data, state$cat_cols, state$training_levels, cat_proj$W_cat, cat_proj$offset
        )
      }
      p_out
    })

    if (comp_idx > ncol(preds)) comp_idx <- ncol(preds)
    as.vector(preds[, comp_idx])
  },
  name_generator = function(gene) .gene_col_name(gene, "famd")
)

# Between-Class PCA (BCA)
evo_transformers$between_group_pca <- create_transformer(
  name = "between_group_pca",
  type = "multivariate",
  input_type = "mixed",
  output_type = "numeric",
  fit_func = function(data, gene, target_col = NULL) {
    input_cols <- gene$input_cols
    cat_col <- input_cols[1]
    num_cols <- input_cols[-1]
    N <- nrow(data)
    if (N == 0L || length(num_cols) == 0L) return(list(valid = FALSE))

    scaled_res <- .fast_extract_and_scale(data, num_cols)
    mu <- scaled_res$mu
    sigma <- scaled_res$sigma
    Z_num <- scaled_res$X

    cat_vals <- as.character(data[[cat_col]])
    cat_vals[is.na(cat_vals)] <- "NA"
    grp_f <- factor(cat_vals)
    g_cnt <- as.numeric(tabulate(as.integer(grp_f), nbins = nlevels(grp_f)))
    W <- rowsum(Z_num, group = grp_f, reorder = TRUE) / sqrt(g_cnt)

    tryCatch({
      C <- max(2L, as.integer(round(log2(ncol(W)))))
      nv <- min(C, nrow(W), ncol(W))
      if (nv < 1L) return(list(valid = FALSE))
      res <- svd(W, nu = 0, nv = nv)
      list(
        v = res$v,
        mu = mu,
        sigma = sigma,
        num_cols = num_cols,
        valid = TRUE,
        preds_cache = new.env(hash = TRUE, parent = emptyenv())
      )
    }, error = function(e) {
      list(valid = FALSE)
    })
  },
  apply_func = function(data, gene, state = NULL) {
    if (nrow(data) == 0L) return(numeric(0))
    comp_idx <- if (!is.null(gene$params$comp_idx)) gene$params$comp_idx else 1L
    if (is.null(state) || !isTRUE(state$valid)) return(rep(0, nrow(data)))

    preds <- .cached_multi_preds(data, state$num_cols, state, function() {
      scaled_res <- .fast_extract_and_scale(data, state$num_cols, stats = state)
      scaled_res$X %*% state$v
    })

    if (comp_idx > ncol(preds)) comp_idx <- ncol(preds)
    as.vector(preds[, comp_idx])
  },
  name_generator = function(gene) .gene_col_name(gene, "bgpca")
)

# Supervised Between-Group PCA (Supervised BG-PCA)
evo_transformers$supervised_bgpca <- create_transformer(
  name = "supervised_bgpca",
  type = "multivariate",
  input_type = "numeric",
  output_type = "numeric",
  fit_func = function(data, gene, target_col = NULL) {
    if (is.null(target_col)) return(list(valid = FALSE))
    input_cols <- gene$input_cols
    N <- nrow(data)
    if (N == 0L || length(input_cols) == 0L) return(list(valid = FALSE))

    y_raw <- data[[target_col]]
    grps_all <- .target_to_groups(y_raw)
    valid_y <- !is.na(grps_all)
    if (sum(valid_y) < 2L) return(list(valid = FALSE))

    X_raw <- .extract_numeric_matrix(data, input_cols)
    scaled_res <- matrix_impute_and_scale(X_raw[valid_y, , drop = FALSE])
    mu <- scaled_res$mu
    sigma <- scaled_res$sigma
    Z <- scaled_res$X

    grp_f <- factor(grps_all[valid_y])
    G <- nlevels(grp_f)
    if (G < 2L) return(list(valid = FALSE))
    g_cnt <- as.numeric(tabulate(as.integer(grp_f), nbins = G))
    W <- rowsum(Z, group = grp_f, reorder = TRUE) / sqrt(g_cnt)

    tryCatch({
      C <- max(2L, as.integer(round(log2(ncol(W)))))
      V <- .svd_ranked_basis(W, C, G)
      if (is.null(V)) return(list(valid = FALSE))
      nv_eff <- ncol(V)

      folds <- .make_oof_folds(y_raw, data = data)
      u_f <- sort(unique(folds))
      loo_train_list <- NULL
      if (length(u_f) >= 2L) {
        oof_mat <- matrix(0.0, nrow = N, ncol = nv_eff)
        for (fk in u_f) {
          in_k <- which(folds == fk)
          tr_k <- which(folds != fk & valid_y)
          if (length(tr_k) < 2L) next
          grps_k <- .target_to_groups(y_raw[tr_k])
          ok_k <- !is.na(grps_k)
          if (sum(ok_k) < 2L) next
          tr_ok <- tr_k[ok_k]
          grp_k <- factor(grps_k[ok_k])
          G_k <- nlevels(grp_k)
          if (G_k < 2L) next
          sc_k <- matrix_impute_and_scale(X_raw[tr_ok, , drop = FALSE])
          g_cnt_k <- as.numeric(tabulate(as.integer(grp_k), nbins = G_k))
          W_k <- rowsum(sc_k$X, group = grp_k, reorder = TRUE) / sqrt(g_cnt_k)
          V_k <- .svd_ranked_basis(W_k, C, G_k)
          if (is.null(V_k)) next
          V_k <- .align_svd_signs(V, V_k)
          X_in_k <- matrix_impute_and_scale(X_raw[in_k, , drop = FALSE], stats = sc_k)$X
          proj_k <- X_in_k %*% V_k
          m_k <- min(nv_eff, ncol(proj_k))
          oof_mat[in_k, seq_len(m_k)] <- proj_k[, seq_len(m_k), drop = FALSE]
        }
        loo_train_list <- lapply(seq_len(nv_eff), function(m) oof_mat[, m])
      }

      list(
        v = V,
        mu = mu,
        sigma = sigma,
        loo_train_list = loo_train_list,
        valid = TRUE,
        preds_cache = new.env(hash = TRUE, parent = emptyenv())
      )
    }, error = function(e) list(valid = FALSE))
  },
  apply_func = function(data, gene, state = NULL) {
    if (nrow(data) == 0L) return(numeric(0))
    comp_idx <- if (!is.null(gene$params$comp_idx)) gene$params$comp_idx else 1L
    if (is.null(state) || !isTRUE(state$valid)) return(rep(0, nrow(data)))
    input_cols <- gene$input_cols

    preds <- .cached_multi_preds(data, input_cols, state, function() {
      scaled_res <- .fast_extract_and_scale(data, input_cols, stats = state)
      scaled_res$X %*% state$v
    })
    if (comp_idx > ncol(preds)) return(rep(0.0, nrow(data)))
    as.vector(preds[, comp_idx])
  },
  name_generator = function(gene) .gene_col_name(gene, "sbgpca")
)

# Supervised MCA (groups by target, discriminant on categorical features)
evo_transformers$supervised_mca <- create_transformer(
  name = "supervised_mca",
  type = "multivariate",
  input_type = "categorical",
  output_type = "numeric",
  fit_func = function(data, gene, target_col = NULL) {
    if (is.null(target_col)) return(list(valid = FALSE))
    input_cols <- gene$input_cols
    N <- nrow(data)
    D <- length(input_cols)
    if (N == 0L || D == 0L) return(list(valid = FALSE))

    y_raw <- data[[target_col]]
    grps_all <- .target_to_groups(y_raw)
    valid_y <- !is.na(grps_all)
    n_fit <- sum(valid_y)
    if (n_fit < 2L) return(list(valid = FALSE))

    ohe <- .cat_cols_to_sparse_ohe(data, input_cols, max_levels = 256L)
    if (is.null(ohe$Z_sp)) return(list(valid = FALSE))
    Z_sp_all <- ohe$Z_sp
    Z_sp_fit <- if (all(valid_y)) Z_sp_all else Z_sp_all[valid_y, , drop = FALSE]
    C_col_raw <- if (all(valid_y)) ohe$C_col else if (inherits(Z_sp_fit, "Matrix")) as.numeric(Matrix::colSums(Z_sp_fit)) else colSums(Z_sp_fit)
    if (length(C_col_raw) == 0L || any(C_col_raw <= 0)) {
      keep_fit <- which(C_col_raw > 0)
      if (length(keep_fit) == 0L) return(list(valid = FALSE))
      # Re-extract levels strictly on valid_y rows if NA-target rows held exclusive levels
      ohe_fit <- .cat_cols_to_sparse_ohe(data[valid_y, ], input_cols, max_levels = 256L)
      if (is.null(ohe_fit$Z_sp) || length(ohe_fit$C_col) == 0L || any(ohe_fit$C_col <= 0)) return(list(valid = FALSE))
      Z_sp_fit <- ohe_fit$Z_sp
      C_col <- ohe_fit$C_col
      training_levels <- ohe_fit$training_levels
      Z_sp_all <- NULL
    } else {
      C_col <- C_col_raw
      training_levels <- ohe$training_levels
    }
    p_col <- C_col / n_fit

    grp_f <- factor(grps_all[valid_y])
    G <- nlevels(grp_f)
    if (G < 2L) return(list(valid = FALSE))
    g_idx <- as.integer(grp_f)
    g_cnt <- as.numeric(tabulate(g_idx, nbins = G))

    tryCatch({
      S_raw <- .group_sum_sparse(Z_sp_fit, grp_f, g_idx, G)
      W <- sweep((S_raw - tcrossprod(g_cnt, p_col)) / sqrt(g_cnt), 2L, sqrt(C_col), "/")
      C <- max(2L, as.integer(round(log2(ncol(W)))))
      V <- .svd_ranked_basis(W, C, G)
      if (is.null(V)) return(list(valid = FALSE))
      nv_eff <- ncol(V)
      cat_proj <- .precompute_cat_proj(V, C_col, p_col)

      folds <- .make_oof_folds(y_raw, data = data)
      u_f <- sort(unique(folds))
      loo_train_list <- NULL
      if (length(u_f) >= 2L && !is.null(Z_sp_all)) {
        oof_mat <- matrix(0.0, nrow = N, ncol = nv_eff)
        inv_sqrt_d <- 1.0 / sqrt(D)
        for (fk in u_f) {
          in_k <- which(folds == fk)
          tr_k <- which(folds != fk & valid_y)
          if (length(tr_k) < 2L) next
          grps_k <- .target_to_groups(y_raw[tr_k])
          ok_k <- !is.na(grps_k)
          if (sum(ok_k) < 2L) next
          tr_ok <- tr_k[ok_k]
          n_tr <- length(tr_ok)
          grp_k <- factor(grps_k[ok_k])
          G_k <- nlevels(grp_k)
          if (G_k < 2L) next
          Z_k <- Z_sp_all[tr_ok, , drop = FALSE]
          C_k_raw <- if (inherits(Z_k, "Matrix")) as.numeric(Matrix::colSums(Z_k)) else colSums(Z_k)
          keep_c <- which(C_k_raw > 0)
          if (length(keep_c) == 0L) next
          Z_k <- Z_k[, keep_c, drop = FALSE]
          C_k <- C_k_raw[keep_c]
          p_k <- C_k / n_tr
          g_idx_k <- as.integer(grp_k)
          g_cnt_k <- as.numeric(tabulate(g_idx_k, nbins = G_k))
          S_k <- .group_sum_sparse(Z_k, grp_k, g_idx_k, G_k)
          W_k <- sweep((S_k - tcrossprod(g_cnt_k, p_k)) / sqrt(g_cnt_k), 2L, sqrt(C_k), "/")
          V_k <- .svd_ranked_basis(W_k, C, G_k)
          if (is.null(V_k)) next
          V_k <- .align_svd_signs(V, V_k, keep_c)
          cat_proj_k <- .precompute_cat_proj(V_k, C_k, p_k)
          Z_in_k <- Z_sp_all[in_k, keep_c, drop = FALSE]
          nv_k <- ncol(V_k)
          proj_k <- inv_sqrt_d * (
            as.matrix(Z_in_k %*% cat_proj_k$W_cat) -
              matrix(rep(cat_proj_k$offset, each = length(in_k)), nrow = length(in_k), ncol = nv_k)
          )
          m_k <- min(nv_eff, nv_k)
          oof_mat[in_k, seq_len(m_k)] <- proj_k[, seq_len(m_k), drop = FALSE]
        }
        loo_train_list <- lapply(seq_len(nv_eff), function(m) oof_mat[, m])
      }

      list(
        v = V,
        cat_proj = cat_proj,
        training_levels = training_levels,
        C_col = C_col,
        N = n_fit,
        D = D,
        loo_train_list = loo_train_list,
        valid = TRUE,
        preds_cache = new.env(hash = TRUE, parent = emptyenv())
      )
    }, error = function(e) list(valid = FALSE))
  },
  apply_func = function(data, gene, state = NULL) {
    if (nrow(data) == 0L) return(numeric(0))
    input_cols <- gene$input_cols
    comp_idx <- if (!is.null(gene$params$comp_idx)) gene$params$comp_idx else 1L
    if (is.null(state) || !isTRUE(state$valid)) return(rep(0, nrow(data)))

    preds <- .cached_multi_preds(data, input_cols, state, function() {
      cat_proj <- if (!is.null(state$cat_proj)) {
        state$cat_proj
      } else {
        .precompute_cat_proj(state$v, state$C_col, state$C_col / state$N)
      }
      (1 / sqrt(state$D)) * .project_cat_lookup(
        data, input_cols, state$training_levels, cat_proj$W_cat, cat_proj$offset
      )
    })
    if (comp_idx > ncol(preds)) return(rep(0.0, nrow(data)))
    as.vector(preds[, comp_idx])
  },
  name_generator = function(gene) .gene_col_name(gene, "smca")
)

# Supervised FAMD (groups by target, discriminant on mixed features)
evo_transformers$supervised_famd <- create_transformer(
  name = "supervised_famd",
  type = "multivariate",
  input_type = "mixed",
  output_type = "numeric",
  fit_func = function(data, gene, target_col = NULL) {
    if (is.null(target_col)) return(list(valid = FALSE))
    input_cols <- gene$input_cols
    N <- nrow(data)
    if (N == 0L || length(input_cols) == 0L) return(list(valid = FALSE))

    is_num <- vapply(input_cols, function(col) is.numeric(data[[col]]), logical(1L))
    num_cols <- input_cols[is_num]
    cat_cols <- input_cols[!is_num]
    if (length(num_cols) == 0L && length(cat_cols) == 0L) return(list(valid = FALSE))

    y_raw <- data[[target_col]]
    grps_all <- .target_to_groups(y_raw)
    valid_y <- !is.na(grps_all)
    n_fit <- sum(valid_y)
    if (n_fit < 2L) return(list(valid = FALSE))

    mu <- numeric(0)
    sigma <- numeric(0)
    P_num <- length(num_cols)
    X_num_raw <- NULL
    Z_num <- NULL
    if (P_num > 0L) {
      X_num_raw <- .extract_numeric_matrix(data, num_cols)
      scaled_res <- matrix_impute_and_scale(X_num_raw[valid_y, , drop = FALSE])
      mu <- scaled_res$mu
      sigma <- scaled_res$sigma
      Z_num <- scaled_res$X
    }

    training_levels <- list()
    Z_sp_all <- NULL
    Z_sp_fit <- NULL
    C_col <- numeric(0)
    p_col <- numeric(0)
    if (length(cat_cols) > 0L) {
      ohe <- .cat_cols_to_sparse_ohe(data, cat_cols, max_levels = 256L)
      training_levels <- ohe$training_levels
      Z_sp_all <- ohe$Z_sp
      if (!is.null(Z_sp_all)) {
        Z_sp_fit <- if (all(valid_y)) Z_sp_all else Z_sp_all[valid_y, , drop = FALSE]
        C_col <- if (all(valid_y)) ohe$C_col else if (inherits(Z_sp_fit, "Matrix")) as.numeric(Matrix::colSums(Z_sp_fit)) else colSums(Z_sp_fit)
        if (any(C_col <= 0)) {
          ohe_fit <- .cat_cols_to_sparse_ohe(data[valid_y, ], cat_cols, max_levels = 256L)
          training_levels <- ohe_fit$training_levels
          Z_sp_fit <- ohe_fit$Z_sp
          C_col <- ohe_fit$C_col
          Z_sp_all <- NULL
        }
        if (length(C_col) > 0L) p_col <- C_col / n_fit
      }
    }

    K <- length(p_col)
    P_tot <- P_num + K
    if (P_tot == 0L) return(list(valid = FALSE))

    grp_f <- factor(grps_all[valid_y])
    G <- nlevels(grp_f)
    if (G < 2L) return(list(valid = FALSE))
    g_idx <- as.integer(grp_f)
    g_cnt <- as.numeric(tabulate(g_idx, nbins = G))

    tryCatch({
      W_num <- if (P_num > 0L) rowsum(Z_num, group = grp_f, reorder = TRUE) / sqrt(g_cnt) else NULL
      W_cat <- if (K > 0L) {
        S_raw <- .group_sum_sparse(Z_sp_fit, grp_f, g_idx, G)
        sweep((S_raw - tcrossprod(g_cnt, p_col)) / sqrt(g_cnt), 2L, sqrt(p_col), "/")
      } else {
        NULL
      }

      W <- if (!is.null(W_num) && !is.null(W_cat)) {
        cbind(W_num, W_cat)
      } else if (!is.null(W_num)) {
        W_num
      } else {
        W_cat
      }

      C <- max(2L, as.integer(round(log2(ncol(W)))))
      V <- .svd_ranked_basis(W, C, G)
      if (is.null(V)) return(list(valid = FALSE))
      nv_eff <- ncol(V)
      V_num <- if (P_num > 0L) V[seq_len(P_num), , drop = FALSE] else matrix(0.0, nrow = 0L, ncol = nv_eff)
      V_cat <- if (K > 0L) V[P_num + seq_len(K), , drop = FALSE] else matrix(0.0, nrow = 0L, ncol = nv_eff)
      cat_proj <- if (K > 0L) .precompute_cat_proj(V_cat, p_col, p_col) else NULL

      folds <- .make_oof_folds(y_raw, data = data)
      u_f <- sort(unique(folds))
      loo_train_list <- NULL
      if (length(u_f) >= 2L && (K == 0L || !is.null(Z_sp_all))) {
        oof_mat <- matrix(0.0, nrow = N, ncol = nv_eff)
        for (fk in u_f) {
          in_k <- which(folds == fk)
          tr_k <- which(folds != fk & valid_y)
          if (length(tr_k) < 2L) next
          grps_k <- .target_to_groups(y_raw[tr_k])
          ok_k <- !is.na(grps_k)
          if (sum(ok_k) < 2L) next
          tr_ok <- tr_k[ok_k]
          n_tr <- length(tr_ok)
          grp_k <- factor(grps_k[ok_k])
          G_k <- nlevels(grp_k)
          if (G_k < 2L) next
          g_idx_k <- as.integer(grp_k)
          g_cnt_k <- as.numeric(tabulate(g_idx_k, nbins = G_k))

          sc_k <- NULL
          W_num_k <- if (P_num > 0L) {
            sc_k <- matrix_impute_and_scale(X_num_raw[tr_ok, , drop = FALSE])
            rowsum(sc_k$X, group = grp_k, reorder = TRUE) / sqrt(g_cnt_k)
          } else {
            NULL
          }

          keep_c <- integer(0)
          p_k <- numeric(0)
          W_cat_k <- NULL
          if (K > 0L) {
            Z_k <- Z_sp_all[tr_ok, , drop = FALSE]
            C_k_raw <- if (inherits(Z_k, "Matrix")) as.numeric(Matrix::colSums(Z_k)) else colSums(Z_k)
            keep_c <- which(C_k_raw > 0)
            if (length(keep_c) > 0L) {
              Z_k <- Z_k[, keep_c, drop = FALSE]
              p_k <- C_k_raw[keep_c] / n_tr
              S_k <- .group_sum_sparse(Z_k, grp_k, g_idx_k, G_k)
              W_cat_k <- sweep((S_k - tcrossprod(g_cnt_k, p_k)) / sqrt(g_cnt_k), 2L, sqrt(p_k), "/")
            }
          }

          W_k <- if (!is.null(W_num_k) && !is.null(W_cat_k)) {
            cbind(W_num_k, W_cat_k)
          } else if (!is.null(W_num_k)) {
            W_num_k
          } else {
            W_cat_k
          }
          if (is.null(W_k)) next

          V_k <- .svd_ranked_basis(W_k, C, G_k)
          if (is.null(V_k)) next
          active_idx <- c(
            if (P_num > 0L) seq_len(P_num) else integer(0),
            if (length(keep_c) > 0L) P_num + keep_c else integer(0)
          )
          V_k <- .align_svd_signs(V, V_k, active_idx)
          nv_k <- ncol(V_k)
          proj_k <- matrix(0.0, nrow = length(in_k), ncol = nv_k)
          if (P_num > 0L) {
            Z_num_in <- matrix_impute_and_scale(X_num_raw[in_k, , drop = FALSE], stats = sc_k)$X
            proj_k <- proj_k + Z_num_in %*% V_k[seq_len(P_num), , drop = FALSE]
          }
          if (length(keep_c) > 0L) {
            V_cat_k <- V_k[P_num + seq_len(length(keep_c)), , drop = FALSE]
            cat_proj_k <- .precompute_cat_proj(V_cat_k, p_k, p_k)
            Z_in_k <- Z_sp_all[in_k, keep_c, drop = FALSE]
            proj_k <- proj_k + (
              as.matrix(Z_in_k %*% cat_proj_k$W_cat) -
                matrix(rep(cat_proj_k$offset, each = length(in_k)), nrow = length(in_k), ncol = nv_k)
            )
          }
          m_k <- min(nv_eff, nv_k)
          oof_mat[in_k, seq_len(m_k)] <- proj_k[, seq_len(m_k), drop = FALSE]
        }
        loo_train_list <- lapply(seq_len(nv_eff), function(m) oof_mat[, m])
      }

      list(
        v = V,
        V_num = V_num,
        cat_proj = cat_proj,
        mu = mu,
        sigma = sigma,
        training_levels = training_levels,
        p_col = p_col,
        num_cols = num_cols,
        cat_cols = cat_cols,
        loo_train_list = loo_train_list,
        valid = TRUE,
        preds_cache = new.env(hash = TRUE, parent = emptyenv())
      )
    }, error = function(e) list(valid = FALSE))
  },
  apply_func = function(data, gene, state = NULL) {
    if (nrow(data) == 0L) return(numeric(0))
    comp_idx <- if (!is.null(gene$params$comp_idx)) gene$params$comp_idx else 1L
    if (is.null(state) || !isTRUE(state$valid)) return(rep(0, nrow(data)))

    N_new <- nrow(data)
    preds <- .cached_multi_preds(data, c(state$num_cols, state$cat_cols), state, function() {
      nv <- ncol(state$v)
      p_out <- matrix(0.0, nrow = N_new, ncol = nv)
      if (length(state$num_cols) > 0L) {
        Z_num <- .fast_extract_and_scale(data, state$num_cols, stats = state)$X
        V_num <- if (!is.null(state$V_num)) {
          state$V_num
        } else {
          state$v[seq_len(length(state$num_cols)), , drop = FALSE]
        }
        p_out <- p_out + Z_num %*% V_num
      }
      if (length(state$cat_cols) > 0L && length(state$p_col) > 0L) {
        cat_proj <- if (!is.null(state$cat_proj)) {
          state$cat_proj
        } else {
          V_cat <- state$v[length(state$num_cols) + seq_len(length(state$p_col)), , drop = FALSE]
          .precompute_cat_proj(V_cat, state$p_col, state$p_col)
        }
        p_out <- p_out + .project_cat_lookup(
          data, state$cat_cols, state$training_levels, cat_proj$W_cat, cat_proj$offset
        )
      }
      p_out
    })
    if (comp_idx > ncol(preds)) return(rep(0.0, nrow(data)))
    as.vector(preds[, comp_idx])
  },
  name_generator = function(gene) .gene_col_name(gene, "sfamd")
)

# Swap-Noise Denoising Autoencoder (Transductive Self-Supervised Representation + Recon Anomaly Score)
evo_transformers$dae_embed <- create_transformer(
  name = "dae_embed",
  type = "multivariate",
  input_type = "numeric",
  fit_func = function(data, gene, target_col = NULL) {
    input_cols <- gene$input_cols
    n_rows <- nrow(data)
    if (n_rows < 16L || length(input_cols) < 2L) {
      return(list(model = NULL, valid = FALSE))
    }
    x_mat <- .extract_numeric_matrix(data, input_cols)
    # Deterministic cap on huge datasets so DAE fits swiftly while capturing full distribution
    max_fit_rows <- as.integer(getOption("evoFE.max_clustering_size", 50000L))
    if (!is.finite(max_fit_rows) || max_fit_rows < 500L) max_fit_rows <- 50000L
    if (n_rows > max_fit_rows) {
      sub_idx <- as.integer(round(seq.int(1L, n_rows, length.out = max_fit_rows)))
      x_fit <- x_mat[sub_idx, , drop = FALSE]
    } else {
      x_fit <- x_mat
    }

    D <- ncol(x_fit)
    latent_dim <- max(2L, min(6L, as.integer(round(log2(D))) + 1L))
    hidden_dim <- max(24L, min(96L, as.integer(4L * D)))
    swap_prob <- if (!is.null(gene$params$swap_prob) && is.finite(gene$params$swap_prob)) {
      as.numeric(gene$params$swap_prob)
    } else {
      0.15
    }
    n_epochs <- if (nrow(x_fit) > 20000L) 16L else 24L
    batch_size <- min(256L, max(32L, as.integer(nrow(x_fit) %/% 8L)))
    threads <- max(1L, as.integer(getOption("evoFE.threads", 1L)))

    mod <- tryCatch(
      rcpp_dae_fit(
        x = x_fit,
        latent_dim = latent_dim,
        hidden_dim = hidden_dim,
        n_epochs = n_epochs,
        batch_size = batch_size,
        swap_prob = swap_prob,
        lr = 0.005,
        weight_decay = 1e-4,
        seed = 42L,
        threads = threads
      ),
      error = function(e) NULL
    )
    if (is.null(mod) || !isTRUE(mod$valid)) {
      return(list(model = NULL, valid = FALSE))
    }
    list(
      model = mod,
      valid = TRUE,
      latent_dim = latent_dim,
      preds_cache = new.env(hash = TRUE, parent = emptyenv())
    )
  },
  apply_func = function(data, gene, state = NULL) {
    n_rows <- nrow(data)
    if (n_rows == 0L) return(numeric(0))
    comp_idx <- if (!is.null(gene$params$comp_idx)) as.integer(gene$params$comp_idx) else 1L
    if (is.null(state) || !isTRUE(state$valid) || is.null(state$model)) {
      return(rep(0.0, n_rows))
    }
    input_cols <- gene$input_cols
    preds <- .cached_multi_preds(data, input_cols, state, function() {
      x_mat <- .extract_numeric_matrix(data, input_cols)
      threads <- max(1L, as.integer(getOption("evoFE.threads", 1L)))
      rcpp_dae_transform(state$model, x_mat, include_recon_error = TRUE, threads = threads)
    })
    if (is.null(preds) || ncol(preds) == 0L) return(rep(0.0, n_rows))
    if (comp_idx > ncol(preds)) comp_idx <- ncol(preds)
    as.vector(preds[, comp_idx])
  },
  name_generator = function(gene) .gene_col_name(gene, "dae")
)

# Regularized Shrinkage Mahalanobis Anomaly Distance (Transductive Unsupervised)
evo_transformers$mahalanobis_dist <- create_transformer(
  name = "mahalanobis_dist",
  type = "multivariate",
  input_type = "numeric",
  fit_func = function(data, gene, target_col = NULL) {
    input_cols <- gene$input_cols
    n_rows <- nrow(data)
    if (n_rows < 8L || length(input_cols) < 2L) {
      return(list(valid = FALSE))
    }
    sc <- .fast_extract_and_scale(data, input_cols)
    Z <- sc$X
    D <- ncol(Z)
    if (D < 2L || nrow(Z) < 8L) return(list(valid = FALSE))
    # Cap fit subsample deterministically for covariance estimate on huge tables
    Z_fit <- if (nrow(Z) > 50000L) {
      Z[as.integer(round(seq.int(1L, nrow(Z), length.out = 50000L))), , drop = FALSE]
    } else {
      Z
    }
    cov_m <- crossprod(Z_fit) / max(1.0, as.numeric(nrow(Z_fit) - 1L))
    cov_m[!is.finite(cov_m)] <- 0.0
    # Ledoit-Wolf style ridge shrinkage toward identity guarantees strict positive-definiteness
    S <- 0.95 * cov_m + 0.05 * diag(D)
    R_chol <- tryCatch(chol(S), error = function(e) diag(D))
    L_inv <- tryCatch(backsolve(R_chol, diag(D)), error = function(e) diag(D))
    list(
      valid = TRUE,
      mu = sc$mu,
      sigma = sc$sigma,
      L_inv = L_inv,
      in_dim = D
    )
  },
  apply_func = function(data, gene, state = NULL) {
    n_rows <- nrow(data)
    if (n_rows == 0L) return(numeric(0))
    if (is.null(state) || !isTRUE(state$valid) || is.null(state$L_inv)) {
      return(rep(0.0, n_rows))
    }
    Z <- .fast_extract_and_scale(data, gene$input_cols, stats = state)$X
    W <- Z %*% state$L_inv
    d2 <- rowSums(W * W) / max(1.0, as.numeric(state$in_dim))
    out <- log1p(pmax(0.0, d2))
    out[!is.finite(out)] <- 0.0
    as.numeric(out)
  },
  name_generator = function(gene) .gene_col_name(gene, "maha")
)
