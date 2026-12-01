# Dimension-reduction transformers: PCA, SVD, UMAP, MCA, FAMD, BG-PCA (+ supervised variants).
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

.hash_dr_input <- function(data, cols) {
  digest::digest(lapply(cols, function(col) data[[col]]), algo = "xxhash64")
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
    x <- .extract_numeric_matrix(data, input_cols)
    tryCatch({
      sc <- matrix_impute_and_scale(x)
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
    comp_idx <- if (!is.null(gene$params$comp_idx)) gene$params$comp_idx else 1
    if (is.null(state) || !state$valid) return(rep(0, nrow(data)))
    x <- .extract_numeric_matrix(data, input_cols)
    if (!is.null(state$mu) && !is.null(state$sigma)) {
      x_use <- matrix_impute_and_scale(x, stats = state)$X
      if (!is.null(state$keep_cols)) x_use <- x_use[, state$keep_cols, drop = FALSE]
    } else {
      x[!is.finite(x)] <- 0
      x_use <- x
    }

    if (is.null(state$preds_cache)) {
      preds <- stats::predict(state$model, x_use)
    } else {
      x_key <- digest::digest(x_use, algo = "xxhash64")
      if (exists(x_key, envir = state$preds_cache)) {
        preds <- get(x_key, envir = state$preds_cache)
      } else {
        preds <- stats::predict(state$model, x_use)
        assign(x_key, preds, envir = state$preds_cache)
      }
    }

    if (comp_idx > ncol(preds)) comp_idx <- ncol(preds)
    preds[, comp_idx]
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
    x <- .extract_numeric_matrix(data, input_cols)
    tryCatch({
      sc <- matrix_impute_and_scale(x)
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
    comp_idx <- if (!is.null(gene$params$comp_idx)) gene$params$comp_idx else 1
    if (is.null(state) || !state$valid) return(rep(0, nrow(data)))
    x <- .extract_numeric_matrix(data, input_cols)
    if (!is.null(state$mu) && !is.null(state$sigma)) {
      x <- matrix_impute_and_scale(x, stats = state)$X
    } else {
      x[!is.finite(x)] <- 0
    }

    if (is.null(state$preds_cache)) {
      preds <- x %*% state$v
    } else {
      x_key <- digest::digest(x, algo = "xxhash64")
      if (exists(x_key, envir = state$preds_cache)) {
        preds <- get(x_key, envir = state$preds_cache)
      } else {
        preds <- x %*% state$v
        assign(x_key, preds, envir = state$preds_cache)
      }
    }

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
    sc <- matrix_impute_and_scale(.extract_numeric_matrix(data, input_cols))
    x <- sc$X

    verbose <- is_verbose()
    if (!requireNamespace("uwot", quietly = TRUE)) {
      if (verbose) message("  [UMAP Fit] Failed: uwot package is not available")
      return(list(model = NULL, valid = FALSE))
    }
    x_s <- .cluster_prep_x(x, min_rows = 15, verbose = verbose, tag = "UMAP Fit")
    if (is.null(x_s)) {
      x_s <- x
    }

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
    comp_idx <- if (!is.null(gene$params$comp_idx)) gene$params$comp_idx else 1
    verbose <- is_verbose()
    if (is.null(state) || !state$valid || is.null(state$x_train)) {
      if (verbose) {
        message("  [UMAP Apply] Skipped because fitted state is invalid or NULL.")
      }
      return(rep(0, nrow(data)))
    }
    if (!requireNamespace("uwot", quietly = TRUE)) {
      if (verbose) message("  [UMAP Apply] uwot package is not available.")
      return(rep(0, nrow(data)))
    }
    x <- .extract_numeric_matrix(data, input_cols)
    if (!is.null(state$mu) && !is.null(state$sigma)) {
      x <- matrix_impute_and_scale(x, stats = state)$X
    } else {
      x[!is.finite(x)] <- 0
    }

    compute <- function() {
      if (nrow(x) == nrow(state$x_train) && all(x == state$x_train)) {
        if (verbose) {
          message("  [UMAP Apply] (Fast Path): using cached training predictions. 0.000 s")
        }
        state$training_embedding
      } else {
        t0 <- Sys.time()
        threads <- max(1L, as.integer(getOption("evoFE.threads", 1L)))
        preds <- uwot::umap_transform(x, model = state$model, n_threads = threads,
                                      n_sgd_threads = threads, batch = (threads > 1L),
                                      verbose = FALSE)
        if (verbose) {
          message(sprintf("  [UMAP Apply] Transform: %d test rows. %.3f s",
                          nrow(x), as.numeric(difftime(Sys.time(), t0, units = "secs"))))
        }
        preds
      }
    }

    if (is.null(state$preds_cache)) {
      preds <- compute()
    } else {
      x_key <- digest::digest(x, algo = "xxhash64")
      if (exists(x_key, envir = state$preds_cache)) {
        preds <- get(x_key, envir = state$preds_cache)
      } else {
        preds <- compute()
        assign(x_key, preds, envir = state$preds_cache)
      }
    }

    if (comp_idx > ncol(preds)) comp_idx <- ncol(preds)
    preds[, comp_idx]
  },
  name_generator = function(gene) .gene_col_name(gene, "ump")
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
    sc <- if (nrow(data) > 0L) matrix_impute_and_scale(.extract_numeric_matrix(data, input_cols)) else NULL
    w <- stats::rnorm(P)
    w_norm <- sqrt(sum(w^2))
    w <- if (w_norm == 0) rep(1 / sqrt(P), P) else w / w_norm
    list(w = w, mu = if (!is.null(sc)) sc$mu else NULL, sigma = if (!is.null(sc)) sc$sigma else NULL)
  },
  apply_func = function(data, gene, state = NULL) {
    if (nrow(data) == 0L) return(numeric(0))
    input_cols <- gene$input_cols
    if (is.null(state) || is.null(state$w)) return(rep(0, nrow(data)))
    x <- .extract_numeric_matrix(data, input_cols)
    if (!is.null(state$mu) && !is.null(state$sigma)) {
      x <- matrix_impute_and_scale(x, stats = state)$X
    } else {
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

    compute <- function() {
      cat_proj <- if (!is.null(state$cat_proj)) {
        state$cat_proj
      } else {
        .precompute_cat_proj(state$v, state$C_col, state$C_col / state$N)
      }
      (1 / sqrt(state$D)) * .project_cat_lookup(
        data, input_cols, state$training_levels, cat_proj$W_cat, cat_proj$offset
      )
    }

    if (is.null(state$preds_cache)) {
      preds <- compute()
    } else {
      x_key <- .hash_dr_input(data, input_cols)
      if (exists(x_key, envir = state$preds_cache)) {
        preds <- get(x_key, envir = state$preds_cache)
      } else {
        preds <- compute()
        assign(x_key, preds, envir = state$preds_cache)
      }
    }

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
      scaled_res <- matrix_impute_and_scale(.extract_numeric_matrix(data, num_cols))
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
    compute <- function() {
      nv <- ncol(state$v)
      preds <- matrix(0.0, nrow = N_new, ncol = nv)
      if (length(state$num_cols) > 0L) {
        Z_num <- matrix_impute_and_scale(.extract_numeric_matrix(data, state$num_cols), stats = state)$X
        V_num <- if (!is.null(state$V_num)) {
          state$V_num
        } else {
          state$v[seq_len(length(state$num_cols)), , drop = FALSE]
        }
        preds <- preds + Z_num %*% V_num
      }
      if (length(state$cat_cols) > 0L && length(state$p_col) > 0L) {
        cat_proj <- if (!is.null(state$cat_proj)) {
          state$cat_proj
        } else {
          V_cat <- state$v[length(state$num_cols) + seq_len(length(state$p_col)), , drop = FALSE]
          .precompute_cat_proj(V_cat, state$p_col, state$p_col)
        }
        preds <- preds + .project_cat_lookup(
          data, state$cat_cols, state$training_levels, cat_proj$W_cat, cat_proj$offset
        )
      }
      preds
    }

    if (is.null(state$preds_cache)) {
      preds <- compute()
    } else {
      x_key <- .hash_dr_input(data, c(state$num_cols, state$cat_cols))
      if (exists(x_key, envir = state$preds_cache)) {
        preds <- get(x_key, envir = state$preds_cache)
      } else {
        preds <- compute()
        assign(x_key, preds, envir = state$preds_cache)
      }
    }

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

    scaled_res <- matrix_impute_and_scale(.extract_numeric_matrix(data, num_cols))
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

    compute <- function() {
      scaled_res <- matrix_impute_and_scale(.extract_numeric_matrix(data, state$num_cols), stats = state)
      scaled_res$X %*% state$v
    }

    if (is.null(state$preds_cache)) {
      preds <- compute()
    } else {
      x_key <- .hash_dr_input(data, state$num_cols)
      if (exists(x_key, envir = state$preds_cache)) {
        preds <- get(x_key, envir = state$preds_cache)
      } else {
        preds <- compute()
        assign(x_key, preds, envir = state$preds_cache)
      }
    }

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

    X_raw <- .extract_numeric_matrix(data, input_cols)
    scaled_res <- matrix_impute_and_scale(X_raw)
    mu <- scaled_res$mu
    sigma <- scaled_res$sigma
    Z <- scaled_res$X

    grps <- .target_to_groups(data[[target_col]])
    grps[is.na(grps)] <- "NA"
    grp_f <- factor(grps)
    G <- nlevels(grp_f)
    if (G < 2L) return(list(valid = FALSE))
    g_cnt <- as.numeric(tabulate(as.integer(grp_f), nbins = G))
    W <- rowsum(Z, group = grp_f, reorder = TRUE) / sqrt(g_cnt)

    tryCatch({
      C <- max(2L, as.integer(round(log2(ncol(W)))))
      V <- .svd_ranked_basis(W, C, G)
      if (is.null(V)) return(list(valid = FALSE))
      nv_eff <- ncol(V)

      folds <- .make_oof_folds(data[[target_col]], data = data)
      u_f <- sort(unique(folds))
      loo_train_list <- NULL
      if (length(u_f) >= 2L) {
        oof_mat <- matrix(0.0, nrow = N, ncol = nv_eff)
        for (fk in u_f) {
          in_k <- which(folds == fk)
          tr_k <- which(folds != fk)
          if (length(tr_k) < 2L) next
          grp_k <- factor(grps[tr_k])
          G_k <- nlevels(grp_k)
          if (G_k < 2L) next
          sc_k <- matrix_impute_and_scale(X_raw[tr_k, , drop = FALSE])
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

    compute <- function() {
      scaled_res <- matrix_impute_and_scale(.extract_numeric_matrix(data, input_cols), stats = state)
      scaled_res$X %*% state$v
    }

    if (is.null(state$preds_cache)) {
      preds <- compute()
    } else {
      x_key <- .hash_dr_input(data, input_cols)
      if (exists(x_key, envir = state$preds_cache)) {
        preds <- get(x_key, envir = state$preds_cache)
      } else {
        preds <- compute()
        assign(x_key, preds, envir = state$preds_cache)
      }
    }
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

    ohe <- .cat_cols_to_sparse_ohe(data, input_cols, max_levels = 256L)
    if (is.null(ohe$Z_sp)) return(list(valid = FALSE))
    Z_sp <- ohe$Z_sp
    C_col <- ohe$C_col
    if (length(C_col) == 0L || any(C_col <= 0)) return(list(valid = FALSE))
    p_col <- C_col / N

    grps <- .target_to_groups(data[[target_col]])
    grps[is.na(grps)] <- "NA"
    grp_f <- factor(grps)
    G <- nlevels(grp_f)
    if (G < 2L) return(list(valid = FALSE))
    g_idx <- as.integer(grp_f)
    g_cnt <- as.numeric(tabulate(g_idx, nbins = G))

    tryCatch({
      S_raw <- .group_sum_sparse(Z_sp, grp_f, g_idx, G)
      W <- sweep((S_raw - tcrossprod(g_cnt, p_col)) / sqrt(g_cnt), 2L, sqrt(C_col), "/")
      C <- max(2L, as.integer(round(log2(ncol(W)))))
      V <- .svd_ranked_basis(W, C, G)
      if (is.null(V)) return(list(valid = FALSE))
      nv_eff <- ncol(V)
      cat_proj <- .precompute_cat_proj(V, C_col, p_col)

      folds <- .make_oof_folds(data[[target_col]], data = data)
      u_f <- sort(unique(folds))
      loo_train_list <- NULL
      if (length(u_f) >= 2L) {
        oof_mat <- matrix(0.0, nrow = N, ncol = nv_eff)
        inv_sqrt_d <- 1.0 / sqrt(D)
        for (fk in u_f) {
          in_k <- which(folds == fk)
          tr_k <- which(folds != fk)
          n_tr <- length(tr_k)
          if (n_tr < 2L) next
          grp_k <- factor(grps[tr_k])
          G_k <- nlevels(grp_k)
          if (G_k < 2L) next
          Z_k <- Z_sp[tr_k, , drop = FALSE]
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
          Z_in_k <- Z_sp[in_k, keep_c, drop = FALSE]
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
        training_levels = ohe$training_levels,
        C_col = C_col,
        N = N,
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

    compute <- function() {
      cat_proj <- if (!is.null(state$cat_proj)) {
        state$cat_proj
      } else {
        .precompute_cat_proj(state$v, state$C_col, state$C_col / state$N)
      }
      (1 / sqrt(state$D)) * .project_cat_lookup(
        data, input_cols, state$training_levels, cat_proj$W_cat, cat_proj$offset
      )
    }

    if (is.null(state$preds_cache)) {
      preds <- compute()
    } else {
      x_key <- .hash_dr_input(data, input_cols)
      if (exists(x_key, envir = state$preds_cache)) {
        preds <- get(x_key, envir = state$preds_cache)
      } else {
        preds <- compute()
        assign(x_key, preds, envir = state$preds_cache)
      }
    }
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

    mu <- numeric(0)
    sigma <- numeric(0)
    P_num <- length(num_cols)
    X_num_raw <- NULL
    Z_num <- NULL
    if (P_num > 0L) {
      X_num_raw <- .extract_numeric_matrix(data, num_cols)
      scaled_res <- matrix_impute_and_scale(X_num_raw)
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

    grps <- .target_to_groups(data[[target_col]])
    grps[is.na(grps)] <- "NA"
    grp_f <- factor(grps)
    G <- nlevels(grp_f)
    if (G < 2L) return(list(valid = FALSE))
    g_idx <- as.integer(grp_f)
    g_cnt <- as.numeric(tabulate(g_idx, nbins = G))

    tryCatch({
      W_num <- if (P_num > 0L) rowsum(Z_num, group = grp_f, reorder = TRUE) / sqrt(g_cnt) else NULL
      W_cat <- if (K > 0L) {
        S_raw <- .group_sum_sparse(Z_sp, grp_f, g_idx, G)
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

      folds <- .make_oof_folds(data[[target_col]], data = data)
      u_f <- sort(unique(folds))
      loo_train_list <- NULL
      if (length(u_f) >= 2L) {
        oof_mat <- matrix(0.0, nrow = N, ncol = nv_eff)
        for (fk in u_f) {
          in_k <- which(folds == fk)
          tr_k <- which(folds != fk)
          n_tr <- length(tr_k)
          if (n_tr < 2L) next
          grp_k <- factor(grps[tr_k])
          G_k <- nlevels(grp_k)
          if (G_k < 2L) next
          g_idx_k <- as.integer(grp_k)
          g_cnt_k <- as.numeric(tabulate(g_idx_k, nbins = G_k))

          sc_k <- NULL
          W_num_k <- if (P_num > 0L) {
            sc_k <- matrix_impute_and_scale(X_num_raw[tr_k, , drop = FALSE])
            rowsum(sc_k$X, group = grp_k, reorder = TRUE) / sqrt(g_cnt_k)
          } else {
            NULL
          }

          keep_c <- integer(0)
          p_k <- numeric(0)
          W_cat_k <- NULL
          if (K > 0L) {
            Z_k <- Z_sp[tr_k, , drop = FALSE]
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
            Z_in_k <- Z_sp[in_k, keep_c, drop = FALSE]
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
    compute <- function() {
      nv <- ncol(state$v)
      preds <- matrix(0.0, nrow = N_new, ncol = nv)
      if (length(state$num_cols) > 0L) {
        Z_num <- matrix_impute_and_scale(.extract_numeric_matrix(data, state$num_cols), stats = state)$X
        V_num <- if (!is.null(state$V_num)) {
          state$V_num
        } else {
          state$v[seq_len(length(state$num_cols)), , drop = FALSE]
        }
        preds <- preds + Z_num %*% V_num
      }
      if (length(state$cat_cols) > 0L && length(state$p_col) > 0L) {
        cat_proj <- if (!is.null(state$cat_proj)) {
          state$cat_proj
        } else {
          V_cat <- state$v[length(state$num_cols) + seq_len(length(state$p_col)), , drop = FALSE]
          .precompute_cat_proj(V_cat, state$p_col, state$p_col)
        }
        preds <- preds + .project_cat_lookup(
          data, state$cat_cols, state$training_levels, cat_proj$W_cat, cat_proj$offset
        )
      }
      preds
    }

    if (is.null(state$preds_cache)) {
      preds <- compute()
    } else {
      x_key <- .hash_dr_input(data, c(state$num_cols, state$cat_cols))
      if (exists(x_key, envir = state$preds_cache)) {
        preds <- get(x_key, envir = state$preds_cache)
      } else {
        preds <- compute()
        assign(x_key, preds, envir = state$preds_cache)
      }
    }
    if (comp_idx > ncol(preds)) return(rep(0.0, nrow(data)))
    as.vector(preds[, comp_idx])
  },
  name_generator = function(gene) .gene_col_name(gene, "sfamd")
)
