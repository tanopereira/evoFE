# Unsupervised categorical encoders: frequency, one-hot, hashing, n-gram & similarity encodings.
# Split out of transformers.R; loaded after it (alphabetical file order).

.extract_3grams <- function(s) {
  if (is.na(s) || nchar(s) == 0L) return(character(0))
  s_clean <- paste0("^", tolower(s), "$")
  n <- nchar(s_clean)
  if (n < 3L) return(s_clean)
  substring(s_clean, 1:(n - 2L), 3:n)
}

# Extract unique strings and row-to-unique index mapping without materializing N strings on factors.
.unique_strings_map <- function(raw_x) {
  n <- length(raw_x)
  if (n == 0L) {
    return(list(u_s = character(0), inv_idx = integer(0), has_na = FALSE))
  }
  if (is.factor(raw_x)) {
    lvls <- levels(raw_x)
    L <- length(lvls)
    codes <- as.integer(raw_x)
    has_na <- anyNA(codes)
    if (has_na) {
      codes[is.na(codes)] <- L + 1L
      u_s <- c(lvls, NA_character_)
    } else {
      u_s <- lvls
    }
    return(list(u_s = u_s, inv_idx = codes, has_na = has_na))
  }
  xc <- if (is.character(raw_x)) raw_x else as.character(raw_x)
  u_s <- unique(xc)
  list(u_s = u_s, inv_idx = match(xc, u_s), has_na = anyNA(u_s))
}

.fit_frequency_mapping <- function(x) {
  if (is.factor(x) || is.character(x)) {
    enc <- .encode_cat_codes(x)
    G <- length(enc$keys)
    cnt <- if (G > 0L) tabulate(enc$codes, nbins = G) else integer(0)
    mapping <- data.table::data.table(x = enc$keys, N = cnt)
    data.table::setkey(mapping, x)
    return(list(mapping = mapping, default_val = 0.0))
  }
  xn <- if (is.numeric(x)) as.numeric(x) else suppressWarnings(as.numeric(x))
  xn[!is.finite(xn)] <- NA_real_
  fin <- !is.na(xn)
  if (any(fin)) xn[fin] <- xn[fin] + 0.0
  u <- unique(xn)
  cnt <- if (length(u) > 0L) tabulate(match(xn, u), nbins = length(u)) else integer(0)
  mapping <- data.table::data.table(x = u, N = cnt)
  data.table::setkey(mapping, x)
  list(mapping = mapping, default_val = 0.0)
}

.apply_frequency_mapping <- function(x, state) {
  def_val <- if (!is.null(state) && !is.null(state$default_val)) as.numeric(state$default_val) else 0.0
  if (is.null(x) || length(x) == 0L || is.null(state) || is.null(state$mapping)) {
    return(rep(def_val, if (!is.null(x)) length(x) else 0L))
  }
  .apply_cat_mapping_lookup(x, state$mapping, val_col = "N", default_val = def_val, key_col = "x")
}

evo_transformers$frequency_encode <- create_transformer(
  name = "frequency_encode",
  type = "unary",
  input_type = "categorical",
  fit_func = function(data, gene, target_col = NULL) {
    .fit_frequency_mapping(data[[gene$input_cols[1]]])
  },
  apply_func = function(data, gene, state) {
    .apply_frequency_mapping(data[[gene$input_cols[1]]], state)
  },
  name_generator = function(gene) .gene_col_name(gene, "freq")
)

evo_transformers$numeric_freq <- create_transformer(
  name = "numeric_freq",
  type = "unary",
  input_type = "numeric",
  fit_func = function(data, gene, target_col = NULL) {
    .fit_frequency_mapping(data[[gene$input_cols[1]]])
  },
  apply_func = function(data, gene, state) {
    .apply_frequency_mapping(data[[gene$input_cols[1]]], state)
  },
  name_generator = function(gene) .gene_col_name(gene, "nfreq")
)

evo_transformers$pair_freq_encode <- create_transformer(
  name = "pair_freq_encode",
  type = "binary",
  input_type = "any",
  output_type = "numeric",
  fit_func = function(data, gene, target_col = NULL) {
    cols <- gene$input_cols
    if (length(cols) < 2L) return(list(valid = FALSE))
    d1 <- .fit_col_discretizer(data[[cols[1L]]])
    d2 <- .fit_col_discretizer(data[[cols[2L]]])
    c1 <- .apply_col_code_discretizer(data[[cols[1L]]], d1)
    c2 <- .apply_col_code_discretizer(data[[cols[2L]]], d2)
    m2 <- as.double(d2$M)
    j_id <- (as.double(c1) - 1.0) * m2 + as.double(c2)
    u_j <- unique(j_id)
    cnt <- if (length(u_j) > 0L) as.numeric(tabulate(match(j_id, u_j), nbins = length(u_j))) else numeric(0)
    mapping <- data.table::data.table(j_id = u_j, N = cnt)
    data.table::setkey(mapping, j_id)
    freq_state <- list(mapping = mapping, m2 = m2, default_val = 0.0)
    list(valid = TRUE, d1 = d1, d2 = d2, freq = freq_state)
  },
  apply_func = function(data, gene, state = NULL) {
    n_out <- nrow(data)
    if (n_out == 0L) return(numeric(0))
    if (is.null(state) || !isTRUE(state$valid) || is.null(state$freq) || length(gene$input_cols) < 2L) {
      return(rep(0, n_out))
    }
    cols <- gene$input_cols
    if (!is.null(state$freq$m2) && !is.null(state$freq$mapping) && "j_id" %in% names(state$freq$mapping)) {
      c1 <- .apply_col_code_discretizer(data[[cols[1L]]], state$d1)
      c2 <- .apply_col_code_discretizer(data[[cols[2L]]], state$d2)
      def_v <- if (!is.null(state$freq$default_val)) as.numeric(state$freq$default_val) else 0.0
      res <- rep.int(def_v, n_out)
      ok <- (c1 > 0L) & (c2 > 0L)
      if (!any(ok)) return(res)
      j_id <- (as.double(c1[ok]) - 1.0) * as.double(state$freq$m2) + as.double(c2[ok])
      idx <- match(j_id, state$freq$mapping$j_id)
      hit <- !is.na(idx)
      if (any(hit)) {
        ok_pos <- which(ok)
        res[ok_pos[hit]] <- as.numeric(state$freq$mapping$N[idx[hit]])
      }
      return(as.numeric(res))
    }
    k1 <- .apply_col_discretizer(data[[cols[1L]]], state$d1)
    k2 <- .apply_col_discretizer(data[[cols[2L]]], state$d2)
    .apply_frequency_mapping(paste0(k1, "___", k2), state$freq)
  },
  name_generator = function(gene) .gene_col_name(gene, "pfreq")
)


# --- STATEFUL MIXED TRANSFORMERS ---

evo_transformers$one_hot_encode <- create_transformer(
  name = "one_hot_encode",
  type = "unary",
  input_type = "categorical",
  output_type = "numeric",
  fit_func = function(data, gene, target_col = NULL) {
    raw_x <- data[[gene$input_cols[1]]]
    if (is.factor(raw_x)) {
      lvls <- levels(raw_x)
      codes <- as.integer(raw_x)
      valid_codes <- codes[!is.na(codes)]
      total_n <- length(valid_codes)
      if (total_n == 0L || length(lvls) == 0L) {
        return(list(top_categories = character(0)))
      }
      cnt <- tabulate(valid_codes, nbins = length(lvls))
      present <- which(cnt > 0L)
      cats <- lvls[present]
      counts <- cnt[present]
    } else {
      x <- if (is.character(raw_x)) raw_x else as.character(raw_x)
      valid_x <- x[!is.na(x)]
      total_n <- length(valid_x)
      if (total_n == 0L) {
        return(list(top_categories = character(0)))
      }
      cats <- unique(valid_x)
      counts <- tabulate(match(valid_x, cats), nbins = length(cats))
    }

    # Sort descending by count, breaking ties alphabetically by category name (identical to base::table)
    ord <- order(-counts, cats)
    cats <- cats[ord]
    counts <- counts[ord]
    pct <- counts / max(1L, total_n)

    top_cats <- cats[pct >= 0.05]
    if (length(top_cats) == 0L && length(cats) > 0L) {
      top_cats <- cats[seq_len(min(5L, length(cats)))]
    }
    if (length(top_cats) > 5L) {
      top_cats <- top_cats[1:5]
    }

    list(top_categories = top_cats)
  },
  apply_func = function(data, gene, state = NULL) {
    raw_x <- data[[gene$input_cols[1]]]
    n <- length(raw_x)
    comp_idx <- if (!is.null(gene$params$comp_idx)) gene$params$comp_idx else 1L

    if (is.null(state) || is.null(state$top_categories)) {
      return(rep(0.0, n))
    }

    top_cats <- state$top_categories

    if (is.factor(raw_x)) {
      lvls <- levels(raw_x)
      codes <- as.integer(raw_x)
      if (comp_idx == 6L) {
        is_other_lvl <- !(lvls %in% top_cats)
        res <- is_other_lvl[codes]
        res[is.na(codes)] <- TRUE
        return(as.numeric(res))
      }
      if (comp_idx <= length(top_cats)) {
        t_code <- match(top_cats[comp_idx], lvls)
        if (is.na(t_code)) return(numeric(n))
        return(as.numeric(!is.na(codes) & codes == t_code))
      }
      return(numeric(n))
    }

    x <- if (is.character(raw_x)) raw_x else as.character(raw_x)
    if (comp_idx == 6L) {
      as.numeric(!(x %in% top_cats) | is.na(x))
    } else if (comp_idx <= length(top_cats)) {
      target_cat <- top_cats[comp_idx]
      as.numeric(!is.na(x) & x == target_cat)
    } else {
      numeric(n)
    }
  },
  name_generator = function(gene) .gene_col_name(gene, "ohe")
)

# --- ADDITIONAL TRANSFORMERS ---

evo_transformers$concat <- create_transformer(
  name = "concat",
  type = "multivariate",
  input_type = "categorical",
  output_type = "categorical",
  apply_func = function(data, gene, state = NULL) {
    input_cols <- gene$input_cols
    col_list <- lapply(input_cols, function(c) as.character(data[[c]]))
    do.call(paste, c(col_list, list(sep = "_")))
  },
  name_generator = function(gene) .gene_col_name(gene, "concat"),
  allow_replace = FALSE
)

# Feature Hashing
evo_transformers$feature_hash <- create_transformer(
  name = "feature_hash",
  type = "unary",
  input_type = "categorical",
  output_type = "numeric",
  apply_func = function(data, gene, state = NULL) {
    raw_x <- data[[gene$input_cols[1]]]
    n <- length(raw_x)
    if (n == 0L) return(numeric(0))
    num_bins <- if (!is.null(gene$params$num_bins)) gene$params$num_bins else 8L
    comp_idx <- if (!is.null(gene$params$comp_idx)) gene$params$comp_idx else 1L

    um <- .unique_strings_map(raw_x)
    u_s <- um$u_s
    u_res <- rep(NA_real_, length(u_s))
    valid_u <- which(!is.na(u_s))
    if (length(valid_u) > 0L) {
      v_hash <- digest::getVDigest(algo = "xxhash32")
      hex_vals <- v_hash(u_s[valid_u])
      int_vals <- strtoi(substr(hex_vals, 1L, 7L), 16L)
      bin_indices <- (int_vals %% num_bins) + 1L
      u_res[valid_u] <- as.numeric(bin_indices == comp_idx)
    }
    u_res[um$inv_idx]
  },
  name_generator = function(gene) .gene_col_name(gene, "fh")
)

# Similarity String Encoder
evo_transformers$similarity_encode <- create_transformer(
  name = "similarity_encode",
  type = "unary",
  input_type = "categorical",
  output_type = "numeric",
  fit_func = function(data, gene, target_col = NULL) {
    raw_x <- data[[gene$input_cols[1]]]
    if (is.factor(raw_x)) {
      lvls <- levels(raw_x)
      codes <- as.integer(raw_x)
      valid_c <- codes[!is.na(codes)]
      if (length(valid_c) == 0L || length(lvls) == 0L) return(list(valid = FALSE))
      cnt <- tabulate(valid_c, nbins = length(lvls))
      keep <- which(cnt > 0L & nzchar(lvls))
      if (length(keep) == 0L) return(list(valid = FALSE))
      cats <- lvls[keep]
      counts <- cnt[keep]
      ord <- order(-counts, cats)
      prototypes <- cats[ord[seq_len(min(5L, length(ord)))]]
    } else {
      x <- as.character(raw_x)
      valid_x <- x[!is.na(x) & nzchar(x)]
      if (length(valid_x) == 0L) return(list(valid = FALSE))
      cats <- unique(valid_x)
      counts <- tabulate(match(valid_x, cats), nbins = length(cats))
      ord <- order(-counts, cats)
      prototypes <- cats[ord[seq_len(min(5L, length(ord)))]]
    }

    proto_3grams <- lapply(prototypes, unique)
    proto_3grams <- lapply(prototypes, function(p) unique(.extract_3grams(p)))
    list(
      prototypes = prototypes,
      proto_3grams = proto_3grams,
      valid = TRUE,
      preds_cache = new.env(hash = TRUE, parent = emptyenv())
    )
  },
  apply_func = function(data, gene, state = NULL) {
    n_rows <- nrow(data)
    if (n_rows == 0L) return(numeric(0))
    comp_idx <- if (!is.null(gene$params$comp_idx)) gene$params$comp_idx else 1L
    if (is.null(state) || !isTRUE(state$valid) || comp_idx > length(state$prototypes)) {
      return(rep(0, n_rows))
    }
    input_cols <- gene$input_cols

    # Cache compact [n_unique x n_prototypes] Jaccard table + 1D index map so each component does a 1D gather!
    cached <- .cached_multi_preds(data, input_cols, state, function() {
      um <- .unique_strings_map(data[[input_cols[1]]])
      u_s <- um$u_s
      n_u <- length(u_s)
      n_p <- length(state$proto_3grams)
      u_grams <- lapply(u_s, function(s) {
        if (is.na(s) || !nzchar(s)) character(0) else unique(.extract_3grams(s))
      })
      u_lens <- lengths(u_grams)
      u_mat <- matrix(0.0, nrow = n_u, ncol = n_p)
      for (p_idx in seq_len(n_p)) {
        pg <- unique(state$proto_3grams[[p_idx]])
        p_len <- length(pg)
        for (i in seq_len(n_u)) {
          s_i <- u_s[i]
          if (is.na(s_i) || !nzchar(s_i)) {
            u_mat[i, p_idx] <- 0.0
          } else {
            g_len <- u_lens[i]
            if (g_len == 0L && p_len == 0L) {
              u_mat[i, p_idx] <- 1.0
            } else if (g_len == 0L || p_len == 0L) {
              u_mat[i, p_idx] <- 0.0
            } else {
              inter <- sum(!is.na(match(u_grams[[i]], pg)))
              union_len <- g_len + p_len - inter
              u_mat[i, p_idx] <- if (union_len == 0L) 0.0 else inter / union_len
            }
          }
        }
      }
      list(u_mat = u_mat, inv_idx = um$inv_idx)
    })

    as.numeric(cached$u_mat[, comp_idx][cached$inv_idx])
  },
  name_generator = function(gene) .gene_col_name(gene, "sim")
)

# MinHash Sub-string Encoder
evo_transformers$minhash_encode <- create_transformer(
  name = "minhash_encode",
  type = "unary",
  input_type = "categorical",
  output_type = "numeric",
  fit_func = function(data, gene, target_col = NULL) {
    seeds <- c(1013L, 2017L, 3089L, 4099L, 5023L, 6037L, 7053L, 8081L)
    list(seeds = seeds, valid = TRUE, preds_cache = new.env(hash = TRUE, parent = emptyenv()))
  },
  apply_func = function(data, gene, state = NULL) {
    n_rows <- nrow(data)
    if (n_rows == 0L) return(numeric(0))
    comp_idx <- if (!is.null(gene$params$comp_idx)) gene$params$comp_idx else 1L
    if (is.null(state) || !isTRUE(state$valid)) return(rep(0, n_rows))
    seeds <- state$seeds
    if (comp_idx > length(seeds)) comp_idx <- ((comp_idx - 1L) %% length(seeds)) + 1L
    input_cols <- gene$input_cols

    # Cache compact [n_unique x 8] MinHash table + 1D index map across sibling components!
    cached <- .cached_multi_preds(data, input_cols, state, function() {
      v_hash <- digest::getVDigest(algo = "xxhash32")
      um <- .unique_strings_map(data[[input_cols[1]]])
      u_s <- um$u_s
      n_u <- length(u_s)
      n_seeds <- length(seeds)
      gram_list <- lapply(u_s, .extract_3grams)
      lens <- lengths(gram_list)
      u_mat <- matrix(0.0, nrow = n_u, ncol = n_seeds)
      pos_nz <- which(lens > 0L)
      if (length(pos_nz) > 0L) {
        all_grams <- unlist(gram_list[pos_nz], use.names = FALSE)
        uniq_grams <- unique(all_grams)
        gram_idx <- match(all_grams, uniq_grams)
        starts <- cumsum(c(1L, lens[pos_nz][-length(pos_nz)]))
        ends <- starts + lens[pos_nz] - 1L
        for (s_i in seq_len(n_seeds)) {
          h_hex <- v_hash(paste0(uniq_grams, "_", seeds[s_i]), serialize = FALSE)
          uniq_hashes <- strtoi(substr(h_hex, 1L, 7L), base = 16L) / 268435455
          mapped_h <- uniq_hashes[gram_idx]
          u_mat[pos_nz, s_i] <- vapply(seq_along(pos_nz), function(k) {
            min(mapped_h[starts[k]:ends[k]])
          }, numeric(1L))
        }
      }
      list(u_mat = u_mat, inv_idx = um$inv_idx)
    })

    as.numeric(cached$u_mat[, comp_idx][cached$inv_idx])
  },
  name_generator = function(gene) .gene_col_name(gene, "minhash")
)

# Sub-string N-gram Topic Encoder (inspired by skrub GapEncoder)
evo_transformers$gap_encode <- create_transformer(
  name = "gap_encode",
  type = "unary",
  input_type = "categorical",
  output_type = "numeric",
  fit_func = function(data, gene, target_col = NULL) {
    raw_x <- data[[gene$input_cols[1]]]
    total_n <- length(raw_x)
    if (total_n == 0L) return(list(valid = FALSE))

    if (is.factor(raw_x)) {
      lvls <- levels(raw_x)
      codes <- as.integer(raw_x)
      valid_c <- codes[!is.na(codes)]
      if (length(valid_c) == 0L || length(lvls) == 0L) return(list(valid = FALSE))
      cnt <- tabulate(valid_c, nbins = length(lvls))
      keep <- which(cnt > 0L & nzchar(lvls))
      if (length(keep) == 0L) return(list(valid = FALSE))
      u_valid_x <- lvls[keep]
      u_counts <- as.numeric(cnt[keep])
    } else {
      x <- as.character(raw_x)
      valid_x <- x[!is.na(x) & nzchar(x)]
      if (length(valid_x) == 0L) return(list(valid = FALSE))
      u_valid_x <- unique(valid_x)
      u_counts <- as.numeric(tabulate(match(valid_x, u_valid_x), nbins = length(u_valid_x)))
    }

    u_grams <- lapply(u_valid_x, .extract_3grams)
    lens <- lengths(u_grams)
    pos_nz <- which(lens > 0L)
    if (length(pos_nz) == 0L) return(list(valid = FALSE))

    flat_grams <- unlist(u_grams[pos_nz], use.names = FALSE)
    flat_weights <- rep.int(u_counts[pos_nz], lens[pos_nz])
    u_all_grams <- unique(flat_grams)
    rs <- rowsum(flat_weights, group = match(flat_grams, u_all_grams), reorder = TRUE)
    gram_freqs <- as.numeric(rs[, 1L])
    names(gram_freqs) <- u_all_grams[as.integer(rownames(rs))]
    top_grams <- names(sort(gram_freqs, decreasing = TRUE))[seq_len(min(30L, length(gram_freqs)))]

    mat_u <- matrix(0, nrow = length(u_valid_x), ncol = length(top_grams))
    colnames(mat_u) <- top_grams
    top_idx <- match(flat_grams, top_grams)
    keep_t <- !is.na(top_idx)
    if (any(keep_t)) {
      row_rep <- rep.int(pos_nz, lens[pos_nz])[keep_t]
      col_rep <- top_idx[keep_t]
      mat_u[] <- as.numeric(tabulate((col_rep - 1L) * length(u_valid_x) + row_rep,
                                     nbins = length(u_valid_x) * length(top_grams)))
    }

    col_means <- colSums(mat_u * u_counts) / max(1, total_n)
    mat_c_u <- sweep(mat_u, 2, col_means, "-")
    n_zero <- total_n - sum(u_counts)
    cov_mat <- crossprod(mat_c_u * sqrt(u_counts)) + n_zero * tcrossprod(col_means)

    tryCatch({
      nv <- min(4L, ncol(cov_mat))
      eig <- eigen(cov_mat, symmetric = TRUE)
      v <- eig$vectors[, seq_len(nv), drop = FALSE]
      list(
        top_grams = top_grams,
        col_means = col_means,
        v = v,
        valid = TRUE,
        preds_cache = new.env(hash = TRUE, parent = emptyenv())
      )
    }, error = function(e) list(valid = FALSE))
  },
  apply_func = function(data, gene, state = NULL) {
    n_rows <- nrow(data)
    if (n_rows == 0L) return(numeric(0))
    comp_idx <- if (!is.null(gene$params$comp_idx)) gene$params$comp_idx else 1L
    if (is.null(state) || !isTRUE(state$valid)) return(rep(0, n_rows))
    input_cols <- gene$input_cols
    top_grams <- state$top_grams

    cached <- .cached_multi_preds(data, input_cols, state, function() {
      um <- .unique_strings_map(data[[input_cols[1]]])
      u_x <- um$u_s
      n_ux <- length(u_x)
      mat_u <- matrix(0, nrow = n_ux, ncol = length(top_grams))
      u_grams <- lapply(u_x, .extract_3grams)
      lens <- lengths(u_grams)
      pos_nz <- which(lens > 0L)
      if (length(pos_nz) > 0L) {
        flat_grams <- unlist(u_grams[pos_nz], use.names = FALSE)
        top_idx <- match(flat_grams, top_grams)
        keep_t <- !is.na(top_idx)
        if (any(keep_t)) {
          row_rep <- rep.int(pos_nz, lens[pos_nz])[keep_t]
          col_rep <- top_idx[keep_t]
          mat_u[] <- as.numeric(tabulate((col_rep - 1L) * n_ux + row_rep,
                                         nbins = n_ux * length(top_grams)))
        }
      }
      mat_centered_u <- sweep(mat_u, 2, state$col_means, "-")
      proj_u <- mat_centered_u %*% state$v
      list(u_mat = proj_u, inv_idx = um$inv_idx)
    })

    if (comp_idx > ncol(cached$u_mat)) comp_idx <- ncol(cached$u_mat)
    as.numeric(cached$u_mat[, comp_idx][cached$inv_idx])
  },
  name_generator = function(gene) .gene_col_name(gene, "gap")
)
