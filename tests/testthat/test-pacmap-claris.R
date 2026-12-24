# Unit tests for native C++17 PaCMAP, PaCMAP derivatives (pacmap_genie,
# pacmap_lumbermark), and CLARIS consensus clustering transformer.

test_that("pacmap, pacmap_genie, pacmap_lumbermark, claris, and claris_score are registered unsupervised manifold transformers", {
  expected_t <- c("pacmap", "pacmap_genie", "pacmap_lumbermark", "claris", "claris_score")
  expect_true(all(expected_t %in% names(evo_transformers)))
  for (nm in expected_t) {
    expect_false(is_supervised_transformer(nm))
    expect_true(evoFE:::.requires_unsupervised_inputs(nm))
  }
  clust_t <- evoFE:::resolve_allowed_transformers("clustering")
  expect_true(all(expected_t %in% clust_t))
})

test_that("native C++17 pacmap fit, fixed-basis transform, order-invariance, and multi-threading work", {
  set.seed(101)
  n_per <- 50L
  x1 <- c(rnorm(n_per, -5, 0.4), rnorm(n_per, 5, 0.4))
  x2 <- c(rnorm(n_per, -5, 0.4), rnorm(n_per, 5, 0.4))
  x3 <- c(rnorm(n_per, 2, 0.4), rnorm(n_per, -2, 0.4))
  x4 <- rnorm(2L * n_per, 0, 0.5)
  df_tr <- data.table::data.table(x1 = x1, x2 = x2, x3 = x3, x4 = x4, y = rep(c(0L, 1L), each = n_per))

  df_te <- data.table::data.table(
    x1 = c(rnorm(20, -5, 0.4), rnorm(20, 5, 0.4)),
    x2 = c(rnorm(20, -5, 0.4), rnorm(20, 5, 0.4)),
    x3 = c(rnorm(20, 2, 0.4), rnorm(20, -2, 0.4)),
    x4 = rnorm(40, 0, 0.5),
    y = rep(c(0L, 1L), each = 20L)
  )

  g1 <- create_gene("pacmap", c("x1", "x2", "x3", "x4"))
  g1$params$comp_idx <- 1L
  g1$params$n_neighbors <- 10L
  g1$params$mn_ratio <- 0.5
  g1$params$fp_ratio <- 2.0
  g1$output_col <- evo_transformers$pacmap$name_generator(g1)

  st <- evo_transformers$pacmap$fit_func(df_tr, g1, "y")
  expect_true(isTRUE(st$valid))
  expect_true(is.matrix(st$training_embedding))
  expect_equal(nrow(st$training_embedding), nrow(df_tr))
  expect_equal(ncol(st$training_embedding), 2L)
  expect_true(all(is.finite(st$training_embedding)))

  # 1. Exact training fast path
  p_tr <- evo_transformers$pacmap$apply_func(df_tr, g1, st)
  expect_equal(p_tr, st$training_embedding[, 1L], tolerance = 1e-12)

  # 2. Fixed-basis inductive transform on unseen test data preserves cluster separation
  emb_tr <- st$training_embedding
  emb_te <- evoFE:::.pacmap_transform_core(
    evoFE:::.fast_extract_and_scale(df_te, g1$input_cols, stats = st)$X,
    model = st$model,
    threads = 1L
  )
  expect_equal(dim(emb_te), c(nrow(df_te), 2L))
  expect_true(all(is.finite(emb_te)))

  # Nearest training neighbor in PaCMAP embedding space should recover cluster label >= 90%
  nn_lbl <- apply(emb_te, 1L, function(r) {
    d2 <- colSums((t(emb_tr) - r)^2)
    df_tr$y[which.min(d2)]
  })
  expect_gte(mean(nn_lbl == df_te$y), 0.90)

  # 3. Single-row vs full-batch order-invariance and OpenMP multi-thread determinism
  x_te_s <- evoFE:::.fast_extract_and_scale(df_te, g1$input_cols, stats = st)$X
  emb_te_t2 <- evoFE:::.pacmap_transform_core(x_te_s, model = st$model, threads = 2L)
  expect_equal(emb_te_t2, emb_te, tolerance = 1e-12)

  emb_row7 <- evoFE:::.pacmap_transform_core(x_te_s[7L, , drop = FALSE], model = st$model, threads = 1L)
  expect_equal(as.numeric(emb_row7), as.numeric(emb_te[7L, ]), tolerance = 1e-12)

  # Exact training row inside an unseen batch maps directly to its training embedding
  x_mix <- rbind(x_te_s[1L:3L, , drop = FALSE], st$x_train[5L, , drop = FALSE])
  emb_mix <- evoFE:::.pacmap_transform_core(x_mix, model = st$model, threads = 1L)
  expect_equal(as.numeric(emb_mix[4L, ]), as.numeric(emb_tr[5L, ]), tolerance = 1e-12)
})

test_that("pacmap handles high-dimensional input (P > 50) via compact SVD projection", {
  set.seed(102)
  n_tr <- 60L
  n_te <- 15L
  p <- 60L
  mat_tr <- matrix(rnorm(n_tr * p), nrow = n_tr, ncol = p)
  mat_te <- matrix(rnorm(n_te * p), nrow = n_te, ncol = p)
  colnames(mat_tr) <- paste0("v", seq_len(p))
  colnames(mat_te) <- paste0("v", seq_len(p))
  dt_tr <- data.table::as.data.table(mat_tr)
  dt_te <- data.table::as.data.table(mat_te)

  g <- create_gene("pacmap", paste0("v", seq_len(p)))
  g$params$comp_idx <- 1L
  st <- evo_transformers$pacmap$fit_func(dt_tr, g)
  expect_true(isTRUE(st$valid))
  expect_false(is.null(st$model$proj_rot))

  p_tr <- evo_transformers$pacmap$apply_func(dt_tr, g, st)
  p_te <- evo_transformers$pacmap$apply_func(dt_te, g, st)
  expect_length(p_tr, n_tr)
  expect_length(p_te, n_te)
  expect_true(all(is.finite(p_tr)))
  expect_true(all(is.finite(p_te)))
})

test_that("pacmap_genie and pacmap_lumbermark fit, apply, deduplicate, and reject constant data", {
  set.seed(103)
  n_per <- 40L
  dt_tr <- data.table::data.table(
    x1 = c(rnorm(n_per, -5, 0.3), rnorm(n_per, 5, 0.3)),
    x2 = c(rnorm(n_per, -5, 0.3), rnorm(n_per, 5, 0.3)),
    x3 = c(rnorm(n_per, 0, 0.3), rnorm(n_per, 6, 0.3)),
    target = rep(c(0L, 1L), each = n_per)
  )
  # Duplicate rows to exercise dedup fast path and test dedup
  dt_tr_dup <- rbind(dt_tr, dt_tr[1:10])
  dt_te <- data.table::data.table(
    x1 = c(rnorm(10, -5, 0.3), rnorm(10, 5, 0.3)),
    x2 = c(rnorm(10, -5, 0.3), rnorm(10, 5, 0.3)),
    x3 = c(rnorm(10, 0, 0.3), rnorm(10, 6, 0.3)),
    target = rep(c(0L, 1L), each = 10L)
  )
  dt_te_dup <- rbind(dt_te, dt_te[1:5])

  # 1. pacmap_genie
  g_pg <- create_gene("pacmap_genie", c("x1", "x2", "x3"))
  g_pg$params$k <- 2L
  st_pg <- evo_transformers$pacmap_genie$fit_func(dt_tr_dup, g_pg, "target")
  expect_true(isTRUE(st_pg$valid))
  withr::with_options(list(evoFE.verbose = 2), {
    msgs_tr <- testthat::capture_messages({
      pred_tr <- evo_transformers$pacmap_genie$apply_func(dt_tr_dup, g_pg, st_pg)
    })
    msgs_te <- testthat::capture_messages({
      pred_te <- evo_transformers$pacmap_genie$apply_func(dt_te_dup, g_pg, st_pg)
    })
  })
  expect_true(any(grepl("\\[PaCMAP-Genie Apply\\].*Fast Path", msgs_tr)))
  expect_true(any(grepl("\\[PaCMAP-Genie Apply\\] Transform: 20 unique / 25 rows", msgs_te)))
  expect_length(pred_tr, nrow(dt_tr_dup))
  expect_length(pred_te, nrow(dt_te_dup))
  expect_equal(pred_te[1:5], pred_te[21:25])
  # Cluster recovery (invariant to label swap 1<->2)
  acc_pg <- max(mean((pred_te[1:20] == 1L) == (dt_te$target == 0L)),
                mean((pred_te[1:20] == 2L) == (dt_te$target == 0L)))
  expect_gte(acc_pg, 0.90)

  # 2. pacmap_lumbermark
  skip_if_not_installed("lumbermark")
  g_pl <- create_gene("pacmap_lumbermark", c("x1", "x2", "x3"))
  g_pl$params$k <- 2L
  st_pl <- evo_transformers$pacmap_lumbermark$fit_func(dt_tr_dup, g_pl, "target")
  expect_true(isTRUE(st_pl$valid))
  pred_pl_tr <- evo_transformers$pacmap_lumbermark$apply_func(dt_tr_dup, g_pl, st_pl)
  pred_pl_te <- evo_transformers$pacmap_lumbermark$apply_func(dt_te_dup, g_pl, st_pl)
  expect_length(pred_pl_tr, nrow(dt_tr_dup))
  expect_length(pred_pl_te, nrow(dt_te_dup))
  expect_equal(pred_pl_te[1:5], pred_pl_te[21:25])

  # 3. Constant all-zero data is rejected cleanly
  dt_zero <- data.table::data.table(x1 = rep(0, 30), x2 = rep(0, 30), target = rep(0:1, 15))
  expect_false(isTRUE(evo_transformers$pacmap$fit_func(dt_zero, create_gene("pacmap", c("x1", "x2")))$valid))
  expect_false(isTRUE(evo_transformers$pacmap_genie$fit_func(dt_zero, create_gene("pacmap_genie", c("x1", "x2")))$valid))
  expect_false(isTRUE(evo_transformers$pacmap_lumbermark$fit_func(dt_zero, create_gene("pacmap_lumbermark", c("x1", "x2")))$valid))
})

test_that("multi-component pacmap shares one fit and one transform across sibling components", {
  set.seed(104)
  n <- 80L
  df_tr <- data.table::as.data.table(setNames(lapply(1:8, function(i) rnorm(n)), paste0("x", 1:8)))
  df_tr[, target := as.integer(x1 + x2 > 0)]
  df_te <- data.table::as.data.table(setNames(lapply(1:8, function(i) rnorm(25L)), paste0("x", 1:8)))
  df_te[, target := as.integer(x1 + x2 > 0)]

  cols <- paste0("x", 1:8)
  genes <- lapply(1:3, function(comp) {
    g <- create_gene("pacmap", cols)
    g$params$comp_idx <- comp
    g$params$n_neighbors <- 10L
    g$params$mn_ratio <- 0.5
    g$params$fp_ratio <- 2.0
    g$output_col <- evo_transformers$pacmap$name_generator(g)
    g
  })

  # All sibling components share identical state formula
  sf <- vapply(genes, gene_to_state_formula, character(1))
  expect_equal(length(unique(sf)), 1L)
  expect_match(sf[1L], "^pacmap_nn10_mn0\\.5_fp2\\(")

  ind <- create_individual(genes = genes, numeric_cols = cols)
  withr::with_options(list(evoFE.verbose = 2), {
    msgs_fit <- testthat::capture_messages({
      res_fit <- apply_individual(ind, data.table::copy(df_tr), target_col = "target")
    })
    msgs_te <- testthat::capture_messages({
      res_te <- apply_individual(res_fit$ind, data.table::copy(df_te), target_col = NULL)
    })
  })
  expect_equal(sum(grepl("\\[PaCMAP Fit\\] pacmap on", msgs_fit)), 1L)
  expect_equal(sum(grepl("\\[PaCMAP Apply\\] Transform:", msgs_te)), 1L)
  expect_true(all(vapply(genes, function(g) g$output_col %in% names(res_te$train), logical(1))))
})

test_that("pacmap params, formula serialization, cache signature, and mutation work", {
  set.seed(105)
  cols <- paste0("x", 1:6)
  g <- create_gene("pacmap", cols)
  expect_equal(g$transformer_name, "pacmap")
  expect_true(g$params$comp_idx %in% 1:3)
  expect_true(g$params$n_neighbors >= 2L)
  expect_true(g$params$mn_ratio %in% c(0.25, 0.5, 1.0))
  expect_true(g$params$fp_ratio %in% c(1.0, 2.0, 4.0))

  f_str <- gene_to_formula(g)
  expect_match(f_str, "^pacmap[0-9]+_nn[0-9]+_mn[0-9\\.]+_fp[0-9\\.]+\\(x1, x2, x3, \\.\\.\\. \\+ 3 more\\)$")
  sf_str <- gene_to_state_formula(g)
  expect_match(sf_str, "^pacmap_nn[0-9]+_mn[0-9\\.]+_fp[0-9\\.]+\\(x1, x2, x3, x4, x5, x6\\)$")

  # Parameter signature fully covered by gene_to_formula for all 5 new transformers
  g_pg <- create_gene("pacmap_genie", cols)
  g_pl <- create_gene("pacmap_lumbermark", cols)
  g_cl <- create_gene("claris", cols)
  g_cs <- create_gene("claris_score", cols)
  ind_sig <- create_individual(genes = list(g, g_pg, g_pl, g_cl, g_cs), numeric_cols = cols)
  expect_identical(evoFE:::.extra_gene_params_signature(ind_sig), "")

  # Mutation adds all sibling components for pacmap with identical nn, mn_ratio, fp_ratio
  ind_base <- create_individual(genes = list(), numeric_cols = cols)
  added <- FALSE
  for (attempt in 1:50) {
    ind_mut <- mutate(ind_base, allowed_transformers = "pacmap", force_add = TRUE)
    if (length(ind_mut$genes) > 0L && ind_mut$genes[[1L]]$transformer_name == "pacmap") {
      added <- TRUE
      expect_equal(length(ind_mut$genes), max(2L, as.integer(round(log2(length(ind_mut$genes[[1L]]$input_cols))))))
      nns <- unique(vapply(ind_mut$genes, function(x) x$params$n_neighbors, numeric(1)))
      mns <- unique(vapply(ind_mut$genes, function(x) x$params$mn_ratio, numeric(1)))
      fps <- unique(vapply(ind_mut$genes, function(x) x$params$fp_ratio, numeric(1)))
      expect_length(nns, 1L)
      expect_length(mns, 1L)
      expect_length(fps, 1L)
      break
    }
  }
  expect_true(added)

  # Parameter mutation changes discrete / Poisson params cleanly
  new_mn <- evoFE:::mutate_transformer_param(g, "mn_ratio")
  expect_true(new_mn %in% c(0.25, 0.5, 1.0))
  expect_false(identical(new_mn, g$params$mn_ratio))
  new_fp <- evoFE:::mutate_transformer_param(g, "fp_ratio")
  expect_true(new_fp %in% c(1.0, 2.0, 4.0))
  expect_false(identical(new_fp, g$params$fp_ratio))
})

test_that("claris transformer fits, predicts inductively, preserves state across RDS, and recovers clusters", {
  skip_if_not_installed("claris")
  set.seed(106)
  n_per <- 40L
  dt_tr <- data.table::data.table(
    x1 = c(rnorm(n_per, -5, 0.35), rnorm(n_per, 5, 0.35)),
    x2 = c(rnorm(n_per, -5, 0.35), rnorm(n_per, 5, 0.35)),
    x3 = c(rnorm(n_per, 0, 0.35), rnorm(n_per, 5, 0.35)),
    target = rep(c(0L, 1L), each = n_per)
  )
  dt_te <- data.table::data.table(
    x1 = c(rnorm(12, -5, 0.35), rnorm(12, 5, 0.35)),
    x2 = c(rnorm(12, -5, 0.35), rnorm(12, 5, 0.35)),
    x3 = c(rnorm(12, 0, 0.35), rnorm(12, 5, 0.35)),
    target = rep(c(0L, 1L), each = 12L)
  )

  g <- create_gene("claris", c("x1", "x2", "x3"))
  g$params$k <- 3L
  g$params$estimate_k <- TRUE
  g$params$embedder <- "pacmap"
  g$params$n_neighbors <- 12L
  g$output_col <- evo_transformers$claris$name_generator(g)

  expect_match(gene_to_formula(g), "^claris_auto3_pacmap_nn12\\(x1, x2, x3\\)$")

  withr::with_options(list(evoFE.verbose = 2), {
    msgs_fit <- testthat::capture_messages({
      st <- evo_transformers$claris$fit_func(dt_tr, g, "target")
    })
  })
  expect_true(isTRUE(st$valid))
  expect_true(any(grepl("\\[CLARIS Fit\\]", msgs_fit)))
  # Lightweight state: stores manifold_index only (no heavy ensemble/consensus)
  expect_false(is.null(st$manifold_index))
  expect_null(st$ensemble)
  expect_null(st$consensus)

  # Fast path on train + inductive C++ predict on unseen test + single row
  withr::with_options(list(evoFE.verbose = 2), {
    msgs_tr <- testthat::capture_messages({
      p_tr <- evo_transformers$claris$apply_func(dt_tr, g, st)
    })
    msgs_te <- testthat::capture_messages({
      p_te <- evo_transformers$claris$apply_func(dt_te, g, st)
    })
  })
  expect_true(any(grepl("\\[CLARIS Apply\\].*Fast Path", msgs_tr)))
  expect_true(any(grepl("\\[CLARIS Apply\\] Transform:", msgs_te)))
  expect_true(is.integer(p_tr))
  expect_true(is.integer(p_te))
  expect_length(p_tr, nrow(dt_tr))
  expect_length(p_te, nrow(dt_te))

  # Single-row inductive predict works cleanly
  p_one <- evo_transformers$claris$apply_func(dt_te[1L], g, st)
  expect_length(p_one, 1L)
  expect_identical(p_one, p_te[1L])

  # Cluster recovery on held-out test set
  acc <- max(mean((p_te == 1L) == (dt_te$target == 0L)),
             mean((p_te == 2L) == (dt_te$target == 0L)))
  expect_gte(acc, 0.90)

  # saveRDS / readRDS round-trip safety
  tmp <- tempfile(fileext = ".rds")
  on.exit(unlink(tmp), add = TRUE)
  saveRDS(st, tmp)
  st_rt <- readRDS(tmp)
  st_rt$preds_cache <- new.env(hash = TRUE, parent = emptyenv())
  p_te_rt <- evo_transformers$claris$apply_func(dt_te, g, st_rt)
  expect_identical(p_te_rt, p_te)
})

test_that("claris_score exposes all 6 continuous scores, shares 1 fit + 1 query with claris, mutates, and respects cap", {
  skip_if_not_installed("claris")
  set.seed(107)
  n_per <- 45L
  # 3 non-collinear clusters in a triangle with mild overlap so all 6 scores (including
  # margin vs stability, vote_margin, and vote_entropy) vary non-trivially without collinearity
  dt_tr <- data.table::data.table(
    x1 = c(rnorm(n_per, -3.0, 0.9), rnorm(n_per, 3.0, 0.9), rnorm(n_per, 0.0, 0.9)),
    x2 = c(rnorm(n_per, -2.0, 0.9), rnorm(n_per, -2.0, 0.9), rnorm(n_per, 3.2, 0.9)),
    x3 = c(rnorm(n_per,  0.0, 0.9), rnorm(n_per,  1.5, 0.9), rnorm(n_per, -1.5, 0.9)),
    target = rep(c(0L, 1L, 0L), each = n_per)
  )
  # Test set with core points from each cluster, a central boundary point, and a far OOD point
  dt_te <- data.table::data.table(
    x1 = c(rnorm(6, -3.0, 0.4), rnorm(6, 3.0, 0.4), rnorm(6, 0.0, 0.4), 0.0, 30.0),
    x2 = c(rnorm(6, -2.0, 0.4), rnorm(6, -2.0, 0.4), rnorm(6, 3.2, 0.4), 0.0, 30.0),
    x3 = c(rnorm(6,  0.0, 0.4), rnorm(6, 1.5, 0.4), rnorm(6, -1.5, 0.4), 0.0, 30.0),
    target = c(rep(0L, 6), rep(1L, 6), rep(0L, 6), 0L, 1L)
  )

  cols <- c("x1", "x2", "x3")
  g_lbl <- create_gene("claris", cols)
  g_lbl$params <- list(k = 3L, estimate_k = FALSE, embedder = "pacmap", n_neighbors = 12L)
  g_lbl$output_col <- evo_transformers$claris$name_generator(g_lbl)

  g_scores <- lapply(1:6, function(ci) {
    g <- create_gene("claris_score", cols)
    g$params <- list(comp_idx = ci, k = 3L, estimate_k = FALSE, embedder = "pacmap", n_neighbors = 12L)
    g$output_col <- evo_transformers$claris_score$name_generator(g)
    g
  })

  # Distinct gene_to_formula names for all 6 scores, identical shared gene_to_state_formula across all 7 genes
  f_scores <- vapply(g_scores, gene_to_formula, character(1))
  expect_equal(length(unique(f_scores)), 6L)
  expect_match(f_scores[1L], "^claris_margin_k3_pacmap_nn12\\(x1, x2, x3\\)$")
  expect_match(f_scores[6L], "^claris_bridge_score_k3_pacmap_nn12\\(x1, x2, x3\\)$")

  all_genes <- c(list(g_lbl), g_scores)
  sf_all <- vapply(all_genes, gene_to_state_formula, character(1))
  expect_equal(length(unique(sf_all)), 1L)

  # Single apply_individual runs CLARIS fit ONCE and inductive transform ONCE across claris + all 6 claris_score genes
  ind <- create_individual(genes = all_genes, numeric_cols = cols)
  withr::with_options(list(evoFE.verbose = 2), {
    msgs_fit <- testthat::capture_messages({
      res_tr <- apply_individual(ind, data.table::copy(dt_tr), target_col = "target", validate_genes = FALSE)
    })
    msgs_te <- testthat::capture_messages({
      res_te <- apply_individual(res_tr$ind, data.table::copy(dt_te), target_col = NULL, validate_genes = FALSE)
    })
  })
  expect_equal(sum(grepl("\\[CLARIS Fit\\] claris \\(", msgs_fit)), 1L)
  expect_equal(sum(grepl("\\[CLARIS Apply\\] Transform:", msgs_te)), 1L)

  # Cluster label and all 6 continuous score columns exist, are finite, and have valid ranges
  expect_true(g_lbl$output_col %in% names(res_tr$train))
  expect_true(g_lbl$output_col %in% names(res_te$train))
  sc_cols <- vapply(g_scores, function(g) g$output_col, character(1))
  for (cn in sc_cols) {
    expect_true(cn %in% names(res_tr$train))
    expect_true(cn %in% names(res_te$train))
    expect_true(is.numeric(res_tr$train[[cn]]))
    expect_true(all(is.finite(res_tr$train[[cn]])))
    expect_true(all(is.finite(res_te$train[[cn]])))
  }

  # Value ranges: margin [-1,1], stability [0,1], vote_margin [0,1], vote_entropy [0,1], log_core >= 0, bridge >= 0
  expect_true(all(res_te$train[[sc_cols[1L]]] >= -1 & res_te$train[[sc_cols[1L]]] <= 1))
  expect_true(all(res_te$train[[sc_cols[2L]]] >= 0 & res_te$train[[sc_cols[2L]]] <= 1))
  expect_true(all(res_te$train[[sc_cols[3L]]] >= 0 & res_te$train[[sc_cols[3L]]] <= 1))
  expect_true(all(res_te$train[[sc_cols[4L]]] >= 0 & res_te$train[[sc_cols[4L]]] <= 1))
  expect_true(all(res_te$train[[sc_cols[5L]]] >= 0))
  expect_true(all(res_te$train[[sc_cols[6L]]] >= 0))

  # LOO train/test parity: bridge_score on training rows is strictly positive (not collapsed to 0)
  expect_true(all(res_tr$train[[sc_cols[6L]]] > 0))
  # OOD test point (row 20) has higher bridge_score than core test points (rows 1..18)
  expect_gt(res_te$train[[sc_cols[6L]]][20L], median(res_te$train[[sc_cols[6L]]][1:18]))

  # Mutation adds all 6 sibling claris_score components with identical hyperparameters
  ind_base <- create_individual(genes = list(), numeric_cols = cols)
  added <- FALSE
  for (attempt in 1:50) {
    ind_mut <- mutate(ind_base, allowed_transformers = "claris_score", force_add = TRUE)
    if (length(ind_mut$genes) > 0L && ind_mut$genes[[1L]]$transformer_name == "claris_score") {
      added <- TRUE
      expect_equal(length(ind_mut$genes), 6L)
      expect_identical(sort(vapply(ind_mut$genes, function(x) as.integer(x$params$comp_idx), integer(1))), 1:6)
      expect_length(unique(vapply(ind_mut$genes, gene_to_state_formula, character(1))), 1L)
      break
    }
  }
  expect_true(added)

  # Obeys standard evoFE.max_clustering_size cap when set + inductive projection on all rows
  withr::with_options(list(evoFE.max_clustering_size = 50L, evoFE.verbose = 2), {
    msgs_cap <- testthat::capture_messages({
      st_cap <- evo_transformers$claris_score$fit_func(dt_tr, g_scores[[1L]], "target")
    })
  })
  expect_true(isTRUE(st_cap$valid))
  expect_equal(nrow(st_cap$x_train), 50L)
  expect_true(any(grepl("on 50 rows", msgs_cap)))
  p_cap_tr <- evo_transformers$claris_score$apply_func(dt_tr, g_scores[[1L]], st_cap)
  p_cap_te <- evo_transformers$claris_score$apply_func(dt_te, g_scores[[1L]], st_cap)
  expect_length(p_cap_tr, nrow(dt_tr))
  expect_length(p_cap_te, nrow(dt_te))
  expect_true(all(is.finite(p_cap_tr)))
  expect_true(all(is.finite(p_cap_te)))

  # Backward compatibility when a legacy RDS state lacks train_mat
  st_legacy <- res_tr$ind$genes[[1L]]$state
  st_legacy$train_mat <- NULL
  st_legacy$preds_cache <- new.env(hash = TRUE, parent = emptyenv())
  p_leg_lbl <- evo_transformers$claris$apply_func(dt_te, g_lbl, st_legacy)
  p_leg_mrg <- evo_transformers$claris_score$apply_func(dt_te, g_scores[[1L]], st_legacy)
  expect_identical(as.character(p_leg_lbl), as.character(res_te$train[[g_lbl$output_col]]))
  expect_equal(p_leg_mrg, res_te$train[[sc_cols[1L]]], tolerance = 1e-12)
})
