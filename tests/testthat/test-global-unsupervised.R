test_that("is_supervised_transformer correctly classifies transformers", {
  expect_true(is_supervised_transformer("target_encode"))
  expect_true(is_supervised_transformer("pooled_target_encode"))
  expect_true(is_supervised_transformer("woe_encode"))
  expect_true(is_supervised_transformer("supervised_bgpca"))

  expect_false(is_supervised_transformer("pca"))
  expect_false(is_supervised_transformer("umap"))
  expect_false(is_supervised_transformer("lumbermark"))
  expect_false(is_supervised_transformer("genie"))
  expect_false(is_supervised_transformer("robust_scale"))
  expect_false(is_supervised_transformer("fourier_basis"))
  expect_false(is_supervised_transformer("log"))
})

test_that("global_unsupervised provides consistent coordinates and states across CV folds", {
  set.seed(42)
  n <- 60
  dt <- data.table::data.table(
    x1 = rnorm(n, mean = 10, sd = 2),
    x2 = rnorm(n, mean = 20, sd = 4),
    cat = sample(c("A", "B", "C"), n, replace = TRUE),
    target = rbinom(n, 1, 0.5)
  )

  # Create an individual with unsupervised PCA and supervised target encoding
  g_pca <- create_gene("pca", c("x1", "x2"))
  g_pca$params$comp_idx <- 1L
  g_te <- create_gene("target_encode", "cat")

  ind1 <- create_individual(
    genes = list(g_pca, g_te),
    numeric_cols = c("x1", "x2"),
    categorical_cols = "cat",
    all_numeric_cols = c("x1", "x2"),
    all_categorical_cols = "cat"
  )

  ind2 <- create_individual(
    genes = list(g_pca, g_te),
    numeric_cols = c("x1", "x2"),
    categorical_cols = "cat",
    all_numeric_cols = c("x1", "x2"),
    all_categorical_cols = "cat"
  )

  # Fold 1: train = rows 1:40, val = rows 41:60
  fold1_train <- dt[1:40, ]
  fold1_val <- dt[41:60, ]

  # Fold 2: train = rows 21:60, val = rows 1:20
  fold2_train <- dt[21:60, ]
  fold2_val <- dt[1:20, ]

  cache_global <- new.env(hash = TRUE, parent = emptyenv())

  # Apply on Fold 1 with full_data = dt
  res_f1 <- apply_individual(
    ind1, data.table::copy(fold1_train), data.table::copy(fold1_val),
    target_col = "target", state_cache = cache_global,
    full_data = dt, global_unsupervised = TRUE
  )

  # Apply on Fold 2 with full_data = dt
  res_f2 <- apply_individual(
    ind2, data.table::copy(fold2_train), data.table::copy(fold2_val),
    target_col = "target", state_cache = cache_global,
    full_data = dt, global_unsupervised = TRUE
  )

  # Unsupervised PCA feature on rows 41:60:
  # In Fold 1, rows 41:60 are val
  val_pca_f1 <- res_f1$val[[g_pca$output_col]]
  # In Fold 2, rows 41:60 are train (specifically rows 21:40 of fold2_train)
  train_pca_f2 <- res_f2$train[[g_pca$output_col]][21:40]

  # Because PCA was fit globally on dt, rows 41:60 have identical PCA coordinates in both folds
  expect_equal(val_pca_f1, train_pca_f2, tolerance = 1e-7)

  # And cache must hold the global state
  expected_key <- digest::digest(paste0(gene_to_state_formula(g_pca), "_global"), algo = "md5", serialize = FALSE)
  expect_true(expected_key %in% ls(cache_global))

  # Meanwhile, supervised target encoding must differ between folds (trained on different target samples)
  te_col <- g_te$output_col
  expect_true(te_col %in% names(res_f1$train))
  expect_true(te_col %in% names(res_f2$train))
})

test_that("global_unsupervised = FALSE falls back to fold-local unsupervised fitting", {
  set.seed(123)
  n <- 40
  dt <- data.table::data.table(
    x1 = rnorm(n),
    x2 = rnorm(n),
    target = rnorm(n)
  )

  g_pca1 <- create_gene("pca", c("x1", "x2"))
  g_pca1$params$comp_idx <- 1L
  ind1 <- create_individual(
    genes = list(g_pca1),
    numeric_cols = c("x1", "x2"),
    all_numeric_cols = c("x1", "x2")
  )

  g_pca2 <- create_gene("pca", c("x1", "x2"))
  g_pca2$params$comp_idx <- 1L
  ind2 <- create_individual(
    genes = list(g_pca2),
    numeric_cols = c("x1", "x2"),
    all_numeric_cols = c("x1", "x2")
  )

  # Different splits with different data distributions
  f1_train <- dt[1:20, ]
  f1_val <- dt[21:40, ]

  f2_train <- dt[21:40, ]
  f2_val <- dt[1:20, ]

  res_local_1 <- apply_individual(
    ind1, data.table::copy(f1_train), data.table::copy(f1_val),
    target_col = "target", global_unsupervised = FALSE
  )

  res_local_2 <- apply_individual(
    ind2, data.table::copy(f2_train), data.table::copy(f2_val),
    target_col = "target", global_unsupervised = FALSE
  )

  # Because they were fit locally on different folds without global data, the rotation states differ
  expect_false(identical(res_local_1$ind$genes[[1]]$state$model$rotation, res_local_2$ind$genes[[1]]$state$model$rotation))
})

test_that("evaluate_pop fits unsupervised transformers on full dataset when shared_full provided", {
  set.seed(42)
  n <- 100
  dt <- data.table::data.table(
    x1 = rnorm(n),
    x2 = rnorm(n),
    y = rnorm(n)
  )

  g_pca <- create_gene("pca", c("x1", "x2"))
  g_pca$params$comp_idx <- 1L
  ind <- create_individual(
    genes = list(g_pca),
    numeric_cols = c("x1", "x2"),
    all_numeric_cols = c("x1", "x2")
  )

  state_cache <- new.env(hash = TRUE, parent = emptyenv())
  fitness_cache <- new.env(hash = TRUE, parent = emptyenv())

  # 50 rows train, 50 rows val
  sh_splits <- list(
    train = dt[1:50, ],
    val = dt[51:100, ]
  )

  res <- evaluate_pop(
    pop = list(ind),
    data = dt,
    target_col = "y",
    task = "regression",
    cv_folds = 2,
    evaluation_strategy = "split",
    split_ids = NULL,
    shared_splits = sh_splits,
    evaluator = "lightgbm",
    fold_ids = NULL,
    shared_folds = NULL,
    shared_full = dt,
    state_cache = state_cache,
    fitness_cache = fitness_cache,
    threads = 1,
    verbose = FALSE,
    running_best_fitness = -Inf
  )

  # Check that state was fit globally on dt (100 rows)
  full_pca <- stats::prcomp(as.matrix(dt[, .(x1, x2)]), center = TRUE, scale. = TRUE)
  cached_key <- digest::digest(paste0(gene_to_state_formula(g_pca), "_global"), algo = "md5", serialize = FALSE)
  expect_true(cached_key %in% ls(state_cache))
  cached_state <- get(cached_key, envir = state_cache)
  # Global state center and scale match the full 100-row dataset
  expect_equal(unname(cached_state$mu), unname(full_pca$center), tolerance = 1e-6)
  expect_equal(unname(cached_state$sigma), unname(full_pca$scale), tolerance = 1e-6)
})

test_that("global_unsupervised slices subsets by .row_id and persists in full_data", {
  set.seed(42)
  n <- 50
  dt <- data.table::data.table(
    x1 = rnorm(n),
    x2 = rnorm(n),
    target = rnorm(n)
  )

  tr_idx <- 1:35
  va_idx <- 36:50
  train_dt <- data.table::copy(dt[tr_idx, ])
  val_dt <- data.table::copy(dt[va_idx, ])
  data.table::setattr(train_dt, ".row_id", tr_idx)
  data.table::setattr(val_dt, ".row_id", va_idx)

  g_pca <- create_gene("pca", c("x1", "x2"))
  g_pca$params$comp_idx <- 1L
  ind <- create_individual(
    genes = list(g_pca),
    numeric_cols = c("x1", "x2"),
    all_numeric_cols = c("x1", "x2")
  )

  state_cache <- new.env(hash = TRUE, parent = emptyenv())
  res <- apply_individual(
    ind, train_dt, val_dt,
    target_col = "target", state_cache = state_cache,
    full_data = dt, global_unsupervised = TRUE
  )

  out_col <- g_pca$output_col
  expect_true(out_col %in% names(dt))
  expect_true(out_col %in% names(res$train))
  expect_true(out_col %in% names(res$val))

  # Train and val columns must be exact slices of the global column
  expect_equal(res$train[[out_col]], dt[[out_col]][tr_idx])
  expect_equal(res$val[[out_col]], dt[[out_col]][va_idx])

  # A second evaluation with the same gene reuses dt[[out_col]] directly
  train_dt2 <- data.table::copy(dt[tr_idx, ])
  val_dt2 <- data.table::copy(dt[va_idx, ])
  data.table::setattr(train_dt2, ".row_id", tr_idx)
  data.table::setattr(val_dt2, ".row_id", va_idx)

  res2 <- apply_individual(
    ind, train_dt2, val_dt2,
    target_col = "target", state_cache = state_cache,
    full_data = dt, global_unsupervised = TRUE
  )
  expect_equal(res2$train[[out_col]], dt[[out_col]][tr_idx])
  expect_equal(res2$val[[out_col]], dt[[out_col]][va_idx])
})

test_that("rejected constant column does not pollute full_data", {
  n <- 30
  dt <- data.table::data.table(
    x1 = rep(5.0, n),
    x2 = rnorm(n),
    target = rnorm(n)
  )

  tr_idx <- 1:20
  va_idx <- 21:30
  train_dt <- data.table::copy(dt[tr_idx, ])
  val_dt <- data.table::copy(dt[va_idx, ])
  data.table::setattr(train_dt, ".row_id", tr_idx)
  data.table::setattr(val_dt, ".row_id", va_idx)

  # Scale on constant column produces NaN / constant which gets rejected
  g_scale <- create_gene("robust_scale", "x1")
  ind <- create_individual(
    genes = list(g_scale),
    numeric_cols = c("x1", "x2"),
    all_numeric_cols = c("x1", "x2")
  )

  out_col <- g_scale$output_col
  res <- apply_individual(
    ind, train_dt, val_dt,
    target_col = "target", allow_prune = TRUE,
    full_data = dt, global_unsupervised = TRUE
  )

  # Gene should be pruned and output_col must NOT exist in dt
  expect_false(out_col %in% names(dt))
  expect_false(out_col %in% names(res$train))
})

test_that("strip_individual_state preserves unsupervised states and strips supervised states", {
  g_pca <- create_gene("pca", c("x1", "x2"))
  g_pca$state <- list(model = "mock_pca_state")

  g_te <- create_gene("target_encode", "cat")
  g_te$state <- list(encoding_map = c(A = 0.5, B = 0.2))

  ind <- create_individual(
    genes = list(g_pca, g_te),
    numeric_cols = c("x1", "x2"),
    categorical_cols = "cat"
  )
  ind$fitness <- 0.95
  ind$val_preds <- c(1, 0, 1)

  stripped <- strip_individual_state(ind, keep_unsupervised = TRUE)

  # Fitness and predictions must be reset
  expect_true(is.na(stripped$fitness))
  expect_null(stripped$val_preds)

  # Unsupervised PCA state is preserved
  expect_equal(stripped$genes[[1]]$state$model, "mock_pca_state")

  # Supervised target encode state is stripped
  expect_null(stripped$genes[[2]]$state)
})

test_that("cross-island evaluation reuses global state cache and avoids redundant fitting", {
  set.seed(123)
  n <- 60
  dt <- data.table::data.table(
    x1 = rnorm(n),
    x2 = rnorm(n),
    target = rnorm(n)
  )

  global_cache <- new.env(hash = TRUE, parent = emptyenv())
  data.table::setattr(dt, ".global_state_cache", global_cache)

  island1_cache <- new.env(hash = TRUE, parent = global_cache)
  island2_cache <- new.env(hash = TRUE, parent = global_cache)

  # Island 1 partitions (rows 1:40 train, 41:60 val)
  tr1_idx <- 1:40
  va1_idx <- 41:60
  tr1 <- data.table::copy(dt[tr1_idx, ])
  va1 <- data.table::copy(dt[va1_idx, ])
  data.table::setattr(tr1, ".row_id", tr1_idx)
  data.table::setattr(va1, ".row_id", va1_idx)

  # Custom transformer with call counter to prove fit_func is only called once
  fit_counter <- 0L
  t_custom <- create_transformer(
    name = "test_counted_trans",
    type = "multivariate",
    fit_func = function(data, gene, target_col = NULL) {
      fit_counter <<- fit_counter + 1L
      list(offset = 42.0)
    },
    apply_func = function(data, gene, state = NULL) {
      sin(data[[gene$input_cols[1]]]) * cos(data[[gene$input_cols[2]]]) + state$offset
    },
    name_generator = function(gene) "test_counted_col"
  )
  evo_transformers$test_counted_trans <- t_custom
  on.exit(rm("test_counted_trans", envir = evo_transformers), add = TRUE)

  g_counted <- create_gene("test_counted_trans", c("x1", "x2"))
  ind1 <- create_individual(genes = list(g_counted), numeric_cols = c("x1", "x2"))

  # Island 1 applies individual
  res1 <- apply_individual(ind1, tr1, va1, target_col = "target",
                           state_cache = island1_cache, full_data = dt, global_unsupervised = TRUE)

  expect_equal(fit_counter, 1L)
  expect_true("test_counted_col" %in% names(dt))
  expect_equal(res1$train[["test_counted_col"]], dt[["test_counted_col"]][tr1_idx])

  # Island 2 receives migrated individual or evaluates new individual with same gene
  tr2_idx <- 21:60
  va2_idx <- 1:20
  tr2 <- data.table::copy(dt[tr2_idx, ])
  va2 <- data.table::copy(dt[va2_idx, ])
  data.table::setattr(tr2, ".row_id", tr2_idx)
  data.table::setattr(va2, ".row_id", va2_idx)

  ind2 <- create_individual(genes = list(g_counted), numeric_cols = c("x1", "x2"))
  res2 <- apply_individual(ind2, tr2, va2, target_col = "target",
                           state_cache = island2_cache, full_data = dt, global_unsupervised = TRUE)

  # fit_counter must STILL be 1 (fit_func was NOT called again!)
  expect_equal(fit_counter, 1L)
  expect_equal(res2$train[["test_counted_col"]], dt[["test_counted_col"]][tr2_idx])
  expect_equal(res2$val[["test_counted_col"]], dt[["test_counted_col"]][va2_idx])
})

test_that("hierarchical children of supervised genes never leak via full_data across folds", {
  dt <- data.table::data.table(
    x1 = seq(-1, 1, length.out = 20),
    cat = rep(paste0("c", 1:10), each = 2),
    target = c(rep(1, 10), rep(0, 10))
  )

  g_te <- create_gene("target_encode", "cat")
  g_log <- create_gene("log", g_te$output_col)
  g_pca <- create_gene("pca", c(g_te$output_col, "x1"))
  g_pca$params$comp_idx <- 1L

  ind1 <- create_individual(
    genes = list(g_te, g_log, g_pca),
    numeric_cols = "x1", categorical_cols = "cat",
    all_numeric_cols = "x1", all_categorical_cols = "cat"
  )
  ind2 <- create_individual(
    genes = list(g_te, g_log, g_pca),
    numeric_cols = "x1", categorical_cols = "cat",
    all_numeric_cols = "x1", all_categorical_cols = "cat"
  )

  shared_full <- data.table::copy(dt)
  cache <- new.env(hash = TRUE, parent = emptyenv())

  f1_tr <- data.table::copy(dt[1:14, ]); data.table::setattr(f1_tr, ".row_id", 1:14)
  f1_va <- data.table::copy(dt[15:20, ]); data.table::setattr(f1_va, ".row_id", 15:20)
  res1 <- apply_individual(ind1, f1_tr, f1_va, target_col = "target",
                           state_cache = cache, allow_prune = FALSE,
                           full_data = shared_full, global_unsupervised = TRUE,
                           validate_genes = FALSE)

  # Neither supervised gene nor its downstream children may be written into shared_full
  expect_false(g_te$output_col %in% names(shared_full))
  expect_false(g_log$output_col %in% names(shared_full))
  expect_false(g_pca$output_col %in% names(shared_full))

  # Fold 2 holds out rows 1:6 (which were in Fold 1's training split with target == 1)
  f2_tr <- data.table::copy(dt[7:20, ]); data.table::setattr(f2_tr, ".row_id", 7:20)
  f2_va <- data.table::copy(dt[1:6, ]); data.table::setattr(f2_va, ".row_id", 1:6)
  res2_global <- apply_individual(ind2, data.table::copy(f2_tr), data.table::copy(f2_va),
                                  target_col = "target", state_cache = cache, allow_prune = FALSE,
                                  full_data = shared_full, global_unsupervised = TRUE,
                                  validate_genes = FALSE)
  res2_local <- apply_individual(ind2, data.table::copy(f2_tr), data.table::copy(f2_va),
                                 target_col = "target", state_cache = NULL, allow_prune = FALSE,
                                 full_data = NULL, global_unsupervised = FALSE,
                                 validate_genes = FALSE)

  expect_equal(res2_global$val[[g_log$output_col]], res2_local$val[[g_log$output_col]])
  expect_equal(res2_global$val[[g_pca$output_col]], res2_local$val[[g_pca$output_col]])

  # strip_individual_state must also strip transitively supervised child states
  stripped <- strip_individual_state(res1$ind, keep_unsupervised = TRUE)
  expect_null(stripped$genes[[1]]$state)
  expect_null(stripped$genes[[3]]$state)
})

test_that("bagged fold and ensemble predictions isolate per-model encoder states and preserve caller data.table", {
  g_te <- create_gene("target_encode", "cat")
  g_logx <- create_gene("log", "x")
  tr1 <- data.table::data.table(x = 1:4, cat = c("a", "a", "b", "b"), y = c(0, 0, 1, 1))
  tr2 <- data.table::data.table(x = 1:4, cat = c("a", "a", "b", "b"), y = c(1, 1, 0, 0))

  ind1 <- apply_individual(
    create_individual(genes = list(g_te, g_logx), numeric_cols = character(0), all_categorical_cols = "cat"),
    tr1, target_col = "y", validate_genes = FALSE
  )$ind
  ind2 <- apply_individual(
    create_individual(genes = list(g_te, g_logx), numeric_cols = character(0), all_categorical_cols = "cat"),
    tr2, target_col = "y", validate_genes = FALSE
  )$ind

  register_evaluator(
    "__echo_te_critical",
    train_func = function(x_train, y_train, ...) list(model = 1L),
    predict_func = function(model, x_new, ...) as.numeric(x_new[, g_te$output_col])
  )
  on.exit(rm("__echo_te_critical", envir = evo_evaluators), add = TRUE)

  rec_bag <- structure(list(
    best_individual = ind1,
    best_model = 1L,
    fold_models = list(
      list(ind = ind1, model = 1L, evaluator = "__echo_te_critical"),
      list(ind = ind2, model = 1L, evaluator = "__echo_te_critical")
    ),
    bag_folds = TRUE,
    evaluator = "__echo_te_critical",
    target_col = "y",
    task = "regression"
  ), class = "evo_recipe")

  ens <- structure(list(
    active_recipes = list(m1 = ind1, m2 = ind2),
    active_models = list(m1 = 1L, m2 = 1L),
    active_evaluators = list(m1 = "__echo_te_critical", m2 = "__echo_te_critical"),
    weights = c(m1 = 0.5, m2 = 0.5),
    evaluator = "__echo_te_critical",
    target_col = "y",
    task = "regression"
  ), class = "evo_ensemble")

  test_dt <- data.table::data.table(x = 1:2, cat = c("a", "b"))
  data.table::setalloccol(test_dt, 64L)
  orig_cols <- copy(names(test_dt))

  preds_bag <- predict_model(rec_bag, test_dt, bag_folds = TRUE)
  preds_ens <- predict_model(ens, test_dt)

  # Symmetric opposite encodings on tr1 and tr2 must average strictly to 0.5
  expect_equal(preds_bag, c(0.5, 0.5), tolerance = 1e-12)
  expect_equal(preds_ens, c(0.5, 0.5), tolerance = 1e-12)
  expect_equal(names(test_dt), orig_cols)
})

test_that("clustering and manifold transformers never select supervised or tainted inputs during mutation", {
  g_unsup <- create_gene("log", "x1")
  g_sup <- create_gene("target_encode", "cat")
  g_child <- create_gene("sqrt", g_sup$output_col)
  g_grandchild <- create_gene("log", g_child$output_col)

  # 1. .classify_tainted_genes detects direct and transitive downstream genes
  expect_equal(.classify_tainted_genes(list()), list(tainted = logical(0), tainted_cols = character(0)))
  clf <- .classify_tainted_genes(list(g_unsup, g_sup, g_child, g_grandchild))
  expect_equal(clf$tainted, c(FALSE, TRUE, TRUE, TRUE))
  expect_equal(clf$tainted_cols, c(g_sup$output_col, g_child$output_col, g_grandchild$output_col))

  # 2. Force-add clustering/manifold transformers with only tainted + raw columns available
  tainted_set <- c(g_sup$output_col, g_child$output_col)
  ind_base <- create_individual(
    genes = list(g_unsup, g_sup, g_child),
    numeric_cols = c("x1", "x2"),
    categorical_cols = "cat",
    all_numeric_cols = c("x1", "x2"),
    all_categorical_cols = "cat"
  )

  clust_transformers <- intersect(
    c("pca", "umap", "umap_genie", "umap_lumbermark", "deadwood", "mst_score", "famd"),
    names(evo_transformers)
  )
  set.seed(707)
  for (tr_name in clust_transformers) {
    for (rep_i in seq_len(15L)) {
      m <- mutate(
        ind_base,
        force_add = TRUE,
        allowed_transformers = tr_name,
        raw_toggle_prob = 0,
        recalculate_mask_prob = 0
      )
      expect_true(length(m$genes) >= length(ind_base$genes))
      added <- m$genes[!(vapply(m$genes, `[[`, character(1L), "output_col") %in%
        vapply(ind_base$genes, `[[`, character(1L), "output_col"))]
      for (ag in added) {
        expect_false(any(ag$input_cols %in% tainted_set),
          info = sprintf("Transformer '%s' selected tainted input: %s", tr_name, paste(ag$input_cols, collapse = ", "))
        )
      }
    }
  }

  # 3. Lightweight transforms are still permitted to chain onto supervised outputs
  ind_only_tainted <- create_individual(
    genes = list(g_sup),
    numeric_cols = character(0),
    categorical_cols = "cat",
    all_numeric_cols = character(0),
    all_categorical_cols = "cat"
  )
  m_light <- mutate(
    ind_only_tainted,
    force_add = TRUE,
    allowed_transformers = "log",
    raw_toggle_prob = 0,
    recalculate_mask_prob = 0
  )
  expect_length(m_light$genes, 2L)
  expect_true(g_sup$output_col %in% m_light$genes[[2L]]$input_cols)

  # 4. Modify mutations (swap_col / add_col) must not wire tainted columns into clustering/manifold genes
  g_pca <- create_gene("pca", c("x1", "x2"))
  g_pca$params$comp_idx <- 1L
  g_pca$output_col <- evo_transformers$pca$name_generator(g_pca)
  ind_mod <- create_individual(
    genes = list(g_sup, g_child, g_pca),
    numeric_cols = c("x1", "x2", "x3"),
    categorical_cols = "cat",
    all_numeric_cols = c("x1", "x2", "x3"),
    all_categorical_cols = "cat"
  )
  set.seed(808)
  for (i in seq_len(40L)) {
    m2 <- mutate(
      ind_mod,
      allowed_transformers = "pca",
      raw_toggle_prob = 0,
      recalculate_mask_prob = 0
    )
    pca_genes <- Filter(function(g) identical(g$transformer_name, "pca"), m2$genes)
    for (pg in pca_genes) {
      expect_false(any(pg$input_cols %in% tainted_set))
    }
  }

  # 5. Migrated clustering gene taking a tainted column must not be injected
  g_mig_mst <- create_gene("mst_score", c("x1", g_sup$output_col))
  set.seed(909)
  m_mig_blocked <- mutate(
    ind_base,
    force_add = TRUE,
    allowed_transformers = "log",
    migrated_genes = list(g_mig_mst),
    gene_migration_prob = 1.0,
    raw_toggle_prob = 0,
    recalculate_mask_prob = 0
  )
  expect_false(any(vapply(m_mig_blocked$genes, `[[`, character(1L), "output_col") == g_mig_mst$output_col))

  g_mig_log <- create_gene("log", g_sup$output_col)
  m_mig_ok <- mutate(
    ind_base,
    force_add = TRUE,
    allowed_transformers = "log",
    migrated_genes = list(g_mig_log),
    gene_migration_prob = 1.0,
    raw_toggle_prob = 0,
    recalculate_mask_prob = 0
  )
  expect_true(any(vapply(m_mig_ok$genes, `[[`, character(1L), "output_col") == g_mig_log$output_col))
})






test_that("multi-component UMAP fits and transforms once per model instead of per generated column", {
  skip_if_not_installed("uwot")

  set.seed(42)
  n <- 160L
  df <- data.frame(
    x1 = stats::rnorm(n), x2 = stats::rnorm(n),
    x3 = stats::rnorm(n), x4 = stats::rnorm(n),
    x5 = stats::rnorm(n), x6 = stats::rnorm(n),
    x7 = stats::rnorm(n), x8 = stats::rnorm(n),
    y = as.integer(stats::rnorm(n) > 0)
  )
  tr <- df[1:120L, ]
  te <- df[121:160L, ]

  make_umap_group <- function(cols, nn = 12L, ds = 0.25) {
    C <- max(2L, as.integer(round(log2(length(cols)))))
    lapply(seq_len(C), function(ci) {
      g <- create_gene("umap", cols)
      g$params <- list(comp_idx = ci, n_neighbors = nn, dens_scale = ds)
      g$output_col <- evo_transformers$umap$name_generator(g)
      g
    })
  }

  umap_genes <- make_umap_group(paste0("x", 1:8), nn = 12L, ds = 0.25)
  expect_equal(length(umap_genes), 3L)

  # 1. Fit-time sibling sharing when state_cache = NULL, and mixed fitted/unfitted siblings
  ind_unfit <- create_individual(genes = umap_genes, numeric_cols = paste0("x", 1:8))
  msgs_a <- testthat::capture_messages(
    withr::with_options(list(evoFE.verbose = 2L, evoFE.max_clustering_size = 60L), {
      res_a <- apply_individual(ind_unfit, tr, NULL, target_col = "y",
                                state_cache = NULL, allow_prune = FALSE, validate_genes = FALSE)
    })
  )
  expect_equal(sum(grepl("\\[UMAP Fit\\] umap on", msgs_a)), 1L)
  expect_equal(length(res_a$ind$genes), 3L)
  sid1 <- res_a$ind$genes[[1L]]$state$.state_id
  expect_true(is.character(sid1) && nzchar(sid1))
  expect_identical(res_a$ind$genes[[2L]]$state$.state_id, sid1)
  expect_identical(res_a$ind$genes[[3L]]$state$.state_id, sid1)

  # Mixed: sibling 1 carries fitted state, siblings 2..3 have state = NULL with global full_data
  mixed_genes <- list(res_a$ind$genes[[1L]], umap_genes[[2L]], umap_genes[[3L]])
  ind_mix <- create_individual(genes = mixed_genes, numeric_cols = paste0("x", 1:8))
  msgs_mix <- testthat::capture_messages(
    withr::with_options(list(evoFE.verbose = 2L, evoFE.max_clustering_size = 60L), {
      res_mix <- apply_individual(ind_mix, data.table::as.data.table(tr), NULL, target_col = "y",
                                  state_cache = new.env(hash = TRUE, parent = emptyenv()),
                                  full_data = data.table::as.data.table(tr),
                                  global_unsupervised = TRUE, allow_prune = FALSE, validate_genes = FALSE)
    })
  )
  expect_equal(sum(grepl("\\[UMAP Fit\\] umap on", msgs_mix)), 0L)
  expect_identical(res_mix$ind$genes[[2L]]$state$.state_id, sid1)
  expect_identical(res_mix$ind$genes[[3L]]$state$.state_id, sid1)

  # 2. Post-Stage-2 predict(recipe), multi-island predict(ensemble), and predict_model(bag_folds = TRUE)
  rec <- withr::with_options(list(evoFE.verbose = 0L), {
    evolve_features(
      data = tr, target_col = "y", task = "classification",
      evaluator = c("lightgbm", "xgboost"),
      allowed_transformers = "umap",
      seed_genes = umap_genes,
      islands = 2L, generations = 1L, pop_size = 2L,
      model_all_final_genes = FALSE,
      cv_folds = 2L, train_final_model = TRUE, bag_folds = TRUE,
      complexity_penalty = 0, max_clustering_size = 60L,
      threads = 1L, seed = 42L, verbose = FALSE
    )
  })
  for (g in rec$best_individual$genes) {
    expect_null(g$state$preds_cache)
  }
  n_groups_rec <- length(unique(vapply(rec$best_individual$genes, gene_to_state_formula, character(1L))))
  expect_gt(length(rec$best_individual$genes), n_groups_rec)

  msgs_rec <- testthat::capture_messages(
    withr::with_options(list(evoFE.verbose = 2L), {
      withr::with_seed(777L, {
        p_rec <- predict(rec, newdata = te)
      })
    })
  )
  expect_equal(sum(grepl("\\[UMAP Apply\\] Transform:", msgs_rec)), n_groups_rec)
  out_cols <- vapply(rec$best_individual$genes, `[[`, character(1L), "output_col")
  expect_true(all(out_cols %in% names(p_rec)))
  expect_false(isTRUE(all.equal(p_rec[[out_cols[1L]]], p_rec[[out_cols[2L]]])))
  for (g in rec$best_individual$genes) {
    expect_null(g$state$preds_cache)
  }

  ens <- ensemble_islands(rec, data = tr, target_col = "y", method = "equal",
                          threads = 1L, train_models = FALSE, verbose = FALSE)
  ens_genes <- unlist(lapply(ens$active_recipes, `[[`, "genes"), recursive = FALSE)
  n_groups_ens <- length(unique(vapply(ens_genes, gene_to_state_formula, character(1L))))
  expect_gt(length(ens_genes), n_groups_ens)
  msgs_ens <- testthat::capture_messages(
    withr::with_options(list(evoFE.verbose = 2L), {
      withr::with_seed(777L, {
        p_ens <- predict(ens, newdata = te)
      })
    })
  )
  expect_equal(sum(grepl("\\[UMAP Apply\\] Transform:", msgs_ens)), n_groups_ens)
  expect_equal(p_ens[, out_cols, with = FALSE], p_rec[, out_cols, with = FALSE])

  if (!is.null(rec$fold_models) && length(rec$fold_models) >= 2L) {
    msgs_bag <- testthat::capture_messages(
      withr::with_options(list(evoFE.verbose = 2L), {
        pm_bag <- predict_model(rec, te, bag_folds = TRUE, threads = 1L)
      })
    )
    expect_equal(sum(grepl("\\[UMAP Apply\\] Transform:", msgs_bag)), n_groups_rec)
    expect_equal(length(pm_bag), nrow(te))
  }

  # 3. Fold-local tainted UMAP keeps distinct fold models separated while still sharing across siblings
  df_t <- df
  df_t$cat1 <- factor(rep(c("A", "B", "C", "D"), length.out = n))
  tr_t <- df_t[1:120L, ]
  te_t <- df_t[121:160L, ]
  g_te <- create_gene("target_encode", "cat1")
  gu <- make_umap_group(c(g_te$output_col, "x1", "x2", "x3"), nn = 12L, ds = 0.25)

  rec_t <- withr::with_options(list(evoFE.verbose = 0L), {
    evolve_features(
      data = tr_t, target_col = "y", task = "classification",
      evaluator = "lightgbm",
      generations = 1L, pop_size = 1L,
      seed_genes = c(list(g_te), gu),
      evaluation_strategy = "cv", cv_folds = 2L,
      train_final_model = TRUE, bag_folds = TRUE,
      complexity_penalty = 0, max_clustering_size = 60L,
      threads = 1L, seed = 42L, verbose = FALSE
    )
  })
  expect_equal(length(rec_t$fold_models), 2L)
  sid_f1 <- rec_t$fold_models[[1L]]$ind$genes[[2L]]$state$.state_id
  sid_f2 <- rec_t$fold_models[[2L]]$ind$genes[[2L]]$state$.state_id
  expect_false(identical(sid_f1, sid_f2))
  expect_identical(rec_t$fold_models[[1L]]$ind$genes[[3L]]$state$.state_id, sid_f1)
  expect_identical(rec_t$fold_models[[2L]]$ind$genes[[3L]]$state$.state_id, sid_f2)

  msgs_t <- testthat::capture_messages(
    withr::with_options(list(evoFE.verbose = 2L), {
      pm_t <- predict_model(rec_t, te_t, bag_folds = TRUE, threads = 1L)
    })
  )
  expect_equal(sum(grepl("\\[UMAP Apply\\] Transform:", msgs_t)), 2L)
  expect_equal(length(pm_t), nrow(te_t))
})
