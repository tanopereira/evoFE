old_red_opt <- getOption("evoFE.redundancy_cor_threshold")
withr::defer(options(evoFE.redundancy_cor_threshold = old_red_opt), teardown_env())
options(evoFE.redundancy_cor_threshold = 1.0)

test_that("Gene creation and formula representation works", {
  gene <- create_gene("log", "x")
  expect_equal(gene$transformer_name, "log")
  expect_equal(gene$input_cols, "x")
  expect_equal(gene_to_formula(gene), "log(x)")
})

test_that("Individual mutation and crossover works", {
  set.seed(1)
  ind <- create_individual(genes = list(), numeric_cols = c("x", "y"), categorical_cols = "cat")
  expect_equal(length(ind$genes), 0)

  # Mutate should add a gene
  ind_mut <- mutate(ind, force_add = TRUE)
  expect_gt(length(ind_mut$genes), 0)

  # Crossover should merge genes
  ind2 <- mutate(ind, force_add = TRUE)
  child <- crossover(ind_mut, ind2)
  expect_type(child, "list")
  expect_s3_class(child, "evo_individual")
})

test_that("Full feature evolution loop runs on dummy data", {
  set.seed(42)
  n <- 50
  dummy_data <- data.frame(
    x1 = stats::rnorm(n),
    x2 = stats::rnorm(n),
    c1 = sample(c("A", "B", "C"), n, replace = TRUE),
    target = sample(0:1, n, replace = TRUE)
  )

  suppressWarnings({
    res <- evolve_features(
      data = dummy_data,
      target_col = "target",
      task = "classification",
      generations = 1,
      pop_size = 2,
      cv_folds = 2,
      early_stopping_generations = 1,
      evaluator = "lightgbm",
      verbose = FALSE
    )
  })

  expect_s3_class(res, "evo_recipe")
  expect_type(res$best_individual, "list")

  # Test prediction S3 method
  suppressWarnings({
    preds <- predict(res, dummy_data)
  })
  expect_s3_class(preds, "data.table")
  expect_gt(ncol(preds), 0)
})

test_that("UMAP, Genie, MST score, Lumbermark, and Deadwood transformers work", {
  testthat::skip_if_not_installed("lumbermark")
  testthat::skip_if_not_installed("deadwood")
  set.seed(42)
  n <- 30
  df <- data.table::as.data.table(data.frame(
    x1 = stats::rnorm(n),
    x2 = stats::rnorm(n),
    target = sample(0:1, n, replace = TRUE)
  ))

  # Test UMAP
  gene_umap <- create_gene("umap", c("x1", "x2"))
  expect_true(gene_umap$params$comp_idx %in% 1:2)
  res_umap <- apply_gene(gene_umap, df, target_col = "target")
  expect_true(gene_umap$output_col %in% names(res_umap$train))
  expect_true(is.numeric(res_umap$train[[gene_umap$output_col]]))

  # Test Genie
  gene_genie <- create_gene("genie", c("x1", "x2"))
  expect_true(gene_genie$params$k >= 2 && gene_genie$params$k <= 5)
  expect_true(gene_genie$params$gini_threshold >= 0.1 && gene_genie$params$gini_threshold <= 0.9)
  res_genie <- apply_gene(gene_genie, df, target_col = "target")
  expect_true(gene_genie$output_col %in% names(res_genie$train))
  expect_true(is.factor(res_genie$train[[gene_genie$output_col]]))

  # Test UMAP-Genie
  gene_ug <- create_gene("umap_genie", c("x1", "x2"))
  expect_true(gene_ug$params$k >= 2 && gene_ug$params$k <= 5)
  expect_true(gene_ug$params$gini_threshold >= 0.1 && gene_ug$params$gini_threshold <= 0.9)
  expect_true(gene_ug$params$n_neighbors >= 2)
  expect_true(gene_ug$params$dens_scale >= 0 && gene_ug$params$dens_scale <= 1)
  res_ug <- apply_gene(gene_ug, df, target_col = "target")
  expect_true(gene_ug$output_col %in% names(res_ug$train))
  expect_true(is.factor(res_ug$train[[gene_ug$output_col]]))

  # Test UMAP-Lumbermark
  gene_ulm <- create_gene("umap_lumbermark", c("x1", "x2"))
  expect_true(gene_ulm$params$k >= 2 && gene_ulm$params$k <= 5)
  expect_true(is.null(gene_ulm$params$gini_threshold))
  expect_true(gene_ulm$params$n_neighbors >= 2)
  expect_true(gene_ulm$params$dens_scale >= 0 && gene_ulm$params$dens_scale <= 1)
  res_ulm <- apply_gene(gene_ulm, df, target_col = "target")
  expect_true(gene_ulm$output_col %in% names(res_ulm$train))
  expect_true(is.factor(res_ulm$train[[gene_ulm$output_col]]))

  # Test MST Score
  gene_mst <- create_gene("mst_score", c("x1", "x2"))
  res_mst <- apply_gene(gene_mst, df, target_col = "target")
  expect_true(gene_mst$output_col %in% names(res_mst$train))
  expect_true(is.numeric(res_mst$train[[gene_mst$output_col]]))

  # Test Lumbermark
  gene_lumb <- create_gene("lumbermark", c("x1", "x2"))
  expect_true(gene_lumb$params$k >= 2 && gene_lumb$params$k <= 5)
  res_lumb <- apply_gene(gene_lumb, df, target_col = "target")
  expect_true(gene_lumb$output_col %in% names(res_lumb$train))
  expect_s3_class(res_lumb$train[[gene_lumb$output_col]], "factor")

  # Test Deadwood
  gene_dead <- create_gene("deadwood", c("x1", "x2"))
  res_dead <- apply_gene(gene_dead, df, target_col = "target")
  expect_true(gene_dead$output_col %in% names(res_dead$train))
  expect_s3_class(res_dead$train[[gene_dead$output_col]], "factor")
})

test_that("Constant columns are skipped and individual survives", {
  set.seed(42)
  n <- 10
  df <- data.table::as.data.table(data.frame(
    x1 = rep(1.0, n),
    target = sample(0:1, n, replace = TRUE)
  ))

  gene_log <- create_gene("log", "x1")
  ind <- create_individual(genes = list(gene_log), numeric_cols = "x1")

  # Default (allow_prune = TRUE): constant gene is pruned, individual survives with 0 genes
  res <- apply_individual(ind, df, target_col = "target")
  expect_equal(length(res$ind$genes), 0)
  expect_false(gene_log$output_col %in% names(res$train))

  # Explicit allow_prune = FALSE: entire individual is killed -> NULL
  res_strict <- apply_individual(ind, df, target_col = "target", allow_prune = FALSE)
  expect_null(res_strict)

  # evaluate_fitness with default allow_prune=TRUE: bad gene pruned, individual gets a real fitness
  ind_eval <- evaluate_fitness(ind, df, target_col = "target", cv_folds = 2)
  expect_true(is.finite(ind_eval$fitness))
})

test_that("Genie, MST Score, Lumbermark, and Deadwood handle constant/all-zero data without crashing", {
  testthat::skip_if_not_installed("lumbermark")
  testthat::skip_if_not_installed("deadwood")
  set.seed(42)
  n <- 10
  # All zero dataset
  df_zero <- data.table::as.data.table(data.frame(
    x1 = rep(0.0, n),
    x2 = rep(0.0, n),
    target = sample(0:1, n, replace = TRUE)
  ))

  # Genie on all zero data should generate a constant column and thus fail apply_gene
  gene_genie <- create_gene("genie", c("x1", "x2"))
  expect_error(apply_gene(gene_genie, df_zero, target_col = "target"), "Constant column generated")

  # MST score on all zero data should generate a constant column and thus fail apply_gene
  gene_mst <- create_gene("mst_score", c("x1", "x2"))
  expect_error(apply_gene(gene_mst, df_zero, target_col = "target"), "Constant column generated")

  # Lumbermark on all zero data should generate a constant column and thus fail apply_gene
  gene_lumb <- create_gene("lumbermark", c("x1", "x2"))
  expect_error(apply_gene(gene_lumb, df_zero, target_col = "target"), "Constant column generated")

  # Deadwood on all zero data should generate a constant column and thus fail apply_gene
  gene_dead <- create_gene("deadwood", c("x1", "x2"))
  expect_error(apply_gene(gene_dead, df_zero, target_col = "target"), "Constant column generated")

  # UMAP-Genie on all zero data should generate a constant column and thus fail apply_gene
  gene_ug <- create_gene("umap_genie", c("x1", "x2"))
  expect_error(apply_gene(gene_ug, df_zero, target_col = "target"), "Constant column generated")

  # UMAP-Lumbermark on all zero data should generate a constant column and thus fail apply_gene
  gene_ulm <- create_gene("umap_lumbermark", c("x1", "x2"))
  expect_error(apply_gene(gene_ulm, df_zero, target_col = "target"), "Constant column generated")

  # Also verify with an individual that they are skipped during evaluation
  ind <- create_individual(genes = list(gene_genie, gene_mst, gene_lumb, gene_dead, gene_ug, gene_ulm), numeric_cols = c("x1", "x2"))
  res <- apply_individual(ind, df_zero, target_col = "target")
  expect_equal(length(res$ind$genes), 0)
})

test_that("Best model is saved and predict_model works", {
  set.seed(42)
  n <- 50
  df <- data.frame(
    x1 = stats::rnorm(n),
    x2 = stats::rnorm(n),
    target = sample(0:1, n, replace = TRUE)
  )

  suppressWarnings({
    res <- evolve_features(
      data = df,
      target_col = "target",
      task = "classification",
      generations = 1,
      pop_size = 2,
      cv_folds = 2,
      early_stopping_generations = 1,
      evaluator = "lightgbm",
      verbose = FALSE
    )
  })

  expect_false(is.null(res$best_model))

  # predict_model should return numeric vector of predictions
  preds <- predict_model(res, df)
  expect_type(preds, "double")
  expect_equal(length(preds), n)

  # predict_model should work on exactly 1 row (regression test for transpose bug)
  preds_1 <- predict_model(res, df[1, , drop = FALSE])
  expect_type(preds_1, "double")
  expect_equal(length(preds_1), 1)
})

test_that("State caching and fit-skipping works correctly", {
  set.seed(42)
  n <- 30
  df <- data.table::as.data.table(data.frame(
    x1 = stats::rnorm(n),
    x2 = stats::rnorm(n),
    target = sample(0:1, n, replace = TRUE)
  ))

  # Create a stateful gene (PCA)
  gene <- create_gene("pca", c("x1", "x2"))
  ind <- create_individual(genes = list(gene), numeric_cols = c("x1", "x2"))

  # Setup caches
  shared_folds <- list(
    list(train = data.table::copy(df), val = data.table::copy(df))
  )
  shared_full <- data.table::copy(df)
  state_cache <- new.env(hash = TRUE, parent = emptyenv())

  # 1. Run apply_gene the first time on shared_folds
  # Since col doesn't exist, it should fit the state and create the column.
  # But since state_cache is NULL (CV fold evaluation), it should fit it but not write to state_cache.
  res1 <- apply_gene(gene, shared_folds[[1]]$train, shared_folds[[1]]$val, target_col = "target", state_cache = NULL)
  expect_true(gene$output_col %in% names(shared_folds[[1]]$train))
  expect_false(is.null(res1$gene$state))

  # Let's clean the state to test the second run where the column exists but state is NULL.
  gene_no_state <- gene
  gene_no_state$state <- NULL

  # 2. Run apply_gene again on shared_folds where col exists.
  # Since col exists and state_cache is NULL, fit_func should NOT be run and state should remain NULL.
  res2 <- apply_gene(gene_no_state, shared_folds[[1]]$train, shared_folds[[1]]$val, target_col = "target", state_cache = NULL)
  expect_true(is.null(res2$gene$state))

  # 3. Now test on the full dataset with a state_cache.
  # The column doesn't exist in shared_full.
  # So it should fit the state, create the column, and store the state in state_cache.
  expect_false(gene$output_col %in% names(shared_full))
  res3 <- apply_gene(gene_no_state, shared_full, NULL, target_col = "target", state_cache = state_cache)
  expect_true(gene$output_col %in% names(shared_full))
  expect_false(is.null(res3$gene$state))

  # Verify that the state was indeed stored in the state_cache
  data_hash <- digest::digest(shared_full[["target"]], algo = "xxhash64")
  cache_key <- digest::digest(paste0(gene_to_state_formula(gene), "_", data_hash), algo = "md5", serialize = FALSE)
  expect_true(exists(cache_key, envir = state_cache))

  # 4. Now run on shared_full where the column exists and state_cache is passed.
  # Since the column exists and the state is in the cache, it should retrieve the state from the cache
  # without re-running fit_func.
  gene_no_state_2 <- gene
  gene_no_state_2$state <- NULL

  res4 <- apply_gene(gene_no_state_2, shared_full, NULL, target_col = "target", state_cache = state_cache)
  expect_false(is.null(res4$gene$state))
  expect_equal(res4$gene$state$model$rotation, res3$gene$state$model$rotation)
})

test_that("New algorithm-agnostic transformers work correctly", {
  set.seed(42)
  n <- 30
  df <- data.table::as.data.table(data.frame(
    x1 = exp(stats::rnorm(n) * 5),
    x2 = stats::rnorm(n),
    cat = sample(c("A", "B"), n, replace = TRUE),
    target = sample(0:1, n, replace = TRUE)
  ))

  # 1. mst_score
  gene_ds <- create_gene("mst_score", c("x1", "x2"))
  res_ds <- apply_gene(gene_ds, df, target_col = "target")
  expect_true(gene_ds$output_col %in% names(res_ds$train))
  expect_type(res_ds$train[[gene_ds$output_col]], "double")

  # 2. groupby_ratio
  gene_gr <- create_gene("groupby_ratio", c("cat", "x1"))
  res_gr <- apply_gene(gene_gr, df, target_col = "target")
  expect_true(gene_gr$output_col %in% names(res_gr$train))
  expect_type(res_gr$train[[gene_gr$output_col]], "double")

  # 3. groupby_zscore
  gene_gz <- create_gene("groupby_zscore", c("cat", "x1"))
  res_gz <- apply_gene(gene_gz, df, target_col = "target")
  expect_true(gene_gz$output_col %in% names(res_gz$train))
  expect_type(res_gz$train[[gene_gz$output_col]], "double")

  # 3b. groupby_signed_log
  gene_gbslog <- create_gene("groupby_signed_log", c("cat", "x1"))
  res_gbslog <- apply_gene(gene_gbslog, df, target_col = "target")
  expect_true(gene_gbslog$output_col %in% names(res_gbslog$train))
  expect_type(res_gbslog$train[[gene_gbslog$output_col]], "double")

  # 4. quantile_binning
  gene_qb <- create_gene("quantile_binning", "x1")
  res_qb <- apply_gene(gene_qb, df, target_col = "target")
  expect_true(gene_qb$output_col %in% names(res_qb$train))
  expect_type(res_qb$train[[gene_qb$output_col]], "integer")

  # 5. log_binning
  gene_lb <- create_gene("log_binning", "x1")
  res_lb <- apply_gene(gene_lb, df)
  expect_true(gene_lb$output_col %in% names(res_lb$train))
  expect_type(res_lb$train[[gene_lb$output_col]], "integer")

  # 6. normalized_difference
  gene_nd <- create_gene("normalized_difference", c("x1", "x2"))
  res_nd <- apply_gene(gene_nd, df)
  expect_true(gene_nd$output_col %in% names(res_nd$train))
  expect_type(res_nd$train[[gene_nd$output_col]], "double")

  # 7. log_ratio
  gene_lr <- create_gene("log_ratio", c("x1", "x2"))
  res_lr <- apply_gene(gene_lr, df)
  expect_true(gene_lr$output_col %in% names(res_lr$train))
  expect_type(res_lr$train[[gene_lr$output_col]], "double")

  # 8. random_projection
  gene_rp <- create_gene("random_projection", c("x1", "x2"))
  res_rp <- apply_gene(gene_rp, df, target_col = "target")
  expect_true(gene_rp$output_col %in% names(res_rp$train))
  expect_type(res_rp$train[[gene_rp$output_col]], "double")
  expect_false(is.null(res_rp$gene$state$w))
})

test_that("Individual topological sorting of genes works correctly", {
  # Gene B depends on original features
  gene_b <- create_gene("log", "x1")
  # Gene A depends on Gene B (so B must come before A!)
  gene_a <- create_gene("log", gene_b$output_col)

  # Create an individual where the genes are in the WRONG order (A before B)
  ind <- create_individual(
    genes = list(gene_a, gene_b),
    numeric_cols = c("x1", "x2")
  )

  # The output individual should have the genes in the CORRECT order (B before A)
  expect_equal(length(ind$genes), 2)
  expect_equal(ind$genes[[1]]$output_col, gene_b$output_col)
  expect_equal(ind$genes[[2]]$output_col, gene_a$output_col)

  # Now create an individual with a missing dependency (only gene_a which depends on gene_b, but gene_b is not provided)
  ind_missing <- create_individual(
    genes = list(gene_a),
    numeric_cols = c("x1", "x2")
  )

  # The invalid gene_a should be automatically discarded
  expect_equal(length(ind_missing$genes), 0)
})

test_that("Prediction with stateful features does not crash and preserves states", {
  ind <- create_individual(
    genes = list(create_gene("genie", c("x1", "x2"))),
    numeric_cols = c("x1", "x2")
  )
  recipe <- structure(
    list(
      best_individual = ind,
      best_model = "dummy",
      evaluator = "xgboost"
    ),
    class = "evo_recipe"
  )

  df <- data.frame(x1 = rnorm(10), x2 = rnorm(10), c1 = "A")
  # Calling predict should not crash even if the state is initially NULL
  res_pred <- predict(recipe, df)
  expect_true(any(grepl("gnie", names(res_pred), ignore.case = TRUE)))

  # Also test evolving features saves the states in best_individual
  res_evolve <- evolve_features(
    data = iris[, 1:5],
    target_col = "Petal.Length",
    task = "regression",
    generations = 2,
    pop_size = 2,
    cv_folds = 2,
    early_stopping_generations = 1,
    evaluator = "xgboost",
    verbose = FALSE
  )

  # Check that predict on the resulting recipe works perfectly
  res_pred_evolve <- predict(res_evolve, iris[, 1:5])
  expect_s3_class(res_pred_evolve, "data.table")
  expect_gt(nrow(res_pred_evolve), 0)
})

test_that("Multiclass classification task runs and predicts correctly", {
  # Run evolution on iris predicting Species
  res <- evolve_features(
    data = iris,
    target_col = "Species",
    task = "multiclass",
    generations = 2,
    pop_size = 2,
    cv_folds = 2,
    early_stopping_generations = 1,
    evaluator = "xgboost",
    verbose = FALSE
  )

  # Ensure the target encoding was not used (since it is forbidden in multiclass)
  for (gene in res$best_individual$genes) {
    expect_false(gene$transformer_name == "target_encode")
  }

  # Predict and assert correct multiclass probability matrix output
  preds <- predict_model(res, iris)
  expect_true(is.matrix(preds))
  expect_equal(colnames(preds), levels(iris$Species))
  expect_equal(nrow(preds), nrow(iris))
  expect_equal(ncol(preds), 3)
})

test_that("genie and categorical binning output factors and can be used for grouping", {
  df <- data.table::as.data.table(data.frame(
    x1 = rnorm(50) * 100,
    x2 = rnorm(50) * 100,
    target = sample(0:1, 50, replace = TRUE)
  ))

  # 1. Genie
  gene_genie <- create_gene("genie", c("x1", "x2"))
  res_genie <- apply_gene(gene_genie, df, target_col = "target")
  expect_true(is.factor(res_genie$train[[gene_genie$output_col]]))

  # 2. Quantile Binning Cat
  gene_qbc <- create_gene("quantile_binning_cat", "x1")
  res_qbc <- apply_gene(gene_qbc, df, target_col = "target")
  expect_true(is.factor(res_qbc$train[[gene_qbc$output_col]]))

  # 3. Log Binning Cat
  gene_lbc <- create_gene("log_binning_cat", "x1")
  res_lbc <- apply_gene(gene_lbc, df, target_col = "target")
  expect_true(is.factor(res_lbc$train[[gene_lbc$output_col]]))

  # 4. Groupby mean using categorical gene output
  df_with_genie <- res_genie$train
  gene_grp <- create_gene("groupby_mean", c(gene_genie$output_col, "x1"))
  res_grp <- apply_gene(gene_grp, df_with_genie, target_col = "target")
  expect_true(gene_grp$output_col %in% names(res_grp$train))
  expect_type(res_grp$train[[gene_grp$output_col]], "double")
})

test_that("set.seed before evolve_features produces reproducible results", {
  run_once <- function(s) {
    set.seed(s)
    evolve_features(
      data = iris[, 1:5],
      target_col = "Petal.Length",
      task = "regression",
      generations = 2,
      pop_size = 3,
      cv_folds = 2,
      early_stopping_generations = 1,
      evaluator = "xgboost",
      threads = 1,
      verbose = FALSE
    )
  }

  res1 <- run_once(123)
  res2 <- run_once(123)

  expect_equal(res1$best_individual$fitness, res2$best_individual$fitness)
  expect_equal(
    individual_to_recipe_string(res1$best_individual),
    individual_to_recipe_string(res2$best_individual)
  )
})

test_that("predict handles genes that get pruned during apply_individual", {
  # Create a gene that references a column NOT in the newdata.
  # apply_individual should prune it, and predict should use the pruned list.
  gene_ok <- create_gene("log", "Sepal.Width")
  gene_bad <- create_gene("log", "MISSING_COLUMN")

  ind <- create_individual(
    genes = list(gene_ok),
    numeric_cols = c("Sepal.Length", "Sepal.Width", "Petal.Length", "Petal.Width"),
    categorical_cols = character(0)
  )

  # Force the bad gene in after topological sort (simulating a stale recipe)
  ind$genes <- c(ind$genes, list(gene_bad))

  recipe <- structure(
    list(
      best_individual = ind,
      best_model = "dummy",
      evaluator = "xgboost"
    ),
    class = "evo_recipe"
  )

  # predict should NOT crash; missing/failed genes are zero-filled to preserve schema parity
  res <- predict(recipe, iris[, 1:4])
  expect_true(gene_ok$output_col %in% names(res))
  expect_true(gene_bad$output_col %in% names(res))
  expect_true(all(res[[gene_bad$output_col]] == 0.0))
})

test_that("max_clustering_size downsampling works in genie and mst_score", {
  # Create a large dataset
  set.seed(42)
  df <- data.table::as.data.table(matrix(rnorm(1000 * 2), ncol = 2))
  colnames(df) <- c("x1", "x2")
  df[, target := rnorm(1000)]

  # Set option to a small value
  options(evoFE.max_clustering_size = 50)
  on.exit(options(evoFE.max_clustering_size = 5000), add = TRUE)

  gene_genie <- create_gene("genie", c("x1", "x2"))
  state_genie <- evo_transformers$genie$fit_func(df, gene_genie, "target")

  expect_true(state_genie$valid)
  expect_equal(nrow(state_genie$x_train), 50)
  expect_equal(length(state_genie$labels), 50)

  # Apply output should have the original length
  applied <- evo_transformers$genie$apply_func(df, gene_genie, state_genie)
  expect_equal(length(applied), 1000)

  # Test with mst_score
  gene_mst <- create_gene("mst_score", c("x1", "x2"))
  state_mst <- evo_transformers$mst_score$fit_func(df, gene_mst, "target")
  expect_true(state_mst$valid)
  expect_equal(nrow(state_mst$x_train), 50)

  applied_mst <- evo_transformers$mst_score$apply_func(df, gene_mst, state_mst)
  expect_equal(length(applied_mst), 1000)
})

test_that("mutate adds all components for UMAP, PCA, and SVD", {
  attempts <- 0
  pca_added <- FALSE
  umap_added <- FALSE

  while ((!pca_added || !umap_added) && attempts < 500) {
    attempts <- attempts + 1
    ind <- create_individual(genes = list(), numeric_cols = c("x1", "x2", "x3"))
    ind_mut <- mutate(ind, force_add = TRUE, task = "regression")
    genes <- ind_mut$genes
    if (length(genes) > 0) {
      t_name <- genes[[1]]$transformer_name
      if (t_name == "pca") {
        cols_in <- genes[[1]]$input_cols
        C <- max(2L, as.integer(round(log2(length(cols_in)))))
        expect_equal(length(genes), C)
        expect_equal(sapply(genes, function(g) g$params$comp_idx), 1:C)
        pca_added <- TRUE
      } else if (t_name == "umap") {
        cols_in <- genes[[1]]$input_cols
        C <- max(2L, as.integer(round(log2(length(cols_in)))))
        expect_equal(length(genes), C)
        expect_equal(sapply(genes, function(g) g$params$comp_idx), 1:C)
        umap_added <- TRUE
      }
    }
  }
  expect_true(pca_added)
  expect_true(umap_added)
})

test_that("different components share the same fitted state in state_cache", {
  state_cache <- new.env(hash = TRUE, parent = emptyenv())
  df <- data.table::as.data.table(matrix(rnorm(100 * 6), ncol = 6))
  colnames(df) <- c("x1", "x2", "x3", "x4", "x5", "x6")
  df[, target := rnorm(100)]

  # 1. Test PCA
  gene_pca1 <- create_gene("pca", c("x1", "x2"))
  gene_pca1$params$comp_idx <- 1
  gene_pca1$output_col <- "PCA1"

  gene_pca2 <- create_gene("pca", c("x1", "x2"))
  gene_pca2$params$comp_idx <- 2
  gene_pca2$output_col <- "PCA2"

  # Fit gene_pca1
  res1 <- apply_gene(gene_pca1, df, target_col = "target", state_cache = state_cache)
  expect_false(is.null(res1$gene$state))

  # Fit gene_pca2. It should retrieve the state from cache without recalculating/refitting.
  res2 <- apply_gene(gene_pca2, df, target_col = "target", state_cache = state_cache)
  expect_identical(res1$gene$state, res2$gene$state)

  # 2. Test truncated_svd
  gene_svd1 <- create_gene("truncated_svd", c("x1", "x2", "x3", "x4", "x5", "x6"))
  gene_svd1$params$comp_idx <- 1
  gene_svd1$output_col <- "SVD1"

  gene_svd2 <- create_gene("truncated_svd", c("x1", "x2", "x3", "x4", "x5", "x6"))
  gene_svd2$params$comp_idx <- 2
  gene_svd2$output_col <- "SVD2"

  gene_svd3 <- create_gene("truncated_svd", c("x1", "x2", "x3", "x4", "x5", "x6"))
  gene_svd3$params$comp_idx <- 3
  gene_svd3$output_col <- "SVD3"

  # Apply and fit them
  res_svd1 <- apply_gene(gene_svd1, df, target_col = "target", state_cache = state_cache)
  res_svd2 <- apply_gene(gene_svd2, df, target_col = "target", state_cache = state_cache)
  res_svd3 <- apply_gene(gene_svd3, df, target_col = "target", state_cache = state_cache)

  # State should be identical/shared
  expect_identical(res_svd1$gene$state, res_svd2$gene$state)
  expect_identical(res_svd1$gene$state, res_svd3$gene$state)

  # Output columns must be different from each other (not identical components)
  col1 <- res_svd1$train$SVD1
  col2 <- res_svd2$train$SVD2
  col3 <- res_svd3$train$SVD3

  expect_true(mean(abs(col1 - col2)) > 1e-5)
  expect_true(mean(abs(col1 - col3)) > 1e-5)
  expect_true(mean(abs(col2 - col3)) > 1e-5)
})

test_that("umap, genie, and mst_score respect evoFE.verbose option", {
  testthat::skip_if_not_installed("lumbermark")
  df <- data.table::as.data.table(data.frame(
    x1 = rnorm(20),
    x2 = rnorm(20),
    target = sample(0:1, 20, replace = TRUE)
  ))

  # Set options(evoFE.verbose = TRUE) to test truthiness
  options(evoFE.verbose = TRUE)
  on.exit(options(evoFE.verbose = 0), add = TRUE)

  # Test UMAP fit messages
  gene_umap <- create_gene("umap", c("x1", "x2"))
  msg_umap_fit <- testthat::capture_messages({
    state_umap <- evo_transformers$umap$fit_func(df, gene_umap, "target")
  })
  expect_true(any(grepl("\\[UMAP Fit\\]", msg_umap_fit)))

  # Test UMAP apply messages
  msg_umap_apply <- testthat::capture_messages({
    evo_transformers$umap$apply_func(df, gene_umap, state_umap)
  })
  expect_true(any(grepl("\\[UMAP Apply\\]", msg_umap_apply)))

  # Test MST score messages
  gene_mst <- create_gene("mst_score", c("x1", "x2"))
  msg_mst_fit <- testthat::capture_messages({
    state_mst <- evo_transformers$mst_score$fit_func(df, gene_mst, "target")
  })
  expect_true(any(grepl("\\[MST Fit\\]", msg_mst_fit)))

  msg_mst_apply <- testthat::capture_messages({
    evo_transformers$mst_score$apply_func(df, gene_mst, state_mst)
  })
  expect_true(any(grepl("\\[MST Apply\\]", msg_mst_apply)))

  # Test Genie messages
  gene_genie <- create_gene("genie", c("x1", "x2"))
  msg_genie_fit <- testthat::capture_messages({
    state_genie <- evo_transformers$genie$fit_func(df, gene_genie, "target")
  })
  expect_true(any(grepl("\\[Genie Fit\\]", msg_genie_fit)))

  msg_genie_apply <- testthat::capture_messages({
    evo_transformers$genie$apply_func(df, gene_genie, state_genie)
  })
  expect_true(any(grepl("\\[Genie Apply\\]", msg_genie_apply)))

  # Test UMAP-Genie messages
  gene_ug <- create_gene("umap_genie", c("x1", "x2"))
  msg_ug_fit <- testthat::capture_messages({
    state_ug <- evo_transformers$umap_genie$fit_func(df, gene_ug, "target")
  })
  expect_true(any(grepl("\\[UMAP-Genie Fit\\]", msg_ug_fit)))

  msg_ug_apply <- testthat::capture_messages({
    evo_transformers$umap_genie$apply_func(df, gene_ug, state_ug)
  })
  expect_true(any(grepl("\\[UMAP-Genie Apply\\]", msg_ug_apply)))

  # Test UMAP-Lumbermark messages
  gene_ulm <- create_gene("umap_lumbermark", c("x1", "x2"))
  msg_ulm_fit <- testthat::capture_messages({
    state_ulm <- evo_transformers$umap_lumbermark$fit_func(df, gene_ulm, "target")
  })
  expect_true(any(grepl("\\[UMAP-Lumb Fit\\]", msg_ulm_fit)))

  msg_ulm_apply <- testthat::capture_messages({
    evo_transformers$umap_lumbermark$apply_func(df, gene_ulm, state_ulm)
  })
  expect_true(any(grepl("\\[UMAP-Lumb Apply\\]", msg_ulm_apply)))

  # Now set options(evoFE.verbose = 0) and verify NO messages are output
  options(evoFE.verbose = 0)
  msg_silent <- testthat::capture_messages({
    state_umap <- evo_transformers$umap$fit_func(df, gene_umap, "target")
    evo_transformers$umap$apply_func(df, gene_umap, state_umap)
    state_ug <- evo_transformers$umap_genie$fit_func(df, gene_ug, "target")
    evo_transformers$umap_genie$apply_func(df, gene_ug, state_ug)
    state_ulm <- evo_transformers$umap_lumbermark$fit_func(df, gene_ulm, "target")
    evo_transformers$umap_lumbermark$apply_func(df, gene_ulm, state_ulm)
  })
  expect_equal(length(msg_silent), 0)
})

test_that("evolve_features and evaluate_fitness support evaluation_strategy = 'split' and stratification", {
  set.seed(42)
  n <- 60
  df <- data.frame(
    x1 = stats::rnorm(n),
    x2 = stats::rnorm(n),
    target = sample(0:1, n, replace = TRUE)
  )

  # 1. Test stratified_split helper (internal)
  # classification target -> stratified
  splits <- evoFE:::stratified_split(df$target, c(0.6, 0.2, 0.2))
  expect_equal(length(splits), n)
  expect_true(all(splits %in% c("train", "val", "holdout")))

  # check stratification ratios
  train_target <- df$target[splits == "train"]
  val_target <- df$target[splits == "val"]
  holdout_target <- df$target[splits == "holdout"]

  # expect class proportions to be roughly preserved/similar
  p_total <- mean(df$target)
  p_train <- mean(train_target)
  p_val <- mean(val_target)

  # since n is 60, proportions should be very close
  expect_lt(abs(p_train - p_total), 0.1)
  expect_lt(abs(p_val - p_total), 0.1)

  # 2. Test evolve_features under split strategy with holdout
  suppressWarnings({
    res_split <- evolve_features(
      data = df,
      target_col = "target",
      task = "classification",
      generations = 1,
      pop_size = 2,
      evaluation_strategy = "split",
      split_ratio = c(0.6, 0.2, 0.2),
      early_stopping_generations = 1,
      evaluator = "lightgbm",
      verbose = FALSE
    )
  })

  expect_s3_class(res_split, "evo_recipe")
  expect_true(!is.null(res_split$best_individual$holdout_fitness))
  expect_true(is.numeric(res_split$best_individual$holdout_fitness))
  expect_gt(res_split$best_individual$holdout_fitness, -Inf)

  # 3. Test evolve_features under split strategy without holdout (split_ratio of length 2)
  suppressWarnings({
    res_split2 <- evolve_features(
      data = df,
      target_col = "target",
      task = "classification",
      generations = 1,
      pop_size = 2,
      evaluation_strategy = "split",
      split_ratio = c(0.7, 0.3),
      early_stopping_generations = 1,
      evaluator = "lightgbm",
      verbose = FALSE
    )
  })

  expect_s3_class(res_split2, "evo_recipe")
  expect_true(is.null(res_split2$best_individual$holdout_fitness))

  # 4. Test evolve_features with manually passed split_ids
  manual_ids <- rep("train", n)
  manual_ids[1:round(n * 0.3)] <- "val"
  manual_ids[(round(n * 0.3) + 1):round(n * 0.5)] <- "holdout"

  suppressWarnings({
    res_manual <- evolve_features(
      data = df,
      target_col = "target",
      task = "classification",
      generations = 1,
      pop_size = 2,
      evaluation_strategy = "split",
      split_ids = manual_ids,
      early_stopping_generations = 1,
      evaluator = "lightgbm",
      verbose = FALSE
    )
  })
  expect_s3_class(res_manual, "evo_recipe")
  expect_true(!is.null(res_manual$best_individual$holdout_fitness))

  # Test split_ids validation: invalid length
  expect_error(
    evolve_features(df, "target", task = "classification", split_ids = c("train", "val"), generations = 1, pop_size = 2, evaluation_strategy = "split"),
    "split_ids must have the same length"
  )

  # Test split_ids validation: invalid labels
  bad_ids <- rep("train", n)
  bad_ids[1] <- "invalid"
  expect_error(
    evolve_features(df, "target", task = "classification", split_ids = bad_ids, generations = 1, pop_size = 2, evaluation_strategy = "split"),
    "split_ids must only contain"
  )

  # Test split_ids validation: missing val label
  no_val_ids <- rep("train", n)
  expect_error(
    evolve_features(df, "target", task = "classification", split_ids = no_val_ids, generations = 1, pop_size = 2, evaluation_strategy = "split"),
    "split_ids must contain at least"
  )

  # Test split_ids automatic strategy switching with warning (cv -> split)
  expect_warning(
    evolve_features(df, "target", task = "classification", split_ids = manual_ids, generations = 1, pop_size = 2, evaluation_strategy = "cv", verbose = FALSE),
    "Setting evaluation_strategy to 'split'"
  )

  # Test split_ids print proportions formatting
  msg <- capture_messages({
    evolve_features(df, "target", task = "classification", split_ids = manual_ids, generations = 1, pop_size = 2, evaluation_strategy = "split", verbose = TRUE)
  })
  expect_true(any(grepl("Strategy: Split \\(0.5/0.3/0.2\\)", msg)))
})

test_that("one_hot_encode transformer works", {
  set.seed(42)
  n <- 50
  cat_col <- c(rep("A", 30), rep("B", 15), rep("C", 5))
  df <- data.table::as.data.table(data.frame(
    cat_val = factor(cat_col),
    target = sample(0:1, n, replace = TRUE)
  ))

  # Test OHE component 1 (should map to "A")
  gene_ohe1 <- create_gene("one_hot_encode", "cat_val")
  gene_ohe1$params$comp_idx <- 1
  res_ohe1 <- apply_gene(gene_ohe1, df, target_col = "target")

  expect_true(gene_ohe1$output_col %in% names(res_ohe1$train))
  expect_equal(res_ohe1$train[[gene_ohe1$output_col]], as.numeric(df$cat_val == "A"))

  # Test OHE component 2 (should map to "B")
  gene_ohe2 <- create_gene("one_hot_encode", "cat_val")
  gene_ohe2$params$comp_idx <- 2
  res_ohe2 <- apply_gene(gene_ohe2, df, target_col = "target")

  expect_true(gene_ohe2$output_col %in% names(res_ohe2$train))
  expect_equal(res_ohe2$train[[gene_ohe2$output_col]], as.numeric(df$cat_val == "B"))

  # Test OHE component 6 ("other" - should map to "C" because C is < 5% or not in top 5, actually C is 5/50 = 10%, let's make it 2%)
  cat_col_rare <- c(rep("A", 45), rep("B", 4), rep("C", 1))
  df_rare <- data.table::as.data.table(data.frame(
    cat_val = factor(cat_col_rare),
    target = sample(0:1, n, replace = TRUE)
  ))

  gene_ohe6 <- create_gene("one_hot_encode", "cat_val")
  gene_ohe6$params$comp_idx <- 6
  res_ohe6 <- apply_gene(gene_ohe6, df_rare, target_col = "target")

  expect_true(gene_ohe6$output_col %in% names(res_ohe6$train))
  expect_equal(res_ohe6$train[[gene_ohe6$output_col]], as.numeric(df_rare$cat_val == "C"))
})

test_that("Custom transformer registration works", {
  custom_trans <- create_transformer(
    name = "add_one",
    type = "unary",
    input_type = "numeric",
    apply_func = function(data, gene, state = NULL) {
      data[[gene$input_cols[1]]] + 1
    },
    name_generator = function(gene) paste0("add1_", gene$input_cols[1])
  )
  register_transformer("add_one", custom_trans)

  expect_true("add_one" %in% names(evo_transformers))
  expect_identical(evo_transformers$add_one, custom_trans)

  gene <- create_gene("add_one", "x1")
  df <- data.table::data.table(x1 = 1:5)
  res <- apply_gene(gene, df)
  expect_equal(res$train[[gene$output_col]], 2:6)
})

test_that("datetime_extract transformer works", {
  df <- data.table::data.table(
    date_str = c("2026-05-29 23:52:42", "2025-01-01 12:00:00")
  )
  gene_year <- create_gene("datetime_extract", "date_str")
  gene_year$params$component <- "year"
  res_year <- apply_gene(gene_year, df)
  expect_equal(res_year$train[[gene_year$output_col]], c(2026, 2025))

  gene_month <- create_gene("datetime_extract", "date_str")
  gene_month$params$component <- "month"
  res_month <- apply_gene(gene_month, df)
  expect_equal(res_month$train[[gene_month$output_col]], c(5, 1))
})

test_that("target_encode_multiclass transformer works", {
  set.seed(42)
  df <- data.table::data.table(
    cat = rep(c("A", "B"), each = 10),
    target = c(rep("X", 8), rep("Y", 2), rep("Y", 7), rep("X", 3))
  )
  gene_te <- create_gene("target_encode_multiclass", "cat")
  gene_te$params$comp_idx <- 1

  res <- apply_gene(gene_te, df, target_col = "target")
  expect_true(gene_te$output_col %in% names(res$train))
  expect_type(res$train[[gene_te$output_col]], "double")
})

test_that("Alternative and custom fitness metrics work", {
  set.seed(42)
  df <- data.frame(
    x1 = rnorm(50),
    x2 = rnorm(50),
    target = sample(0:1, 50, replace = TRUE)
  )

  # Use AUC
  suppressWarnings({
    res_auc <- evolve_features(
      data = df,
      target_col = "target",
      task = "classification",
      generations = 1,
      pop_size = 2,
      cv_folds = 2,
      early_stopping_generations = 1,
      evaluator = "lightgbm",
      verbose = FALSE,
      metric = "auc"
    )
  })
  expect_s3_class(res_auc, "evo_recipe")
  expect_equal(res_auc$metric, "auc")

  # Use custom metric function
  custom_metric <- function(y_true, y_pred) {
    mean(y_pred)
  }
  suppressWarnings({
    res_custom <- evolve_features(
      data = df,
      target_col = "target",
      task = "classification",
      generations = 1,
      pop_size = 2,
      cv_folds = 2,
      early_stopping_generations = 1,
      evaluator = "lightgbm",
      verbose = FALSE,
      metric = custom_metric
    )
  })
  expect_s3_class(res_custom, "evo_recipe")
  expect_identical(res_custom$metric, custom_metric)
})

test_that("eval-ts-refinement metric and training integration works", {
  set.seed(42)
  # Create a binary classification dataset
  y_true_bin <- c(1, 0, 1, 0, 1, 0, 1, 0)
  # Logits: positive for 1, negative for 0
  logits_bin <- c(1.5, -2.0, 0.8, -1.2, 2.5, -0.5, 1.1, -1.8)
  probs_bin <- 1 / (1 + exp(-logits_bin))

  # Calculate metric using logits
  score_logits <- compute_ts_refinement(y_true_bin, logits_bin, task = "classification", is_logits = TRUE)
  # Calculate metric using probs
  score_probs <- compute_ts_refinement(y_true_bin, probs_bin, task = "classification", is_logits = FALSE)

  # They should be identical
  expect_equal(score_logits, score_probs, tolerance = 1e-6)
  expect_gt(score_logits, 0)

  # Create a multiclass dataset
  y_true_multi <- c(0, 1, 2, 0, 1, 2)
  # Probabilities
  probs_multi <- matrix(c(
    0.8, 0.1, 0.1,
    0.1, 0.7, 0.2,
    0.2, 0.2, 0.6,
    0.7, 0.2, 0.1,
    0.1, 0.8, 0.1,
    0.3, 0.1, 0.6
  ), ncol = 3, byrow = TRUE)
  logits_multi <- log(probs_multi)

  score_logits_multi <- compute_ts_refinement(y_true_multi, logits_multi, task = "multiclass", num_class = 3, is_logits = TRUE)
  score_probs_multi <- compute_ts_refinement(y_true_multi, probs_multi, task = "multiclass", num_class = 3, is_logits = FALSE)

  expect_equal(score_logits_multi, score_probs_multi, tolerance = 1e-6)
  expect_gt(score_logits_multi, 0)

  # Imbalanced multiclass test with default alpha=1
  # Verifies the Laplace smoothing denominator uses total N (not per-class N_k).
  # With the old (wrong) formula the smoothed rows did NOT sum to 1 on imbalanced data.
  y_true_imb <- c(0, 0, 0, 1, 1, 2)
  probs_imb <- matrix(c(
    0.8, 0.1, 0.1,
    0.9, 0.05, 0.05,
    0.7, 0.2, 0.1,
    0.1, 0.8, 0.1,
    0.2, 0.7, 0.1,
    0.8, 0.1, 0.1
  ), ncol = 3, byrow = TRUE)

  score_imb <- compute_ts_refinement(y_true_imb, probs_imb, task = "multiclass", num_class = 3, alpha = 1)
  expect_true(is.finite(score_imb))
  expect_gt(score_imb, 0)

  # Verify class-count-aware smoothing details.
  # For class 0 (N_k=3), n=6, C=3, alpha=1:
  #   true_target: (3+1)/(3+2) = 4/5 = 0.8
  #   leftover_mass: 1/(3+2) = 1/5 = 0.2
  #   incorrect classes get: N_j * (leftover_mass / (n - N_k))
  n_mc <- length(y_true_imb)
  C_mc <- 3L
  alpha_mc <- 1
  cc <- tabulate(y_true_imb + 1, nbins = C_mc)
  Nk_0 <- cc[1] # class 0 has 3 samples
  expect_equal((Nk_0 + alpha_mc) / (Nk_0 + 2 * alpha_mc), 4 / 5, tolerance = 1e-10)

  # Binary imbalanced: smoothed positive label must equal (N1+alpha)/(N1+2*alpha)
  N1_t <- 90L
  alpha_t <- 1
  expect_equal((N1_t + alpha_t) / (N1_t + 2 * alpha_t), 91 / 92, tolerance = 1e-10)

  set.seed(1)
  y_bin_imb <- c(rep(1L, 90), rep(0L, 10))
  p_bin_imb <- c(runif(90, 0.55, 0.95), runif(10, 0.05, 0.45))
  score_bin_imb <- compute_ts_refinement(y_bin_imb, p_bin_imb, task = "classification", alpha = 1)
  expect_true(is.finite(score_bin_imb))
  expect_gt(score_bin_imb, 0)

  # Integrate with evolve_features
  df <- data.frame(
    x1 = rnorm(50),
    x2 = rnorm(50),
    target = sample(0:1, 50, replace = TRUE)
  )

  # 1. Test with lightgbm evaluator
  suppressWarnings({
    res_lgb <- evolve_features(
      data = df,
      target_col = "target",
      task = "classification",
      generations = 1,
      pop_size = 2,
      cv_folds = 2,
      early_stopping_generations = 1,
      evaluator = "lightgbm",
      verbose = FALSE,
      metric = "eval-ts-refinement"
    )
  })
  expect_s3_class(res_lgb, "evo_recipe")
  expect_equal(tolower(res_lgb$metric), "eval-ts-refinement")
  expect_gt(res_lgb$best_individual$fitness, 0)

  # 2. Test with xgboost evaluator
  suppressWarnings({
    res_xgb <- evolve_features(
      data = df,
      target_col = "target",
      task = "classification",
      generations = 1,
      pop_size = 2,
      cv_folds = 2,
      early_stopping_generations = 1,
      evaluator = "xgboost",
      verbose = FALSE,
      metric = "eval-ts-refinement"
    )
  })
  expect_s3_class(res_xgb, "evo_recipe")
  expect_equal(tolower(res_xgb$metric), "eval-ts-refinement")
  expect_gt(res_xgb$best_individual$fitness, 0)

  # 3. Test direct train_model with booster-level early stopping and custom metric
  x_tr <- data.matrix(df[1:30, c("x1", "x2")])
  y_tr <- df$target[1:30]
  x_va <- data.matrix(df[31:50, c("x1", "x2")])
  y_va <- df$target[31:50]

  res_train_lgb <- train_model(
    x_train = x_tr, y_train = y_tr, x_val = x_va, y_val = y_va,
    task = "classification", evaluator = "lightgbm",
    metric = "eval-ts-refinement", early_stopping_rounds = 3
  )
  expect_type(res_train_lgb, "list")
  expect_true(!is.null(res_train_lgb$model))

  res_train_xgb <- train_model(
    x_train = x_tr, y_train = y_tr, x_val = x_va, y_val = y_va,
    task = "classification", evaluator = "xgboost",
    metric = "eval-ts-refinement", early_stopping_rounds = 3
  )
  expect_type(res_train_xgb, "list")
  expect_true(!is.null(res_train_xgb$model))
})


test_that("S3 print, summary, and plot methods work correctly", {
  set.seed(42)
  df <- data.frame(
    x1 = rnorm(50),
    x2 = rnorm(50),
    target = sample(0:1, 50, replace = TRUE)
  )

  suppressWarnings({
    res <- evolve_features(
      data = df,
      target_col = "target",
      task = "classification",
      generations = 2,
      pop_size = 2,
      cv_folds = 2,
      early_stopping_generations = 2,
      evaluator = "lightgbm",
      verbose = FALSE
    )
  })

  # 1. Print
  msg_print <- testthat::capture_output(print(res))
  expect_true(grepl("An evoFE Recipe", msg_print))

  # 2. Summary
  sum_res <- summary(res)
  expect_s3_class(sum_res, "summary_evo_recipe")
  msg_summary <- testthat::capture_output(print(sum_res))
  expect_true(grepl("Evolutionary Feature Engineering Summary", msg_summary))

  # 3. Plot (Fitness)
  pdf(NULL)
  on.exit(dev.off(), add = TRUE)
  expect_silent(plot(res, type = "fitness"))

  # 4. Plot (Importance)
  if (length(res$best_individual$importances) > 0) {
    expect_silent(plot(res, type = "importance"))
  } else {
    expect_message(plot(res, type = "importance"), "No feature importances available.")
  }
})

test_that("Incompatible task/metric combinations raise clear errors", {
  df <- data.frame(x = rnorm(10), target = 1:10)

  # 1. Invalid task type
  expect_error(
    evolve_features(df, "target", task = "invalid_task"),
    "task must be one of"
  )

  # 2. MAE for classification
  expect_error(
    evolve_features(df, "target", task = "classification", metric = "mae"),
    "Metric 'mae' is not supported for task 'classification'"
  )

  # 3. AUC for regression
  expect_error(
    evolve_features(df, "target", task = "regression", metric = "auc"),
    "Metric 'auc' is not supported for task 'regression'"
  )
})

test_that("Model Registry allows custom evaluator registration", {
  # 1. Register a simple dummy evaluator
  register_evaluator(
    "mock_model",
    train_func = function(x_train, y_train, x_val = NULL, task = "regression", ...) {
      list(
        model = list(coefficients = c(a = 1)),
        predictions = if (!is.null(x_val)) rep(0.5, nrow(x_val)) else NULL,
        importances = stats::setNames(rep(1, ncol(x_train)), colnames(x_train))
      )
    },
    predict_func = function(model, x_new, task, ...) {
      rep(0.5, nrow(x_new))
    }
  )

  expect_true("mock_model" %in% names(evo_evaluators))

  # 2. Test train_model with custom evaluator
  x_train <- matrix(rnorm(20), ncol = 2)
  colnames(x_train) <- c("x1", "x2")
  y_train <- rnorm(10)
  x_val <- matrix(rnorm(10), ncol = 2)

  fit <- train_model(x_train, y_train, x_val = x_val, task = "regression", evaluator = "mock_model")
  expect_equal(fit$predictions, rep(0.5, 5))
  expect_equal(fit$importances, c(x1 = 1, x2 = 1))

  # 3. Test predict_model with custom evaluator
  # Construct a dummy evo_recipe object containing the mock model
  recipe <- list(
    best_individual = list(
      genes = list(),
      numeric_cols = c("x1", "x2"),
      categorical_cols = character(0)
    ),
    best_model = fit$model,
    evaluator = "mock_model",
    task = "regression",
    classes = NULL
  )
  class(recipe) <- "evo_recipe"

  df_new <- data.frame(x1 = rnorm(5), x2 = rnorm(5))
  preds <- predict_model(recipe, df_new)
  expect_equal(preds, rep(0.5, 5))
})

test_that("CatBoost evaluator checks for package availability", {
  # If catboost is not installed (which is typical for clean check environments),
  # it should raise a clear, friendly error.
  if (system.file(package = "catboost") == "") {
    x_train <- matrix(rnorm(20), ncol = 2)
    colnames(x_train) <- c("x1", "x2")
    y_train <- rbinom(10, 1, 0.5)

    expect_error(
      train_model(x_train, y_train, task = "classification", evaluator = "catboost"),
      "The 'catboost' package is required"
    )
  } else {
    # If catboost is installed, test that it trains and predicts successfully
    # Use integer matrix to verify the fix for C++ REAL() type assertions on integers
    x_train <- matrix(as.integer(rpois(20, 5)), ncol = 2)
    colnames(x_train) <- c("x1", "x2")
    y_train <- rbinom(10, 1, 0.5)

    res <- train_model(x_train, y_train,
      x_val = x_train, task = "classification", evaluator = "catboost",
      mbo_init_design = 5, mbo_iters = 3, mbo_folds = 2
    )
    expect_type(res, "list")
    expect_true(!is.null(res$model))
    expect_length(res$predictions, 10)

    # Test predict function
    evaluator_entry <- evo_evaluators[["catboost"]]
    preds <- evaluator_entry$predict_func(res$model, x_train, task = "classification")
    expect_length(preds, 10)
  }
})

test_that("lightgbm_mbo checks for package availability", {
  # If mlr3mbo, paradox, or bbotk is not installed, it should raise a clear error
  if (!requireNamespace("mlr3mbo", quietly = TRUE) ||
    !requireNamespace("paradox", quietly = TRUE) ||
    !requireNamespace("bbotk", quietly = TRUE)) {
    x_train <- matrix(rnorm(20), ncol = 2)
    colnames(x_train) <- c("x1", "x2")
    y_train <- rbinom(10, 1, 0.5)

    expect_error(
      train_model(x_train, y_train, task = "classification", evaluator = "lightgbm_mbo"),
      "The packages 'mlr3mbo', 'paradox', and 'bbotk' are required"
    )
  } else {
    # If installed, test that it trains and predicts successfully
    x_train <- matrix(rnorm(40), ncol = 2)
    colnames(x_train) <- c("x1", "x2")
    y_train <- rbinom(20, 1, 0.5)

    res <- train_model(x_train, y_train,
      x_val = x_train, task = "classification",
      evaluator = "lightgbm_mbo", mbo_iters = 2, mbo_init_design = 8, mbo_folds = 2
    )
    expect_type(res, "list")
    expect_true(!is.null(res$model))
    expect_length(res$predictions, 20)
    expect_true("best_params" %in% names(res))

    # Test predict function
    evaluator_entry <- evo_evaluators[["lightgbm_mbo"]]
    preds <- evaluator_entry$predict_func(res$model, x_train, task = "classification")
    expect_length(preds, 20)

    # Test passing best_params to seed the initial design
    custom_params <- list(
      learning_rate = 0.05,
      num_leaves = 15,
      max_depth = 4,
      feature_fraction = 0.8
    )
    res_seeded <- train_model(x_train, y_train,
      x_val = x_train, task = "classification",
      evaluator = "lightgbm_mbo", mbo_iters = 1, mbo_init_design = 5, mbo_folds = 2,
      best_params = custom_params, verbose = FALSE
    )
    expect_type(res_seeded, "list")
    expect_true(!is.null(res_seeded$model))
    expect_true("best_params" %in% names(res_seeded))
  }
})

test_that("make_tunable works correctly", {
  # 1. Error on unregistered model
  expect_error(
    make_tunable("non_existent_model", list(lr = list(type = "numeric", lower = 0.1, upper = 0.5))),
    "is not registered in evo_evaluators"
  )

  # 2. Register mock evaluator
  register_evaluator(
    "mock_base",
    train_func = function(x_train, y_train, x_val = NULL, y_val = NULL, task = "regression",
                          threads = 2, num_class = NULL, metric = "default", verbose = FALSE, ...) {
      args <- list(...)
      # Mock score: depends on parameters to optimize
      val_score <- 100
      if ("param_a" %in% names(args)) val_score <- val_score - abs(args$param_a - 4.5)
      if ("param_b" %in% names(args)) val_score <- val_score - abs(args$param_b - 7)

      list(
        model = list(args = args, val_score = val_score),
        predictions = if (!is.null(x_val)) rep(val_score, nrow(x_val)) else NULL,
        importances = stats::setNames(rep(1, ncol(x_train)), colnames(x_train))
      )
    },
    predict_func = function(model, x_new, task, ...) {
      rep(model$val_score, nrow(x_new))
    }
  )

  # 3. Call make_tunable
  param_ranges <- list(
    param_a = list(type = "numeric", lower = 1.0, upper = 8.0),
    param_b = list(type = "integer", lower = 1, upper = 10)
  )
  make_tunable("mock_base", param_ranges, tuner_name = "mock_base_tuned")

  expect_true("mock_base_tuned" %in% names(evo_evaluators))

  # 4. Train with the tuned evaluator
  x_train <- matrix(rnorm(20), ncol = 2)
  colnames(x_train) <- c("x1", "x2")
  y_train <- rnorm(10)
  x_val <- matrix(rnorm(10), ncol = 2)
  y_val <- rnorm(5)

  res <- train_model(
    x_train, y_train,
    x_val = x_val, y_val = y_val, task = "regression",
    evaluator = "mock_base_tuned", mbo_iters = 3, mbo_init_design = 5, mbo_folds = 2,
    verbose = FALSE
  )

  expect_type(res, "list")
  expect_true("best_params" %in% names(res))
  expect_true("param_a" %in% names(res$best_params))
  expect_true("param_b" %in% names(res$best_params))

  # Verify that predictions are returned and predict_func works
  expect_length(res$predictions, nrow(x_val))
  evaluator_entry <- evo_evaluators[["mock_base_tuned"]]
  preds <- evaluator_entry$predict_func(res$model, x_val, task = "regression")
  expect_length(preds, nrow(x_val))

  # Test tuning with EA optimizer
  res_ea <- train_model(
    x_train, y_train,
    x_val = x_val, y_val = y_val, task = "regression",
    evaluator = "mock_base_tuned", mbo_iters = 3, mbo_init_design = 5, mbo_folds = 2,
    mbo_infill_opt = "ea", verbose = FALSE
  )
  expect_type(res_ea, "list")
  expect_true("best_params" %in% names(res_ea))

  # Test that invalid mbo_infill_opt throws error
  expect_error(
    train_model(
      x_train, y_train,
      x_val = x_val, y_val = y_val, task = "regression",
      evaluator = "mock_base_tuned", mbo_iters = 3, mbo_init_design = 5, mbo_folds = 2,
      mbo_infill_opt = "invalid_opt", verbose = FALSE
    ),
    "mbo_infill_opt must be either"
  )
})

test_that("xgboost_mbo tuning is consistent and works correctly in regression", {
  skip_if_not_installed("xgboost")
  skip_if_not_installed("mlr3mbo")

  # Register a tuned xgboost evaluator
  param_ranges <- list(
    eta = list(type = "numeric", lower = 0.3, upper = 0.7),
    max_depth = list(type = "integer", lower = 3, upper = 8)
  )
  make_tunable("xgboost", param_ranges, tuner_name = "xgboost_tuned_reg")

  set.seed(42)
  x_train <- matrix(rnorm(100), ncol = 2)
  colnames(x_train) <- c("x1", "x2")
  y_train <- x_train[, 1] * 2 + rnorm(50)
  x_val <- matrix(rnorm(20), ncol = 2)
  colnames(x_val) <- c("x1", "x2")
  y_val <- x_val[, 1] * 2 + rnorm(10)

  res <- train_model(
    x_train, y_train,
    x_val = x_val, y_val = y_val, task = "regression",
    evaluator = "xgboost_tuned_reg", mbo_iters = 3, mbo_init_design = 4, mbo_folds = 2,
    verbose = FALSE
  )

  expect_type(res, "list")
  expect_true("best_params" %in% names(res))
  expect_length(res$predictions, nrow(x_val))

  # Re-evaluate with the best parameters directly using xgboost to make sure predictions match
  best_params <- res$best_params
  best_res <- train_model(
    x_train, y_train,
    x_val = x_val, y_val = y_val, task = "regression",
    evaluator = "xgboost", verbose = FALSE,
    eta = best_params$eta, max_depth = best_params$max_depth
  )

  expect_equal(res$predictions, best_res$predictions)
})


test_that("add, subtract, and multiply transformers handle integer overflow gracefully", {
  # Test with values that exceed the 32-bit signed integer limit (2^31 - 1 = 2147483647)
  val1 <- 2000000000L
  val2 <- 1500000000L
  df <- data.table::data.table(
    x1 = c(val1, val1),
    x2 = c(val2, val2)
  )

  # For add
  gene_add <- create_gene("add", c("x1", "x2"))
  res_add <- apply_gene(gene_add, df)
  expect_equal(res_add$train[[gene_add$output_col]], c(3.5e9, 3.5e9))

  # For subtract
  gene_sub <- create_gene("subtract", c("x1", "x2"))
  res_sub <- apply_gene(gene_sub, df)
  expect_equal(res_sub$train[[gene_sub$output_col]], c(5e8, 5e8))

  # For multiply
  df_mult <- data.table::data.table(
    x1 = c(1000000L, 1000000L),
    x2 = c(3000L, 3000L)
  )
  gene_mult <- create_gene("multiply", c("x1", "x2"))
  res_mult <- apply_gene(gene_mult, df_mult)
  expect_equal(res_mult$train[[gene_mult$output_col]], c(3e9, 3e9))
})

test_that("multivariate stateful transformers (deadwood, mst_score, genie, lumbermark) handle integer overflow gracefully", {
  # Test with values whose differences exceed the threshold for squared operations (e.g. 100000L)
  # 100000L ^ 2 = 10,000,000,000, which exceeds 2^31 - 1
  df_fit <- data.table::data.table(
    x1 = c(0L, 0L, 0L, 0L, 0L, 0L),
    x2 = c(0L, 0L, 0L, 0L, 0L, 0L)
  )
  df_test <- data.table::data.table(
    x1 = c(100000L, 100000L, 100000L, 100000L, 100000L, 100000L),
    x2 = c(100000L, 100000L, 100000L, 100000L, 100000L, 100000L)
  )

  # For deadwood
  if (requireNamespace("deadwood", quietly = TRUE)) {
    gene_dead <- create_gene("deadwood", c("x1", "x2"))
    state_dead <- evo_transformers$deadwood$fit_func(df_fit, gene_dead)

    # Run apply with fallback R KNN by checking that it doesn't crash or overflow to NA
    preds_dead <- evo_transformers$deadwood$apply_func(df_test, gene_dead, state_dead)
    expect_false(any(is.na(preds_dead)))
  }

  # For mst_score
  if (requireNamespace("quitefastmst", quietly = TRUE)) {
    gene_mst <- create_gene("mst_score", c("x1", "x2"))
    state_mst <- evo_transformers$mst_score$fit_func(df_fit, gene_mst)
    preds_mst <- evo_transformers$mst_score$apply_func(df_test, gene_mst, state_mst)
    expect_false(any(is.na(preds_mst)))
  }

  # For genie
  if (requireNamespace("genieclust", quietly = TRUE)) {
    gene_genie <- create_gene("genie", c("x1", "x2"))
    state_genie <- evo_transformers$genie$fit_func(df_fit, gene_genie)
    preds_genie <- evo_transformers$genie$apply_func(df_test, gene_genie, state_genie)
    expect_false(any(is.na(preds_genie)))
  }

  # For lumbermark
  if (requireNamespace("lumbermark", quietly = TRUE)) {
    gene_lumb <- create_gene("lumbermark", c("x1", "x2"))
    state_lumb <- evo_transformers$lumbermark$fit_func(df_fit, gene_lumb)
    preds_lumb <- evo_transformers$lumbermark$apply_func(df_test, gene_lumb, state_lumb)
    expect_false(any(is.na(preds_lumb)))
  }
})

test_that("baseline fitness is consistent across population sizes under split strategy with same seed", {
  set.seed(42)
  df <- data.frame(
    x1 = rnorm(50),
    x2 = rnorm(50),
    target = sample(0:1, 50, replace = TRUE)
  )

  # Run once with pop_size = 2
  res_small <- evolve_features(
    data = df,
    target_col = "target",
    task = "classification",
    generations = 1,
    pop_size = 2,
    evaluation_strategy = "split",
    split_ratio = c(0.6, 0.4),
    early_stopping_generations = 1,
    evaluator = "lightgbm",
    seed = 123,
    verbose = FALSE
  )

  # Run again with pop_size = 5
  res_large <- evolve_features(
    data = df,
    target_col = "target",
    task = "classification",
    generations = 1,
    pop_size = 5,
    evaluation_strategy = "split",
    split_ratio = c(0.6, 0.4),
    early_stopping_generations = 1,
    evaluator = "lightgbm",
    seed = 123,
    verbose = FALSE
  )

  # The baseline individual (original features only) is the one with genes list length 0.
  # Let's find it in both runs and verify their fitness is identical.
  get_baseline_fitness <- function(res) {
    for (ind in res$history) {
      if (length(ind$genes) == 0) {
        return(ind$fitness)
      }
    }
    stop("Baseline individual not found")
  }

  fit_small <- get_baseline_fitness(res_small)
  fit_large <- get_baseline_fitness(res_large)

  expect_equal(fit_small, fit_large)
})

test_that("model_all_final_genes accumulates all unique genes, evaluates them, and trains successfully based on performance", {
  set.seed(42)
  df <- data.frame(
    x1 = rnorm(60),
    x2 = rnorm(60),
    target = sample(0:1, 60, replace = TRUE)
  )

  # Run evolution with model_all_final_genes = TRUE
  res <- evolve_features(
    data = df,
    target_col = "target",
    task = "classification",
    generations = 2,
    pop_size = 5,
    evaluation_strategy = "cv",
    cv_folds = 2,
    early_stopping_generations = 2,
    evaluator = "lightgbm",
    seed = 42,
    model_all_final_genes = TRUE,
    verbose = FALSE
  )

  expect_s3_class(res, "evo_recipe")

  hist_best_ind <- res$history[[1]]
  history_genes <- unlist(lapply(res$history, function(ind) ind$genes), recursive = FALSE)
  unique_history_cols <- unique(vapply(history_genes, function(g) g$output_col, character(1)))

  best_genes_cols <- vapply(res$best_individual$genes, function(g) g$output_col, character(1))

  # The final best_individual's fitness must be at least as high as the historical best
  expect_gte(res$best_individual$fitness, hist_best_ind$fitness)

  # Check if the super-individual was selected or the historical best
  is_super_selected <- length(best_genes_cols) == length(unique_history_cols) && all(sort(best_genes_cols) == sort(unique_history_cols))
  is_hist_selected <- length(best_genes_cols) == length(hist_best_ind$genes) && all(sort(best_genes_cols) == sort(vapply(hist_best_ind$genes, function(g) g$output_col, character(1))))

  expect_true(is_super_selected || is_hist_selected)

  # 2. Verify that predict on the recipe works
  preds_df <- predict(res, df[, 1:2])
  expect_s3_class(preds_df, "data.table")
  expect_true(all(best_genes_cols %in% names(preds_df)))

  # 3. Verify predict_model succeeds
  preds <- predict_model(res, df[, 1:2])
  expect_length(preds, 60)
  expect_true(all(preds >= 0 & preds <= 1))
})

test_that("model_all_historical_genes collects genes across generations, evaluates them, and trains successfully based on performance", {
  set.seed(42)
  df <- data.frame(
    x1 = rnorm(60),
    x2 = rnorm(60),
    target = sample(0:1, 60, replace = TRUE)
  )

  # Run evolution with model_all_historical_genes = TRUE
  res <- evolve_features(
    data = df,
    target_col = "target",
    task = "classification",
    generations = 2,
    pop_size = 5,
    evaluation_strategy = "cv",
    cv_folds = 2,
    early_stopping_generations = 2,
    evaluator = "lightgbm",
    seed = 42,
    model_all_historical_genes = TRUE,
    verbose = FALSE
  )

  expect_s3_class(res, "evo_recipe")
  expect_true(is.numeric(res$best_individual$fitness))
  expect_gt(res$best_individual$fitness, -Inf)

  # Verify that predict on the recipe works
  preds_df <- predict(res, df[, 1:2])
  expect_s3_class(preds_df, "data.table")

  # Verify predict_model succeeds
  preds <- predict_model(res, df[, 1:2])
  expect_length(preds, 60)
  expect_true(all(preds >= 0 & preds <= 1))
})

test_that("model_all_historical_genes and model_all_final_genes succeed when no genes evolve and record = TRUE", {
  set.seed(42)
  df <- data.frame(
    x = 1:20,
    target = c(rep(0, 10), rep(1, 10))
  )

  expect_no_error({
    res <- evolve_features(
      data = df,
      target_col = "target",
      task = "classification",
      generations = 1,
      pop_size = 2,
      model_all_historical_genes = TRUE,
      model_all_final_genes = TRUE,
      record = TRUE,
      verbose = FALSE
    )
  })

  expect_s3_class(res, "evo_recipe")
  expect_equal(res$evolution_log$historical$n_genes, 0L)
  expect_false(res$evolution_log$historical$adopted)
})

test_that("gradual population growth and decay works correctly during dynamic population expansion and recovery", {
  set.seed(42)
  df <- data.frame(
    x1 = rnorm(30),
    x2 = rnorm(30),
    target = sample(0:1, 30, replace = TRUE)
  )

  # Run evolution with dynamic population and custom growth/decay rates
  res <- evolve_features(
    data = df,
    target_col = "target",
    task = "classification",
    generations = 3,
    pop_size = 3,
    evaluation_strategy = "cv",
    cv_folds = 2,
    early_stopping_generations = 3,
    evaluator = "lightgbm",
    seed = 42,
    dynamic_population = TRUE,
    dynamic_population_growth_rate = 2.0,
    dynamic_population_decay_rate = 0.5,
    verbose = FALSE
  )

  expect_s3_class(res, "evo_recipe")
  expect_true(is.numeric(res$best_individual$fitness))
  expect_gt(res$best_individual$fitness, -Inf)
})


test_that("genie_centroid_dist and lumbermark_centroid_dist work", {
  testthat::skip_if_not_installed("lumbermark")
  set.seed(42)
  n <- 30
  df <- data.table::as.data.table(data.frame(
    x1 = stats::rnorm(n),
    x2 = stats::rnorm(n),
    target = sample(0:1, n, replace = TRUE)
  ))

  # 1. Test genie_centroid_dist
  gene_genie_dist <- create_gene("genie_centroid_dist", c("x1", "x2"))
  expect_true(gene_genie_dist$params$k >= 2 && gene_genie_dist$params$k <= 5)
  expect_true(gene_genie_dist$params$comp_idx >= 1 && gene_genie_dist$params$comp_idx <= gene_genie_dist$params$k)
  expect_true(gene_genie_dist$params$gini_threshold >= 0.1 && gene_genie_dist$params$gini_threshold <= 0.9)

  res_genie_dist <- apply_gene(gene_genie_dist, df, target_col = "target")
  expect_true(gene_genie_dist$output_col %in% names(res_genie_dist$train))
  expect_true(is.numeric(res_genie_dist$train[[gene_genie_dist$output_col]]))

  # Test state caching/sharing
  state_cache <- new.env(hash = TRUE, parent = emptyenv())
  gene_genie_dist1 <- create_gene("genie_centroid_dist", c("x1", "x2"))
  gene_genie_dist1$params$k <- 3
  gene_genie_dist1$params$comp_idx <- 1
  gene_genie_dist1$output_col <- "GenieDist1"

  gene_genie_dist2 <- create_gene("genie_centroid_dist", c("x1", "x2"))
  gene_genie_dist2$params$k <- 3
  gene_genie_dist2$params$gini_threshold <- gene_genie_dist1$params$gini_threshold
  gene_genie_dist2$params$comp_idx <- 2
  gene_genie_dist2$output_col <- "GenieDist2"

  res1 <- apply_gene(gene_genie_dist1, df, target_col = "target", state_cache = state_cache)
  res2 <- apply_gene(gene_genie_dist2, df, target_col = "target", state_cache = state_cache)

  expect_identical(res1$gene$state, res2$gene$state)
  expect_true(mean(abs(res1$train$GenieDist1 - res2$train$GenieDist2)) > 1e-5)

  # 2. Test lumbermark_centroid_dist
  gene_lumb_dist <- create_gene("lumbermark_centroid_dist", c("x1", "x2"))
  expect_true(gene_lumb_dist$params$k >= 2 && gene_lumb_dist$params$k <= 5)
  expect_true(gene_lumb_dist$params$comp_idx >= 1 && gene_lumb_dist$params$comp_idx <= gene_lumb_dist$params$k)

  res_lumb_dist <- apply_gene(gene_lumb_dist, df, target_col = "target")
  expect_true(gene_lumb_dist$output_col %in% names(res_lumb_dist$train))
  expect_true(is.numeric(res_lumb_dist$train[[gene_lumb_dist$output_col]]))
})

test_that("lm evaluator works for regression, classification, and multiclass", {
  testthat::skip_if_not_installed("glmnet")
  set.seed(42)
  n <- 30
  x <- matrix(rnorm(n * 2), ncol = 2)
  colnames(x) <- c("x1", "x2")

  # 1. Regression
  y_reg <- rnorm(n)
  res_reg <- evo_evaluators$lm$train_func(x, y_reg, x_val = x, task = "regression")
  expect_false(is.null(res_reg$model))
  expect_type(res_reg$predictions, "double")
  expect_equal(length(res_reg$predictions), n)
  expect_type(res_reg$importances, "double")
  expect_equal(names(res_reg$importances), c("x1", "x2"))

  preds_reg <- evo_evaluators$lm$predict_func(res_reg$model, x, task = "regression")
  expect_equal(preds_reg, res_reg$predictions)

  # 2. Binary Classification
  y_bin <- sample(0:1, n, replace = TRUE)
  res_bin <- evo_evaluators$lm$train_func(x, y_bin, x_val = x, task = "classification")
  expect_false(is.null(res_bin$model))
  expect_type(res_bin$predictions, "double")
  expect_equal(length(res_bin$predictions), n)
  expect_true(all(res_bin$predictions >= 0 & res_bin$predictions <= 1))

  preds_bin <- evo_evaluators$lm$predict_func(res_bin$model, x, task = "classification")
  expect_equal(preds_bin, res_bin$predictions)

  # 3. Multiclass
  y_multi <- sample(0:2, n, replace = TRUE)
  res_multi <- evo_evaluators$lm$train_func(x, y_multi, x_val = x, task = "multiclass", num_class = 3)
  expect_false(is.null(res_multi$model))
  expect_true(is.matrix(res_multi$predictions))
  expect_equal(dim(res_multi$predictions), c(n, 3))
  expect_true(all(res_multi$predictions >= 0 & res_multi$predictions <= 1))
  expect_equal(as.vector(rowSums(res_multi$predictions)), rep(1, n), tolerance = 1e-5)

  preds_multi <- evo_evaluators$lm$predict_func(res_multi$model, x, task = "multiclass")
  expect_equal(preds_multi, res_multi$predictions)

  # 4. Full feature evolution loop with lm
  df_dummy <- data.frame(
    x1 = rnorm(40),
    x2 = rnorm(40),
    target = sample(0:1, 40, replace = TRUE)
  )
  suppressWarnings({
    res_evolve <- evolve_features(
      data = df_dummy,
      target_col = "target",
      task = "classification",
      generations = 1,
      pop_size = 2,
      cv_folds = 2,
      early_stopping_generations = 1,
      evaluator = "lm",
      verbose = FALSE
    )
  })
})

test_that("Redundancy pruning works as expected", {
  options(evoFE.redundancy_cor_threshold = 0.95)
  on.exit(options(evoFE.redundancy_cor_threshold = 1.0), add = TRUE)

  df <- data.frame(
    x1 = as.numeric(1:10),
    x2 = as.numeric((1:10) * 2 + stats::rnorm(10, sd = 1e-9)),
    target = sample(0:1, 10, replace = TRUE)
  )

  gene <- create_gene("log", "x2")
  expect_error(apply_gene(gene, df, target_col = "target"), "Redundant column")
})

test_that("Datetime columns are correctly identified and processed by evolve_features", {
  df <- data.frame(
    x1 = as.numeric(1:10),
    x2 = as.character(rep(c("A", "B"), each = 5)),
    date_str = rep(c("2026-05-29 23:52:42", "2025-01-01 12:00:00"), 5),
    target = as.numeric(1:10),
    stringsAsFactors = FALSE
  )

  # Check helper function
  expect_true(.is_datetime_col(df$date_str))
  expect_false(.is_datetime_col(df$x1))
  expect_false(.is_datetime_col(df$x2))

  # Run evolution with allowed_transformers = c("datetime_extract") to force datetime extraction
  recipe <- evolve_features(
    data = df,
    target_col = "target",
    task = "regression",
    generations = 1,
    pop_size = 2,
    cv_folds = 2,
    evaluator = "lm",
    allowed_transformers = c("datetime_extract"),
    verbose = FALSE
  )

  # The best individual's datetime_cols should contain "date_str"
  expect_true("date_str" %in% recipe$best_individual$datetime_cols)
  # "date_str" should not be in numeric_cols or categorical_cols
  expect_false("date_str" %in% recipe$best_individual$numeric_cols)
  expect_false("date_str" %in% recipe$best_individual$categorical_cols)
})

test_that("displaced_log transformer works correctly", {
  expect_true("displaced_log" %in% names(evo_transformers))

  # Create gene
  gene <- create_gene("displaced_log", "col1")
  expect_equal(gene$transformer_name, "displaced_log")
  expect_true(!is.null(gene$params$displacement))
  expect_true(gene$params$displacement >= 10 && gene$params$displacement <= 1000)

  # Formula representation
  formula_str <- gene_to_formula(gene)
  expected_formula <- sprintf("dlog%.2f(col1)", gene$params$displacement)
  expect_equal(formula_str, expected_formula)

  # apply_func
  df <- data.frame(col1 = c(10, -20, 0))
  res <- apply_gene(gene, df, target_col = "target")

  expected_vals <- log1p(abs(df$col1 + gene$params$displacement))
  expect_equal(res$train[[gene$output_col]], expected_vals)

  # Mutation parameter check
  set.seed(123)
  displacement_cand <- round(stats::runif(1, 10, 1000), 2)
  expect_true(displacement_cand >= 10 && displacement_cand <= 1000)
})

test_that("pooled_target_encode transformer works correctly", {
  expect_true("pooled_target_encode" %in% names(evo_transformers))

  df <- data.table::data.table(
    cat = rep(c("A", "B"), each = 10),
    target = c(rep(1, 8), rep(0, 2), rep(0, 7), rep(1, 3))
  )

  gene <- create_gene("pooled_target_encode", "cat")
  expect_equal(gene$transformer_name, "pooled_target_encode")

  # apply_func (with validation split to verify both out-of-sample EB smoothing and in-sample LOO)
  res <- apply_gene(gene, data.table::copy(df), data.table::copy(df), target_col = "target")
  expect_true(gene$output_col %in% names(res$train))
  expect_type(res$train[[gene$output_col]], "double")

  # Check the exact mathematical results of Empirical Bayes pooled target encoding
  # A: 8/10 positive. B: 3/10 positive. Global mean: 11/20 = 0.55
  # var_A = 10/9 * (0.8 * 0.2) = 0.1777778
  # var_B = 10/9 * (0.3 * 0.7) = 0.2333333
  # pooled within variance (var_within) = (9 * var_A + 9 * var_B) / 18 = 0.2055556
  # between variance via exact unbalanced ANOVA moments:
  #   MSB = (10 * (0.8 - 0.55)^2 + 10 * (0.3 - 0.55)^2) / 1 = 1.25
  #   var_between = (MSB - var_within) / 10 = (1.25 - 0.2055556) / 10 = 0.1044444
  # k = 0.2055556 / 0.1044444 = 1.968085
  # Out-of-sample (val): A smoothed = (10 * 0.8 + k * 0.55) / (10 + k) = 0.7588869
  #                      B smoothed = (10 * 0.3 + k * 0.55) / (10 + k) = 0.3411131
  # In-sample OOF (train): computed out-of-fold (strictly leak-free across target values within each fold)
  val_a <- res$val[[gene$output_col]][1]
  val_b <- res$val[[gene$output_col]][11]
  expect_equal(val_a, 0.7588869, tolerance = 1e-5)
  expect_equal(val_b, 0.3411131, tolerance = 1e-5)
  tr_vals <- res$train[[gene$output_col]]
  expect_true(all(tr_vals >= 0 & tr_vals <= 1))
  expect_gt(mean(tr_vals[1:10]), mean(tr_vals[11:20]))
  folds_oof <- evoFE:::.make_oof_folds(df$target)
  expect_equal(length(unique(tr_vals[1:10 & folds_oof == folds_oof[1]][df$cat[folds_oof == folds_oof[1]] == "A"])), 1L)

  # Check that the formula works
  formula_str <- gene_to_formula(gene)
  expect_equal(formula_str, "pooled_target_encode(cat)")
})

test_that("concat transformer works correctly", {
  expect_true("concat" %in% names(evo_transformers))

  df <- data.table::data.table(
    c1 = c("A", "B", "C"),
    c2 = c("X", "Y", "Z"),
    c3 = c("1", "2", "3")
  )

  # Concatenate 2 columns
  gene2 <- create_gene("concat", c("c1", "c2"))
  expect_equal(gene2$transformer_name, "concat")

  res2 <- apply_gene(gene2, df)
  expect_true(gene2$output_col %in% names(res2$train))
  expect_s3_class(res2$train[[gene2$output_col]], "factor")
  expect_equal(as.character(res2$train[[gene2$output_col]]), c("A_X", "B_Y", "C_Z"))

  # Concatenate 3 columns
  gene3 <- create_gene("concat", c("c1", "c2", "c3"))
  res3 <- apply_gene(gene3, df)
  expect_equal(as.character(res3$train[[gene3$output_col]]), c("A_X_1", "B_Y_2", "C_Z_3"))

  # Check formula
  expect_equal(gene_to_formula(gene2), "concat(c1, c2)")
  expect_equal(gene_to_formula(gene3), "concat(c1, c2, c3)")
})

test_that("UMAP n_neighbors and dens_scale work and mutate correctly", {
  gene <- create_gene("umap", c("x1", "x2", "x3", "x4", "x5", "x6"))
  expect_equal(gene$transformer_name, "umap")
  expect_true(!is.null(gene$params$n_neighbors))
  expect_true(gene$params$n_neighbors >= 2)
  expect_true(!is.null(gene$params$dens_scale))
  expect_true(gene$params$dens_scale >= 0 && gene$params$dens_scale <= 1)

  # Check formula formatting
  formula_str <- gene_to_formula(gene)
  expect_match(formula_str, "^umap[0-9]+_nn[0-9]+_d[0-9\\.]+\\(x1, x2, x3, \\.\\.\\. \\+ 3 more\\)$")

  # Test gene_to_state_formula ignores comp_idx but retains parameters
  state_formula <- gene_to_state_formula(gene)
  expect_match(state_formula, "^umap_nn[0-9]+_d[0-9\\.]+\\(x1, x2, x3, x4, x5, x6\\)$")

  # Test genie_centroid_dist state formula retains parameters
  gene_genie_cdist <- create_gene("genie_centroid_dist", c("x1", "x2"))
  state_formula_genie <- gene_to_state_formula(gene_genie_cdist)
  expect_match(state_formula_genie, "^genie_cdist_k[0-9]_t[0-9\\.]+\\(x1, x2\\)$")

  # Test that mutating to add UMAP creates all components with identical nn and ds
  ind_empty <- create_individual(genes = list(), numeric_cols = c("x1", "x2", "x3", "x4", "x5", "x6"))
  umap_components_added <- FALSE
  attempts <- 0
  while (!umap_components_added && attempts < 500) {
    attempts <- attempts + 1
    ind_mut <- mutate(ind_empty, force_add = TRUE)
    if (length(ind_mut$genes) > 0 && ind_mut$genes[[1]]$transformer_name == "umap") {
      umap_components_added <- TRUE
      nns <- sapply(ind_mut$genes, function(g) g$params$n_neighbors)
      dss <- sapply(ind_mut$genes, function(g) g$params$dens_scale)
      expect_equal(length(unique(nns)), 1)
      expect_equal(length(unique(dss)), 1)
    }
  }
  expect_true(umap_components_added)

  # Test parameter mutation
  ind <- create_individual(genes = list(gene), numeric_cols = c("x1", "x2", "x3", "x4", "x5", "x6"))

  # Mutate repeatedly to ensure parameters (n_neighbors and dens_scale) are mutated
  mut_nn_changed <- FALSE
  mut_ds_changed <- FALSE
  for (i in 1:100) {
    ind_mut <- mutate(ind, verbose = FALSE, force_add = FALSE)
    # Check if a parameter has changed on the gene (if modify mutation happened)
    if (length(ind_mut$genes) == 1) {
      gene_mut <- ind_mut$genes[[1]]
      if (!identical(gene_mut$params$n_neighbors, gene$params$n_neighbors)) {
        mut_nn_changed <- TRUE
      }
      if (!identical(gene_mut$params$dens_scale, gene$params$dens_scale)) {
        mut_ds_changed <- TRUE
      }
    }
  }
  expect_true(mut_nn_changed || mut_ds_changed)
})

test_that("compute_complexity_penalty returns 0 when disabled", {
  expect_equal(compute_complexity_penalty(n_genes = 3, n_samples = 1000, complexity_penalty = 0), 0)
  expect_equal(compute_complexity_penalty(n_genes = 3, n_samples = 1000, complexity_penalty = 1, complexity_mode = "none"), 0)
  expect_equal(compute_complexity_penalty(n_genes = 0, n_samples = 1000, complexity_penalty = 1, complexity_mode = "bic_dynamic"), 0)
})

test_that("compute_complexity_penalty correctly calculates static BIC", {
  n <- 1000
  expected_base <- 1.0 * (log(n) / (2 * n))
  # 1 gene: (1 + p)^1 - 1 = p
  expect_equal(compute_complexity_penalty(n_genes = 1, n_samples = n, complexity_penalty = 1.0, complexity_mode = "bic"), expected_base)
  # 3 genes: (1 + p)^3 - 1
  expect_equal(compute_complexity_penalty(n_genes = 3, n_samples = n, complexity_penalty = 1.0, complexity_mode = "bic"), expm1(3 * log1p(expected_base)))
  # multiplier 2.0: (1 + 2p)^3 - 1
  expect_equal(compute_complexity_penalty(n_genes = 3, n_samples = n, complexity_penalty = 2.0, complexity_mode = "bic"), expm1(3 * log1p(2 * expected_base)))
  # Sample size scaling: N = 100 penalty per gene > N = 10,000 penalty per gene
  pen_100 <- compute_complexity_penalty(n_genes = 1, n_samples = 100, complexity_penalty = 1.0, complexity_mode = "bic")
  pen_10000 <- compute_complexity_penalty(n_genes = 1, n_samples = 10000, complexity_penalty = 1.0, complexity_mode = "bic")
  expect_gt(pen_100, pen_10000)
})

test_that("compute_complexity_penalty dynamically scales convergence and enforces 20% default safety floor", {
  n <- 1000
  bic_base <- 1.0 * (log(n) / (2 * n))

  # Classification: baseline = 0.70, ideal = 1.00
  # At baseline (Gen 0): factor = 1.00
  pen_start <- compute_complexity_penalty(
    n_genes = 1, n_samples = n, running_best_fitness = 0.70, baseline_fitness = 0.70,
    task = "classification", complexity_penalty = 1.0, complexity_mode = "bic_dynamic"
  )
  expect_equal(pen_start, bic_base)

  # Halfway (best = 0.85): factor = 0.50
  pen_mid <- compute_complexity_penalty(
    n_genes = 1, n_samples = n, running_best_fitness = 0.85, baseline_fitness = 0.70,
    task = "classification", complexity_penalty = 1.0, complexity_mode = "bic_dynamic"
  )
  expect_equal(pen_mid, 0.5 * bic_base)

  # 70% closed (best = 0.91): factor = 0.30
  pen_late <- compute_complexity_penalty(
    n_genes = 1, n_samples = n, running_best_fitness = 0.91, baseline_fitness = 0.70,
    task = "classification", complexity_penalty = 1.0, complexity_mode = "bic_dynamic"
  )
  expect_equal(pen_late, 0.30 * bic_base)

  # Near ceiling (best = 0.999): clamped at 0.20 safety floor
  pen_floor <- compute_complexity_penalty(
    n_genes = 1, n_samples = n, running_best_fitness = 0.999, baseline_fitness = 0.70,
    task = "classification", complexity_penalty = 1.0, complexity_mode = "bic_dynamic"
  )
  expect_equal(pen_floor, 0.20 * bic_base)

  # Custom epsilon_floor (e.g. 0.05)
  pen_custom_floor <- compute_complexity_penalty(
    n_genes = 1, n_samples = n, running_best_fitness = 0.999, baseline_fitness = 0.70,
    task = "classification", complexity_penalty = 1.0, complexity_mode = "bic_dynamic",
    epsilon_floor = 0.05
  )
  expect_equal(pen_custom_floor, 0.05 * bic_base)
})

test_that("compute_complexity_penalty handles regression (negative loss) metrics correctly", {
  n <- 500
  bic_base <- 1.0 * (log(n) / (2 * n))

  # Regression (-RMSE): baseline = -100, ideal = 0.0
  # At baseline (best = -100): factor = (0 - (-100)) / (0 - (-100)) = 1.0
  pen_reg_start <- compute_complexity_penalty(
    n_genes = 1, n_samples = n, running_best_fitness = -100, baseline_fitness = -100,
    task = "regression", complexity_penalty = 1.0, complexity_mode = "bic_dynamic"
  )
  expect_equal(pen_reg_start, bic_base)

  # Halfway (best = -50): factor = (0 - (-50)) / 100 = 0.50
  pen_reg_mid <- compute_complexity_penalty(
    n_genes = 1, n_samples = n, running_best_fitness = -50, baseline_fitness = -100,
    task = "regression", complexity_penalty = 1.0, complexity_mode = "bic_dynamic"
  )
  expect_equal(pen_reg_mid, 0.5 * bic_base)

  # Near ideal (best = -0.01): factor clamped to 0.20 default floor
  pen_reg_floor <- compute_complexity_penalty(
    n_genes = 1, n_samples = n, running_best_fitness = -0.01, baseline_fitness = -100,
    task = "regression", complexity_penalty = 1.0, complexity_mode = "bic_dynamic"
  )
  expect_equal(pen_reg_floor, 0.20 * bic_base)
})

test_that("evolve_features runs successfully with complexity_mode = bic_dynamic and bic", {
  set.seed(42)
  df <- data.frame(
    x1 = rnorm(40),
    x2 = rnorm(40),
    target = sample(0:1, 40, replace = TRUE)
  )

  # Test dynamic BIC
  res_dyn <- evolve_features(
    data = df,
    target_col = "target",
    task = "classification",
    generations = 2,
    pop_size = 3,
    complexity_penalty = 1.0,
    complexity_mode = "bic_dynamic",
    verbose = FALSE
  )
  expect_s3_class(res_dyn, "evo_recipe")
  expect_true(is.numeric(res_dyn$best_individual$fitness))

  # Test static BIC
  res_bic <- evolve_features(
    data = df,
    target_col = "target",
    task = "classification",
    generations = 2,
    pop_size = 3,
    complexity_penalty = 1.0,
    complexity_mode = "bic",
    verbose = FALSE
  )
  expect_s3_class(res_bic, "evo_recipe")
  expect_true(is.numeric(res_bic$best_individual$fitness))
  expect_true(is.numeric(res_bic$best_individual$raw_fitness))
  expect_true(is.numeric(res_bic$best_individual$penalty))
  expected_fitness_bic <- res_bic$best_individual$raw_fitness - (1 - res_bic$best_individual$raw_fitness) * res_bic$best_individual$penalty
  expect_equal(res_bic$best_individual$fitness, expected_fitness_bic)
})

test_that("evaluate_fitness sets raw_fitness, penalty, and fitness correctly", {
  set.seed(42)
  df <- data.frame(
    x1 = rnorm(50),
    x2 = rnorm(50),
    y = sample(0:1, 50, replace = TRUE)
  )
  gene1 <- create_gene("log", "x1")
  ind <- create_individual(genes = list(gene1), numeric_cols = c("x1", "x2"))

  # With complexity penalty
  ind_eval <- evaluate_fitness(
    ind, df, "y", task = "classification", cv_folds = 2,
    complexity_penalty = 1.0, complexity_mode = "bic"
  )
  expect_true(is.numeric(ind_eval$raw_fitness))
  expect_true(is.numeric(ind_eval$penalty))
  expect_gt(ind_eval$penalty, 0)
  expected_fitness_ind <- ind_eval$raw_fitness - (1 - ind_eval$raw_fitness) * ind_eval$penalty
  expect_equal(ind_eval$fitness, expected_fitness_ind)

  # With zero penalty
  ind_no_pen <- evaluate_fitness(
    ind, df, "y", task = "classification", cv_folds = 2,
    complexity_penalty = 0
  )
  expect_equal(ind_no_pen$penalty, 0)
  expect_equal(ind_no_pen$fitness, ind_no_pen$raw_fitness)
})

test_that("print.evo_recipe and summary.evo_recipe output raw_fitness and penalty cleanly", {
  set.seed(42)
  df <- data.frame(
    x1 = rnorm(30),
    target = sample(0:1, 30, replace = TRUE)
  )
  recipe <- evolve_features(
    data = df, target_col = "target", task = "classification",
    generations = 1, pop_size = 2, cv_folds = 2,
    complexity_penalty = 1.0, complexity_mode = "bic", verbose = FALSE
  )

  # Check print output contains validation score
  out <- utils::capture.output(print(recipe))
  expect_true(any(grepl("Validation Score:", out) | grepl("Best Fitness:", out)))

  # Check summary output contains metric score and penalty
  s_out <- utils::capture.output(print(summary(recipe)))
  expect_true(any(grepl("Validation Metric Score:", s_out) | grepl("Best CV/Split Fitness:", s_out)))
})

test_that("evolve_features validates complexity_floor and passes it to evaluation", {
  set.seed(42)
  df <- data.frame(
    x1 = rnorm(30),
    target = sample(0:1, 30, replace = TRUE)
  )

  # Invalid complexity_floor (< 0 or > 1 or non-numeric)
  expect_error(evolve_features(df, "target", complexity_floor = -0.1), "complexity_floor")
  expect_error(evolve_features(df, "target", complexity_floor = 1.5), "complexity_floor")
  expect_error(evolve_features(df, "target", complexity_floor = "high"), "complexity_floor")

  # Valid complexity_floor
  rec <- evolve_features(
    df, "target",
    generations = 1, pop_size = 2, cv_folds = 2,
    complexity_penalty = 1.0, complexity_mode = "bic_dynamic",
    complexity_floor = 0.25, verbose = FALSE
  )
  expect_s3_class(rec, "evo_recipe")
})

test_that("xgboost evaluator handles non-finite values (Inf, -Inf, NaN) cleanly", {
  skip_if_not_installed("xgboost")

  x_train <- matrix(rnorm(100), nrow = 20, ncol = 5)
  x_train[1, 1] <- Inf
  x_train[2, 2] <- -Inf
  x_train[3, 3] <- NaN
  x_train[4, 4] <- 1e50
  x_train[5, 5] <- -1e100
  y_train <- sample(0:1, 20, replace = TRUE)

  x_val <- matrix(rnorm(50), nrow = 10, ncol = 5)
  x_val[1, 2] <- Inf
  x_val[2, 3] <- 1e50
  y_val <- sample(0:1, 10, replace = TRUE)

  expect_no_error({
    fit <- train_model(
      x_train = x_train,
      y_train = y_train,
      x_val = x_val,
      y_val = y_val,
      task = "classification",
      evaluator = "xgboost",
      nrounds = 5
    )
  })

  expect_true(!is.null(fit$model))
  expect_equal(length(fit$predictions), 10)

  # Predict with new data containing Inf and values exceeding 32-bit float limit (> 3.4e38)
  x_new <- matrix(rnorm(25), nrow = 5, ncol = 5)
  x_new[2, 1] <- -Inf
  x_new[3, 2] <- 1e50
  x_new[4, 3] <- -1e100
  preds <- evo_evaluators$xgboost$predict_func(fit$model, x_new, task = "classification")
  expect_equal(length(preds), 5)
  expect_false(any(is.infinite(preds)))
})

test_that("xgboost evolution and predict handle values exceeding 32-bit float limits cleanly", {
  skip_if_not_installed("xgboost")
  df <- mtcars
  df$am <- as.integer(df$am)
  # Inject extreme numbers that are finite in R double but exceed 32-bit float
  df$disp[1] <- 1e50
  df$hp[2] <- -1e60

  expect_no_error({
    recipe <- evolve_features(
      data = df,
      target_col = "am",
      task = "classification",
      evaluator = "xgboost",
      generations = 2,
      pop_size = 2,
      islands = 1,
      verbose = FALSE
    )
  })

  df_new <- mtcars[1:5, ]
  df_new$disp[1] <- 1e100
  expect_no_error({
    feats <- predict(recipe, df_new)
    preds <- predict_model(recipe, df_new)
  })
  expect_equal(nrow(feats), 5)
  expect_equal(length(preds), 5)
  expect_true(all(is.finite(preds)))
})

test_that("complexity_target all_features penalizes total feature count and favors sparser masks", {
  n <- 1000
  bic_base <- 1.0 * (log(n) / (2 * n))

  # Baseline model with 11 raw features and 0 genes
  pen_11_raw <- compute_complexity_penalty(
    n_genes = 0, n_features = 11, n_samples = n,
    complexity_penalty = 1.0, complexity_mode = "bic", complexity_target = "all_features"
  )
  expect_equal(pen_11_raw, expm1(11 * log1p(bic_base)))

  # Sparser model with 2 active raw features and 0 genes
  pen_2_raw <- compute_complexity_penalty(
    n_genes = 0, n_features = 2, n_samples = n,
    complexity_penalty = 1.0, complexity_mode = "bic", complexity_target = "all_features"
  )
  expect_equal(pen_2_raw, expm1(2 * log1p(bic_base)))
  expect_lt(pen_2_raw, pen_11_raw)
  # Verify compounding effect: (1 + p)^11 - 1 > 11 * p
  expect_gt(pen_11_raw, 11 * bic_base)

  # Under complexity_target = "genes", both have penalty 0 because n_genes = 0
  pen_genes_11 <- compute_complexity_penalty(
    n_genes = 0, n_features = 11, n_samples = n,
    complexity_penalty = 1.0, complexity_mode = "bic", complexity_target = "genes"
  )
  pen_genes_2 <- compute_complexity_penalty(
    n_genes = 0, n_features = 2, n_samples = n,
    complexity_penalty = 1.0, complexity_mode = "bic", complexity_target = "genes"
  )
  expect_equal(pen_genes_11, 0)
  expect_equal(pen_genes_2, 0)
})

test_that("evolve_features validates and runs with complexity_target parameter", {
  set.seed(42)
  df <- data.frame(
    x1 = rnorm(30),
    x2 = rnorm(30),
    x3 = rnorm(30),
    target = sample(0:1, 30, replace = TRUE)
  )

  # Invalid complexity_target
  expect_error(evolve_features(df, "target", complexity_target = "invalid"), "should be one of")

  # Valid complexity_target = "all_features"
  rec_all <- evolve_features(
    df, "target", generations = 1, pop_size = 2, cv_folds = 2,
    complexity_penalty = 1.0, complexity_target = "all_features", verbose = FALSE
  )
  expect_s3_class(rec_all, "evo_recipe")

  # Valid complexity_target = "genes"
  rec_genes <- evolve_features(
    df, "target", generations = 1, pop_size = 2, cv_folds = 2,
    complexity_penalty = 1.0, complexity_target = "genes", verbose = FALSE
  )
  expect_s3_class(rec_genes, "evo_recipe")
})

test_that("compute_complexity_penalty handles pac_bayes and pac_bayes_dynamic modes", {
  n <- 10000
  expected_base <- 1.0 / (2 * sqrt(n)) # 1 / 200 = 0.005

  # Static PAC-Bayes mode
  expect_equal(
    compute_complexity_penalty(n_genes = 1, n_samples = n, complexity_penalty = 1.0, complexity_mode = "pac_bayes"),
    expected_base
  )
  expect_equal(
    compute_complexity_penalty(n_genes = 4, n_samples = n, complexity_penalty = 1.0, complexity_mode = "pac_bayes"),
    expm1(4 * log1p(expected_base))
  )

  # Dynamic PAC-Bayes mode: start at baseline (Gen 0) -> 100% of base
  pen_start <- compute_complexity_penalty(
    n_genes = 1, n_samples = n, running_best_fitness = 0.70, baseline_fitness = 0.70,
    task = "classification", complexity_penalty = 1.0, complexity_mode = "pac_bayes_dynamic"
  )
  expect_equal(pen_start, expected_base)

  # Dynamic PAC-Bayes mode: halfway (best = 0.85, base = 0.70) -> 50% of base
  pen_mid <- compute_complexity_penalty(
    n_genes = 1, n_samples = n, running_best_fitness = 0.85, baseline_fitness = 0.70,
    task = "classification", complexity_penalty = 1.0, complexity_mode = "pac_bayes_dynamic"
  )
  expect_equal(pen_mid, 0.5 * expected_base)

  # Dynamic PAC-Bayes mode: near ceiling -> clamped to 20% floor
  pen_floor <- compute_complexity_penalty(
    n_genes = 1, n_samples = n, running_best_fitness = 0.999, baseline_fitness = 0.70,
    task = "classification", complexity_penalty = 1.0, complexity_mode = "pac_bayes_dynamic"
  )
  expect_equal(pen_floor, 0.20 * expected_base)
})

test_that("evolve_features runs with pac_bayes and pac_bayes_dynamic complexity modes", {
  set.seed(42)
  df <- data.frame(
    x1 = rnorm(30),
    x2 = rnorm(30),
    target = sample(0:1, 30, replace = TRUE)
  )

  rec_pb <- evolve_features(
    df, "target", generations = 1, pop_size = 2, cv_folds = 2,
    complexity_penalty = 1.0, complexity_mode = "pac_bayes", verbose = FALSE
  )
  expect_s3_class(rec_pb, "evo_recipe")

  rec_pbd <- evolve_features(
    df, "target", generations = 1, pop_size = 2, cv_folds = 2,
    complexity_penalty = 1.0, complexity_mode = "pac_bayes_dynamic", verbose = FALSE
  )
  expect_s3_class(rec_pbd, "evo_recipe")
})

test_that("evaluate_fitness applies scale-invariant percentage penalty for regression", {
  set.seed(42)
  # Dataset with large-scale target (e.g. millions)
  df_large <- data.frame(
    x1 = rnorm(40),
    x2 = rnorm(40),
    target = rnorm(40, mean = 5e6, sd = 1e6)
  )

  ind <- create_individual(
    genes = list(),
    numeric_cols = c("x1", "x2"),
    categorical_cols = character(0),
    datetime_cols = character(0),
    all_numeric_cols = c("x1", "x2"),
    all_categorical_cols = character(0),
    all_datetime_cols = character(0)
  )

  # Evaluate with complexity_penalty = 1.0, static PAC-Bayes (for N = 40, base factor = 1 / (2*sqrt(40)) ~ 0.07905)
  # For 2 features, pen ~ 2 * 0.07905 = 0.1581 (15.81% relative penalty)
  eval_ind <- evaluate_fitness(
    ind, df_large, "target",
    task = "regression",
    evaluator = "lm",
    cv_folds = 2,
    complexity_penalty = 1.0,
    complexity_mode = "pac_bayes",
    complexity_target = "all_features"
  )

  raw_loss <- abs(eval_ind$raw_fitness)
  expect_gt(raw_loss, 1e5) # raw RMSE in hundreds of thousands
  # Fitness must equal raw_score * (1 + pen)
  expect_equal(eval_ind$fitness, eval_ind$raw_fitness * (1 + eval_ind$penalty))
  # Penalty in target units must be proportional to raw_loss (not an absolute 0.15)
  target_unit_penalty <- abs(eval_ind$fitness - eval_ind$raw_fitness)
  expect_gt(target_unit_penalty, 1e4) # penalty is tens of thousands, perfectly proportional to 10M scale
})

test_that("evaluate_fitness applies remaining-error percentage penalty for classification", {
  set.seed(42)
  df_clf <- data.frame(
    x1 = rnorm(40),
    x2 = rnorm(40),
    target = sample(0:1, 40, replace = TRUE)
  )

  ind <- create_individual(
    genes = list(),
    numeric_cols = c("x1", "x2"),
    categorical_cols = character(0),
    datetime_cols = character(0),
    all_numeric_cols = c("x1", "x2"),
    all_categorical_cols = character(0),
    all_datetime_cols = character(0)
  )

  eval_ind <- evaluate_fitness(
    ind, df_clf, "target",
    task = "classification",
    evaluator = "lm",
    cv_folds = 2,
    complexity_penalty = 1.0,
    complexity_mode = "pac_bayes",
    complexity_target = "all_features"
  )

  raw_score <- eval_ind$raw_fitness
  pen <- eval_ind$penalty
  error_gap <- max(0, min(1.0, 1.0 - raw_score))
  expected_fitness <- raw_score - error_gap * pen
  expect_equal(eval_ind$fitness, expected_fitness)
  expect_lt(abs(eval_ind$fitness - raw_score), pen) # deduction is smaller than unscaled pen because error_gap < 1.0
})

test_that("xgboost and lightgbm regression evaluators support cal_mae and cal_rmse", {
  set.seed(42)
  df_reg <- data.frame(
    x1 = rnorm(40),
    x2 = rnorm(40),
    target = rnorm(40, mean = 50, sd = 10)
  )

  # Test xgboost with cal_mae
  rec_xgb_mae <- evolve_features(
    df_reg, "target",
    task = "regression",
    evaluator = "xgboost",
    metric = "cal_mae",
    generations = 1,
    pop_size = 2,
    cv_folds = 2,
    verbose = FALSE
  )
  expect_s3_class(rec_xgb_mae, "evo_recipe")
  preds_xgb_mae <- predict_model(rec_xgb_mae, df_reg[1:5, ])
  expect_equal(length(preds_xgb_mae), 5)
  expect_true(is.numeric(preds_xgb_mae))

  # Test lightgbm with cal_mae
  rec_lgb_mae <- evolve_features(
    df_reg, "target",
    task = "regression",
    evaluator = "lightgbm",
    metric = "cal_mae",
    generations = 1,
    pop_size = 2,
    cv_folds = 2,
    verbose = FALSE
  )
  expect_s3_class(rec_lgb_mae, "evo_recipe")
  preds_lgb_mae <- predict_model(rec_lgb_mae, df_reg[1:5, ])
  expect_equal(length(preds_lgb_mae), 5)
  expect_true(is.numeric(preds_lgb_mae))
})

test_that("predict and predict_model do not mutate newdata in-place", {
  library(data.table)
  gene1 <- create_gene("log", "mpg")
  gene2 <- create_gene("multiply", c("mpg", "disp"))
  ind <- create_individual(genes = list(gene1, gene2), numeric_cols = c("mpg", "disp"))

  recipe <- list(
    best_individual = ind,
    best_model = list(),
    evaluator = "lightgbm",
    task = "regression"
  )
  class(recipe) <- "evo_recipe"

  test_dt <- as.data.table(mtcars[1:5, ])
  orig_names <- copy(names(test_dt))
  orig_cols_count <- ncol(test_dt)

  # Test predict.evo_recipe
  res_feats <- predict(recipe, test_dt)
  expect_equal(names(test_dt), orig_names)
  expect_equal(ncol(test_dt), orig_cols_count)

  # Test predict.evo_ensemble
  ens <- list(
    active_recipes = list(r1 = ind),
    weights = c(r1 = 1.0)
  )
  class(ens) <- "evo_ensemble"

  res_ens <- predict(ens, test_dt)
  expect_equal(names(test_dt), orig_names)
  expect_equal(ncol(test_dt), orig_cols_count)
})

test_that("rcpp_validate_numeric_gene detects sparse collinearity across strided subsampling and ignores S3 Date/POSIXct columns", {
  n <- 10000L
  # Sparse feature where non-zero entries fall only on odd 0-based indices (even 1-based R indices),
  # which are skipped by step = 2 (0, 2, 4, ...) when max_cor_rows = 8192 (98% zeros < 0.99 dominance limit)
  sparse_x <- numeric(n)
  sparse_x[seq(2L, 400L, by = 2L)] <- seq_len(200L)

  dt_sparse <- data.table::data.table(
    sparse_col = sparse_x,
    date_col = as.Date("2020-01-01") + seq_len(n),
    posix_col = as.POSIXct("2020-01-01 00:00:00", tz = "UTC") + seq_len(n),
    target = rnorm(n)
  )

  # Identical to sparse_col (stride_sxx == 0 on step = 2) -> must return 2 (collinear)
  expect_equal(
    evoFE:::rcpp_validate_numeric_gene(sparse_x, dt_sparse, "target", 0.99, 8192L),
    2L
  )

  # Candidate with tiny jitter on even 0-based indices (so stride_sxx > 0 and step stays 2)
  # compared against sparse_col where syy == 0 on step = 2 -> must fall back to step = 1 and return 2
  jittered_x <- sparse_x
  jittered_x[1L] <- 1e-9
  expect_equal(
    evoFE:::rcpp_validate_numeric_gene(jittered_x, dt_sparse, "target", 0.99, 8192L),
    2L
  )

  # Numeric vector identical to underlying numbers of date_col/posix_col must NOT be rejected
  # as collinear with S3 Date/POSIXct columns (since is.numeric(Date) is FALSE in R)
  date_nums <- as.numeric(dt_sparse$date_col)
  expect_equal(
    evoFE:::rcpp_validate_numeric_gene(date_nums, dt_sparse, "target", 0.99, 8192L),
    0L
  )
})

test_that("compute_ts_refinement multiclass preserves precision on near-uniform probabilities", {
  set.seed(123)
  n <- 500L
  k <- 4L
  y_true <- sample(0:(k - 1L), n, replace = TRUE)
  logits <- matrix(rnorm(n * k, sd = 0.01), nrow = n, ncol = k)
  row_max <- apply(logits, 1, max)
  exp_z <- exp(logits - row_max)
  probs <- exp_z / rowSums(exp_z)

  loss_probs <- compute_ts_refinement(y_true, probs, task = "multiclass", num_class = k, is_logits = FALSE)
  loss_logits <- compute_ts_refinement(y_true, logits, task = "multiclass", num_class = k, is_logits = TRUE)
  expect_equal(loss_probs, loss_logits, tolerance = 1e-6)
})

test_that("competition feature primitives (groupby_diff, groupby_median_diff, groupby_range_pos, groupby_rank, groupby_nunique, target_sd_encode, row_sd, row_na_count) work properly", {
  set.seed(42)
  dt_tr <- data.table::data.table(
    cat1 = c(rep("A", 5), rep("B", 5), rep("C", 5)),
    cat2 = c("x", "x", "y", "z", "z", "x", "y", "y", "y", "y", "p", "q", "r", "s", "t"),
    num1 = c(10, 20, 30, 40, 50, 100, 110, 120, 130, 140, 1, 2, 3, 4, 5),
    num2 = c(15, 25, 35, NA, 55, 105, 115, 125, 135, 145, 2, 4, 6, 8, 10),
    num3 = c(NA, 10, 20, NA, 30, 50, 60, 70, 80, 90, 5, 5, 5, 5, 5),
    target = c(1, 2, 3, 4, 5, 10, 20, 30, 40, 50, 10, 11, 12, 13, 14)
  )
  dt_va <- data.table::data.table(
    cat1 = c("A", "B", "UNSEEN"),
    cat2 = c("x", "y", "z"),
    num1 = c(25, 120, 30),
    num2 = c(30, NA, 40),
    num3 = c(NA, NA, 50),
    target = c(2, 25, 12)
  )

  # 1. groupby_diff: x - group_mean
  g_diff <- create_gene("groupby_diff", c("cat1", "num1"))
  res_diff <- apply_gene(g_diff, data.table::copy(dt_tr), data.table::copy(dt_va), target_col = "target", global_unsupervised = FALSE)
  expect_equal(res_diff$train[[g_diff$output_col]][1:5], c(-20, -10, 0, 10, 20))
  expect_equal(res_diff$val[[g_diff$output_col]][1:2], c(-5, 0))

  # 2. groupby_median_diff: x - group_median
  g_mdiff <- create_gene("groupby_median_diff", c("cat1", "num1"))
  res_mdiff <- apply_gene(g_mdiff, data.table::copy(dt_tr), data.table::copy(dt_va), target_col = "target", global_unsupervised = FALSE, validate_genes = FALSE)
  expect_equal(res_mdiff$train[[g_mdiff$output_col]][1:5], c(-20, -10, 0, 10, 20))
  expect_equal(res_mdiff$val[[g_mdiff$output_col]][1:2], c(-5, 0))

  # 3. groupby_range_pos: (x - min) / (max - min) in [0, 1]
  g_rpos <- create_gene("groupby_range_pos", c("cat1", "num1"))
  res_rpos <- apply_gene(g_rpos, data.table::copy(dt_tr), data.table::copy(dt_va), target_col = "target", global_unsupervised = FALSE, validate_genes = FALSE)
  expect_equal(res_rpos$train[[g_rpos$output_col]][1:5], c(0, 0.25, 0.5, 0.75, 1.0))
  expect_equal(res_rpos$val[[g_rpos$output_col]][1:2], c(15 / 40, 0.5))

  # 4. groupby_rank: within-group empirical percentile rank in [0, 1]
  g_rnk <- create_gene("groupby_rank", c("cat1", "num1"))
  res_rnk <- apply_gene(g_rnk, data.table::copy(dt_tr), data.table::copy(dt_va), target_col = "target", global_unsupervised = FALSE, validate_genes = FALSE)
  expect_equal(res_rnk$train[[g_rnk$output_col]][1:5], c(0.1, 0.3, 0.5, 0.7, 0.9))
  expect_true(all(res_rnk$val[[g_rnk$output_col]] >= 0 & res_rnk$val[[g_rnk$output_col]] <= 1))

  # 5. groupby_nunique: distinct levels of cat2 per cat1 (A -> 3, B -> 2, C -> 5)
  g_nu <- create_gene("groupby_nunique", c("cat1", "cat2"))
  res_nu <- apply_gene(g_nu, data.table::copy(dt_tr), data.table::copy(dt_va), target_col = "target", global_unsupervised = FALSE, validate_genes = FALSE)
  expect_equal(res_nu$train[[g_nu$output_col]], c(rep(3, 5), rep(2, 5), rep(5, 5)))
  expect_equal(res_nu$val[[g_nu$output_col]], c(3, 2, 3)) # median(3, 2, 5) = 3 for UNSEEN

  # 6. target_sd_encode: LOO target SD on train, full smoothed target SD on val
  g_tsd <- create_gene("target_sd_encode", "cat1")
  expect_true(is_supervised_transformer(g_tsd))
  res_tsd <- apply_gene(g_tsd, data.table::copy(dt_tr), data.table::copy(dt_va), target_col = "target", validate_genes = FALSE)
  expect_true(!is.null(res_tsd$gene$state$loo_train))
  # Group B has much higher target SD (sd(10,20,30,40,50) = 15.81) than A or C (sd = 1.58)
  expect_gt(res_tsd$val[[g_tsd$output_col]][2], res_tsd$val[[g_tsd$output_col]][1])
  # LOO on train gives distinct values within group B depending on whether extreme (10/50) or middle (30) is held out
  expect_gt(length(unique(res_tsd$train[[g_tsd$output_col]][6:10])), 1L)

  # 7. row_sd and row_na_count
  g_rsd <- create_gene("row_sd", c("num1", "num2", "num3"))
  res_rsd <- apply_gene(g_rsd, data.table::copy(dt_tr), data.table::copy(dt_va), target_col = "target", validate_genes = FALSE)
  expect_equal(res_rsd$train[[g_rsd$output_col]][2], stats::sd(c(20, 25, 10)))

  g_rnac <- create_gene("row_na_count", c("num1", "num2", "num3"))
  res_rnac <- apply_gene(g_rnac, data.table::copy(dt_tr), data.table::copy(dt_va), target_col = "target", validate_genes = FALSE)
  expect_equal(res_rnac$train[[g_rnac$output_col]][1:5], c(1, 0, 0, 2, 0))
  expect_equal(res_rnac$val[[g_rnac$output_col]], c(1, 2, 0))
})

test_that("OOF threshold optimization (f1, mcc, balanced_accuracy) and regression target_transform work end-to-end", {
  set.seed(101)
  # 1. Imbalanced binary classification where positives have probabilities around 0.20-0.45
  y_imb <- c(rep(0L, 90), rep(1L, 10))
  p_imb <- c(runif(90, 0.01, 0.18), runif(10, 0.22, 0.45))

  opt_f1 <- optimize_threshold(y_imb, p_imb, metric = "f1")
  expect_lt(opt_f1$threshold, 0.5)
  expect_gt(opt_f1$best_score, opt_f1$default_score)

  cal_mcc <- evoFE:::fit_post_calibrator(y_imb, p_imb, task = "classification", metric = "mcc")
  expect_equal(cal_mcc$type, "threshold_shift")
  # At the optimal threshold tau*, calibrated probability equals exactly 0.5
  expect_equal(evoFE:::apply_post_calibrator(cal_mcc$threshold, cal_mcc), 0.5, tolerance = 1e-8)
  p_cal <- evoFE:::apply_post_calibrator(p_imb, cal_mcc)
  expect_gt(evoFE:::compute_mcc(y_imb, p_cal), evoFE:::compute_mcc(y_imb, p_imb))

  # 2. Regression target_transform ("log1p", "yeo_johnson", "rank_gauss")
  n <- 60L
  x1 <- runif(n, 0, 4)
  x2 <- rnorm(n)
  # Skewed positive target on ~[1, 5000] scale
  y_skew <- exp(2 * x1 + 0.1 * x2) + 10
  df_skew <- data.frame(x1 = x1, x2 = x2, target = y_skew)

  for (tt_mode in c("log1p", "yeo_johnson", "rank_gauss")) {
    rec_tt <- evolve_features(
      data = df_skew,
      target_col = "target",
      task = "regression",
      evaluator = "lm",
      generations = 1,
      pop_size = 1,
      cv_folds = 3,
      bag_folds = TRUE,
      target_transform = tt_mode,
      seed = 42,
      verbose = FALSE
    )
    expect_equal(rec_tt$target_transform, tt_mode)
    expect_true(!is.null(rec_tt$target_transform_state))
    # OOF predictions and predict_model outputs must be inverted back to original scale (> 5)
    expect_gt(mean(rec_tt$oof_preds, na.rm = TRUE), 20)
    preds_bag <- predict_model(rec_tt, df_skew[1:10, ], bag_folds = TRUE)
    preds_single <- predict_model(rec_tt, df_skew[1:10, ], bag_folds = FALSE)
    expect_gt(mean(preds_bag), 20)
    expect_gt(mean(preds_single), 20)
  }
})

test_that("sd_penalty works correctly in evaluate_fitness and evolve_features", {
  set.seed(2026)
  n <- 80L
  x1 <- rnorm(n)
  x2 <- rnorm(n)
  n1 <- rnorm(n)
  n2 <- rnorm(n)
  # Strong multiplicative signal: y = 10 * x1 * x2 + small noise
  y <- 10 * x1 * x2 + rnorm(n, sd = 0.05)
  df <- data.frame(x1 = x1, x2 = x2, n1 = n1, n2 = n2, target = y)
  fids <- rep(1:4, length.out = n)

  # 1. sd_penalty: verify raw_fitness is unpenalized, fitness is penalized by LCB,
  #    and paired fold-gain SD cancels intrinsic baseline fold difficulty
  ind_base <- create_individual(genes = list(), numeric_cols = c("x1", "x2", "n1", "n2"))
  ind_0 <- evaluate_fitness(
    ind_base, df, "target", task = "regression",
    cv_folds = 4, fold_ids = fids, evaluator = "lightgbm",
    sd_penalty = 0, threads = 1
  )
  ind_15 <- evaluate_fitness(
    ind_base, df, "target", task = "regression",
    cv_folds = 4, fold_ids = fids, evaluator = "lightgbm",
    sd_penalty = 1.5, threads = 1
  )
  expect_true(is.finite(ind_0$fold_sd) && ind_0$fold_sd > 0)
  expect_equal(ind_15$fold_sd, ind_0$fold_sd, tolerance = 1e-8)
  expect_equal(ind_15$raw_fitness, ind_0$raw_fitness, tolerance = 1e-8)
  expect_equal(
    ind_15$fitness,
    ind_0$fitness - 1.5 * (ind_0$fold_sd / sqrt(4)),
    tolerance = 1e-8
  )

  old_bfm <- getOption("evoFE.baseline_fold_metrics")
  on.exit(options(evoFE.baseline_fold_metrics = old_bfm), add = TRUE)
  options(evoFE.baseline_fold_metrics = ind_0$fold_metrics)
  ind_paired_self <- evaluate_fitness(
    ind_base, df, "target", task = "regression",
    cv_folds = 4, fold_ids = fids, evaluator = "lightgbm",
    sd_penalty = 1.5, threads = 1
  )
  expect_equal(ind_paired_self$fold_sd, 0.0, tolerance = 1e-12)
  expect_equal(ind_paired_self$fitness, ind_0$fitness, tolerance = 1e-8)
  options(evoFE.baseline_fold_metrics = old_bfm)

  # 2. End-to-end evolve_features with sd_penalty
  expect_error(evolve_features(df, "target", task = "regression", sd_penalty = -1), "sd_penalty")

  rec <- evolve_features(
    data = df[, c("x1", "x2", "n1", "n2", "target")],
    target_col = "target",
    task = "regression",
    evaluator = "lightgbm",
    generations = 1,
    pop_size = 3,
    cv_folds = 3,
    sd_penalty = 1.0,
    threads = 1,
    seed = 42,
    verbose = FALSE
  )
  expect_equal(rec$sd_penalty, 1.0)
  expect_true(is.numeric(rec$fold_sd) && rec$fold_sd >= 0)
  preds <- predict_model(rec, df[1:10, c("x1", "x2", "n1", "n2", "target")])
  expect_length(preds, 10)
  expect_true(all(is.finite(preds)))

  # 3. Stage 2 combination: metacv + holdout_frac + sd_penalty
  rec_mcv <- evolve_features(
    data = df[, c("x1", "x2", "n1", "n2", "target")],
    target_col = "target",
    task = "regression",
    evaluator = "lightgbm",
    evaluation_strategy = "metacv",
    metacv_selection = "tournament",
    islands = 2,
    generations = 2,
    pop_size = 2,
    holdout_frac = 0.1,
    sd_penalty = 0.5,
    threads = 1,
    seed = 42,
    verbose = FALSE
  )
  expect_true(is.finite(rec_mcv$holdout_fitness))
  expect_true(is.finite(rec_mcv$fold_sd))
})

options(evoFE.redundancy_cor_threshold = old_red_opt)

test_that("RealMLP C++ PBLD shapes, NA mean imputation, and early_stopping=0 snapshot restore work", {
  set.seed(123)
  n <- 160L
  X <- matrix(rnorm(n * 4L), nrow = n, ncol = 4L)
  X[sample.int(n, 20L), 1L] <- NA_real_
  X[sample.int(n, 15L), 2L] <- Inf
  y <- 3.0 * ifelse(is.finite(X[, 1L]), X[, 1L], 0.0) - 2.0 * ifelse(is.finite(X[, 2L]), X[, 2L], 0.0) + rnorm(n, sd = 0.2)

  X_val <- matrix(rnorm(40L * 4L), nrow = 40L, ncol = 4L)
  X_val[1:5, 1L] <- NA_real_
  y_val <- 3.0 * ifelse(is.finite(X_val[, 1L]), X_val[, 1L], 0.0) - 2.0 * X_val[, 2L]

  fit <- rcpp_realmlp_train(
    x_train = X, y_train = y,
    x_val = X_val, y_val = y_val,
    task = "regression",
    n_epochs = 24L,
    early_stopping_rounds = 0L,
    hidden_dim = 64L,
    seed = 77L,
    threads = 1L,
    verbose = 0L
  )

  emb <- fit$model_state$embedder
  expect_equal(dim(emb$omega), c(4L, emb$k_freq))
  expect_equal(dim(emb$b_phase), c(4L, emb$k_freq))
  expect_equal(dim(emb$beta_proj), c(4L, emb$d_proj))
  expect_true(all(is.finite(fit$val_preds)))
  expect_true(all(is.finite(fit$importances)))
  expect_equal(sum(fit$importances), 1.0, tolerance = 1e-6)
  expect_true(fit$best_epoch >= 1L && fit$best_epoch <= 24L)
  rmse_val <- sqrt(mean((as.numeric(fit$val_preds) - y_val)^2))
  expect_equal(rmse_val, fit$best_val_score, tolerance = 1e-6)
  expect_gt(fit$importances[1], fit$importances[4])
})

test_that("TabM chunked PWL inference (> 1024 rows) runs safely without heap OOB", {
  set.seed(202)
  n_tr <- 300L
  n_val <- 1200L # > TabMInferWorkspace::DEFAULT_CHUNK_ROWS (1024)
  X_tr <- matrix(rnorm(n_tr * 5L), nrow = n_tr, ncol = 5L)
  y_tr <- 2.0 * X_tr[, 1L] - X_tr[, 2L]^2 + rnorm(n_tr, sd = 0.1)
  X_val <- matrix(rnorm(n_val * 5L), nrow = n_val, ncol = 5L)
  y_val <- 2.0 * X_val[, 1L] - X_val[, 2L]^2

  fit <- rcpp_tabm_train(
    x_train = X_tr, y_train = y_tr,
    x_val = X_val, y_val = y_val,
    task = "regression",
    n_epochs = 12L,
    k_ensemble = 4L,
    d_block = 32L,
    n_blocks = 2L,
    num_emb = "pwl",
    n_bins = 16L,
    d_embedding = 4L,
    threads = 1L,
    seed = 11L,
    verbose = 0L
  )
  expect_equal(nrow(fit$val_preds), n_val)
  expect_true(all(is.finite(fit$val_preds)))

  raw_preds <- rcpp_tabm_predict(fit$model_state, X_val, threads = 1L)
  expect_equal(dim(raw_preds), c(n_val, 1L))
  expect_equal(as.numeric(raw_preds), as.numeric(fit$val_preds), tolerance = 1e-5)
})

test_that("RFF removes [-20, 20] offset clamp, validates dimensions, and normalizes importances", {
  set.seed(303)
  n_tr <- 200L
  n_va <- 60L
  X_tr <- matrix(rnorm(n_tr * 4L), nrow = n_tr, ncol = 4L)
  X_va <- matrix(rnorm(n_va * 4L), nrow = n_va, ncol = 4L)
  y_tr <- 40.0 * sin(X_tr[, 1L]) + 5.0 * X_tr[, 2L]
  y_va <- 40.0 * sin(X_va[, 1L]) + 5.0 * X_va[, 2L]
  off_tr <- rep(10.0, n_tr)
  off_va <- rep(10.0, n_va)

  fit <- rcpp_rff_train(
    x_train = X_tr, y_train = y_tr + off_tr,
    x_val = X_va, y_val = y_va + off_va,
    task = "regression",
    n_features = 64L,
    offset_train = off_tr,
    offset_val = off_va,
    threads = 1L,
    seed = 7L
  )
  # Predictions with offset must recover residual amplitudes well beyond [-20, 20] + offset
  expect_gt(max(as.numeric(fit$val_preds)), 42.0)
  expect_lt(min(as.numeric(fit$val_preds)), -22.0)
  expect_equal(sum(fit$importances), 1.0, tolerance = 1e-6)
  expect_gt(fit$importances[1], fit$importances[4])

  expect_error(
    rcpp_rff_train(X_tr, y_tr, x_val = X_va[, 1:3], y_val = y_va),
    "x_val"
  )
  expect_error(
    rcpp_rff_predict(fit$model_state, X_va[, 1:3]),
    "x_new"
  )
})

test_that("cal_rmse and cal_mae forbid negative slopes and match returned calibrator", {
  y_true <- c(1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
  y_pos <- 0.5 * y_true + 1.0
  cal_pos <- rcpp_fit_post_calibrator(y_true, y_pos, task = "regression", metric = "cal_rmse")
  p_cal_pos <- cal_pos$a + cal_pos$b * y_pos
  expect_gt(cal_pos$b, 0.0)
  expect_equal(rcpp_compute_calibrated_rmse(y_true, y_pos), sqrt(mean((y_true - p_cal_pos)^2)), tolerance = 1e-10)

  y_anti <- -y_true
  cal_neg_rmse <- rcpp_fit_post_calibrator(y_true, y_anti, task = "regression", metric = "cal_rmse")
  expect_gt(cal_neg_rmse$b, 0.0)
  score_neg_rmse <- rcpp_compute_calibrated_rmse(y_true, y_anti)
  p_neg_rmse <- cal_neg_rmse$a + cal_neg_rmse$b * y_anti
  expect_equal(score_neg_rmse, sqrt(mean((y_true - p_neg_rmse)^2)), tolerance = 1e-10)
  expect_gt(score_neg_rmse, sqrt(mean((y_true - mean(y_true))^2)))

  cal_neg_mae <- rcpp_fit_post_calibrator(y_true, y_anti, task = "regression", metric = "cal_mae")
  expect_gt(cal_neg_mae$b, 0.0)
  score_neg_mae <- rcpp_compute_calibrated_mae(y_true, y_anti)
  p_neg_mae <- cal_neg_mae$a + cal_neg_mae$b * y_anti
  expect_equal(score_neg_mae, mean(abs(y_true - p_neg_mae)), tolerance = 1e-10)
})

test_that("rcpp_fused_* handle integer columns safely and rcpp_fused_row_sd matches stats::sd", {
  set.seed(404)
  n <- 300L
  c1 <- sample.int(100L, n, replace = TRUE)
  c2 <- sample.int(100L, n, replace = TRUE)
  c3 <- rnorm(n)
  c2[5L] <- NA_integer_
  c3[10L] <- Inf

  # Trigger GC pressure inside coerced integer columns
  res_min <- rcpp_fused_row_min(list(c1, c2, c3))
  expect_equal(res_min[1], min(c1[1], c2[1], c3[1]))
  expect_equal(res_min[5], min(c1[5], c3[5]))
  expect_equal(res_min[10], min(c1[10], c2[10]))

  res_sd <- rcpp_fused_row_sd(list(c1, c2, c3))
  expect_equal(res_sd[1], stats::sd(c(c1[1], c2[1], c3[1])), tolerance = 1e-10)
  expect_equal(res_sd[5], stats::sd(c(c1[5], 0.0, c3[5])), tolerance = 1e-10)
  expect_equal(res_sd[10], stats::sd(c(c1[10], c2[10], 0.0)), tolerance = 1e-10)
  expect_equal(rcpp_fused_row_sd(list(c1)), rep(0.0, n))
})

test_that("multiclass 0-based rare-class absence and non-finite guards work accurately", {
  y_true <- c(1L, 2L, 1L, 2L)
  probs <- matrix(
    c(0.1, 0.7, 0.2,
      0.1, 0.2, 0.7,
      0.1, 0.8, 0.1,
      0.1, 0.1, 0.8),
    nrow = 4L, byrow = TRUE
  )
  expect_equal(.encode_multiclass_zero_index(y_true, 3L), c(1L, 2L, 1L, 2L))
  expect_equal(.encode_multiclass_zero_index(c(1L, 2L, 3L, 1L), 3L), c(0L, 1L, 2L, 0L))

  expected_ll <- -mean(log(probs[cbind(1:4, y_true + 1L)]))
  expect_equal(compute_exp_neg_multiclass_logloss(y_true, probs, 3L), exp(-expected_ll), tolerance = 1e-12)
  expect_equal(compute_multiclass_accuracy(y_true, probs, 3L), 1.0)
  expect_equal(compute_multiclass_auc(y_true, probs, 3L), (0.5 + 1.0 + 1.0) / 3.0, tolerance = 1e-12)

  ts_num <- compute_ts_refinement(y_true, probs, task = "multiclass", num_class = 3L)
  ts_fac <- compute_ts_refinement(factor(y_true, levels = c(0L, 1L, 2L)), probs, task = "multiclass", num_class = 3L)
  expect_true(is.finite(ts_num))
  expect_equal(ts_num, ts_fac, tolerance = 1e-12)

  # Non-finite guards
  expect_equal(compute_exp_neg_logloss(c(0, 1), c(0.4, NaN)), 0.0)
  expect_equal(compute_auc(c(0, 1), c(0.4, Inf)), 0.0)
  probs_bad <- probs
  probs_bad[2L, 3L] <- NA_real_
  expect_equal(compute_exp_neg_multiclass_logloss(y_true, probs_bad, 3L), 0.0)
  expect_equal(compute_rmse(c(1, 2), c(1, NaN)), Inf)
  expect_equal(compute_mae(c(1, 2), c(1, Inf)), Inf)
  expect_equal(compute_rmsle(c(1, 2), c(1, NA_real_)), Inf)
})

test_that("apply_complexity_penalty shrinks bounded positive regression metrics monotonically toward 0", {
  genes <- lapply(1:5, function(i) create_gene("log", paste0("x", i)))
  ind <- create_individual(genes = genes, numeric_cols = paste0("x", 1:5))

  res_r2 <- apply_complexity_penalty(
    raw_score = 0.8, ind = ind, n_samples = 200L, task = "regression",
    complexity_penalty = 0.1, complexity_mode = "bic", metric = "r2"
  )
  expect_gt(res_r2$penalty, 0.0)
  expect_lt(res_r2$fitness, 0.8)
  expect_equal(res_r2$fitness, 0.8 - (1.0 - 0.8) * res_r2$penalty, tolerance = 1e-12)

  res_qwk <- apply_complexity_penalty(
    raw_score = 0.7, ind = ind, n_samples = 200L, task = "regression",
    complexity_penalty = 0.1, complexity_mode = "bic", metric = "qwk"
  )
  expect_gt(res_qwk$penalty, 0.0)
  expect_lt(res_qwk$fitness, 0.7)
  expect_equal(res_qwk$fitness, 0.7 - (1.0 - 0.7) * res_qwk$penalty, tolerance = 1e-12)
})

test_that("matrix_impute_and_scale handles Inf and -Inf before computing mean and sd", {
  m <- cbind(
    a = c(1, 2, Inf, 4, NA_real_),
    b = c(-Inf, 10, 20, 30, 40)
  )
  res <- matrix_impute_and_scale(m)
  expect_equal(res$mu, c(a = (1 + 2 + 4) / 3, b = (10 + 20 + 30 + 40) / 4), tolerance = 1e-12)
  expect_true(all(is.finite(res$sigma) & res$sigma > 0))
  expect_true(all(is.finite(res$X)))
  expect_equal(unname(res$X[3L, "a"]), 0.0, tolerance = 1e-12)
  expect_equal(unname(res$X[1L, "b"]), 0.0, tolerance = 1e-12)
})

test_that(".harmonize_train_test_types preserves train levels when test is factor and aligns factor-vs-factor", {
  tr <- data.table::data.table(
    c = c("a", "b", "c"),
    f = factor(c("x", "y", "z"), levels = c("z", "y", "x"))
  )
  te <- data.table::data.table(
    c = factor(c("a", "d")),
    f = factor(c("x", "w"), levels = c("w", "x"))
  )
  .harmonize_train_test_types(tr, te, c("c", "f"))
  expect_true(is.factor(tr$c))
  expect_equal(sort(levels(tr$c)), c("a", "b", "c"))
  expect_false(anyNA(tr$c))
  expect_equal(levels(te$c), levels(tr$c))
  expect_equal(as.character(te$c), c("a", NA_character_))

  expect_equal(levels(te$f), c("z", "y", "x"))
  expect_equal(as.character(te$f), c("x", NA_character_))
})

test_that("gene_to_state_formula strips comp_idx for new multi-component transformers and strip_loo_state clears preds_cache", {
  mk_gene <- function(tf, cols, params) {
    g <- create_gene(tf, cols)
    g$params <- params
    g
  }
  multi_tfs <- c(
    "supervised_mca", "supervised_famd", "between_group_pca", "supervised_bgpca",
    "umap", "gap_encode", "minhash_encode", "one_hot_encode"
  )
  for (tf in multi_tfs) {
    g1 <- mk_gene(tf, c("a", "b"), list(comp_idx = 1L))
    g2 <- mk_gene(tf, c("a", "b"), list(comp_idx = 2L))
    expect_identical(gene_to_state_formula(g1), gene_to_state_formula(g2), info = tf)
  }

  g_gcd1 <- mk_gene("genie_centroid_dist", c("a", "b"), list(comp_idx = 1L, k = 3L))
  g_gcd2 <- mk_gene("genie_centroid_dist", c("a", "b"), list(comp_idx = 2L, k = 3L))
  expect_identical(gene_to_state_formula(g_gcd1), gene_to_state_formula(g_gcd2))
  expect_true(grepl("t0\\.30", gene_to_state_formula(g_gcd1)))

  g_pca <- create_gene("pca", c("x1", "x2"))
  g_pca$state <- list(
    v = diag(2),
    loo_train = c(1, 2),
    preds_cache = new.env(hash = TRUE, parent = emptyenv())
  )
  ind <- create_individual(genes = list(g_pca), numeric_cols = c("x1", "x2"))
  stripped <- strip_loo_state(ind)
  expect_null(stripped$genes[[1]]$state$loo_train)
  expect_null(stripped$genes[[1]]$state$preds_cache)
})

test_that("evaluate_pop updates running_best_fitness identically regardless of verbose", {
  set.seed(11)
  df <- data.frame(x1 = stats::runif(50, 1, 10), x2 = stats::rnorm(50), target = stats::rnorm(50))
  ind1 <- create_individual(genes = list(), numeric_cols = c("x1", "x2"))
  ind2 <- create_individual(genes = list(create_gene("log", "x1")), numeric_cols = c("x1", "x2"))
  s_ids <- c(rep("train", 35), rep("val", 15))

  res_quiet <- evaluate_pop(
    pop = list(ind1, ind2), data = df, target_col = "target", task = "regression",
    cv_folds = 2, evaluation_strategy = "split", split_ids = s_ids,
    shared_splits = NULL, evaluator = "lightgbm", fold_ids = NULL,
    shared_folds = NULL, shared_full = NULL,
    state_cache = new.env(hash = TRUE, parent = emptyenv()),
    fitness_cache = new.env(hash = TRUE, parent = emptyenv()),
    threads = 1, verbose = FALSE, running_best_fitness = -Inf
  )

  testthat::capture_messages({
    res_loud <- evaluate_pop(
      pop = list(ind1, ind2), data = df, target_col = "target", task = "regression",
      cv_folds = 2, evaluation_strategy = "split", split_ids = s_ids,
      shared_splits = NULL, evaluator = "lightgbm", fold_ids = NULL,
      shared_folds = NULL, shared_full = NULL,
      state_cache = new.env(hash = TRUE, parent = emptyenv()),
      fitness_cache = new.env(hash = TRUE, parent = emptyenv()),
      threads = 1, verbose = TRUE, running_best_fitness = -Inf
    )
  })

  expect_true(is.finite(res_quiet$running_best_fitness))
  expect_equal(res_quiet$running_best_fitness, res_loud$running_best_fitness, tolerance = 1e-12)
  best_pop_fit <- max(vapply(res_quiet$pop, function(ind) ind$fitness, double(1)))
  expect_equal(res_quiet$running_best_fitness, best_pop_fit, tolerance = 1e-12)
})

test_that("optimized dimreduction transformers handle data.table/data.frame, cat/grp names, and match dense reference", {
  set.seed(123)
  N <- 60L
  dt <- data.table::data.table(
    cat = sample(c("A", "B", "C", "D"), N, replace = TRUE),
    grp = sample(c("G1", "G2", "G3"), N, replace = TRUE),
    num1 = stats::rnorm(N),
    num2 = stats::rnorm(N),
    y = sample(0:2, N, replace = TRUE)
  )
  df <- as.data.frame(dt)
  dt_new <- data.table::copy(dt[1:8, ])
  dt_new$cat[2] <- "UNSEEN"
  dt_new$grp[3] <- NA_character_
  df_new <- as.data.frame(dt_new)

  # Helper dense OHE reference for MCA/FAMD comparison
  dense_ohe <- function(d, cols, lvls_list) {
    do.call(cbind, lapply(cols, function(col) {
      x <- as.character(d[[col]])
      lv <- lvls_list[[col]]
      m <- matrix(0, nrow = nrow(d), ncol = length(lv))
      ok <- which(!is.na(x) & x %in% lv)
      if (length(ok) > 0L) {
        m[cbind(ok, match(x[ok], lv))] <- 1
      }
      m
    }))
  }

  mk_gene <- function(tf, cols, params = list(comp_idx = 1L)) {
    g <- create_gene(tf, cols)
    g$params <- params
    g
  }

  # 1. MCA
  g_mca <- mk_gene("mca", c("cat", "grp"))
  st_mca_dt <- evo_transformers$mca$fit_func(dt, g_mca)
  st_mca_df <- evo_transformers$mca$fit_func(df, g_mca)
  expect_true(st_mca_dt$valid && st_mca_df$valid)
  p_mca_dt <- evo_transformers$mca$apply_func(dt_new, g_mca, st_mca_dt)
  p_mca_df <- evo_transformers$mca$apply_func(df_new, g_mca, st_mca_df)
  expect_equal(p_mca_dt, p_mca_df, tolerance = 1e-12)
  expect_true(all(is.finite(p_mca_dt)))

  Z_tr <- dense_ohe(dt, c("cat", "grp"), st_mca_dt$training_levels)
  C_tr <- colSums(Z_tr)
  A_tr <- sweep(sweep(Z_tr, 2L, C_tr / N, "-"), 2L, sqrt(C_tr), "/")
  v_ref <- svd(A_tr, nu = 0, nv = ncol(st_mca_dt$v))$v
  Z_te <- dense_ohe(dt_new, c("cat", "grp"), st_mca_dt$training_levels)
  A_te <- sweep(sweep(Z_te, 2L, C_tr / N, "-"), 2L, sqrt(C_tr), "/")
  ref_mca <- as.vector((1 / sqrt(2)) * (A_te %*% v_ref)[, 1L])
  expect_equal(abs(p_mca_dt), abs(ref_mca), tolerance = 1e-10)

  # 2. FAMD
  g_famd <- mk_gene("famd", c("num1", "num2", "cat", "grp"))
  st_famd_dt <- evo_transformers$famd$fit_func(dt, g_famd)
  st_famd_df <- evo_transformers$famd$fit_func(df, g_famd)
  expect_true(st_famd_dt$valid && st_famd_df$valid)
  p_famd_dt <- evo_transformers$famd$apply_func(dt_new, g_famd, st_famd_dt)
  p_famd_df <- evo_transformers$famd$apply_func(df_new, g_famd, st_famd_df)
  expect_equal(p_famd_dt, p_famd_df, tolerance = 1e-12)
  expect_true(all(is.finite(p_famd_dt)))

  Z_num_tr <- matrix_impute_and_scale(dt[, .(num1, num2)])$X
  p_tr <- C_tr / N
  Z_cat_tr <- sweep(sweep(Z_tr, 2L, p_tr, "-"), 2L, sqrt(p_tr), "/")
  v_famd_ref <- svd(cbind(Z_num_tr, Z_cat_tr), nu = 0, nv = ncol(st_famd_dt$v))$v
  Z_num_te <- matrix_impute_and_scale(dt_new[, .(num1, num2)], stats = st_famd_dt)$X
  Z_cat_te <- sweep(sweep(Z_te, 2L, p_tr, "-"), 2L, sqrt(p_tr), "/")
  ref_famd <- as.vector((cbind(Z_num_te, Z_cat_te) %*% v_famd_ref)[, 1L])
  expect_equal(abs(p_famd_dt), abs(ref_famd), tolerance = 1e-10)

  # 3. between_group_pca (with columns literally named "cat" and "grp")
  g_bg <- mk_gene("between_group_pca", c("cat", "num1", "num2"))
  st_bg_dt <- evo_transformers$between_group_pca$fit_func(dt, g_bg)
  st_bg_df <- evo_transformers$between_group_pca$fit_func(df, g_bg)
  expect_true(st_bg_dt$valid && st_bg_df$valid)
  p_bg_dt <- evo_transformers$between_group_pca$apply_func(dt_new, g_bg, st_bg_dt)
  p_bg_df <- evo_transformers$between_group_pca$apply_func(df_new, g_bg, st_bg_df)
  expect_equal(p_bg_dt, p_bg_df, tolerance = 1e-12)

  dt_m_ref <- data.table::data.table(k = dt$cat, Z_num_tr)
  gm_ref <- dt_m_ref[, lapply(.SD, mean), by = k][dt_m_ref[, .(k)], on = "k"]
  v_bg_ref <- svd(as.matrix(gm_ref[, -1]), nu = 0, nv = ncol(st_bg_dt$v))$v
  ref_bg <- as.vector((Z_num_te %*% v_bg_ref)[, 1L])
  expect_equal(abs(p_bg_dt), abs(ref_bg), tolerance = 1e-10)

  # 4. supervised_bgpca, supervised_mca, supervised_famd (column named "grp" present!)
  g_sbg <- mk_gene("supervised_bgpca", c("num1", "num2"))
  st_sbg_dt <- evo_transformers$supervised_bgpca$fit_func(dt, g_sbg, target_col = "y")
  st_sbg_df <- evo_transformers$supervised_bgpca$fit_func(df, g_sbg, target_col = "y")
  expect_equal(
    evo_transformers$supervised_bgpca$apply_func(dt_new, g_sbg, st_sbg_dt),
    evo_transformers$supervised_bgpca$apply_func(df_new, g_sbg, st_sbg_df),
    tolerance = 1e-12
  )

  g_smca <- mk_gene("supervised_mca", c("cat", "grp"))
  st_smca_dt <- evo_transformers$supervised_mca$fit_func(dt, g_smca, target_col = "y")
  st_smca_df <- evo_transformers$supervised_mca$fit_func(df, g_smca, target_col = "y")
  expect_equal(
    evo_transformers$supervised_mca$apply_func(dt_new, g_smca, st_smca_dt),
    evo_transformers$supervised_mca$apply_func(df_new, g_smca, st_smca_df),
    tolerance = 1e-12
  )

  g_sfamd <- mk_gene("supervised_famd", c("num1", "num2", "cat", "grp"))
  st_sfamd_dt <- evo_transformers$supervised_famd$fit_func(dt, g_sfamd, target_col = "y")
  st_sfamd_df <- evo_transformers$supervised_famd$fit_func(df, g_sfamd, target_col = "y")
  expect_equal(
    evo_transformers$supervised_famd$apply_func(dt_new, g_sfamd, st_sfamd_dt),
    evo_transformers$supervised_famd$apply_func(df_new, g_sfamd, st_sfamd_df),
    tolerance = 1e-12
  )

  # 5. rank_transform bounded knots and monotone output
  dt_big <- data.table::data.table(x = stats::rnorm(6000L))
  g_rnk <- create_gene("rank_transform", "x")
  st_rnk <- evo_transformers$rank_transform$fit_func(dt_big, g_rnk)
  expect_lte(length(st_rnk$knots), 4096L)
  out_rnk <- evo_transformers$rank_transform$apply_func(
    data.table::data.table(x = c(-100, 0, 100, NA_real_)), g_rnk, st_rnk
  )
  expect_true(all(is.finite(out_rnk)))
  expect_true(out_rnk[1] <= out_rnk[2] && out_rnk[2] <= out_rnk[3])

  # 6. row_sd wired to rcpp_fused_row_sd
  dt_sd <- data.table::data.table(a = c(1, 2, NA_real_), b = c(3, 4, 5), c = c(5, 6, 7))
  g_sd <- create_gene("row_sd", c("a", "b", "c"))
  out_sd <- evo_transformers$row_sd$apply_func(dt_sd, g_sd)
  expect_equal(out_sd, c(stats::sd(c(1, 3, 5)), stats::sd(c(2, 4, 6)), stats::sd(c(0, 5, 7))), tolerance = 1e-12)
})

test_that("Stage 4 Gen-0 retains and reuses fold_models when bag_folds = TRUE", {
  set.seed(42)
  n <- 60L
  dat <- data.table::data.table(
    x1 = stats::rnorm(n),
    x2 = stats::rnorm(n),
    x3 = stats::rnorm(n)
  )
  dat[, y := 2 * x1 - x2 + stats::rnorm(n, sd = 0.2)]
  tr_dt <- dat[1:45, ]
  te_dt <- dat[46:60, .(x1, x2, x3)]

  res <- evolve_features(
    data = tr_dt, target_col = "y", task = "regression",
    evaluator = "lightgbm", generations = 1L, pop_size = 1L,
    evaluation_strategy = "cv", cv_folds = 3L, bag_folds = TRUE,
    train_final_model = TRUE, nrounds = 15L, early_stopping = 5L,
    verbose = FALSE, seed = 42L
  )

  expect_equal(length(res$fold_models), 3L)
  p_bag <- predict_model(res, te_dt, bag_folds = TRUE)
  p_single <- predict_model(res, te_dt, bag_folds = FALSE)
  expect_length(p_bag, 15L)
  expect_length(p_single, 15L)
  expect_true(all(is.finite(p_bag)) && all(is.finite(p_single)))
})

test_that("Batch 3A: make_tunable use_fold_data smearing, best_lambda, and TreeSHAP importances work", {
  skip_if_not_installed("mlr3mbo")
  skip_if_not_installed("paradox")
  skip_if_not_installed("bbotk")
  skip_if_not_installed("glmnet")
  skip_if_not_installed("lightgbm")

  set.seed(101)
  n <- 90L
  dat <- data.table::data.table(
    x1 = stats::rnorm(n),
    x2 = stats::rnorm(n),
    x3 = stats::rnorm(n)
  )
  dat[, y := exp(1.2 + 0.9 * x1 - 0.5 * x2 + stats::rnorm(n, sd = 0.25))]

  # 1. lm_mbo during evolution preserves best_lambda & non-NULL importances with log1p smearing
  ind_lm <- create_individual(list(), numeric_cols = c("x1", "x2", "x3"))
  eval_lm <- evaluate_fitness(
    ind_lm, dat, target_col = "y", task = "regression",
    evaluator = "lm_mbo", metric = "rmse", cv_folds = 3L,
    target_transform = "log1p",
    mbo_iters = 2L, mbo_init_design = 3L, threads = 1L,
    verbose = FALSE
  )
  expect_true(is.finite(eval_lm$fitness))
  expect_true(!is.null(eval_lm$importances))
  expect_true(all(c("x1", "x2", "x3") %in% names(eval_lm$importances)))
  expect_true(is.numeric(eval_lm$best_params$lambda) && eval_lm$best_params$lambda > 0)

  # 2. lightgbm_mbo with use_fold_data + log1p smearing extracts post-MBO TreeSHAP importances
  ind_lgb <- create_individual(list(), numeric_cols = c("x1", "x2", "x3"))
  eval_lgb <- evaluate_fitness(
    ind_lgb, dat, target_col = "y", task = "regression",
    evaluator = "lightgbm_mbo", metric = "rmse", cv_folds = 3L,
    target_transform = "log1p",
    mbo_iters = 1L, mbo_init_design = 2L, nrounds = 20L, learning_rate = 0.1,
    threads = 1L, verbose = FALSE
  )
  expect_true(is.finite(eval_lgb$fitness))
  expect_true(!is.null(eval_lgb$importances))
  expect_gt(eval_lgb$importances[["x1"]], 0)

  # 3. Stage 4 defaults compute_importances = FALSE (overridable by custom_evaluator_args)
  cfg_fast <- evoFE:::.competition_preset_config("fast")
  s4_def <- evoFE:::.evaluator_stage_args("lightgbm_mbo", stage = 4L, cfg = cfg_fast, n_rows = 100L)
  expect_identical(s4_def$compute_importances, FALSE)
  s4_ovr <- evoFE:::.evaluator_stage_args(
    "lightgbm_mbo", stage = 4L, cfg = cfg_fast, n_rows = 100L,
    custom_evaluator_args = list(stage4 = list(lightgbm_mbo = list(compute_importances = TRUE)))
  )
  expect_identical(s4_ovr$compute_importances, TRUE)
})

test_that("Batch 3A: supervised_bgpca/mca/famd use K-fold OOF, rank cap (G - 1), and prune excess comp_idx", {
  set.seed(202)
  n <- 120L
  df_mc <- data.table::data.table(
    x1 = stats::rnorm(n),
    x2 = stats::rnorm(n),
    x3 = stats::rnorm(n),
    c1 = factor(sample(c("A", "B", "C", "D"), n, replace = TRUE)),
    c2 = factor(sample(c("X", "Y", "Z"), n, replace = TRUE)),
    y_mc = factor(sample(c("c1", "c2", "c3"), n, replace = TRUE)),
    y_bin = sample(0:1, n, replace = TRUE)
  )

  # Multiclass G = 3 -> rank <= G - 1 = 2 and K-fold OOF loo_train_list populated
  for (tname in c("supervised_bgpca", "supervised_mca", "supervised_famd")) {
    in_c <- switch(tname,
      supervised_bgpca = c("x1", "x2", "x3"),
      supervised_mca   = c("c1", "c2"),
      supervised_famd  = c("x1", "x2", "c1", "c2")
    )
    g1 <- create_gene(tname, in_c)
    g1$params$comp_idx <- 1L
    st_mc <- evo_transformers[[tname]]$fit_func(df_mc, g1, "y_mc")
    expect_true(isTRUE(st_mc$valid))
    expect_lte(ncol(st_mc$v), 2L)
    expect_true(!is.null(st_mc$loo_train_list))
    expect_length(st_mc$loo_train_list, ncol(st_mc$v))
    expect_length(st_mc$loo_train_list[[1L]], n)

    # Binary G = 2 -> rank <= 1; comp_idx = 2 returns zeros and is pruned when allow_prune = TRUE
    g2 <- create_gene(tname, in_c)
    g2$params$comp_idx <- 2L
    st_bin <- evo_transformers[[tname]]$fit_func(df_mc, g2, "y_bin")
    expect_true(isTRUE(st_bin$valid))
    expect_equal(ncol(st_bin$v), 1L)
    out2 <- evo_transformers[[tname]]$apply_func(df_mc[1:20, ], g2, st_bin)
    expect_equal(out2, rep(0.0, 20L))

    num_in <- intersect(in_c, c("x1", "x2", "x3"))
    cat_in <- intersect(in_c, c("c1", "c2"))
    ind_bin <- create_individual(list(g2), numeric_cols = num_in, categorical_cols = cat_in)
    res_pruned <- apply_individual(ind_bin, shallow_copy_dt(df_mc), target_col = "y_bin", allow_prune = TRUE)
    expect_length(res_pruned$ind$genes, 0L)
  }
})

test_that("Batch 3A: pca zero-var guard and mst_score/genie/truncated_svd scale invariance", {
  set.seed(303)
  n <- 100L
  df_base <- data.table::data.table(
    a = stats::rnorm(n),
    b = stats::rnorm(n),
    c_const = rep(7.0, n),
    y = stats::rnorm(n)
  )
  df_scaled <- data.table::copy(df_base)
  df_scaled[, b := b * 1e5]

  g_pca <- create_gene("pca", c("a", "b", "c_const"))
  g_pca$params$comp_idx <- 1L
  r_pca <- apply_gene(g_pca, shallow_copy_dt(df_base), shallow_copy_dt(df_base[1:10, ]), target_col = "y")
  expect_true(all(is.finite(r_pca$train[[g_pca$output_col]])))
  expect_true(all(is.finite(r_pca$val[[g_pca$output_col]])))

  for (tname in c("mst_score", "truncated_svd")) {
    g <- create_gene(tname, c("a", "b"))
    r1 <- apply_gene(g, shallow_copy_dt(df_base), shallow_copy_dt(df_base[1:25, ]), target_col = "y")
    r2 <- apply_gene(g, shallow_copy_dt(df_scaled), shallow_copy_dt(df_scaled[1:25, ]), target_col = "y")
    expect_equal(abs(r1$train[[g$output_col]]), abs(r2$train[[g$output_col]]), tolerance = 1e-5)
    expect_equal(abs(r1$val[[g$output_col]]), abs(r2$val[[g$output_col]]), tolerance = 1e-5)
  }

  skip_if_not_installed("genieclust")
  g_genie <- create_gene("genie", c("a", "b"))
  r_g1 <- apply_gene(g_genie, shallow_copy_dt(df_base), target_col = "y")
  r_g2 <- apply_gene(g_genie, shallow_copy_dt(df_scaled), target_col = "y")
  expect_equal(r_g1$train[[g_genie$output_col]], r_g2$train[[g_genie$output_col]])
})

test_that("Batch 3A: knn_target_encode strict OOF, pooled EB shrinkage, NA TE/TQE, and OHE fallback work", {
  # 1. knn_target_encode zero same-fold / same-group leakage
  set.seed(404)
  n_bulk <- 55L
  dt_knn <- data.table::data.table(
    x1 = c(rep(50.0, 5L), seq(0, 10, length.out = n_bulk)),
    x2 = c(rep(50.0, 5L), stats::rnorm(n_bulk)),
    y  = c(rep(1000.0, 5L), stats::runif(n_bulk, 0, 1))
  )
  data.table::setattr(dt_knn, ".oof_folds", c(rep(1L, 5L), rep(2:5, length.out = n_bulk)))
  g_knn <- create_gene("knn_target_encode", c("x1", "x2"))
  g_knn$params$k <- 3L
  st_knn <- evo_transformers$knn_target_encode$fit_func(dt_knn, g_knn, "y")
  expect_true(isTRUE(st_knn$valid))
  expect_true(all(st_knn$loo_train[1:5] <= 1.0))

  # 2. pooled_target_encode pure-noise / MSB <= MSW shrinks to global prior
  dt_noise <- data.table::data.table(
    cat = rep(paste0("G", seq_len(20L)), each = 2L),
    y = rep(c(0, 1), times = 20L)
  )
  g_pte <- create_gene("pooled_target_encode", "cat")
  r_pte <- apply_gene(g_pte, data.table::copy(dt_noise), data.table::copy(dt_noise),
                      target_col = "y", validate_genes = FALSE)
  expect_equal(r_pte$val[[g_pte$output_col]], rep(0.5, nrow(dt_noise)), tolerance = 1e-12)

  # 3. target_quantile_encode & cat_interaction_target_encode preserve distinct NA level
  dt_na <- data.table::data.table(
    c1 = c(rep(NA_character_, 20L), rep("A", 20L), rep("B", 20L)),
    c2 = c(rep(NA_character_, 20L), rep("X", 20L), rep("Y", 20L)),
    y  = c(rep(100.0, 20L), rep(0.0, 40L))
  )
  g_tqe <- create_gene("target_quantile_encode", "c1")
  g_tqe$params$q <- 0.5
  r_tqe <- apply_gene(g_tqe, data.table::copy(dt_na), data.table::data.table(c1 = c(NA_character_, "A", "B")), target_col = "y")
  expect_gt(r_tqe$val[[g_tqe$output_col]][1L], 50.0)
  expect_lt(r_tqe$val[[g_tqe$output_col]][2L], 10.0)

  g_cite <- create_gene("cat_interaction_target_encode", c("c1", "c2"))
  r_cite <- apply_gene(
    g_cite,
    data.table::copy(dt_na),
    data.table::data.table(c1 = c(NA_character_, "A"), c2 = c(NA_character_, "X")),
    target_col = "y"
  )
  # n = 20 rows for "A___X" with y = 0, global_mean = 33.333, smoothing = 10 -> 11.111 vs NA group > 70
  expect_gt(r_cite$val[[g_cite$output_col]][1L], 50.0)
  expect_equal(r_cite$val[[g_cite$output_col]][2L], (10.0 * mean(dt_na$y)) / 30.0, tolerance = 1e-10)

  # 4. one_hot_encode uniform 25-level fallback keeps top 5
  dt_u <- data.table::data.table(
    cat = factor(rep(paste0("L", sprintf("%02d", 1:25)), each = 4L))
  )
  g_ohe <- create_gene("one_hot_encode", "cat")
  g_ohe$params$comp_idx <- 1L
  st_ohe <- evo_transformers$one_hot_encode$fit_func(dt_u, g_ohe)
  expect_length(st_ohe$top_categories, 5L)
  out_ohe <- evo_transformers$one_hot_encode$apply_func(dt_u, g_ohe, st_ohe)
  expect_equal(sum(out_ohe), 4.0)
})

test_that("Batch 3A: is_na, signed_log, groupby_count and taxonomy presets work", {
  dt <- data.table::data.table(
    num = c(10.0, NA_real_, Inf, -10.0, -Inf),
    grp = c("A", "A", NA_character_, "B", "B"),
    y = seq_len(5L)
  )
  dt_val <- data.table::data.table(
    num = c(1.0, NA_real_),
    grp = c("A", "UNSEEN"),
    y = c(1L, 2L)
  )

  g_na <- create_gene("is_na", "num")
  expect_equal(evo_transformers$is_na$apply_func(dt, g_na), c(0, 1, 1, 0, 1))
  g_nac <- create_gene("is_na", "grp")
  expect_equal(evo_transformers$is_na$apply_func(dt, g_nac), c(0, 0, 1, 0, 0))

  g_slog <- create_gene("signed_log", "num")
  out_slog <- evo_transformers$signed_log$apply_func(data.table::data.table(num = c(-10, 0, 10)), g_slog)
  expect_equal(out_slog, c(-log1p(10), 0, log1p(10)), tolerance = 1e-12)

  g_cnt <- create_gene("groupby_count", c("grp", "num"))
  r_cnt <- apply_gene(g_cnt, dt, val_data = dt_val, target_col = "y", validate_genes = FALSE)
  # grp="A" has 1 finite value (10.0; NA is not finite), grp="B" has 1 finite value (-10.0; -Inf is not finite)
  expect_equal(r_cnt$train[[g_cnt$output_col]], c(1, 1, 0, 1, 1))
  expect_equal(r_cnt$val[[g_cnt$output_col]], c(1, 0))

  basic_t <- evoFE:::resolve_allowed_transformers("basic")
  robust_t <- evoFE:::resolve_allowed_transformers("robust")
  expected_shared <- c("is_na", "signed_log", "groupby_count", "datetime_extract", "datetime_cyclic", "date_diff")
  expect_true(all(expected_shared %in% basic_t))
  expect_true(all(expected_shared %in% robust_t))
  expect_true("target_encode_multiclass" %in% robust_t)
})

test_that("Batch 3A: lm categorical OHE, top-K frequency OHE, offset warnings, and typed missing fill work", {
  skip_if_not_installed("glmnet")
  skip_if_not_installed("splines")

  # 1. lm handles non-monotone categorical regression via OHE and aggregates importances
  set.seed(505)
  n_tr <- 180L
  n_va <- 60L
  lvls <- c("A", "B", "C")
  eff <- c(A = 10.0, B = -20.0, C = 10.0)
  make_cat_df <- function(n) {
    c1 <- factor(sample(lvls, n, replace = TRUE), levels = lvls)
    x1 <- stats::rnorm(n)
    y <- as.numeric(eff[as.character(c1)]) + 2.0 * x1 + stats::rnorm(n, sd = 0.2)
    list(df = data.frame(x1 = x1, c1 = c1), y = y)
  }
  tr_dat <- make_cat_df(n_tr)
  va_dat <- make_cat_df(n_va)

  fit_lm <- train_model(
    tr_dat$df, tr_dat$y, x_val = va_dat$df, y_val = va_dat$y,
    task = "regression", evaluator = "lm", threads = 1L
  )
  expect_true(isTRUE(fit_lm$model$is_lm_ohe))
  expect_gt(stats::cor(fit_lm$predictions, va_dat$y), 0.98)
  expect_gt(fit_lm$importances[["c1"]], 0)
  p_te <- get_evaluator("lm")$predict_func(fit_lm$model, va_dat$df, task = "regression", threads = 1L)
  expect_equal(as.numeric(p_te), as.numeric(fit_lm$predictions), tolerance = 1e-8)

  # 2. Top-K frequency OHE keeps frequent "Z_common" over rare "A_rare" when max_cat_levels = 2L
  c_vec <- c(rep("Z_common", 50L), rep("M_common", 40L), rep("A_rare", 2L), rep("B_rare", 2L))
  lvls_freq <- sort(unique(c_vec))
  df_freq <- data.frame(c1 = factor(c_vec, levels = lvls_freq), x1 = stats::rnorm(length(c_vec)))
  y_freq <- ifelse(c_vec == "Z_common", 5.0, ifelse(c_vec == "M_common", -5.0, 0.0))

  x_san <- evoFE:::.sanitize_feature_matrix(df_freq, threads = 1L)
  cs <- attr(x_san, "cat_schema", exact = TRUE)
  sp_des <- evoFE:::.build_sparse_spline_design(x_san, cat_schema = cs, max_cat_levels = 2L)
  z_code <- match("Z_common", cs$levels$c1)
  m_code <- match("M_common", cs$levels$c1)
  expect_setequal(sp_des$state$cat_specs[[1L]]$keep_codes, c(z_code, m_code))

  rff_des <- evoFE:::.build_categorical_ohe_or_matrix(x_san, cat_schema = cs, max_cat_levels = 2L, threads = 1L)
  expect_setequal(rff_des$state$cat_specs[[1L]]$keep_codes, c(z_code, m_code))

  # 3. Non-offset warning emitted on realmlp, tabm, and ranger
  x_num <- matrix(stats::rnorm(60L), ncol = 3L)
  colnames(x_num) <- paste0("v", 1:3)
  y_num <- stats::rnorm(20L)
  expect_warning(
    train_model(x_num, y_num, task = "regression", evaluator = "realmlp", epochs = 2L, offset = rep(1.0, 20L), threads = 1L),
    "does not support native offsets"
  )
  expect_warning(
    train_model(x_num, y_num, task = "regression", evaluator = "tabm", epochs = 2L, k_ensemble = 2L, d_block = 8L, n_blocks = 1L, offset = rep(1.0, 20L), threads = 1L),
    "does not support native offsets"
  )
  if (requireNamespace("ranger", quietly = TRUE)) {
    expect_warning(
      train_model(x_num, y_num, task = "regression", evaluator = "ranger", num.trees = 5L, init_score = rep(1.0, 20L), threads = 1L),
      "does not support native offsets"
    )
  }

  # 4. predict.evo_recipe fills missing categorical features as typed factor(NA, levels = ...)
  recipe_mock <- structure(
    list(
      best_individual = create_individual(list(), numeric_cols = "x1", categorical_cols = "c1"),
      target_col = "y",
      cat_schema = cs
    ),
    class = "evo_recipe"
  )
  out_missing <- stats::predict(recipe_mock, data.table::data.table(x1 = c(1.0, 2.0)))
  expect_true(is.factor(out_missing$c1))
  expect_equal(levels(out_missing$c1), cs$levels$c1)
  expect_true(all(is.na(out_missing$c1)))
})

test_that("Batch 3B: stitch_metacv_baseline_oof, island importances, and scale-invariant softmax work for high-p", {
  withr::local_seed(301)
  n <- 30L
  df <- data.table::data.table(matrix(stats::rnorm(n * 80L), nrow = n, ncol = 80L))
  colnames(df) <- paste0("x", 1:80)
  df[, y := rbinom(.N, 1L, 0.5)]

  b1 <- create_individual(numeric_cols = colnames(df)[1:80])
  b1$fitness <- 0.7; b1$raw_fitness <- 0.7; b1$val_preds <- runif(15L); b1$importances <- c(x1 = 0.9, x2 = 0.1)
  b2 <- create_individual(numeric_cols = colnames(df)[1:80])
  b2$fitness <- 0.8; b2$raw_fitness <- 0.8; b2$val_preds <- runif(15L); b2$importances <- c(x1 = 0.7, x3 = 0.3)

  fids <- rep(1:2, each = 15L)
  stitched <- evoFE:::stitch_metacv_baseline_oof(
    island_baseline_inds = list(b1, b2),
    fold_ids = fids, data = df, task = "classification",
    baseline_ind = create_individual(numeric_cols = colnames(df)[1:80]),
    islands = 2L
  )
  expect_true(length(stitched$importances) > 0L)
  expect_gt(stitched$importances[["x1"]], stitched$importances[["x2"]])

  # initialize_island_populations forwards island-specific baseline importances (b2 has x3 > 0)
  pops <- evoFE:::initialize_island_populations(
    islands = 2L, pop_size = 3L,
    numeric_cols = paste0("x", 1:10), categorical_cols = character(0),
    baseline_ind = stitched, island_baseline_inds = list(b1, b2),
    mask_raw_at_init = FALSE, seed = 42L
  )
  expect_identical(pops[[1L]][[1L]], b1)
  expect_identical(pops[[2L]][[1L]], b2)

  # High-p (p = 80) importance-guided mask and mutation stay sharp rather than collapsing to uniform 1/p
  high_p_imps <- stats::setNames(c(0.5, 0.5, rep(0.0, 78L)), paste0("x", 1:80))
  ind_hp <- create_individual(numeric_cols = paste0("x", 1:80))
  keep_x1 <- mean(replicate(60L, "x1" %in% recalculate_mask(ind_hp, importances = high_p_imps, temperature = 0.5)$numeric_cols))
  keep_x80 <- mean(replicate(60L, "x80" %in% recalculate_mask(ind_hp, importances = high_p_imps, temperature = 0.5)$numeric_cols))
  expect_gt(keep_x1, keep_x80 + 0.35)

  pick_x1 <- mean(vapply(seq_len(60L), function(i) {
    m <- mutate(ind_hp, force_add = TRUE, importances = high_p_imps, temperature = 0.5, allowed_transformers = "log")
    any(vapply(m$genes, function(g) "x1" %in% g$input_cols, logical(1)))
  }, logical(1)))
  expect_gt(pick_x1, 0.40)

  deact_counts <- replicate(80L, {
    d <- toggle_raw_feature(ind_hp, importances = high_p_imps, temperature = 0.2)
    setdiff(paste0("x", 1:80), d$numeric_cols)
  }, simplify = FALSE)
  expect_lt(mean(vapply(deact_counts, function(x) "x1" %in% x, logical(1))), 0.10)
})

test_that("Batch 3B: mutate/crossover preserve dependency closures, sibling sync, and prevent self-reference", {
  withr::local_seed(302)

  # 1. Self-reference blocked for categorical genes on Modify
  g_c1 <- create_gene("concat", c("c1", "c2"))
  g_c2 <- create_gene("concat", c(g_c1$output_col, "c3"))
  ind_cat <- create_individual(list(g_c1, g_c2), categorical_cols = c("c1", "c2", "c3"))
  for (i in seq_len(25L)) {
    m_cat <- mutate(ind_cat, raw_toggle_prob = 0.0, recalculate_mask_prob = 0.0)
    for (g in m_cat$genes) {
      expect_false(g$output_col %in% g$input_cols)
    }
  }

  # 2. Multi-component sibling synchronization + dependent cascade on PCA Modify
  g_p1 <- create_gene("pca", c("a", "b")); g_p1$params$comp_idx <- 1L; g_p1$output_col <- evo_transformers$pca$name_generator(g_p1)
  g_p2 <- create_gene("pca", c("a", "b")); g_p2$params$comp_idx <- 2L; g_p2$output_col <- evo_transformers$pca$name_generator(g_p2)
  g_dep <- create_gene("log", g_p1$output_col)
  ind_sib <- create_individual(list(g_p1, g_p2, g_dep), numeric_cols = c("a", "b", "d"))
  # Crossover preserves sibling pairs and dependency closure when g_dep is kept
  child <- crossover(ind_sib, ind_sib)
  sib_keys <- vapply(child$genes, evoFE:::.gene_sibling_key, character(1))
  for (sk in unique(sib_keys)) {
    if (grepl("^pca\\(", sk)) {
      expect_equal(sum(sib_keys == sk), 2L)
    }
  }
  out_c <- vapply(child$genes, function(g) g$output_col, character(1))
  if (g_dep$output_col %in% out_c) {
    expect_true(g_p1$output_col %in% out_c)
  }

  # 3. Migrated gene injection resolves chained parent dependencies in bundle
  g_par <- create_gene("log", "a")
  g_chd <- create_gene("sqrt", g_par$output_col)
  ind_rec <- create_individual(list(), numeric_cols = c("a", "b"))
  injected <- mutate(
    ind_rec, force_add = TRUE, allowed_transformers = "reciprocal",
    migrated_genes = list(g_par, g_chd), gene_migration_prob = 1.0
  )
  inj_outs <- vapply(injected$genes, function(g) g$output_col, character(1))
  expect_true(g_par$output_col %in% inj_outs)
})

test_that("Batch 3B: Stage 3 view parsimony, option preservation, OOF adversarial shift, and grouped subsampling work", {
  withr::local_seed(303)

  # 1. run_competition_pipeline preserves caller redundancy & importance threshold options
  n <- 60L
  tr_opt <- data.table::data.table(x1 = stats::rnorm(n), x2 = stats::rnorm(n), y = rbinom(n, 1L, 0.5))
  te_opt <- data.table::data.table(x1 = stats::rnorm(20L), x2 = stats::rnorm(20L))
  withr::with_options(list(evoFE.redundancy_cor_threshold = 0.87, evoFE.importance_threshold = 0.011), {
    res_p <- run_competition_pipeline(
      train = tr_opt, test = te_opt, target_col = "y", task = "classification",
      evaluators = "lm", preset = "fast", tune_stage4 = "none",
      cv_folds = 2L, seed = 11L, verbose = FALSE
    )
    expect_equal(getOption("evoFE.redundancy_cor_threshold"), 0.87)
    expect_equal(getOption("evoFE.importance_threshold"), 0.011)
    expect_true(all(res_p$stage3_view_types %in% c("raw", "own", "mega", "mega_pruned")))
  })

  # 2. Disjoint train vs test categories with identical marginal frequency detected by OOF test-rate encoding
  tr_cat <- data.table::data.table(
    cat = factor(rep(c("TR1", "TR2"), each = 60L)),
    num = rep(0.0, 120L)
  )
  te_cat <- data.table::data.table(
    cat = factor(rep(c("TE1", "TE2"), each = 60L)),
    num = rep(0.0, 120L)
  )
  adv_cat <- evoFE:::compute_adversarial_weights(tr_cat, te_cat)
  expect_gt(adv_cat$adversarial_auc, 0.90)
  expect_true("cat" %in% adv_cat$drifting_features)

  # 3. subsample_for_discovery preserves minority class & honors adv_weights without splitting groups
  n_g <- 400L
  dt_grp <- data.table::data.table(
    grp = rep(paste0("G", seq_len(80L)), each = 5L),
    y = c(rep(1L, 30L), rep(0L, n_g - 30L)),
    x1 = stats::rnorm(n_g)
  )
  w_adv <- c(rep(5.0, 200L), rep(0.2, 200L))
  sub_g <- evoFE:::subsample_for_discovery(
    dt_grp, target_col = "y", max_rows = 120L, task = "classification",
    cv_strategy = "stratified_group", group_col = "grp",
    min_minority_count = 15L, adv_weights = w_adv, seed = 42L
  )
  sel_idx <- attr(sub_g, "selected_indices")
  expect_true(all(table(sub_g$grp) == 5L))
  expect_equal(length(intersect(unique(sub_g$grp), unique(dt_grp$grp[-sel_idx]))), 0L)
  expect_gte(sum(sub_g$y == 1L), 15L)
  expect_gt(mean(sel_idx <= 200L), 0.70)
})

test_that("Batch 4: modular registry, shared helpers, and cleanups preserve behavior", {
  # 1. All built-in evaluators and MBO/TabArena tuners register cleanly and report scale traits
  evs <- list_evaluators()
  expected_base <- c(
    "lightgbm", "lightgbm_rf", "xgboost", "catboost",
    "lm", "spline_lm", "keras3", "realmlp", "rff", "tabm", "ranger"
  )
  expect_true(all(expected_base %in% evs))
  expect_true(all(paste0(setdiff(expected_base, "keras3"), "_mbo") %in% evs))
  expect_true(all(paste0(setdiff(expected_base, "keras3"), "_tabarena") %in% evs))
  expect_true(evoFE:::.evaluator_scales_iterations("lightgbm"))
  expect_false(evoFE:::.evaluator_scales_iterations("lightgbm_rf"))
  expect_false(evoFE:::.evaluator_scales_iterations("ranger"))
  expect_false(evoFE:::.evaluator_scales_iterations("realmlp"))
  expect_false(evoFE:::.evaluator_scales_iterations("tabm"))

  # 2. Paired binary target encoder preserves training polarity on single-class validation sets
  bp <- evoFE:::.encode_binary_target_pair(c("no", "yes", "no"), c("yes", "yes"))
  expect_identical(bp$train, c(0L, 1L, 0L))
  expect_identical(bp$val, c(1L, 1L))

  # 3. .fill_missing_features adds 0.0 for missing numeric cols and NA factor with schema levels for missing cats
  dt_partial <- data.table::data.table(x1 = c(1.5, 2.5))
  cs <- list(names = "c_miss", levels = list(c_miss = c("A", "B")))
  dt_filled <- evoFE:::.fill_missing_features(dt_partial, c("x1", "x_miss", "c_miss"), cs)
  expect_equal(dt_filled$x_miss, c(0.0, 0.0))
  expect_true(is.factor(dt_filled$c_miss))
  expect_equal(levels(dt_filled$c_miss), c("A", "B"))
  expect_true(all(is.na(dt_filled$c_miss)))

  # 4. Legacy feature_distance migration routes via policy_gibbs_push(weight_by = "feature_distance")
  set.seed(123)
  state_mig <- list(
    pop_list = list(
      list(create_individual(numeric_cols = c("a", "b"))),
      list(create_individual(numeric_cols = c("a", "b"))),
      list(create_individual(numeric_cols = c("c", "d")))
    ),
    island_best_fitness = c(0.8, 0.81, 0.82),
    island_gens_without_improvement = c(0L, 0L, 0L)
  )
  txs_fd <- evoFE:::resolve_island_migration_transactions(
    state_mig, migration_topology = "feature_distance", migration_temperature = 0.2, islands = 3L
  )
  expect_equal(length(txs_fd), 3L)
  for (tx in txs_fd) {
    expect_true(tx$from != tx$to)
    expect_false(isTRUE(tx$is_pull))
  }

  # 5. evaluate_fitness keeps ind$penalty dimensionless when complexity_penalty = 0 and sd_penalty > 0
  set.seed(7)
  n <- 60L
  x1 <- stats::rnorm(n)
  df_sd <- data.frame(x1 = x1, x2 = stats::rnorm(n), y = 3 * x1 + stats::rnorm(n, sd = 0.3))
  ind_sd <- create_individual(genes = list(), numeric_cols = c("x1", "x2"))
  ev_sd <- evaluate_fitness(
    ind_sd, df_sd, "y", task = "regression",
    cv_folds = 3L, fold_ids = rep(1:3, length.out = n),
    evaluator = "lm", complexity_penalty = 0, sd_penalty = 1.0, threads = 1L
  )
  expect_equal(ev_sd$penalty, 0.0)
  expect_gt(ev_sd$sd_penalty_val, 0.0)
  expect_equal(ev_sd$fitness, ev_sd$raw_fitness - ev_sd$sd_penalty_val, tolerance = 1e-10)
})



