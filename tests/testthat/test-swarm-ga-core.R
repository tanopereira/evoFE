test_that("evaluate_fitness never mutates caller data.table in-place and strips LOO states", {
  set.seed(101)
  n <- 80L
  user_dt <- data.table::data.table(
    x1 = rnorm(n),
    x2 = rnorm(n),
    cat1 = factor(sample(c("a", "b", "c"), n, replace = TRUE)),
    y = rnorm(n)
  )
  orig_cols <- copy(names(user_dt))

  g_pca <- create_gene("pca", c("x1", "x2"))
  g_pca$params$comp_idx <- 1L
  g_te <- create_gene("target_encode", "cat1")
  ind <- create_individual(
    genes = list(g_pca, g_te),
    numeric_cols = c("x1", "x2"),
    categorical_cols = "cat1"
  )

  s_ids <- c(rep("train", 55L), rep("val", 25L))
  res_split <- evaluate_fitness(
    ind, data = user_dt, target_col = "y", task = "regression",
    evaluation_strategy = "split", split_ids = s_ids,
    evaluator = "lm", threads = 1L, global_unsupervised = TRUE
  )
  expect_identical(names(user_dt), orig_cols)
  expect_true(is.finite(res_split$fitness))
  for (g in res_split$genes) {
    if (is.list(g$state)) {
      expect_null(g$state$loo_train)
      expect_null(g$state$loo_train_list)
      expect_null(g$state$preds_cache)
    }
  }

  res_cv <- evaluate_fitness(
    ind, data = user_dt, target_col = "y", task = "regression",
    evaluation_strategy = "cv", cv_folds = 3L,
    evaluator = "lm", threads = 1L, global_unsupervised = TRUE
  )
  expect_identical(names(user_dt), orig_cols)
  expect_true(is.finite(res_cv$fitness))
  for (g in res_cv$genes) {
    if (is.list(g$state)) {
      expect_null(g$state$loo_train)
      expect_null(g$state$loo_train_list)
      expect_null(g$state$preds_cache)
    }
  }
})

test_that("3-way split strategy strictly isolates holdout rows from global unsupervised fits", {
  set.seed(202)
  n <- 100L
  df <- data.table::data.table(
    x1 = c(rnorm(80, mean = 0, sd = 1), rnorm(20, mean = 1000, sd = 1)),
    x2 = c(rnorm(80, mean = 0, sd = 1), rnorm(20, mean = -1000, sd = 1)),
    y = rnorm(n)
  )
  s_ids <- c(rep("train", 60L), rep("val", 20L), rep("holdout", 20L))

  seen_fit_rows <- integer(0)
  seen_max_x1 <- numeric(0)
  t_probe <- create_transformer(
    name = "test_holdout_probe",
    type = "multivariate",
    input_type = "numeric",
    output_type = "numeric",
    fit_func = function(data, gene, target_col = NULL) {
      seen_fit_rows <<- c(seen_fit_rows, nrow(data))
      seen_max_x1 <<- c(seen_max_x1, max(data$x1))
      list(mu1 = mean(data$x1))
    },
    apply_func = function(data, gene, state = NULL) {
      data[[gene$input_cols[1L]]] - state$mu1 + 0.1 * data[[gene$input_cols[2L]]]
    },
    name_generator = function(gene) "probe_ho_col"
  )
  evo_transformers$test_holdout_probe <- t_probe
  on.exit(rm("test_holdout_probe", envir = evo_transformers), add = TRUE)

  g_p <- create_gene("test_holdout_probe", c("x1", "x2"))
  # Direct evaluate_fitness with split_ids containing holdout
  ind0 <- create_individual(genes = list(g_p), numeric_cols = c("x1", "x2"))
  ev0 <- evaluate_fitness(
    ind0, data = df, target_col = "y", task = "regression",
    evaluation_strategy = "split", split_ids = s_ids,
    evaluator = "lm", threads = 1L, global_unsupervised = TRUE
  )
  expect_true(is.finite(ev0$fitness))
  expect_true(all(seen_fit_rows == 80L))
  expect_true(all(seen_max_x1 < 50))

  # End-to-end evolve_features with 3-way split_ids and seed_genes
  seen_fit_rows <- integer(0)
  seen_max_x1 <- numeric(0)
  rec <- evolve_features(
    data = df, target_col = "y", task = "regression",
    evaluation_strategy = "split", split_ids = s_ids,
    evaluator = "lm", generations = 1L, pop_size = 2L,
    allowed_transformers = "add",
    seed_genes = list(g_p),
    global_unsupervised = TRUE,
    threads = 1L, seed = 42L, verbose = FALSE
  )
  expect_s3_class(rec, "evo_recipe")
  expect_true(all(seen_fit_rows == 80L))
  expect_true(all(seen_max_x1 < 50))
  expect_true(is.finite(rec$holdout_fitness))
})

test_that("evaluate_holdout_fitness forwards all offset aliases and preserves binary target polarity", {
  set.seed(303)
  n <- 90L
  df_reg <- data.table::data.table(
    x1 = rnorm(n),
    x2 = rnorm(n)
  )
  base_off <- seq(-2, 2, length.out = n)
  df_reg[, y := 0.5 * x1 + base_off + rnorm(n, sd = 0.05)]
  s_ids <- c(rep("train", 50L), rep("val", 20L), rep("holdout", 20L))

  ind <- create_individual(numeric_cols = c("x1", "x2"))
  ho_no_off <- evoFE:::evaluate_holdout_fitness(
    ind, data = df_reg, split_ids = s_ids, shared_splits = NULL,
    target_col = "y", task = "regression", evaluator = "lightgbm",
    threads = 1L, state_cache = new.env(hash = TRUE, parent = emptyenv()),
    classes = NULL, num_class = NULL, metric = "rmse", nrounds = 15L
  )
  ho_init_score <- evoFE:::evaluate_holdout_fitness(
    ind, data = df_reg, split_ids = s_ids, shared_splits = NULL,
    target_col = "y", task = "regression", evaluator = "lightgbm",
    threads = 1L, state_cache = new.env(hash = TRUE, parent = emptyenv()),
    classes = NULL, num_class = NULL, metric = "rmse", nrounds = 15L,
    init_score = base_off
  )
  expect_true(is.finite(ho_init_score$holdout_fitness))
  expect_gt(ho_init_score$holdout_fitness, ho_no_off$holdout_fitness)

  # Single-class binary character holdout must keep train polarity ('pos' == 1, not 0)
  df_cls <- data.table::data.table(
    x1 = c(rnorm(30, -2), rnorm(30, 2), rnorm(10, 2.5)),
    x2 = rnorm(70),
    y = c(rep("neg", 30), rep("pos", 30), rep("pos", 10))
  )
  s_cls <- c(rep("train", 25), rep("val", 5), rep("train", 25), rep("val", 5), rep("holdout", 10))
  ind_cls <- create_individual(numeric_cols = c("x1", "x2"))
  ho_cls <- evoFE:::evaluate_holdout_fitness(
    ind_cls, data = df_cls, split_ids = s_cls, shared_splits = NULL,
    target_col = "y", task = "classification", evaluator = "lm",
    threads = 1L, state_cache = new.env(hash = TRUE, parent = emptyenv()),
    classes = NULL, num_class = NULL, metric = "logloss"
  )
  # Predictions on x1 ~ +2.5 are near 1.0; with correct 'pos' -> 1 encoding, exp(-logloss) > 0.7
  expect_true(is.finite(ho_cls$holdout_fitness))
  expect_gt(ho_cls$holdout_fitness, 0.7)
})

test_that("fitness cache key disambiguates masks, secondary params, metrics, and transforms while keeping default MD5 compatibility", {
  ind_a <- create_individual(numeric_cols = c("x1", "x2"), all_numeric_cols = c("x1", "x2", "x3"))
  ind_b <- create_individual(numeric_cols = c("x2", "x3"), all_numeric_cols = c("x1", "x2", "x3"))

  ka <- evoFE:::.make_fitness_cache_key(ind_a, evaluator = "lightgbm")
  kb <- evoFE:::.make_fitness_cache_key(ind_b, evaluator = "lightgbm")
  expect_false(identical(ka, kb))

  # Default key must match legacy digest("evaluator::individual_to_cache_key(ind)")
  legacy_ka <- digest::digest(paste0("lightgbm::", evoFE:::individual_to_cache_key(ind_a)), algo = "md5", serialize = FALSE)
  expect_identical(ka, legacy_ka)

  # Different metric or target_transform or evaluator must not collide
  expect_false(identical(ka, evoFE:::.make_fitness_cache_key(ind_a, evaluator = "xgboost")))
  expect_false(identical(ka, evoFE:::.make_fitness_cache_key(ind_a, evaluator = "lightgbm", metric = "mae")))
  expect_false(identical(ka, evoFE:::.make_fitness_cache_key(ind_a, evaluator = "lightgbm", target_transform = "log1p")))

  # Secondary gene parameter omitted by gene_to_formula (e.g. k + smoothing together) must not collide
  g1 <- list(transformer_name = "knn_target_encode", input_cols = "x1", params = list(k = 10L, smoothing = 2.0), state = NULL, output_col = "knn_te_x1")
  g2 <- list(transformer_name = "knn_target_encode", input_cols = "x1", params = list(k = 10L, smoothing = 50.0), state = NULL, output_col = "knn_te_x1")
  expect_identical(gene_to_formula(g1, truncate = FALSE), gene_to_formula(g2, truncate = FALSE))
  ind_p1 <- create_individual(genes = list(g1), numeric_cols = c("x1", "x2"))
  ind_p2 <- create_individual(genes = list(g2), numeric_cols = c("x1", "x2"))
  expect_false(identical(
    evoFE:::.make_fitness_cache_key(ind_p1, evaluator = "lm"),
    evoFE:::.make_fitness_cache_key(ind_p2, evaluator = "lm")
  ))
  expect_false(evoFE:::is_invalid_individual(ind_p2, list(ind_p1), new.env(parent = emptyenv()), -Inf, evaluator = "lm"))
})

test_that("CV evaluation handles non-1..K fold_ids, preserves topological order on partial pruning, and syncs restored masks", {
  set.seed(404)
  n <- 60L
  dt <- data.table::data.table(
    x1 = c(rep(5.0, 40L), rnorm(20L, mean = 5.0, sd = 2.0)), # constant on Fold 3's train split (rows 1:40)!
    x2 = rnorm(n, mean = 10, sd = 2),
    x3 = rnorm(n),
    y = rnorm(n)
  )
  # Non-1..K fold labels: 0, 2, 5
  f_ids <- c(rep(0L, 20L), rep(2L, 20L), rep(5L, 20L))
  sh_folds <- evoFE:::.build_shared_folds(dt, f_ids)
  sh_full <- evoFE:::shallow_copy_dt(data.table::copy(dt))

  # g1 = robust_scale(x1): fails as constant on Fold 5 (train = rows 1:40 where x1 == 5), survives on Folds 0 & 2!
  # Wait: on Fold 0 (train = rows 21:60), x1 has variance -> g1 survives!
  # Make x1 constant on Fold 0's train split (rows 21:60) so g1 is pruned on Fold 1 (fi=1) and survives on Fold 2 (fi=2)!
  dt_order <- data.table::data.table(
    x1 = c(runif(20L, 1.0, 10.0), rep(5.0, 40L)),
    x2 = runif(n, 2.0, 12.0),
    x3 = rnorm(n),
    y = rnorm(n)
  )
  sh_folds2 <- evoFE:::.build_shared_folds(dt_order, f_ids)
  sh_full2 <- evoFE:::shallow_copy_dt(data.table::copy(dt_order))

  g1 <- create_gene("log", "x1")
  g2 <- create_gene("multiply", c("x2", "x3"))
  g3 <- create_gene("add", c(g1$output_col, "x3"))
  ind <- create_individual(genes = list(g1, g2, g3), numeric_cols = c("x1", "x2", "x3"))
  orig_outs <- vapply(ind$genes, function(g) g$output_col, character(1))
  expect_identical(orig_outs[1L], g1$output_col)

  ev <- evaluate_fitness(
    ind, data = dt_order, target_col = "y", task = "regression",
    evaluation_strategy = "cv", fold_ids = f_ids,
    shared_folds = sh_folds2, shared_full = sh_full2,
    evaluator = "lm", threads = 1L, global_unsupervised = FALSE
  )
  expect_true(is.finite(ev$fitness))
  expect_equal(length(ev$val_preds), n)
  expect_false(anyNA(ev$val_preds))
  # Topological order preserved: g1 MUST still precede g3 (never scrambled to [g2, g1, g3] or [g2, g3, g1])
  surv_outs <- vapply(ev$genes, function(g) g$output_col, character(1))
  expect_identical(surv_outs, orig_outs)

  # If all genes fail and numeric_cols was empty, safety floor restoration propagates onto returned ind
  bad_g <- create_gene("pca", c("missing_a", "missing_b"))
  ind_empty <- create_individual(
    genes = list(bad_g),
    numeric_cols = character(0),
    all_numeric_cols = c("x1", "x2", "x3")
  )
  ev_restored <- evaluate_fitness(
    ind_empty, data = dt_order, target_col = "y", task = "regression",
    evaluation_strategy = "cv", fold_ids = f_ids,
    shared_folds = sh_folds2, shared_full = sh_full2,
    evaluator = "lm", threads = 1L
  )
  expect_equal(length(ev_restored$genes), 0L)
  expect_gte(length(ev_restored$numeric_cols), 2L)
  expect_true(is.finite(ev_restored$fitness))
})

test_that("MetaCV handles factor binary targets, exact tournament dedup, and historical pooling fairly", {
  set.seed(505)
  n <- 90L
  df_bin <- data.table::data.table(
    x1 = rnorm(n),
    x2 = rnorm(n),
    x3 = rnorm(n),
    x4 = rnorm(n)
  )
  df_bin[, y := factor(ifelse(x1 - 0.8 * x2 + rnorm(n, sd = 0.5) > 0, "pos", "neg"), levels = c("neg", "pos"))]

  rec_meta <- evolve_features(
    data = df_bin, target_col = "y", task = "classification",
    evaluator = "lm", evaluation_strategy = "metacv",
    islands = 3L, generations = 2L, pop_size = 3L,
    model_all_historical_genes = TRUE,
    threads = 1L, seed = 42L, verbose = FALSE
  )
  expect_s3_class(rec_meta, "evo_recipe")
  expect_true(is.finite(rec_meta$metacv_oof_fitness))
  expect_equal(length(rec_meta$oof_preds), n)

  # Direct tournament deduplication check on distinct 4-col/masked recipes sharing identical recipe_string
  ind_m1 <- create_individual(numeric_cols = c("x1", "x2"), all_numeric_cols = c("x1", "x2", "x3", "x4"))
  ind_m2 <- create_individual(numeric_cols = c("x3", "x4"), all_numeric_cols = c("x1", "x2", "x3", "x4"))
  expect_identical(individual_to_recipe_string(ind_m1), individual_to_recipe_string(ind_m2))
  ind_m1$fitness <- 0.7
  ind_m2$fitness <- 0.7
  ind_m1$evaluator <- "lm"
  ind_m2$evaluator <- "lm"

  parts <- evoFE:::build_metacv_partitions(df_bin, islands = 2L, target_col = "y", task = "classification")
  sh_full <- evoFE:::shallow_copy_dt(data.table::copy(df_bin))
  base_ind <- create_individual(numeric_cols = c("x1", "x2", "x3", "x4"))
  base_ind$fitness <- 0.6
  champ <- evoFE:::select_metacv_champion(
    island_best_individual = list(ind_m1, ind_m2),
    metacv_selection = "tournament",
    island_baseline_inds = list(base_ind, base_ind),
    baseline_ind = base_ind,
    data = df_bin, target_col = "y", task = "classification",
    islands = 2L, fold_ids = parts$fold_ids,
    island_shared_splits = parts$island_shared_splits,
    shared_full = sh_full,
    state_cache = new.env(hash = TRUE, parent = emptyenv()),
    threads = 1L, metric = "default", verbose = FALSE,
    island_evaluators = c("lm", "lm")
  )
  # Because x1,x2 carry the true signal and x3,x4 are pure noise, tournament must NOT cache-collide them!
  expect_false(isTRUE(all.equal(champ$tournament_fitness[1L], champ$tournament_fitness[2L])))
  expect_equal(champ$winner_idx, 1L)
})

test_that("heterogeneous multi-island migration stamps destination evaluator and isolates per_island_validation", {
  set.seed(606)
  n <- 90L
  df <- data.table::data.table(
    x1 = rnorm(n),
    x2 = rnorm(n),
    x3 = rnorm(n)
  )
  df[, y := 1.5 * x1 - 0.7 * x2 + rnorm(n, sd = 0.4)]

  mc <- migration_config(topology = topology_ring(islands = 2L), policy = policy_push_uniform(), payload = "full_individual")
  rec_het <- evolve_features(
    data = df, target_col = "y", task = "regression",
    evaluator = c("lightgbm", "lm"),
    islands = 2L, generations = 2L, pop_size = 3L, cv_folds = 2L,
    migration = mc, migration_interval = 1L, migration_rate = 1L,
    threads = 1L, seed = 606L, verbose = FALSE
  )
  expect_s3_class(rec_het, "evo_recipe")
  expect_equal(rec_het$island_bests[[1L]]$evaluator, "lightgbm")
  expect_equal(rec_het$island_bests[[2L]]$evaluator, "lm")

  rec_piv <- evolve_features(
    data = df, target_col = "y", task = "regression",
    evaluator = c("lightgbm", "lm"),
    evaluation_strategy = "split", split_ratio = c(0.6, 0.2, 0.2),
    islands = 2L, row_split_islands = TRUE, per_island_validation = TRUE,
    generations = 2L, pop_size = 3L,
    migration = mc, migration_interval = 1L, migration_rate = 1L,
    threads = 1L, seed = 606L, verbose = FALSE
  )
  expect_s3_class(rec_piv, "evo_recipe")
  expect_true(is.finite(rec_piv$holdout_fitness))
  expect_equal(rec_piv$island_bests[[1L]]$evaluator, "lightgbm")
  expect_equal(rec_piv$island_bests[[2L]]$evaluator, "lm")
})

test_that("genetic operators enforce raw pool sync, transitive taint safety, preset keywords, and zero partial-match warnings", {
  old_opt <- options(warnPartialMatchDollar = TRUE)
  on.exit(options(old_opt), add = TRUE)

  # 1. strip_individual_state with preserve_transformers triggers zero partial-match warnings
  g_pca <- create_gene("pca", c("x1", "x2"))
  g_pca$params$comp_idx <- 1L
  g_pca$state <- list(mu = c(0, 0), loo_train = c(1, 2, 3))
  ind_st <- create_individual(genes = list(g_pca), numeric_cols = c("x1", "x2"))
  ind_st$fitness <- 0.9
  ind_st$fold_metrics <- c(0.89, 0.91)
  expect_silent({
    stripped <- strip_individual_state(ind_st, keep_unsupervised = FALSE, preserve_transformers = "pca")
  })
  expect_false(is.null(stripped$genes[[1L]]$state))
  expect_null(stripped$genes[[1L]]$state$loo_train)
  expect_null(stripped$fold_metrics)

  # 2. Crossover across differing all_numeric_cols pools never desynchronizes numeric_cols vs all_numeric_cols
  p1 <- create_individual(numeric_cols = c("a", "b"), all_numeric_cols = c("a", "b"))
  p2 <- create_individual(numeric_cols = c("c", "d"), all_numeric_cols = c("c", "d"))
  g_cd <- create_gene("add", c("c", "d"))
  p2$genes <- list(g_cd)

  ch_u <- union_crossover(p1, p2)
  expect_true(all(ch_u$numeric_cols %in% ch_u$all_numeric_cols))
  expect_true(all(c("a", "b", "c", "d") %in% ch_u$all_numeric_cols))
  expect_equal(length(ch_u$genes), 1L)

  ch_r <- crossover(p1, p2)
  expect_true(all(ch_r$numeric_cols %in% ch_r$all_numeric_cols))
  expect_true(all(c("a", "b", "c", "d") %in% ch_r$all_numeric_cols))

  # 3. Transitive taint protection during Modify mutation and Crossover
  g_te <- create_gene("target_encode", "cat1")
  g_mid <- create_gene("add", c("x1", "x2"))
  g_pca_down <- create_gene("pca", c(g_mid$output_col, "x3"))
  g_pca_down$params$comp_idx <- 1L
  ind_dag <- create_individual(
    genes = list(g_te, g_mid, g_pca_down),
    numeric_cols = c("x1", "x2", "x3"),
    categorical_cols = "cat1"
  )
  set.seed(707)
  for (iter in 1:40) {
    m_ind <- mutate(ind_dag, raw_toggle_prob = 0, recalculate_mask_prob = 0, allowed_transformers = "basic")
    clf <- evoFE:::.classify_tainted_genes(m_ind$genes)
    for (gi in seq_along(m_ind$genes)) {
      g_cur <- m_ind$genes[[gi]]
      if (evoFE:::.requires_unsupervised_inputs(g_cur$transformer_name)) {
        expect_false(any(g_cur$input_cols %in% clf$tainted_cols))
      }
    }
    expect_gte(length(m_ind$numeric_cols) + length(m_ind$categorical_cols) + length(m_ind$genes), 2L)
  }

  # 4. Direct initialize_population with preset keyword "basic"
  pop_basic <- initialize_population(
    pop_size = 3L, numeric_cols = c("x1", "x2", "x3"),
    categorical_cols = "cat1", initial_genes = 2L,
    allowed_transformers = "basic"
  )
  expect_length(pop_basic, 3L)
  expect_gte(length(pop_basic[[2L]]$genes), 1L)
})

test_that("resampling handles multi-rare classes monotonically, fast grouped subsampling, POSIXlt time splits, and confirm_top_k group splits", {
  set.seed(808)
  # 1. Pathological multi-rare-class subsampling must never shrink moderately rare classes below proportional quota
  y_multi <- factor(c(
    rep(sprintf("r%d", 1:9), each = 290L),
    rep("maj", 1200L),
    rep("ultra_rare", 25L)
  ))
  dt_multi <- data.table::data.table(x = rnorm(length(y_multi)), y = y_multi)
  prop_quotas <- evoFE:::.hamilton_quota(as.integer(table(y_multi)), 2000L)
  names(prop_quotas) <- levels(y_multi)

  sub_dt <- subsample_for_discovery(
    dt_multi, target_col = "y", max_rows = 2000L,
    task = "multiclass", cv_strategy = "random",
    min_minority_count = 300L, seed = 42L
  )
  expect_equal(nrow(sub_dt), 2000L)
  sub_counts <- table(sub_dt$y)
  for (cl in c(sprintf("r%d", 1:9), "ultra_rare")) {
    expect_gte(as.integer(sub_counts[[cl]]), prop_quotas[[cl]])
  }
  expect_equal(as.integer(sub_counts[["ultra_rare"]]), 25L)

  # 2. Grouped subsampling keeps cohorts 100% intact and preserves rare minority groups
  n_g <- 200L
  g_sizes <- sample(3:10, n_g, replace = TRUE)
  g_vec <- rep(seq_len(n_g), times = g_sizes)
  n_tot <- length(g_vec)
  rare_grps <- 1:6
  y_g <- factor(ifelse(g_vec %in% rare_grps, "pos", "neg"), levels = c("neg", "pos"))
  dt_grp <- data.table::data.table(x1 = rnorm(n_tot), grp = g_vec, y = y_g)

  sub_grp <- subsample_for_discovery(
    dt_grp, target_col = "y", max_rows = as.integer(round(0.4 * n_tot)),
    task = "classification", cv_strategy = "stratified_group",
    group_col = "grp", min_minority_count = 100L, seed = 99L
  )
  expect_lte(nrow(sub_grp), as.integer(round(0.4 * n_tot)))
  kept_grps <- unique(sub_grp$grp)
  # Every selected group must have 100% of its original rows preserved
  orig_tab <- table(dt_grp$grp[dt_grp$grp %in% kept_grps])
  sub_tab <- table(sub_grp$grp)
  expect_identical(as.integer(sub_tab[names(orig_tab)]), as.integer(orig_tab))
  # All 6 rare positive groups preserved
  expect_true(all(rare_grps %in% kept_grps))

  # 3. POSIXlt time column works in both .build_cv_folds and subsample_for_discovery
  df_time <- data.frame(x = rnorm(50), y = rnorm(50))
  df_time$ts <- as.POSIXlt(as.POSIXct("2025-01-01", tz = "UTC") + sample.int(50) * 3600)
  f_time <- evoFE:::.build_cv_folds(df_time, 5L, strategy = "time", time_col = "ts")
  expect_length(f_time, 50L)
  expect_equal(length(unique(f_time)), 5L)
  sub_time <- subsample_for_discovery(df_time, "y", max_rows = 20L, task = "regression", cv_strategy = "time", time_col = "ts")
  expect_equal(nrow(sub_time), 20L)

  # 4. Distinct-size groups with shuffle_groups = TRUE produce genuinely distinct fold partitions (not mere label permutations)
  distinct_sizes <- c(30L, 28L, 25L, 23L, 21L, 19L, 17L, 15L, 13L)
  dt_dgrp <- data.table::data.table(
    g = rep(seq_along(distinct_sizes), times = distinct_sizes),
    x = rnorm(sum(distinct_sizes)),
    y = rnorm(sum(distinct_sizes))
  )
  f_base <- evoFE:::.build_cv_folds(dt_dgrp, 3L, strategy = "group", group_col = "g", target_col = "y", shuffle_groups = FALSE)
  canon_part <- function(fv) {
    paste(sort(vapply(split(seq_along(fv), fv), function(ix) paste(ix, collapse = ","), character(1))), collapse = "|")
  }
  seen_parts <- unique(vapply(1:5, function(s) {
    with_seed(1000L + s, canon_part(evoFE:::.build_cv_folds(dt_dgrp, 3L, strategy = "group", group_col = "g", target_col = "y", shuffle_groups = TRUE)))
  }, character(1)))
  expect_gt(length(union(canon_part(f_base), seen_parts)), 1L)

  # 5. evolve_features records group_col and time_col on evo_recipe and runs confirm_top_k on grouped CV
  rec_g <- evolve_features(
    dt_dgrp, target_col = "y", task = "regression", evaluator = "lm",
    evaluation_strategy = "cv", cv_strategy = "group", group_col = "g",
    cv_folds = 3L, generations = 1L, pop_size = 3L, confirm_top_k = 2L,
    threads = 1L, seed = 55L, verbose = FALSE
  )
  expect_equal(rec_g$group_col, "g")
  expect_true(is.finite(rec_g$confirm_fitness))

  # 6. format_multiclass_predictions column-major parity and .build_sparse_spline_design dgCMatrix without methods::as
  mat_orig <- matrix(c(0.7, 0.1, 0.5, 0.2, 0.6, 0.3, 0.1, 0.3, 0.2), nrow = 3L, ncol = 3L)
  flat_colmajor <- as.numeric(mat_orig)
  reshaped <- evoFE:::format_multiclass_predictions(flat_colmajor, c("c1", "c2", "c3"))
  expect_equal(unname(reshaped), mat_orig)
  expect_equal(colnames(reshaped), c("c1", "c2", "c3"))

  sp_res <- evoFE:::.build_sparse_spline_design(matrix(rnorm(120), nrow = 40L, ncol = 3L))
  expect_true(inherits(sp_res$matrix, "dgCMatrix"))
  sp_pred <- evoFE:::.build_sparse_spline_design(matrix(rnorm(30), nrow = 10L, ncol = 3L), state = sp_res$state)
  expect_true(inherits(sp_pred, "dgCMatrix"))
  expect_equal(ncol(sp_pred), ncol(sp_res$matrix))
})

test_that("evaluate_pop recomputes dynamic BIC penalty on collapsed_to_cached recipes and keeps penalty separate from sd_penalty", {
  set.seed(909)
  n <- 80L
  df <- data.table::data.table(
    x1 = rnorm(n),
    x2 = rnorm(n)
  )
  df[, y := 2.0 * x1 - 0.5 * x2 + rnorm(n, sd = 0.3)]
  f_ids <- evoFE:::.build_cv_folds(df, 3L, "random", target_col = "y", task = "regression")
  sh_folds <- evoFE:::.build_shared_folds(df, f_ids)
  sh_full <- evoFE:::shallow_copy_dt(data.table::copy(df))

  # Baseline individual (0 genes) evaluated under low running_best_fitness (-1.0)
  ind_base <- create_individual(numeric_cols = c("x1", "x2"))
  cache <- new.env(hash = TRUE, parent = emptyenv())
  state <- new.env(hash = TRUE, parent = emptyenv())

  res1 <- evoFE:::evaluate_pop(
    pop = list(ind_base), data = df, target_col = "y", task = "regression",
    cv_folds = 3L, evaluation_strategy = "cv", split_ids = NULL, shared_splits = NULL,
    evaluator = "lm", fold_ids = f_ids, shared_folds = sh_folds, shared_full = sh_full,
    state_cache = state, fitness_cache = cache, threads = 1L, verbose = FALSE,
    running_best_fitness = -1.0, metric = "rmse",
    complexity_penalty = 2.0, complexity_mode = "bic_dynamic",
    complexity_floor = 0.20, complexity_target = "all_features",
    baseline_fitness = -1.0, n_samples = n, sd_penalty = 0.5
  )
  pen_early <- res1$pop[[1L]]$penalty
  sdp_early <- res1$pop[[1L]]$sd_penalty_val
  expect_gt(pen_early, 0)
  expect_gt(sdp_early, 0)

  # Collinear gene add(x1, x1) gets pruned on Fold 1 and collapses to cached ind_base;
  # under a much closer-to-ceiling running_best_fitness (-0.05), dynamic penalty MUST shrink toward floor!
  g_red <- create_gene("add", c("x1", "x1"))
  ind_collinear <- create_individual(genes = list(g_red), numeric_cols = c("x1", "x2"))
  res2 <- evoFE:::evaluate_pop(
    pop = list(ind_collinear), data = df, target_col = "y", task = "regression",
    cv_folds = 3L, evaluation_strategy = "cv", split_ids = NULL, shared_splits = NULL,
    evaluator = "lm", fold_ids = f_ids, shared_folds = sh_folds, shared_full = sh_full,
    state_cache = state, fitness_cache = cache, threads = 1L, verbose = FALSE,
    running_best_fitness = -0.05, metric = "rmse",
    complexity_penalty = 2.0, complexity_mode = "bic_dynamic",
    complexity_floor = 0.20, complexity_target = "all_features",
    baseline_fitness = -1.0, n_samples = n, sd_penalty = 0.5
  )
  ind_out <- res2$pop[[1L]]
  expect_lt(ind_out$penalty, pen_early)
  expect_equal(ind_out$sd_penalty_val, sdp_early)
  # penalty must NOT have sd_penalty_val added into it
  expected_pen_fit <- apply_complexity_penalty(
    raw_score = ind_out$raw_fitness, ind = ind_base, n_samples = n, task = "regression",
    complexity_penalty = 2.0, complexity_mode = "bic_dynamic", complexity_floor = 0.20,
    complexity_target = "all_features", running_best_fitness = -0.05,
    baseline_fitness = -1.0, metric = "rmse"
  )
  expect_equal(ind_out$penalty, expected_pen_fit$penalty, tolerance = 1e-10)
  expect_equal(ind_out$fitness, expected_pen_fit$fitness - sdp_early, tolerance = 1e-10)
})

test_that(".gc_shared_full_columns prunes dead unsupervised columns while keeping active gene columns", {
  sh <- data.table::data.table(x1 = 1:10, x2 = 11:20, y = rnorm(10))
  for (k in 1:10) {
    data.table::set(sh, j = paste0("dead_g_", k), value = as.numeric(k))
  }
  data.table::set(sh, j = "live_g_1", value = as.numeric(99))

  g_live <- list(transformer_name = "log", input_cols = "x1", output_col = "live_g_1", params = list(), state = NULL)
  ind_live <- create_individual(genes = list(g_live), numeric_cols = c("x1", "x2"))

  evoFE:::.gc_shared_full_columns(sh, base_cols = c("x1", "x2", "y"), pops = list(ind_live), max_cached_cols = 3L)
  expect_true(all(c("x1", "x2", "y", "live_g_1") %in% names(sh)))
  expect_false(any(paste0("dead_g_", 1:10) %in% names(sh)))
})

test_that("compute_adversarial_weights handles >50k subsampling, factors with NAs/unseen levels, and logicals with zero warnings", {
  set.seed(1010)
  n_tr <- 55000L
  n_te <- 12000L
  tr_dt <- data.table::data.table(
    x_shift = rnorm(n_tr, mean = 0, sd = 1),
    x_same = rnorm(n_tr),
    flag = sample(c(TRUE, FALSE), n_tr, replace = TRUE),
    cat_f = factor(sample(c("A", "B", "C", NA), n_tr, replace = TRUE)),
    y = sample(0:1, n_tr, replace = TRUE)
  )
  # Include unseen level "UNSEEN_TR" in tail of tr_dt (outside subsampled rows or sparse) and "UNSEEN_TE" in te_dt
  levels(tr_dt$cat_f) <- c(levels(tr_dt$cat_f), "UNSEEN_TR")
  tr_dt$cat_f[54999L] <- "UNSEEN_TR"

  te_dt <- data.table::data.table(
    x_shift = rnorm(n_te, mean = 2.5, sd = 1),
    x_same = rnorm(n_te),
    flag = sample(c(TRUE, FALSE), n_te, replace = TRUE),
    cat_f = factor(sample(c("A", "B", "UNSEEN_TE", NA), n_te, replace = TRUE))
  )

  expect_silent({
    adv <- compute_adversarial_weights(tr_dt, te_dt, target_col = "y")
  })
  expect_length(adv$weights, n_tr)
  expect_true(all(is.finite(adv$weights)))
  expect_equal(mean(adv$weights), 1.0, tolerance = 1e-6)
  expect_gt(adv$adversarial_auc, 0.85)
  expect_true("x_shift" %in% adv$drifting_features)
})
