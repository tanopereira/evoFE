# 5. Keras 3 Feed-Forward Neural Network Evaluator
register_evaluator(
  "keras3",
  train_func = function(x_train, y_train, x_val = NULL, task = "regression",
                        threads = default_threads(), num_class = NULL, nrounds = 50, ...) {
    if (!requireNamespace("keras3", quietly = TRUE)) {
      stop("The 'keras3' package is required for the keras3 evaluator.")
    }

    # Extract tunable parameters from ... with defaults
    extra_params <- list(...)
    .warn_ignored_offsets(extra_params, "keras3")
    threads <- max(1L, .resolve_eval_threads(extra_params, threads))

    seed_val <- if (!is.null(extra_params$seed) && is.numeric(extra_params$seed) && is.finite(extra_params$seed)) {
      as.integer(extra_params$seed)
    } else {
      42L
    }

    # Ensure deterministic weight initialization for stable fitness evaluations,
    # but restore the R global random state so we don't freeze the genetic algorithm!
    old_seed <- if (exists(".Random.seed", envir = .GlobalEnv)) get(".Random.seed", envir = .GlobalEnv) else NULL
    keras3::set_random_seed(seed_val)
    if (!is.null(old_seed)) {
      assign(".Random.seed", old_seed, envir = .GlobalEnv)
    } else {
      rm(".Random.seed", envir = .GlobalEnv)
    }
    if (!is.null(extra_params$nrounds)) nrounds <- as.integer(extra_params$nrounds)
    if (!is.null(extra_params$num_rounds)) nrounds <- as.integer(extra_params$num_rounds)
    if (!is.null(extra_params$n_rounds)) nrounds <- as.integer(extra_params$n_rounds)
    if (!is.null(extra_params$num_round)) nrounds <- as.integer(extra_params$num_round)
    if (!is.null(extra_params$nround)) nrounds <- as.integer(extra_params$nround)
    if (!is.null(extra_params$epochs)) nrounds <- as.integer(extra_params$epochs)
    if (!is.null(extra_params$n_epochs)) nrounds <- as.integer(extra_params$n_epochs)
    if (!is.null(extra_params$iterations)) nrounds <- as.integer(extra_params$iterations)
    if (!is.null(extra_params$n_iterations)) nrounds <- as.integer(extra_params$n_iterations)
    nn_layers <- if (!is.null(extra_params$nn_layers)) extra_params$nn_layers else 2
    nn_units <- if (!is.null(extra_params$nn_units)) extra_params$nn_units else 64
    nn_dropout <- if (!is.null(extra_params$nn_dropout)) extra_params$nn_dropout else 0.2
    nn_lr <- if (!is.null(extra_params$nn_learning_rate)) extra_params$nn_learning_rate else 0.001

    if (!isTRUE(extra_params$.pre_sanitized) && !isTRUE(attr(x_train, "sanitized", exact = TRUE))) {
      x_train <- .sanitize_feature_matrix(x_train, threads = threads)
    }
    cs <- attr(x_train, "cat_schema", exact = TRUE)
    if (is.null(cs) && !is.null(extra_params$cat_schema)) {
      cs <- extra_params$cat_schema
    }
    tr_feat_names <- colnames(x_train)
    if (!is.null(x_val) && !isTRUE(extra_params$.pre_sanitized) && !isTRUE(attr(x_val, "sanitized", exact = TRUE))) {
      x_val <- .sanitize_feature_matrix(x_val, threads = threads, cat_schema = cs, feature_names = tr_feat_names)
    } else if (!is.null(x_val) && !is.null(tr_feat_names)) {
      x_val <- .align_feature_columns(x_val, tr_feat_names)
    }
    sw <- .resolve_sample_weights(extra_params, n_train = nrow(x_train))

    sc <- matrix_impute_and_scale(x_train)
    x_train_sc <- sc$X
    x_val_sc <- if (!is.null(x_val)) matrix_impute_and_scale(x_val, stats = sc$stats)$X else NULL

    # Define model architecture
    model <- keras3::keras_model_sequential(input_shape = ncol(x_train_sc))
    model <- keras3::layer_dense(model, units = nn_units, activation = "relu")
    if (nn_dropout > 0) model <- keras3::layer_dropout(model, rate = nn_dropout)

    if (nn_layers > 1) {
      for (i in 2:nn_layers) {
        # Reduce units in subsequent layers, bounded at 16
        units_next <- max(16, as.integer(nn_units / (2 ^ (i - 1))))
        model <- keras3::layer_dense(model, units = units_next, activation = "relu")
        if (nn_dropout > 0) model <- keras3::layer_dropout(model, rate = nn_dropout)
      }
    }

    # Task-specific output layer and compilation
    optimizer <- keras3::optimizer_adam(learning_rate = nn_lr)

    if (task == "regression") {
      model <- keras3::layer_dense(model, units = 1)
      keras3::compile(model, optimizer = optimizer, loss = "mse")
    } else if (task == "classification") {
      model <- keras3::layer_dense(model, units = 1, activation = "sigmoid")
      keras3::compile(model, optimizer = optimizer, loss = "binary_crossentropy")
    } else if (task == "multiclass") {
      model <- keras3::layer_dense(model, units = num_class, activation = "softmax")
      # Note: expects y_train to be integer 0 to num_class-1
      keras3::compile(model, optimizer = optimizer, loss = "sparse_categorical_crossentropy")
    }

    # Prepare validation data if provided
    y_val <- extra_params$y_val
    early_stopping_rounds <- extra_params$early_stopping_rounds
    val_data <- NULL
    callbacks <- list()
    if (!is.null(x_val_sc) && !is.null(y_val)) {
      val_data <- list(x_val_sc, y_val)
      if (!is.null(early_stopping_rounds) && early_stopping_rounds > 0) {
        callbacks <- list(
          keras3::callback_early_stopping(
            monitor = "val_loss",
            patience = early_stopping_rounds,
            restore_best_weights = TRUE
          )
        )
      }
    }

    # Train
    fit_args <- list(
      object = model,
      x = x_train_sc,
      y = y_train,
      epochs = nrounds,
      validation_data = val_data,
      callbacks = callbacks,
      verbose = 0
    )
    if (!is.null(sw)) fit_args$sample_weight <- sw
    history <- do.call(keras3::fit, fit_args)

    best_it <- NULL
    vl <- tryCatch(history$metrics$val_loss, error = function(e) NULL)
    if (!is.null(vl) && is.numeric(vl) && length(vl) > 0L) {
      fin_idx <- which(is.finite(vl))
      if (length(fin_idx) > 0L) {
        best_it <- as.integer(fin_idx[which.min(vl[fin_idx])])
      }
    }

    # Predict on validation
    preds <- NULL
    if (!is.null(x_val_sc)) {
      if (task == "regression" || task == "classification") {
        preds <- as.numeric(stats::predict(model, x_val_sc, verbose = 0))
      } else if (task == "multiclass") {
        preds <- .normalize_multiclass_probs(stats::predict(model, x_val_sc, verbose = 0), n_rows = nrow(x_val_sc), num_class = num_class)
      }
    }

    wrapped <- list(
      keras_model = model,
      cat_schema = cs,
      feature_names = tr_feat_names,
      num_class = if (task == "multiclass") as.integer(num_class) else NULL,
      scale_stats = sc$stats,
      mu = sc$mu,
      sigma = sc$sigma,
      is_keras3_wrapped = TRUE
    )
    list(model = wrapped, predictions = preds, importances = NULL, best_iteration = best_it)
  },
  predict_func = function(model, x_new, task, ...) {
    if (!requireNamespace("keras3", quietly = TRUE)) {
      stop("The 'keras3' package is required for the keras3 evaluator.")
    }
    if (is.list(model) && isTRUE(model$is_keras3_wrapped)) {
      extra_args <- list(...)
      th <- max(1L, .resolve_eval_threads(extra_args, default_threads()))
      x_san <- .sanitize_feature_matrix(x_new, threads = th, cat_schema = model$cat_schema, feature_names = model$feature_names)
      x_mat <- matrix_impute_and_scale(x_san, stats = model$scale_stats)$X
      keras_mod <- model$keras_model
      nc_mod <- model$num_class
    } else {
      x_mat <- as.matrix(x_new)
      keras_mod <- model
      nc_mod <- NULL
    }
    if (task == "regression" || task == "classification") {
      as.numeric(stats::predict(keras_mod, x_mat, verbose = 0))
    } else if (task == "multiclass") {
      .normalize_multiclass_probs(stats::predict(keras_mod, x_mat, verbose = 0), n_rows = nrow(x_mat), num_class = nc_mod)
    }
  },
  cleanup_func = NULL,
  traits = list(is_tree = FALSE, iteration_param = "epochs", scale_iterations_with_data = FALSE)
)
