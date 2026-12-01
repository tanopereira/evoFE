#' Create a Tunable Evaluator from a Registered Base Model
#'
#' @description
#' Wraps an existing registered model evaluator in a Bayesian Optimization tuning loop
#' using the \pkg{mlr3mbo} framework. It automatically generates a parameter space, constructs
#' a cross-validation or split-validation objective function, searches for the optimal
#' hyperparameters, and registers the tuned evaluator.
#'
#' @details
#' The tuning loop uses a Latin Hypercube Design (LHS) for the initial parameters layout. It uses
#' the \pkg{mlr3mbo} package to run Bayesian Optimization to optimize hyperparameters.
#'
#' Evaluators registered via \code{make_tunable} accept several control parameters passed via \code{...}:
#' \describe{
#'   \item{\code{mbo_iters}}{Integer: Number of Bayesian Optimization iterations (default 5).}
#'   \item{\code{mbo_init_design}}{Integer: Number of initial layout designs generated (default 8).}
#'   \item{\code{mbo_folds}}{Integer: Number of internal CV folds used for evaluation when no validation split is provided (default 3).}
#'   \item{\code{mbo_infill_opt}}{Character: Strategy for infill optimization to find the next candidate parameter set. Supported values are \code{"focussearch"} (default) and \code{"ea"} (deprecated).}
#'   \item{\code{best_params}}{List: Optional list of initial parameters to seed the MBO search.}
#' }
#'
#' @param base_model_name Character. Name of the registered base evaluator
#'   (e.g., \code{"xgboost"}, \code{"lightgbm"}).
#' @param param_ranges List. A nested list defining the parameter names, types, and bounds/values.
#'   Each parameter definition must be a list containing:
#'   \describe{
#'     \item{\code{type}}{Character: \code{"numeric"}, \code{"integer"}, or \code{"discrete"}.}
#'     \item{\code{lower}}{Numeric/Integer: Lower bound of the search space
#'       (required for \code{"numeric"} and \code{"integer"}).}
#'     \item{\code{upper}}{Numeric/Integer: Upper bound of the search space
#'       (required for \code{"numeric"} and \code{"integer"}).}
#'     \item{\code{log}}{Logical: Whether to sample on a logarithmic scale
#'       (optional for \code{"numeric"}, requires \code{lower > 0}).}
#'     \item{\code{values}}{Vector: Set of valid values (required for \code{"discrete"}).}
#'   }
#' @param tuner_name Character. The name under which to register the tuned evaluator. Defaults to
#'   \code{paste0(base_model_name, "_mbo")}.
#'
#' @return Invisibly returns \code{NULL}. Registers the tuned evaluator in the global \code{evo_evaluators} environment.
#'
#' @importFrom paradox ps p_dbl p_int p_fct generate_design_lhs
#' @importFrom bbotk ObjectiveRFun OptimInstanceBatchSingleCrit trm opt
#' @importFrom lhs maximinLHS
#' @importFrom utils modifyList
#'
#' @examples
#' \dontrun{
#' # 1. Register a simple mock evaluator
#' register_evaluator(
#'   "mock_base",
#'   train_func = function(x_train, y_train, x_val = NULL, y_val = NULL,
#'                         task = "regression", ...) {
#'     args <- list(...)
#'     val_score <- 100 - abs(args$param_a - 4.5)
#'     list(
#'       model = list(args = args, val_score = val_score),
#'       predictions = if (!is.null(x_val)) {
#'         rep(val_score, nrow(x_val))
#'       } else {
#'         NULL
#'       }
#'     )
#'   },
#'   predict_func = function(model, x_new, task, ...) {
#'     rep(model$val_score, nrow(x_new))
#'   }
#' )
#'
#' # 2. Make it tunable
#' param_ranges <- list(
#'   param_a = list(type = "numeric", lower = 1.0, upper = 8.0)
#' )
#' make_tunable("mock_base", param_ranges, tuner_name = "mock_tuned")
#'
#' # 3. Train the tuned model on mock data
#' x_train <- matrix(rnorm(20), ncol = 2)
#' colnames(x_train) <- c("x1", "x2")
#' y_train <- rnorm(10)
#' x_val <- matrix(rnorm(10), ncol = 2)
#' y_val <- rnorm(5)
#'
#' fit <- train_model(
#'   x_train, y_train, x_val = x_val, y_val = y_val,
#'   task = "regression", evaluator = "mock_tuned",
#'   mbo_iters = 3, mbo_init_design = 5, mbo_folds = 2
#' )
#' print(fit$best_params)
#' }
#' @export
make_tunable <- function(base_model_name, param_ranges, tuner_name = paste0(base_model_name, "_mbo")) {
  base_evaluator <- get_evaluator(base_model_name)
  
  # 2. Separate tunable and fixed parameters
  tunable_defs <- list()
  fixed_params <- list()
  
  for (pname in names(param_ranges)) {
    def <- param_ranges[[pname]]
    if (isFALSE(def$tunable)) {
      if (!"value" %in% names(def)) {
        stop(sprintf("Parameter '%s' is marked as not tunable (tunable=FALSE) but has no 'value'.", pname))
      }
      fixed_params[[pname]] <- def$value
    } else {
      tunable_defs[[pname]] <- def
    }
  }

  # 3. Convert tunable parameter ranges list into paradox ParamSets (domain and search space)
  make_param <- function(name, def, is_search = FALSE) {
    if (def$type == "numeric") {
      is_log <- isTRUE(def$log) || isTRUE(def$logscale)
      if (is_log) {
        if (!is.numeric(def$lower) || def$lower <= 0) {
          stop(sprintf("Parameter '%s' has log = TRUE, but lower bound must be positive (got %s).", name, as.character(def$lower)))
        }
        if (is_search) {
          paradox::p_dbl(lower = def$lower, upper = def$upper, logscale = TRUE)
        } else {
          paradox::p_dbl(lower = def$lower, upper = def$upper)
        }
      } else {
        paradox::p_dbl(lower = def$lower, upper = def$upper)
      }
    } else if (def$type == "integer") {
      paradox::p_int(lower = def$lower, upper = def$upper)
    } else if (def$type == "discrete") {
      paradox::p_fct(levels = as.character(def$values))
    } else {
      stop(sprintf("Unsupported parameter type: %s", def$type))
    }
  }

  domain_list <- lapply(names(tunable_defs), function(n) make_param(n, tunable_defs[[n]], is_search = FALSE))
  names(domain_list) <- names(tunable_defs)
  domain_ps <- do.call(paradox::ps, domain_list)

  search_list <- lapply(names(tunable_defs), function(n) make_param(n, tunable_defs[[n]], is_search = TRUE))
  names(search_list) <- names(tunable_defs)
  search_ps <- do.call(paradox::ps, search_list)

  # Maintain backwards-compatible 'ps' reference in closure environment
  ps <- domain_ps
  
  # 4. Create a dynamic training function wrapper
  tuned_train_func <- function(x_train = NULL, y_train = NULL, x_val = NULL, y_val = NULL,
                               task = "classification", threads = default_threads(), num_class = NULL,
                               metric = "default", mbo_iters = 5, mbo_init_design = 8,
                               mbo_folds = 3, mbo_infill_opt = "focussearch",
                               verbose = FALSE, best_params = NULL, fold_data = NULL, ...) {
    
    # Check for required packages
    if (!requireNamespace("mlr3mbo", quietly = TRUE) ||
        !requireNamespace("paradox", quietly = TRUE) ||
        !requireNamespace("bbotk", quietly = TRUE)) {
      stop("The packages 'mlr3mbo', 'paradox', and 'bbotk' are required to use the tuned evaluator. Please install them.")
    }

    extra_args <- list(...)
    want_importances <- !isFALSE(extra_args$compute_importances)
    if (is.null(fold_data) && !is.null(extra_args$fold_data)) {
      fold_data <- extra_args$fold_data
    }
    if (!is.null(extra_args$cv_folds)) {
      mbo_folds <- as.integer(extra_args$cv_folds)
    }

    use_fold_data <- !is.null(fold_data) && is.list(fold_data) && length(fold_data) > 0
    if (use_fold_data) {
      mbo_folds <- length(fold_data)
    }
    use_split <- !use_fold_data && !is.null(x_val) && !is.null(y_val)
    
    if (verbose) {
      metric_name <- if (is.function(metric)) "custom" else metric
      if (use_fold_data) {
        message(sprintf("\n[MBO] Starting %s Hyperparameter Tuning (Iters: %d, Strategy: global-cv-%d, Metric: %s)...", 
                        base_model_name, mbo_iters, mbo_folds, metric_name))
      } else if (use_split) {
        message(sprintf("\n[MBO] Starting %s Hyperparameter Tuning (Iters: %d, Strategy: split, Metric: %s)...", 
                        base_model_name, mbo_iters, metric_name))
      } else {
        message(sprintf("\n[MBO] Starting %s Hyperparameter Tuning (Iters: %d, Strategy: cv-%d, Metric: %s)...", 
                        base_model_name, mbo_iters, mbo_folds, metric_name))
      }
    }

    if (!use_split && !use_fold_data) {
      x_train <- .sanitize_feature_matrix(x_train, threads = threads)
      folds <- stratified_kfold_ids(y_train, mbo_folds, task)
      n_tr_total <- nrow(x_train)
      cv_fold_data <- lapply(seq_len(mbo_folds), function(i) {
        idx_train <- which(folds != i)
        idx_val <- which(folds == i)
        list(
          x_train = .slice_feature_matrix(x_train, idx_train),
          y_train = y_train[idx_train],
          x_val = .slice_feature_matrix(x_train, idx_val),
          y_val = y_train[idx_val],
          offset_args = .extract_sliced_offset_pair(extra_args, idx_train, idx_val, n_tr_total)
        )
      })
    }
    if (use_split) {
      x_train <- .sanitize_feature_matrix(x_train, threads = threads)
      x_val   <- .sanitize_feature_matrix(x_val, threads = threads,
                                          cat_schema = attr(x_train, "cat_schema", exact = TRUE))
    }
    
    keep_models <- isTRUE(extra_args$retain_fold_models)
    strip_shadowed_aliases <- function(params, proposal) {
      p_nms <- names(proposal)
      if ("eta" %in% p_nms) params$learning_rate <- NULL
      if ("learning_rate" %in% p_nms) params$eta <- NULL
      if ("s" %in% p_nms) params$lm_s <- NULL
      if ("lm_s" %in% p_nms) params[["s"]] <- NULL
      if ("realmlp_lr" %in% p_nms) params$lr <- NULL
      if ("lr" %in% p_nms) {
        params$realmlp_lr <- NULL
        params$tabm_lr <- NULL
      }
      if ("realmlp_epochs" %in% p_nms || "tabm_epochs" %in% p_nms) params$epochs <- NULL
      if ("epochs" %in% p_nms) {
        params$realmlp_epochs <- NULL
        params$tabm_epochs <- NULL
      }
      if ("d_block" %in% p_nms) {
        params$tabm_hidden_dim <- NULL
        params$hidden_dim <- NULL
      }
      if ("k_ensemble" %in% p_nms) params$tabm_k <- NULL
      if ("weight_decay" %in% p_nms) params$tabm_weight_decay <- NULL
      if ("dropout" %in% p_nms) params$tabm_dropout <- NULL
      if ("n_blocks" %in% p_nms) params$tabm_n_blocks <- NULL
      if ("n_rounds" %in% p_nms) params$nrounds <- NULL
      if ("nrounds" %in% p_nms) params$n_rounds <- NULL
      if ("stage" %in% p_nms) params$tabweave_stage <- NULL
      if ("tabweave_stage" %in% p_nms) params$stage <- NULL
      params$retain_fold_models <- NULL
      params
    }
    cleanup_fold_list <- function(fl) {
      if (!is.null(fl) && !is.null(base_evaluator$cleanup_func)) {
        for (fr in fl) {
          if (!is.null(fr$model)) {
            tryCatch(base_evaluator$cleanup_func(fr$model), error = function(e) NULL)
          }
        }
      }
    }

    # Cache winning trial outputs so use_fold_data and use_split modes never retrain post-MBO
    best_trial_cache <- new.env(parent = emptyenv())
    best_trial_cache$score <- -Inf
    best_trial_cache$worst_score <- Inf
    best_trial_cache$params <- NULL
    best_trial_cache$res <- NULL
    best_trial_cache$fold_res <- NULL
    best_trial_cache$best_iteration <- NULL
    best_trial_cache$best_lambda <- NULL

    extract_trial_lambda <- function(res) {
      lam <- if (!is.null(res$best_lambda)) res$best_lambda else if (!is.null(res$model$best_lambda)) res$model$best_lambda else NULL
      if (!is.null(lam) && is.numeric(lam) && length(lam) == 1L && is.finite(lam) && lam > 0) {
        as.numeric(lam)
      } else {
        NULL
      }
    }

    sanitize_trial_score <- function(val) {
      if (is.numeric(val) && length(val) == 1L && is.finite(val)) {
        if (val < best_trial_cache$worst_score) best_trial_cache$worst_score <- val
        return(as.numeric(val))
      }
      if (is.finite(best_trial_cache$worst_score)) {
        best_trial_cache$worst_score - max(1.0, 0.1 * abs(best_trial_cache$worst_score))
      } else {
        -1e6
      }
    }

    # Define optimization objective function
    fn <- function(x) {
      # Extract parameters from the MBO proposal and merge with fixed_params and extra args
      trial_params <- utils::modifyList(list(...), fixed_params)
      trial_params <- utils::modifyList(trial_params, x)
      trial_params <- strip_shadowed_aliases(trial_params, x)
      trial_params$fold_data <- NULL
      trial_params$compute_importances <- FALSE
      
      if (use_fold_data) {
        # Global cross-validation mode across pre-computed folds
        scores <- rep(NA_real_, mbo_folds)
        trial_fold_res <- vector("list", mbo_folds)
        trial_lambdas <- numeric(0)
        trial_failed <- FALSE
        for (i in seq_len(mbo_folds)) {
          fd <- fold_data[[i]]
          fold_params <- .apply_offset_pair(trial_params, fd$offset_args)
          if (!keep_models && is.null(fold_params$serializable)) {
            fold_params$serializable <- FALSE
          }
          res <- tryCatch(
            do.call(base_evaluator$train_func, .merge_call_args(
              list(x_train = fd$x_train, y_train = fd$y_train,
                   x_val = fd$x_val, y_val = fd$y_val,
                   task = task, threads = threads, num_class = num_class,
                   metric = metric, verbose = FALSE),
              fold_params
            )),
            error = function(e) NULL
          )
          if (is.null(res) || is.null(res$predictions)) {
            trial_failed <- TRUE
            break
          }
          eval_preds <- res$predictions
          eval_y_val <- fd$y_val
          tt_st_fi <- fd$tt_state
          if (!is.null(tt_st_fi)) {
            if (isTRUE(fd$use_smearing) && !is.null(res$model) && !is.null(fd$y_train_raw)) {
              tt_st_fi <- .estimate_model_train_smearing(
                tt_st_fi, base_model_name, res$model, fd$x_train,
                fd$y_train_raw, task = task, threads = threads
              )
            }
            eval_preds <- .invert_target_transform(eval_preds, tt_st_fi, use_smearing = isTRUE(fd$use_smearing))
            if (!is.null(fd$y_val_raw)) eval_y_val <- fd$y_val_raw
            res$tt_state <- tt_st_fi
          }
          scores[i] <- compute_metric(eval_y_val, eval_preds, task, metric = metric, num_class = num_class, threads = threads)
          res$score <- scores[i]
          res$best_iteration <- extract_best_iteration(res)
          lam_val <- extract_trial_lambda(res)
          if (!is.null(lam_val)) {
            res$best_lambda <- lam_val
            trial_lambdas <- c(trial_lambdas, lam_val)
          }
          if (!keep_models) {
            if (!is.null(base_evaluator$cleanup_func) && !is.null(res$model)) {
              tryCatch(base_evaluator$cleanup_func(res$model), error = function(e) NULL)
            }
            res$model <- NULL
          }
          trial_fold_res[[i]] <- res
        }
        mean_score <- if (trial_failed) NA_real_ else mean(scores)
        is_new_best <- !trial_failed && is.finite(mean_score) &&
          (is.null(best_trial_cache$fold_res) || mean_score > best_trial_cache$score)
        if (is_new_best) {
          if (keep_models && !is.null(best_trial_cache$fold_res)) {
            cleanup_fold_list(best_trial_cache$fold_res)
          }
          best_trial_cache$score <- mean_score
          best_trial_cache$params <- x
          best_trial_cache$fold_res <- trial_fold_res
          best_trial_cache$best_lambda <- if (length(trial_lambdas) > 0L) stats::median(trial_lambdas) else NULL
        } else if (keep_models) {
          cleanup_fold_list(trial_fold_res)
        }
        out_score <- sanitize_trial_score(mean_score)
        if (verbose) {
          param_str <- paste0(names(x), "=", unlist(x), collapse = ", ")
          message(sprintf("  [MBO Eval] %s -> Global CV Fitness: %.4f", param_str, out_score))
        }
        return(out_score)
      } else if (use_split) {
        # Train on split and compute target validation metric
        res <- tryCatch(
          do.call(base_evaluator$train_func, .merge_call_args(
            list(x_train = x_train, y_train = y_train, x_val = x_val, y_val = y_val, task = task, 
                 threads = threads, num_class = num_class, metric = metric, verbose = FALSE),
            trial_params
          )),
          error = function(e) NULL
        )
        score <- if (!is.null(res) && !is.null(res$predictions)) {
          compute_metric(y_val, res$predictions, task, metric = metric, num_class = num_class, threads = threads)
        } else {
          NA_real_
        }
        if (!is.null(res)) res$score <- score
        if (!is.null(res) && is.finite(score) && (is.null(best_trial_cache$res) || score > best_trial_cache$score)) {
          if (!is.null(base_evaluator$cleanup_func) && !is.null(best_trial_cache$res$model)) {
            tryCatch(base_evaluator$cleanup_func(best_trial_cache$res$model), error = function(e) NULL)
          }
          best_trial_cache$score <- score
          best_trial_cache$params <- x
          best_trial_cache$res <- res
        } else {
          if (!is.null(base_evaluator$cleanup_func) && !is.null(res$model)) {
            tryCatch(base_evaluator$cleanup_func(res$model), error = function(e) NULL)
          }
        }
        out_score <- sanitize_trial_score(score)
        if (verbose) {
          param_str <- paste0(names(x), "=", unlist(x), collapse = ", ")
          message(sprintf("  [MBO Eval] %s -> Val Fitness: %.4f", param_str, out_score))
        }
        return(out_score)
      } else {
        # Cross-validation mode across pre-sliced folds
        scores <- rep(NA_real_, mbo_folds)
        trial_best_iters <- integer(0)
        trial_lambdas <- numeric(0)
        trial_failed <- FALSE
        for (i in seq_len(mbo_folds)) {
          fd <- cv_fold_data[[i]]
          fold_params <- .apply_offset_pair(trial_params, fd$offset_args)
          if (is.null(fold_params$serializable)) {
            fold_params$serializable <- FALSE
          }
          
          res <- tryCatch(
            do.call(base_evaluator$train_func, .merge_call_args(
              list(x_train = fd$x_train, 
                   y_train = fd$y_train, 
                   x_val = fd$x_val, 
                   y_val = fd$y_val,
                   task = task, threads = threads, num_class = num_class, 
                   metric = metric, verbose = FALSE),
              fold_params
            )),
            error = function(e) NULL
          )
          if (is.null(res) || is.null(res$predictions)) {
            trial_failed <- TRUE
            break
          }
          iter_val <- extract_best_iteration(res)
          if (!is.null(iter_val)) {
            trial_best_iters <- c(trial_best_iters, iter_val)
          }
          lam_val <- extract_trial_lambda(res)
          if (!is.null(lam_val)) {
            trial_lambdas <- c(trial_lambdas, lam_val)
          }
          if (!is.null(base_evaluator$cleanup_func) && !is.null(res$model)) {
            tryCatch(base_evaluator$cleanup_func(res$model), error = function(e) NULL)
          }
          scores[i] <- compute_metric(fd$y_val, res$predictions, task, metric = metric, num_class = num_class, threads = threads)
        }
        
        mean_score <- if (trial_failed) NA_real_ else mean(scores)
        if (!trial_failed && is.finite(mean_score) && mean_score > best_trial_cache$score) {
          best_trial_cache$score <- mean_score
          best_trial_cache$params <- x
          best_trial_cache$best_iteration <- if (length(trial_best_iters) > 0) as.integer(round(mean(trial_best_iters))) else NULL
          best_trial_cache$best_lambda <- if (length(trial_lambdas) > 0L) stats::median(trial_lambdas) else NULL
        }
        out_score <- sanitize_trial_score(mean_score)
        if (verbose) {
          param_str <- paste0(names(x), "=", unlist(x), collapse = ", ")
          message(sprintf("  [MBO Eval] %s -> CV Fitness: %.4f", param_str, out_score))
        }
        return(out_score)
      }
    }
    
    # 4. Run bbotk/mlr3mbo optimization
    obj_fun_bbotk <- function(xs) {
      params_list <- lapply(xs, function(val) {
        if (is.factor(val)) as.character(val) else val
      })
      score <- fn(params_list)
      list(y = score)
    }
    
    codomain <- paradox::ps(y = paradox::p_dbl(tags = "maximize"))
    
    objective <- bbotk::ObjectiveRFun$new(
      fun = obj_fun_bbotk,
      domain = domain_ps,
      codomain = codomain
    )
    
    if (!mbo_infill_opt %in% c("focussearch", "ea")) {
      stop("mbo_infill_opt must be either 'focussearch' or 'ea'.")
    }
    
    if (mbo_infill_opt == "ea") {
      warning("mbo_infill_opt = 'ea' is deprecated and ignored. mlr3mbo handles infill optimisation internally.", call. = FALSE)
    }
    
    # Ensure initial design size is at least D + 2 for Kriging surrogate stability
    D <- length(domain_ps$ids())
    mbo_init_design <- max(mbo_init_design, D + 2)

    instance <- bbotk::OptimInstanceBatchSingleCrit$new(
      objective = objective,
      search_space = search_ps,
      terminator = bbotk::trm("evals", n_evals = mbo_init_design + mbo_iters)
    )
    
    # Generate initial design in search space
    design <- paradox::generate_design_lhs(search_ps, n = mbo_init_design)$data
    
    # Seed with previous best_params if provided
    if (!is.null(best_params)) {
      req_params <- names(tunable_defs)
      if (all(req_params %in% names(best_params))) {
        seed_list <- best_params[req_params]
        seed_valid <- TRUE
        for (pname in req_params) {
          def <- tunable_defs[[pname]]
          if (is.null(def)) next
          if (def$type %in% c("numeric", "integer")) {
            val <- suppressWarnings(as.numeric(seed_list[[pname]]))
            if (!is.finite(val)) {
              seed_valid <- FALSE
              break
            }
            val <- min(as.numeric(def$upper), max(as.numeric(def$lower), val))
            if (def$type == "numeric" && (isTRUE(def$log) || isTRUE(def$logscale))) {
              val <- log(max(1e-12, val))
              val <- min(log(def$upper), max(log(def$lower), val))
            } else if (def$type == "integer") {
              val <- as.integer(round(val))
            }
            seed_list[[pname]] <- val
          } else if (def$type == "discrete") {
            val_ch <- as.character(seed_list[[pname]])
            lvls_ch <- as.character(def$values)
            if (length(val_ch) != 1L || !(val_ch %in% lvls_ch)) {
              seed_valid <- FALSE
              break
            }
            seed_list[[pname]] <- val_ch
          }
        }
        if (seed_valid) {
          best_df <- data.table::as.data.table(seed_list)
          for (col in names(best_df)) {
            if (is.factor(design[[col]])) {
              best_df[[col]] <- factor(as.character(best_df[[col]]), levels = levels(design[[col]]))
            } else if (is.integer(design[[col]])) {
              best_df[[col]] <- as.integer(best_df[[col]])
            } else if (is.numeric(design[[col]])) {
              best_df[[col]] <- as.numeric(best_df[[col]])
            }
          }
          if (nrow(design) > 1L) {
            design <- rbind(best_df, design[seq_len(nrow(design) - 1L), , drop = FALSE])
          } else {
            design <- best_df
          }
          if (verbose) {
            message("[MBO] Seeding initial design with best parameters from previous tuning.")
          }
        }
      }
    }
    
    # Evaluate initial design points first
    instance$eval_batch(design)
    
    # Run optimization
    optimizer <- bbotk::opt("mbo")
    surrogate <- mlr3mbo::default_surrogate(instance)
    if (inherits(surrogate, "SurrogateLearner")) {
      # Disable mlr3 encapsulation on the surrogate learner: the default
      # "evaluate" method catches a logger serialization error on the trained
      # model object and misreports it as a training failure, triggering the
      # ranger fallback even when training succeeded.
      surrogate$learner$encapsulate(method = "none")
      if (surrogate$learner$id == "regr.km") {
        surrogate$learner$param_set$values$nugget.stability <- 1e-5
      }
    }
    optimizer$surrogate <- surrogate
    optimizer$optimize(instance)
    
    # Extract best hyperparams in real domain coordinates (including fixed_params so unwrapping preserves them)
    best_hyperparams <- if (!is.null(instance$result$x_domain) && length(instance$result$x_domain) > 0L) {
      as.list(instance$result$x_domain[[1]])
    } else {
      as.list(instance$result[, domain_ps$ids(), with = FALSE])
    }
    best_hyperparams <- lapply(names(best_hyperparams), function(pname) {
      val <- best_hyperparams[[pname]]
      if (is.factor(val)) val <- as.character(val)
      def <- tunable_defs[[pname]]
      if (!is.null(def) && identical(def$type, "discrete") && is.numeric(def$values)) {
        if (is.integer(def$values) || all(def$values == as.integer(def$values))) {
          val <- as.integer(val)
        } else {
          val <- as.numeric(val)
        }
      }
      val
    })
    names(best_hyperparams) <- domain_ps$ids()
    if (length(fixed_params) > 0) {
      best_hyperparams <- utils::modifyList(fixed_params, best_hyperparams)
    }
    
    if (verbose) {
      message(sprintf("[MBO] Optimization Complete for %s. Best parameters: %s",
                      base_model_name, paste0(names(best_hyperparams), "=", unlist(best_hyperparams), collapse = ", ")))
    }
    
    # 5. Return cached winning trial outputs (or train on full data when no split/fold_data was used)
    if (use_fold_data) {
      if (!is.null(best_trial_cache$fold_res)) {
        all_null_imp <- all(vapply(best_trial_cache$fold_res, function(fr) is.null(fr$importances), logical(1L)))
        if (want_importances && all_null_imp && length(fold_data) >= 1L) {
          fd1 <- fold_data[[1L]]
          imp_params <- utils::modifyList(list(...), fixed_params)
          imp_params <- utils::modifyList(imp_params, best_hyperparams)
          imp_params <- strip_shadowed_aliases(imp_params, best_hyperparams)
          imp_params$fold_data <- NULL
          imp_params$compute_importances <- TRUE
          if (is.null(imp_params$serializable)) {
            imp_params$serializable <- FALSE
          }
          imp_params <- .apply_offset_pair(imp_params, fd1$offset_args)
          imp_res <- tryCatch(
            do.call(base_evaluator$train_func, .merge_call_args(
              list(x_train = fd1$x_train, y_train = fd1$y_train,
                   x_val = fd1$x_val, y_val = fd1$y_val,
                   task = task, threads = threads, num_class = num_class,
                   metric = metric, verbose = FALSE),
              imp_params
            )),
            error = function(e) NULL
          )
          if (!is.null(imp_res)) {
            if (!is.null(imp_res$importances)) {
              best_trial_cache$fold_res[[1L]]$importances <- imp_res$importances
            }
            if (!is.null(base_evaluator$cleanup_func) && !is.null(imp_res$model)) {
              tryCatch(base_evaluator$cleanup_func(imp_res$model), error = function(e) NULL)
            }
          }
        }
        out <- list(
          best_params = best_hyperparams,
          fold_res = best_trial_cache$fold_res,
          score = best_trial_cache$score
        )
        if (!is.null(best_trial_cache$best_lambda)) {
          out$best_lambda <- best_trial_cache$best_lambda
        }
        return(out)
      }
      final_params <- utils::modifyList(list(...), fixed_params)
      final_params <- utils::modifyList(final_params, best_hyperparams)
      final_params <- strip_shadowed_aliases(final_params, best_hyperparams)
      final_params$fold_data <- NULL
      if (is.null(final_params$compute_importances)) {
        final_params$compute_importances <- FALSE
      }

      fold_res <- vector("list", mbo_folds)
      for (i in seq_len(mbo_folds)) {
        fd <- fold_data[[i]]
        fold_final_params <- .apply_offset_pair(final_params, fd$offset_args)
        fold_res[[i]] <- do.call(base_evaluator$train_func, .merge_call_args(
          list(x_train = fd$x_train, y_train = fd$y_train,
               x_val = fd$x_val, y_val = fd$y_val,
               task = task, threads = threads, num_class = num_class,
               metric = metric, verbose = FALSE),
          fold_final_params
        ))
      }
      return(list(
        best_params = best_hyperparams,
        fold_res = fold_res
      ))
    }

    if (use_split && !is.null(best_trial_cache$res)) {
      final_res <- best_trial_cache$res
      final_res$best_params <- best_hyperparams
      if (is.null(final_res$best_lambda) && !is.null(final_res$model$best_lambda)) {
        final_res$best_lambda <- final_res$model$best_lambda
      }
      return(final_res)
    }

    final_params <- utils::modifyList(list(...), fixed_params)
    final_params <- utils::modifyList(final_params, best_hyperparams)
    final_params <- strip_shadowed_aliases(final_params, best_hyperparams)
    final_params$fold_data <- NULL
    if (!is.null(best_trial_cache$best_lambda) && is.null(final_params$lambda)) {
      final_params$lambda <- best_trial_cache$best_lambda
    }
    target_iters <- NULL
    if (!use_split && !use_fold_data && !is.null(best_trial_cache$best_iteration)) {
      avg_train_size <- mean(vapply(cv_fold_data, function(fd) nrow(fd$x_train), numeric(1)))
      target_iters <- if (.evaluator_scales_iterations(base_model_name)) {
        scale_evaluator_iterations(base_model_name, best_trial_cache$best_iteration, avg_train_size, nrow(x_train))
      } else {
        as.integer(best_trial_cache$best_iteration)
      }
      final_params <- apply_iteration_target(final_params, target_iters, base_model_name)
    }
    final_res <- do.call(base_evaluator$train_func, .merge_call_args(
      list(x_train = x_train, y_train = y_train, x_val = x_val, y_val = y_val, task = task, 
           threads = threads, num_class = num_class, metric = metric, verbose = verbose),
      final_params
    ))
    if (!is.null(target_iters)) {
      final_res$best_iteration <- target_iters
    }
    if (is.null(final_res$best_lambda)) {
      if (!is.null(final_res$model$best_lambda)) {
        final_res$best_lambda <- final_res$model$best_lambda
      } else if (!is.null(best_trial_cache$best_lambda)) {
        final_res$best_lambda <- best_trial_cache$best_lambda
      }
    }
    final_res$best_params <- best_hyperparams
    return(final_res)
  }
  
  # 6. Register under the new tuner name
  register_evaluator(
    name = tuner_name,
    train_func = tuned_train_func,
    predict_func = base_evaluator$predict_func,
    cleanup_func = base_evaluator$cleanup_func,
    base_evaluator = base_model_name,
    traits = if (!is.null(base_evaluator$traits)) base_evaluator$traits else list()
  )
}
