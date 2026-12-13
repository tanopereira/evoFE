#' Internal Caruana Greedy Selection Engine
#' @keywords internal
#' @noRd
caruana_select <- function(y_true, val_preds_list, task, metric, rounds = 50,
                           patience = 15, bag_samples = FALSE, bag_bags = 5,
                           sample_ratio = 0.8, pair_lookahead = FALSE,
                           seed = NULL, num_class = NULL, rank_average = FALSE,
                           stack_space = "prob", verbose = FALSE) {

  n_candidates <- length(val_preds_list)
  candidate_names <- names(val_preds_list)
  n_obs <- if (is.matrix(val_preds_list[[1]])) nrow(val_preds_list[[1]]) else length(val_preds_list[[1]])
  w_fmt <- nchar(as.character(rounds))

  if (isTRUE(rank_average)) {
    val_preds_list <- lapply(val_preds_list, rank_transform_predictions)
  }

  use_logit <- identical(stack_space, "logit") && task %in% c("classification", "multiclass") && !isTRUE(rank_average)
  eff_space <- if (use_logit) "logit" else "prob"
  work_preds_list <- if (use_logit) lapply(val_preds_list, .prob_to_logit) else val_preds_list
  cm_fast <- if (!is.function(metric)) canonical_metric_name(metric, task) else NULL

  eval_fitness <- function(y, p) {
    if (is.null(p) || length(p) == 0L) return(-Inf)
    if (is.matrix(p)) {
      mask <- !is.na(p[, 1]) & !is.na(y)
      if (!any(mask)) return(-Inf)
      res <- tryCatch(
        compute_metric(y[mask], p[mask, , drop = FALSE], task = task, metric = metric, num_class = num_class),
        error = function(e) -Inf
      )
      if (is.na(res) || is.nan(res)) -Inf else res
    } else {
      mask <- !is.na(p) & !is.na(y)
      if (!any(mask)) return(-Inf)
      res <- tryCatch(
        compute_metric(y[mask], p[mask], task = task, metric = metric),
        error = function(e) -Inf
      )
      if (is.na(res) || is.nan(res)) -Inf else res
    }
  }

  blend_preds <- function(current_sum, new_preds, count) {
    if (count == 0) return(new_preds)
    (current_sum * count + new_preds) / (count + 1)
  }

  run_with_seed <- function(seed_val, code) {
    with_seed(seed_val, code)
  }

  run_greedy_trajectory <- function(y_eval, preds_eval, max_rounds, early_patience, is_verbose = FALSE) {
    first_p <- preds_eval[[1]]
    n_eval <- if (is.matrix(first_p)) nrow(first_p) else length(first_p)
    valid_mask <- if (!is.null(y_eval)) !is.na(y_eval) else rep(TRUE, n_eval)
    for (p_v in preds_eval) {
      valid_mask <- valid_mask & (if (is.matrix(p_v)) !is.na(p_v[, 1]) else !is.na(p_v))
    }
    if (!any(valid_mask)) {
      return(list(weights = stats::setNames(rep(1 / n_candidates, n_candidates), candidate_names), best_score = -Inf, best_step = 1L, history = NULL))
    }
    if (!all(valid_mask)) {
      y_eval <- if (is.matrix(y_eval)) y_eval[valid_mask, , drop = FALSE] else y_eval[valid_mask]
      preds_eval <- lapply(preds_eval, function(p) {
        if (is.matrix(p)) p[valid_mask, , drop = FALSE] else p[valid_mask]
      })
    }

    # Fast O(M) exact residual-Gram-matrix trajectory for regression RMSE on large N
    if (identical(task, "regression") && identical(cm_fast, "rmse")) {
      y_num_fast <- as.numeric(y_eval)
      n_fast <- length(y_num_fast)
      fin_all <- n_fast >= 1L && all(is.finite(y_num_fast)) &&
        all(vapply(preds_eval, function(p) !is.matrix(p) && length(p) == n_fast && all(is.finite(p)), logical(1L)))
      if (fin_all) {
        R_mat <- matrix(0.0, nrow = n_fast, ncol = n_candidates)
        for (j in seq_len(n_candidates)) {
          R_mat[, j] <- as.numeric(preds_eval[[candidate_names[j]]]) - y_num_fast
        }
        G_res <- crossprod(R_mat) / n_fast
        rm(R_mat)
        diag_G <- diag(G_res)
        init_scores <- stats::setNames(-sqrt(pmax(0.0, diag_G)), candidate_names)
        best_init_idx <- which.max(init_scores)
        if (length(best_init_idx) == 0L || is.na(best_init_idx)) best_init_idx <- 1L
        best_init_name <- candidate_names[best_init_idx]

        counts <- stats::setNames(rep(0L, n_candidates), candidate_names)
        counts[best_init_idx] <- 1L
        g_sum <- as.numeric(G_res[, best_init_idx])
        q_sum <- as.numeric(diag_G[best_init_idx])
        current_score <- as.numeric(init_scores[best_init_idx])

        best_score <- current_score
        best_counts <- counts
        best_step <- 1L
        no_improve <- 0L

        if (is_verbose) {
          message(sprintf("  [Round %*d/%d] Initialized with %s -> Fitness: %.4f",
                          w_fmt, 1, max_rounds, best_init_name, current_score))
        }

        history <- data.frame(
          round = 1:max_rounds,
          selected_model = character(max_rounds),
          fitness = numeric(max_rounds),
          stringsAsFactors = FALSE
        )
        history$selected_model[1L] <- best_init_name
        history$fitness[1L] <- current_score

        if (max_rounds > 1L) {
          r <- 2L
          while (r <= max_rounds) {
            r_dbl <- as.numeric(r)
            q_cands <- q_sum + 2.0 * g_sum + diag_G
            step1_vec <- -sqrt(pmax(0.0, q_cands) / (r_dbl * r_dbl))
            best_j <- which.max(step1_vec)
            best_cand <- candidate_names[best_j]
            best_cand_score <- step1_vec[best_j]

            used_pair <- FALSE
            if (isTRUE(pair_lookahead) && r + 1L <= max_rounds && n_candidates >= 2L) {
              ord_s1 <- order(step1_vec, decreasing = TRUE)
              top_idx <- ord_s1[seq_len(min(length(ord_s1), 8L))]
              best_pair_score <- -Inf
              best_j1 <- NA_integer_
              best_j2 <- NA_integer_
              best_p1_score <- -Inf
              r2_denom <- (r_dbl + 1.0) * (r_dbl + 1.0)
              top_pos <- rep(NA_integer_, n_candidates)
              top_pos[top_idx] <- seq_along(top_idx)

              for (p1_pos in seq_along(top_idx)) {
                j1 <- top_idx[p1_pos]
                s1 <- step1_vec[j1]
                q1_base <- q_sum + 2.0 * g_sum[j1] + diag_G[j1]
                for (j2 in seq_len(n_candidates)) {
                  p2_pos <- top_pos[j2]
                  if (!is.na(p2_pos) && p2_pos < p1_pos) next
                  q12 <- q1_base + 2.0 * (g_sum[j2] + G_res[j1, j2]) + diag_G[j2]
                  s2 <- -sqrt(max(0.0, q12) / r2_denom)
                  if (is.finite(s2) && s2 > best_pair_score) {
                    best_pair_score <- s2
                    best_j1 <- j1
                    best_j2 <- j2
                    best_p1_score <- s1
                  }
                }
              }

              if (!is.na(best_j1) && !is.na(best_j2) &&
                  best_pair_score > best_cand_score + 1e-7 &&
                  !(best_j1 == best_j && best_j2 == best_j)) {
                used_pair <- TRUE
                best_p1 <- candidate_names[best_j1]
                best_p2 <- candidate_names[best_j2]
                counts[best_j1] <- counts[best_j1] + 1L
                counts[best_j2] <- counts[best_j2] + 1L
                q_sum <- q_sum + 2.0 * (g_sum[best_j1] + g_sum[best_j2] + G_res[best_j1, best_j2]) +
                  diag_G[best_j1] + diag_G[best_j2]
                g_sum <- g_sum + G_res[, best_j1] + G_res[, best_j2]

                history$selected_model[r] <- best_p1
                history$fitness[r] <- best_p1_score

                r2 <- r + 1L
                current_score <- best_pair_score
                if (current_score > best_score + 1e-7) {
                  best_score <- current_score
                  best_counts <- counts
                  best_step <- r2
                  no_improve <- 0L
                } else {
                  no_improve <- no_improve + 1L
                }

                if (is_verbose) {
                  imp_tag <- if (current_score >= best_score) " (Improved!)" else ""
                  message(sprintf("  [Round %*d-%d/%d] Selected pair (%s, %s) -> Ensemble Fitness: %.4f%s",
                                  w_fmt, r, r2, max_rounds, best_p1, best_p2, current_score, imp_tag))
                }

                history$selected_model[r2] <- best_p2
                history$fitness[r2] <- current_score

                if (no_improve >= early_patience) {
                  if (is_verbose) {
                    message(sprintf("  Early stopping at round %d (no improvement for %d rounds; best fitness: %.4f at round %d).",
                                    r2, early_patience, best_score, best_step))
                  }
                  history <- history[1:r2, , drop = FALSE]
                  break
                }
                r <- r + 2L
                next
              }
            }

            counts[best_j] <- counts[best_j] + 1L
            q_sum <- q_cands[best_j]
            g_sum <- g_sum + G_res[, best_j]
            current_score <- best_cand_score

            if (current_score > best_score + 1e-7) {
              best_score <- current_score
              best_counts <- counts
              best_step <- r
              no_improve <- 0L
            } else {
              no_improve <- no_improve + 1L
            }

            if (is_verbose) {
              imp_tag <- if (current_score >= best_score) " (Improved!)" else ""
              message(sprintf("  [Round %*d/%d] Selected %s -> Ensemble Fitness: %.4f%s",
                              w_fmt, r, max_rounds, best_cand, current_score, imp_tag))
            }

            history$selected_model[r] <- best_cand
            history$fitness[r] <- current_score

            if (no_improve >= early_patience) {
              if (is_verbose) {
                message(sprintf("  Early stopping at round %d (no improvement for %d rounds; best fitness: %.4f at round %d).",
                                r, early_patience, best_score, best_step))
              }
              history <- history[1:r, , drop = FALSE]
              break
            }
            r <- r + 1L
          }
        }

        return(list(weights = best_counts / sum(best_counts), best_score = best_score, best_step = best_step, history = history))
      }
    }

    eval_fn <- if (identical(task, "regression") && identical(cm_fast, "rmse")) {
      y_num <- as.numeric(y_eval)
      function(y, p) {
        pv <- as.numeric(p)
        if (any(!is.finite(pv))) return(-Inf)
        -sqrt(mean((pv - y_num)^2))
      }
    } else if (identical(task, "classification") && identical(cm_fast, "logloss")) {
      y_bin <- encode_binary_target(y_eval)
      if (use_logit) {
        function(y, p) {
          pv <- as.numeric(p)
          if (any(!is.finite(pv))) return(-Inf)
          pc <- pmin(pmax(pv, -34.538776), 34.538776)
          exp(-mean(log1p(exp(-abs(pc))) + pmax(pc, 0.0) - y_bin * pc))
        }
      } else {
        function(y, p) {
          pv <- as.numeric(p)
          if (any(!is.finite(pv))) return(-Inf)
          pc <- pmax(pmin(pv, 1.0 - 1e-15), 1e-15)
          exp(mean(y_bin * log(pc) + (1.0 - y_bin) * log(1.0 - pc)))
        }
      }
    } else if (identical(task, "multiclass") && identical(cm_fast, "logloss") && !is.null(num_class)) {
      y_col <- .encode_multiclass_zero_index(y_eval, num_class) + 1L
      idx_mc <- cbind(seq_len(length(y_col)), y_col)
      n_mc <- length(y_col)
      if (use_logit) {
        function(y, p) {
          if (any(!is.finite(p))) return(-Inf)
          rmax <- p[cbind(seq_len(n_mc), max.col(p, ties.method = "first"))]
          exp(-mean(rmax + log(rowSums(exp(p - rmax))) - p[idx_mc]))
        }
      } else {
        function(y, p) {
          pr <- p[idx_mc]
          if (any(!is.finite(pr))) return(-Inf)
          exp(mean(log(pmax(pmin(pr, 1.0 - 1e-15), 1e-15))))
        }
      }
    } else {
      function(y, p) {
        p_eval <- if (use_logit) .logit_to_prob(p) else p
        res <- tryCatch(
          compute_metric(y, p_eval, task = task, metric = metric, num_class = num_class),
          error = function(e) -Inf
        )
        if (length(res) != 1L || !is.finite(res)) -Inf else res
      }
    }

    init_scores <- vapply(candidate_names, function(nm) eval_fn(y_eval, preds_eval[[nm]]), double(1))
    best_init_idx <- which.max(init_scores)
    if (length(best_init_idx) == 0 || is.na(best_init_idx)) best_init_idx <- 1L
    best_init_name <- candidate_names[best_init_idx]

    counts <- stats::setNames(rep(0L, n_candidates), candidate_names)
    counts[best_init_name] <- 1L
    current_blend <- preds_eval[[best_init_name]]
    current_score <- init_scores[best_init_idx]

    best_score <- current_score
    best_counts <- counts
    best_step <- 1L
    no_improve <- 0L

    if (is_verbose) {
      message(sprintf("  [Round %*d/%d] Initialized with %s -> Fitness: %.4f", w_fmt, 1, max_rounds, best_init_name, current_score))
    }

    history <- data.frame(
      round = 1:max_rounds,
      selected_model = character(max_rounds),
      fitness = numeric(max_rounds),
      stringsAsFactors = FALSE
    )
    history$selected_model[1] <- best_init_name
    history$fitness[1] <- current_score

    if (max_rounds > 1L) {
      r <- 2L
      while (r <= max_rounds) {
        best_cand <- NULL
        best_cand_score <- -Inf
        best_cand_blend <- NULL
        step1_scores <- stats::setNames(rep(-Inf, length(candidate_names)), candidate_names)
        step1_blends <- vector("list", length(candidate_names))
        names(step1_blends) <- candidate_names

        for (nm in candidate_names) {
          cand_p <- preds_eval[[nm]]
          cand_blend <- blend_preds(current_blend, cand_p, r - 1L)
          score <- eval_fn(y_eval, cand_blend)
          if (is.finite(score)) {
            step1_scores[[nm]] <- score
            step1_blends[[nm]] <- cand_blend
            if (score > best_cand_score) {
              best_cand_score <- score
              best_cand <- nm
              best_cand_blend <- cand_blend
            }
          }
        }

        used_pair <- FALSE
        if (isTRUE(pair_lookahead) && r + 1L <= max_rounds && length(candidate_names) >= 2L) {
          ord_s1 <- order(step1_scores, decreasing = TRUE)
          top_m <- candidate_names[ord_s1[seq_len(min(length(ord_s1), 8L))]]
          best_pair_score <- -Inf
          best_p1 <- NULL
          best_p2 <- NULL
          best_p1_blend <- NULL
          best_p2_blend <- NULL
          best_p1_score <- -Inf

          top_pos <- stats::setNames(seq_along(top_m), top_m)
          for (nm1 in top_m) {
            b1 <- step1_blends[[nm1]]
            s1 <- step1_scores[[nm1]]
            if (is.null(b1)) next
            p1_idx <- top_pos[[nm1]]
            for (nm2 in candidate_names) {
              p2_idx <- top_pos[nm2]
              if (!is.na(p2_idx) && p2_idx < p1_idx) next
              b2 <- blend_preds(b1, preds_eval[[nm2]], r)
              s2 <- eval_fn(y_eval, b2)
              if (is.finite(s2) && s2 > best_pair_score) {
                best_pair_score <- s2
                best_p1 <- nm1
                best_p2 <- nm2
                best_p1_blend <- b1
                best_p2_blend <- b2
                best_p1_score <- s1
              }
            }
          }

          if (!is.null(best_p1) && !is.null(best_p2) &&
              best_pair_score > best_cand_score + 1e-7 &&
              !(identical(best_p1, best_cand) && identical(best_p2, best_cand))) {
            used_pair <- TRUE
            counts[best_p1] <- counts[best_p1] + 1L
            history$selected_model[r] <- best_p1
            history$fitness[r] <- best_p1_score

            r2 <- r + 1L
            counts[best_p2] <- counts[best_p2] + 1L
            current_blend <- best_p2_blend
            current_score <- best_pair_score

            if (current_score > best_score + 1e-7) {
              best_score <- current_score
              best_counts <- counts
              best_step <- r2
              no_improve <- 0L
            } else {
              no_improve <- no_improve + 1L
            }

            if (is_verbose) {
              imp_tag <- if (current_score >= best_score) " (Improved!)" else ""
              message(sprintf("  [Round %*d-%d/%d] Selected pair (%s, %s) -> Ensemble Fitness: %.4f%s",
                              w_fmt, r, r2, max_rounds, best_p1, best_p2, current_score, imp_tag))
            }

            history$selected_model[r2] <- best_p2
            history$fitness[r2] <- current_score

            if (no_improve >= early_patience) {
              if (is_verbose) {
                message(sprintf("  Early stopping at round %d (no improvement for %d rounds; best fitness: %.4f at round %d).",
                                r2, early_patience, best_score, best_step))
              }
              history <- history[1:r2, , drop = FALSE]
              break
            }
            r <- r + 2L
            next
          }
        }

        if (!is.null(best_cand)) {
          counts[best_cand] <- counts[best_cand] + 1L
          current_blend <- best_cand_blend
          current_score <- best_cand_score

          if (current_score > best_score + 1e-7) {
            best_score <- current_score
            best_counts <- counts
            best_step <- r
            no_improve <- 0L
          } else {
            no_improve <- no_improve + 1L
          }

          if (is_verbose) {
            imp_tag <- if (current_score >= best_score) " (Improved!)" else ""
            message(sprintf("  [Round %*d/%d] Selected %s -> Ensemble Fitness: %.4f%s", w_fmt, r, max_rounds, best_cand, current_score, imp_tag))
          }
        }

        history$selected_model[r] <- if (!is.null(best_cand)) best_cand else best_init_name
        history$fitness[r] <- current_score

        if (no_improve >= early_patience) {
          if (is_verbose) {
            message(sprintf("  Early stopping at round %d (no improvement for %d rounds; best fitness: %.4f at round %d).",
                            r, early_patience, best_score, best_step))
          }
          history <- history[1:r, , drop = FALSE]
          break
        }
        r <- r + 1L
      }
    }

    list(weights = best_counts / sum(best_counts), best_score = best_score, best_step = best_step, history = history)
  }

  selection_res <- if (!bag_samples || bag_bags <= 1) {
    run_with_seed(seed, function() {
      run_greedy_trajectory(y_true, work_preds_list, rounds, patience, is_verbose = verbose)
    })
  } else {
    run_with_seed(seed, function() {
      bag_w_list <- vector("list", bag_bags)
      if (verbose) {
        message(sprintf("  Running Bagged Caruana Ensemble Selection over %d bootstrap bags...", bag_bags))
      }
      for (b in seq_len(bag_bags)) {
        boot_idx <- sample(seq_len(n_obs), size = max(2L, min(n_obs, round(n_obs * sample_ratio))), replace = TRUE)
        y_boot <- if (is.matrix(y_true)) y_true[boot_idx, , drop = FALSE] else y_true[boot_idx]
        preds_boot <- lapply(work_preds_list, function(p) {
          if (is.matrix(p)) p[boot_idx, , drop = FALSE] else p[boot_idx]
        })
        res_b <- run_greedy_trajectory(y_boot, preds_boot, rounds, patience, is_verbose = FALSE)
        bag_w_list[[b]] <- res_b$weights
      }
      avg_w <- Reduce("+", bag_w_list) / bag_bags
      list(weights = avg_w, history = NULL)
    })
  }

  final_w <- selection_res$weights
  final_blend <- .blend_ensemble_preds(val_preds_list, final_w, stack_space = eff_space)
  final_fitness <- eval_fitness(y_true, final_blend)

  list(
    weights = final_w,
    history = selection_res$history,
    final_fitness = final_fitness
  )
}
