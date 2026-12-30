#' Mutate an individual
#'
#' @param ind An evo_individual.
#' @param verbose Logical. Whether to print mutation details.
#' @param force_add Logical. If TRUE, forces adding a new gene.
#' @param importances A numeric vector of feature importances.
#' @param temperature A numeric temperature value controlling selection weights.
#' @param task The task type ("classification", "regression", or "multiclass")
#' @param tested_gene_outputs Character vector of gene output names that have
#'   been evaluated in a previous generation and are safe for chaining. When
#'   NULL (default), all existing gene outputs are available. Pass character(0)
#'   to block all chaining (e.g. during initialization).
#' @param allowed_transformers A character vector of allowed transformer names,
#'   or NULL/"all" to allow all.
#' @param migrated_genes A list of genes migrated from other islands.
#' @param gene_migration_prob Probability of selecting a migrated gene during mutation.
#' @param raw_toggle_prob Numeric in \code{[0, 1]}. Probability that a mutation
#'   event toggles one or more raw input features in the individual's active
#'   mask rather than adding/modifying/removing a gene.  Default \code{0.15}.
#' @param recalculate_mask_prob Numeric in \code{[0, 1]}. Probability that a
#'   mutation event completely recalculates the active raw feature mask from
#'   scratch using feature importances.  Default \code{0.05}.
#' @param transformer_bandit Optional adaptive per-island transformer bandit state
#'   produced by \code{.init_transformer_bandit()}. When \code{NULL} (default),
#'   transformers are sampled uniformly.
#' @param stagnation_ratio Numeric in \code{[0, 1]}. Current island stagnation ratio
#'   used to widen bandit exploration under stagnation. Default \code{0.0}.
#' @param residual_proposals Optional list of C++ residual-guided gene proposals
#'   produced by \code{.build_residual_proposals()}. When \code{NULL} (default),
#'   mutations sample strictly via the bandit or uniform sampling.
#' @return An \code{evo_individual} with the mutation applied
#'   (gene added, removed, or modified) and \code{fitness} reset
#'   to \code{NA_real_}.
#' @examples
#' \donttest{
#' ind <- create_individual(
#'   numeric_cols = c("a", "b"),
#'   categorical_cols = c("c")
#' )
#' mutated_ind <- mutate(ind)
#' }
#' @export
mutate <- function(ind, verbose = FALSE, force_add = FALSE, importances = numeric(0), temperature = 1.0, task = "classification", tested_gene_outputs = NULL, allowed_transformers = NULL, migrated_genes = list(), gene_migration_prob = 0.2, raw_toggle_prob = 0.15, recalculate_mask_prob = 0.05, transformer_bandit = NULL, stagnation_ratio = 0.0, residual_proposals = NULL) {
  if (length(ind$all_numeric_cols) == 0 && length(ind$all_categorical_cols) == 0 && length(ind$all_datetime_cols) == 0) return(ind)
  orig_fitness <- if (!is.null(ind$fitness) && is.finite(ind$fitness)) as.numeric(ind$fitness) else NA_real_
  mut_meta <- NULL
  
  if (!force_add) {
    r <- stats::runif(1)
    if (r < recalculate_mask_prob) {
      return(recalculate_mask(ind, importances = importances, temperature = temperature, verbose = verbose))
    } else if (r < recalculate_mask_prob + raw_toggle_prob) {
      return(toggle_raw_feature(ind, importances = importances, temperature = temperature, verbose = verbose))
    }
  }
  
  # Categorize existing gene outputs by type, restricted to tested genes
  gene_num <- character(0)
  gene_cat <- character(0)
  gene_date <- character(0)
  for (gene in ind$genes) {
    # Skip if this gene's output hasn't been evaluated yet
    if (!is.null(tested_gene_outputs) && !(gene$output_col %in% tested_gene_outputs)) {
      next
    }
    t_def <- evo_transformers[[gene$transformer_name]]
    out_type <- if (!is.null(t_def$output_type)) t_def$output_type else "numeric"
    if (out_type == "categorical") {
      gene_cat <- c(gene_cat, gene$output_col)
    } else if (out_type == "datetime") {
      gene_date <- c(gene_date, gene$output_col)
    } else {
      gene_num <- c(gene_num, gene$output_col)
    }
  }
  tainted_cols <- .classify_tainted_genes(ind$genes)$tainted_cols

  if (length(importances) > 0) {
    importances[!is.finite(importances) | importances < 0] <- 0
    imp_sum <- sum(importances, na.rm = TRUE)
    if (imp_sum > 0) {
      importances <- importances / imp_sum
    }
  }
  clean_importances <- importances[!is.na(importances) & is.finite(importances) & importances > 0]
  baseline <- if (length(clean_importances) > 0) min(clean_importances) else 0.01
  active_raw_cols <- c(ind$numeric_cols, ind$categorical_cols, ind$datetime_cols)
  all_raw_cols <- c(ind$all_numeric_cols, ind$all_categorical_cols, ind$all_datetime_cols)

  weighted_sample <- function(cols, size, replace = FALSE) {
    if (length(cols) == 0L || size <= 0L) return(character(0))
    if (length(cols) == 1L) return(if (replace) rep(cols, size) else cols)
    if (length(importances) == 0L) return(sample(cols, size, replace = replace))

    is_active_vec <- !(cols %in% all_raw_cols) | (cols %in% active_raw_cols)
    vals <- unname(importances[cols])
    bad_v <- is.na(vals) | !is.finite(vals)
    if (any(bad_v)) vals[bad_v] <- baseline

    eff_temp <- max(1e-6, temperature / max(1.0, length(cols)))
    max_v <- if (any(is_active_vec)) max(vals[is_active_vec]) else max(vals)
    weights <- exp((vals - max_v) / eff_temp)
    weights[is.na(weights) | !is.finite(weights) | weights < 0] <- 0

    if (any(is_active_vec)) {
      weights[is_active_vec] <- pmax(weights[is_active_vec], 1e-10)
    }
    if (any(is_active_vec) && any(!is_active_vec)) {
      n_inactive <- sum(!is_active_vec)
      active_w <- weights[is_active_vec]
      active_floor <- min(active_w)
      active_sum <- sum(active_w)
      inactive_w <- min(0.05 * active_floor, 0.05 * active_sum / max(1L, n_inactive))
      weights[!is_active_vec] <- max(1e-12, inactive_w)
    }

    if (!replace && sum(weights > 0) < size) {
      weights <- weights + 1e-10
    }
    if (sum(weights) == 0) {
      weights <- rep(1.0, length(weights))
    }

    sample(cols, size, replace = replace, prob = weights)
  }
  
  mut_type <- 3 # Default to Add
  if (!force_add && length(ind$genes) > 0) {
    r <- stats::runif(1)
    if (r < 0.33) {
      mut_type <- 1 # Remove
    } else if (r < 0.66) {
      mut_type <- 2 # Modify
    }
  }
  
  if (mut_type == 1) {
    # Importance-guided gene removal: protect parents of high-importance downstream chains
    if (length(importances) > 0 && length(ind$genes) > 1) {
      gene_imps <- vapply(ind$genes, function(g) {
        deps <- .gene_dependents(g$output_col, ind$genes)
        rel_cols <- c(g$output_col, deps)
        vals <- unname(importances[rel_cols])
        vals[is.na(vals) | !is.finite(vals)] <- 0.0
        max(vals)
      }, numeric(1))
      # Invert: low importance -> high removal probability
      removal_weights <- 1 / (gene_imps + 1e-8)
      removal_weights[!is.finite(removal_weights)] <- 1
      idx <- sample(seq_along(ind$genes), 1, prob = removal_weights)
    } else {
      idx <- sample(seq_along(ind$genes), 1)
    }
    removed <- ind$genes[[idx]]
    ind$genes <- ind$genes[-idx]
    ind$fitness <- NA_real_
    if (verbose) {
      message(sprintf("    [Mutation] Removed gene: %s (%s)", removed$output_col, gene_to_formula(removed)))
    }
  } else if (mut_type == 2) {
    # Enriched Modify mutation: pick a random gene, then apply one of 4 sub-operations
    idx <- sample(seq_along(ind$genes), 1)
    gene_to_mod <- ind$genes[[idx]]
    t_name <- gene_to_mod$transformer_name
    t_def <- evo_transformers[[t_name]]
    is_multi <- t_def$type %in% c("multivariate", "supervised_multivariate")
    old_formula <- gene_to_formula(gene_to_mod)

    blocked_deps <- .gene_dependents(gene_to_mod$output_col, ind$genes)
    blocked_self <- unique(c(gene_to_mod$output_col, blocked_deps))
    gene_num_ex <- setdiff(gene_num, blocked_self)
    gene_cat_ex <- setdiff(gene_cat, blocked_self)
    gene_date_ex <- setdiff(gene_date, blocked_self)
    avail_num <- c(ind$all_numeric_cols, gene_num_ex)
    avail_cat <- c(ind$all_categorical_cols, gene_cat_ex)
    avail_date <- c(ind$all_datetime_cols, gene_date_ex)
    dep_requires_unsup <- length(blocked_deps) > 0L && any(vapply(ind$genes, function(g) {
      (g$output_col %in% blocked_deps) && .requires_unsupervised_inputs(g$transformer_name)
    }, logical(1)))
    if ((.requires_unsupervised_inputs(t_name) || dep_requires_unsup) && length(tainted_cols) > 0L) {
      avail_num <- setdiff(avail_num, tainted_cols)
      avail_cat <- setdiff(avail_cat, tainted_cols)
      avail_date <- setdiff(avail_date, tainted_cols)
    }
    is_bgpca <- identical(t_name, "between_group_pca")
    is_mixed_pair <- identical(t_def$input_type, "mixed") && t_def$type %in% c("binary", "supervised_binary")
    avail_for_type <- if (t_def$input_type == "numeric") {
      avail_num
    } else if (t_def$input_type == "categorical") {
      avail_cat
    } else if (t_def$input_type == "datetime") {
      avail_date
    } else if (is_bgpca) {
      avail_num
    } else {
      c(avail_cat, avail_num)
    }
    unused <- if (is_bgpca) {
      setdiff(avail_num, gene_to_mod$input_cols[-1L])
    } else {
      setdiff(avail_for_type, gene_to_mod$input_cols)
    }
    
    n_avail_max <- if (is_bgpca) 1L + length(avail_num) else length(avail_for_type)
    max_cols <- transformer_max_cols(
      t_name, n_avail_max,
      is_multi = is_multi,
      current_len = length(gene_to_mod$input_cols),
      mode = "modify"
    )
    min_cols <- if (is_bgpca) 3L else 2L
    
    # Determine which sub-operations are applicable
    can_add_col <- is_multi && length(unused) > 0 && length(gene_to_mod$input_cols) < max_cols
    can_remove_col <- is_multi && length(gene_to_mod$input_cols) > min_cols
    can_swap_col <- if (is_mixed_pair) {
      length(setdiff(avail_cat, gene_to_mod$input_cols[1L])) > 0 ||
        length(setdiff(avail_num, gene_to_mod$input_cols[2L])) > 0
    } else if (is_bgpca) {
      length(setdiff(avail_cat, gene_to_mod$input_cols[1L])) > 0 || length(unused) > 0
    } else {
      length(gene_to_mod$input_cols) > 0 && length(unused) > 0
    }
    can_mutate_params <- length(gene_to_mod$params) > 0
    
    applicable_ops <- c()
    if (can_add_col) applicable_ops <- c(applicable_ops, "add_col")
    if (can_remove_col) applicable_ops <- c(applicable_ops, "remove_col")
    if (can_swap_col) applicable_ops <- c(applicable_ops, "swap_col")
    if (can_mutate_params) applicable_ops <- c(applicable_ops, "mutate_params")
    
    mod_success <- FALSE
    sub_op <- NULL
    param_name <- NULL
    if (length(applicable_ops) > 0) {
      sub_op <- .sample_one(applicable_ops)

      if (sub_op == "add_col") {
        # Add an unused column to a multivariate gene
        new_col <- weighted_sample(unused, 1)
        gene_to_mod$input_cols <- c(gene_to_mod$input_cols, new_col)
        gene_to_mod$state <- NULL
        gene_to_mod$output_col <- t_def$name_generator(gene_to_mod)
        mod_success <- TRUE
        if (verbose) {
          message(sprintf("    [Mutation] Modify (add_col): added '%s' to %s -> %s",
                          new_col, old_formula, gene_to_formula(gene_to_mod)))
        }

      } else if (sub_op == "remove_col") {
        # Remove one column from a multivariate gene (importance-guided)
        cand_indices <- if (is_bgpca) seq.int(2L, length(gene_to_mod$input_cols)) else seq_along(gene_to_mod$input_cols)
        col_imps <- if (length(importances) > 0L) unname(importances[gene_to_mod$input_cols[cand_indices]]) else numeric(length(cand_indices))
        col_imps[is.na(col_imps) | !is.finite(col_imps)] <- 0.0
        removal_weights <- 1 / (col_imps + 1e-8)
        removal_weights[!is.finite(removal_weights)] <- 1
        drop_idx <- cand_indices[sample.int(length(cand_indices), 1L, prob = removal_weights)]
        dropped_col <- gene_to_mod$input_cols[drop_idx]
        gene_to_mod$input_cols <- gene_to_mod$input_cols[-drop_idx]
        gene_to_mod$state <- NULL
        gene_to_mod$output_col <- t_def$name_generator(gene_to_mod)
        mod_success <- TRUE
        if (verbose) {
          message(sprintf("    [Mutation] Modify (remove_col): removed '%s' from %s -> %s",
                          dropped_col, old_formula, gene_to_formula(gene_to_mod)))
        }

      } else if (sub_op == "swap_col") {
        # Swap one input column for a different unused column of matching slot type
        if (is_mixed_pair || is_bgpca) {
          unused_cat <- setdiff(avail_cat, gene_to_mod$input_cols[1L])
          unused_num <- setdiff(avail_num, gene_to_mod$input_cols[-1L])
          valid_slots <- integer(0)
          if (length(unused_cat) > 0) valid_slots <- c(valid_slots, 1L)
          if (length(unused_num) > 0) valid_slots <- c(valid_slots, seq.int(2L, length(gene_to_mod$input_cols)))
          swap_idx <- .sample_one(valid_slots)
          old_col <- gene_to_mod$input_cols[swap_idx]
          new_col <- if (swap_idx == 1L) weighted_sample(unused_cat, 1) else weighted_sample(unused_num, 1)
        } else {
          swap_idx <- sample.int(length(gene_to_mod$input_cols), 1L)
          old_col <- gene_to_mod$input_cols[swap_idx]
          new_col <- weighted_sample(unused, 1)
        }
        gene_to_mod$input_cols[swap_idx] <- new_col
        gene_to_mod$state <- NULL
        gene_to_mod$output_col <- t_def$name_generator(gene_to_mod)
        mod_success <- TRUE
        if (verbose) {
          message(sprintf("    [Mutation] Modify (swap_col): swapped '%s' for '%s' in %s -> %s",
                          old_col, new_col, old_formula, gene_to_formula(gene_to_mod)))
        }

      } else if (sub_op == "mutate_params") {
        # Mutate one parameter of the gene
        param_name <- .sample_one(names(gene_to_mod$params))
        old_val <- gene_to_mod$params[[param_name]]
        new_val <- mutate_transformer_param(gene_to_mod, param_name)

        if (!identical(new_val, old_val)) {
          gene_to_mod$params[[param_name]] <- new_val
          if (param_name == "k" && !is.null(gene_to_mod$params$comp_idx) && gene_to_mod$params$comp_idx > gene_to_mod$params$k) {
            gene_to_mod$params$comp_idx <- gene_to_mod$params$k
          }
          if (param_name == "num_bins" && !is.null(gene_to_mod$params$comp_idx) && gene_to_mod$params$comp_idx > gene_to_mod$params$num_bins) {
            gene_to_mod$params$comp_idx <- gene_to_mod$params$num_bins
          }
          gene_to_mod$state <- NULL
          gene_to_mod$output_col <- t_def$name_generator(gene_to_mod)
          mod_success <- TRUE
          if (verbose) {
            message(sprintf("    [Mutation] Modify (mutate_params): changed %s from %s to %s in %s -> %s",
                            param_name, as.character(old_val), as.character(new_val),
                            old_formula, gene_to_formula(gene_to_mod)))
          }
        }
      }
    }

    if (mod_success) {
      old_genes <- ind$genes
      old_sib_key <- .gene_sibling_key(old_genes[[idx]])
      sib_keys <- vapply(old_genes, .gene_sibling_key, character(1))
      is_comp_idx_only <- identical(sub_op, "mutate_params") && identical(param_name, "comp_idx")
      sib_idx <- if (!is_comp_idx_only && !is.null(old_genes[[idx]]$params$comp_idx)) {
        which(sib_keys == old_sib_key)
      } else {
        idx
      }

      cand_genes <- old_genes
      rename_map <- stats::setNames(character(0), character(0))
      for (s_i in sib_idx) {
        g_s <- old_genes[[s_i]]
        old_s_out <- g_s$output_col
        if (s_i == idx) {
          g_s <- gene_to_mod
        } else {
          if (sub_op %in% c("add_col", "remove_col", "swap_col")) {
            g_s$input_cols <- gene_to_mod$input_cols
          } else if (identical(sub_op, "mutate_params")) {
            g_s$params[[param_name]] <- gene_to_mod$params[[param_name]]
            if (identical(param_name, "k") && !is.null(g_s$params$comp_idx) && g_s$params$comp_idx > g_s$params$k) {
              g_s$params$comp_idx <- g_s$params$k
            }
            if (identical(param_name, "num_bins") && !is.null(g_s$params$comp_idx) && g_s$params$comp_idx > g_s$params$num_bins) {
              g_s$params$comp_idx <- g_s$params$num_bins
            }
          }
          g_s$state <- NULL
          g_s$output_col <- t_def$name_generator(g_s)
        }
        cand_genes[[s_i]] <- g_s
        if (!identical(old_s_out, g_s$output_col)) {
          rename_map[old_s_out] <- g_s$output_col
        }
      }

      # Cascade renamed output columns through downstream non-sibling dependents (in topological order)
      no_rep_binary <- c("subtract", "divide", "date_diff", "groupby_nunique",
                         "cat_interaction_target_encode", "pair_target_encode", "pair_freq_encode")
      cascade_invalid <- FALSE
      if (length(rename_map) > 0L) {
        non_sib_idx <- setdiff(seq_along(cand_genes), sib_idx)
        for (d_i in non_sib_idx) {
          gd <- cand_genes[[d_i]]
          hit <- gd$input_cols %in% names(rename_map)
          if (any(hit)) {
            old_d_out <- gd$output_col
            gd$input_cols[hit] <- unname(rename_map[gd$input_cols[hit]])
            td_def <- evo_transformers[[gd$transformer_name]]
            allow_rep_d <- if (gd$transformer_name %in% no_rep_binary) {
              FALSE
            } else if (!is.null(td_def) && td_def$type %in% c("multivariate", "supervised_multivariate")) {
              isTRUE(td_def$allow_replace)
            } else {
              TRUE
            }
            if (!allow_rep_d && anyDuplicated(gd$input_cols) > 0L) {
              cascade_invalid <- TRUE
              break
            }
            gd$state <- NULL
            if (!is.null(td_def) && !is.null(td_def$name_generator)) {
              gd$output_col <- td_def$name_generator(gd)
            }
            cand_genes[[d_i]] <- gd
            if (!identical(old_d_out, gd$output_col)) {
              rename_map[old_d_out] <- gd$output_col
            }
          }
        }
      }

      changed_set <- unique(c(sib_idx, which(vapply(seq_along(cand_genes), function(k) {
        !(k %in% sib_idx) && !identical(cand_genes[[k]]$output_col, old_genes[[k]]$output_col)
      }, logical(1)))))
      untouched_outs <- if (length(changed_set) < length(cand_genes)) {
        vapply(cand_genes[-changed_set], function(g) g$output_col, character(1))
      } else {
        character(0)
      }

      kept_mask <- rep(TRUE, length(cand_genes))
      seen_sib_outs <- character(0)
      conflict_found <- cascade_invalid
      for (k in changed_set) {
        ok_out <- cand_genes[[k]]$output_col
        if (ok_out %in% untouched_outs) {
          conflict_found <- TRUE
          break
        }
        if (k %in% sib_idx) {
          if (ok_out %in% seen_sib_outs) {
            kept_mask[k] <- FALSE
          } else {
            seen_sib_outs <- c(seen_sib_outs, ok_out)
          }
        }
      }
      if (!conflict_found) {
        non_sib_changed <- setdiff(changed_set, sib_idx)
        if (length(non_sib_changed) > 0L) {
          non_sib_outs <- vapply(cand_genes[non_sib_changed], function(g) g$output_col, character(1))
          if (anyDuplicated(non_sib_outs) > 0L || any(non_sib_outs %in% seen_sib_outs)) {
            conflict_found <- TRUE
          }
        }
      }

      if (!conflict_found) {
        ind$genes <- cand_genes[kept_mask]
        ind$fitness <- NA_real_
        mut_meta <- list(
          op = t_name,
          parent_fitness = orig_fitness,
          added_cols = gene_to_mod$output_col
        )
      } else {
        mut_type <- 3 # Conflict, fallback to add
      }
    } else {
      mut_type <- 3 # No applicable sub-operation, fallback to add
    }
  }

  if (mut_type == 3) {
    # Attempt to inject migrated gene(s) with dependency & sibling closure
    injected <- FALSE
    if (length(migrated_genes) > 0 && stats::runif(1) < gene_migration_prob) {
      orig_cols <- c(ind$all_numeric_cols, ind$all_categorical_cols, ind$all_datetime_cols)
      existing_out_cols <- if (length(ind$genes) > 0L) vapply(ind$genes, function(g) g$output_col, character(1)) else character(0)
      existing_formulas <- if (length(ind$genes) > 0L) vapply(ind$genes, gene_to_formula, character(1)) else character(0)
      cand_order <- sample.int(length(migrated_genes), size = min(length(migrated_genes), 8L), replace = FALSE)
      mig_sib_keys <- vapply(migrated_genes, .gene_sibling_key, character(1))

      for (m_idx in cand_order) {
        g_mig <- migrated_genes[[m_idx]]
        if (gene_to_formula(g_mig) %in% existing_formulas) next

        skey <- mig_sib_keys[m_idx]
        target_outs <- vapply(migrated_genes[mig_sib_keys == skey], function(g) g$output_col, character(1))
        bundle <- .gene_dependency_closure(target_outs, migrated_genes, c(orig_cols, existing_out_cols))
        if (is.null(bundle) || length(bundle) == 0L) next

        bundle_new <- Filter(function(g) !(g$output_col %in% existing_out_cols), bundle)
        if (length(bundle_new) == 0L) next

        running_tainted <- tainted_cols
        valid_bundle <- TRUE
        for (bi in seq_along(bundle_new)) {
          gb <- bundle_new[[bi]]
          if (.requires_unsupervised_inputs(gb$transformer_name) && any(gb$input_cols %in% running_tainted)) {
            valid_bundle <- FALSE
            break
          }
          if (is_supervised_transformer(gb) || any(gb$input_cols %in% running_tainted)) {
            running_tainted <- c(running_tainted, gb$output_col)
          }
          bundle_new[[bi]]$state <- NULL
        }
        if (!valid_bundle) next

        ind$genes <- c(ind$genes, bundle_new)
        ind$fitness <- NA_real_
        injected <- TRUE
        mut_meta <- list(
          op = g_mig$transformer_name,
          parent_fitness = orig_fitness,
          added_cols = vapply(bundle_new, function(gx) gx$output_col, character(1L))
        )
        if (verbose) {
          message(sprintf("    [Mutation] Injected %d migrated gene(s) starting with %s (%s)",
                          length(bundle_new), bundle_new[[1L]]$output_col, gene_to_formula(bundle_new[[1L]])))
        }
        break
      }
    }
    
    if (!injected) {
      # Add a random gene
      allowed_t <- if (isTRUE(attr(allowed_transformers, "resolved", exact = TRUE))) {
        allowed_transformers
      } else {
        .resolve_allowed_transformers(allowed_transformers)
      }
      allowed_t <- filter_transformers_for_task(allowed_t, task)
      if (length(allowed_t) == 0L) return(ind)
      avail_num <- c(ind$all_numeric_cols, gene_num)
      avail_cat <- c(ind$all_categorical_cols, gene_cat)
      avail_date <- c(ind$all_datetime_cols, gene_date)

      added_guided <- FALSE
      if (!is.null(residual_proposals) && length(residual_proposals) > 0L) {
        stag_clamped <- if (is.numeric(stagnation_ratio) && length(stagnation_ratio) == 1L && is.finite(stagnation_ratio)) {
          min(1.0, max(0.0, stagnation_ratio))
        } else {
          0.0
        }
        p_guided <- 0.25 + 0.15 * stag_clamped
        if (stats::runif(1) < p_guided) {
          prop <- .sample_residual_proposal(
            residual_proposals = residual_proposals,
            allowed_t = allowed_t,
            task = task,
            avail_num = avail_num,
            avail_cat = avail_cat,
            tainted_cols = tainted_cols,
            existing_genes = ind$genes,
            transformer_bandit = transformer_bandit,
            temperature = temperature
          )
          if (!is.null(prop)) {
            g_prop <- create_gene(prop$transformer_name, prop$input_cols)
            if (!is.null(prop$params_override)) {
              for (pn in names(prop$params_override)) {
                g_prop$params[[pn]] <- prop$params_override[[pn]]
              }
              t_def_p <- evo_transformers[[prop$transformer_name]]
              if (!is.null(t_def_p) && !is.null(t_def_p$name_generator)) {
                g_prop$output_col <- t_def_p$name_generator(g_prop)
              }
            }
            existing_out <- if (length(ind$genes) > 0L) vapply(ind$genes, function(gx) gx$output_col, character(1)) else character(0)
            if (!(g_prop$output_col %in% existing_out)) {
              ind$genes <- c(ind$genes, list(g_prop))
              ind$fitness <- NA_real_
              added_guided <- TRUE
              mut_meta <- list(
                op = prop$transformer_name,
                parent_fitness = orig_fitness,
                added_cols = g_prop$output_col,
                guided = TRUE
              )
              if (verbose) {
                message(sprintf("    [Mutation] Added residual-guided gene: %s (%s)",
                                g_prop$output_col, gene_to_formula(g_prop)))
              }
            }
          }
        }
      }

      max_add_attempts <- if (added_guided) 0L else if (force_add) 25L else 5L
      for (add_attempt in seq_len(max_add_attempts)) {
        t_name <- if (!is.null(transformer_bandit)) {
          .sample_bandit_transformer(allowed_t, transformer_bandit, stagnation_ratio = stagnation_ratio)
        } else {
          .sample_one(allowed_t)
        }
        t_def <- evo_transformers[[t_name]]

        req_unsup <- .requires_unsupervised_inputs(t_name) && length(tainted_cols) > 0L
        cand_num <- if (req_unsup) setdiff(avail_num, tainted_cols) else avail_num
        cand_cat <- if (req_unsup) setdiff(avail_cat, tainted_cols) else avail_cat
        cand_date <- if (req_unsup) setdiff(avail_date, tainted_cols) else avail_date

        # Select available columns based on input_type
        available_cols <- if (t_def$input_type == "numeric") {
          cand_num
        } else if (t_def$input_type == "categorical") {
          cand_cat
        } else if (t_def$input_type == "datetime") {
          cand_date
        } else if (t_def$input_type == "mixed") {
          c(cand_cat, cand_num) # Placeholder to pass length check
        } else if (t_def$input_type == "any") {
          c(cand_cat, cand_num)
        } else {
          character(0)
        }

        # If no columns available for this type, continue to next attempt
        if (t_def$input_type == "mixed") {
          if (length(cand_num) == 0 || length(cand_cat) == 0) next
        } else {
          if (length(available_cols) == 0) next
        }

        # Select random columns
        if (t_def$input_type == "mixed") {
          if (t_name %in% c("famd", "supervised_famd")) {
            num_cat <- min(sample(1:3, 1), length(cand_cat))
            num_num <- min(sample(1:5, 1), length(cand_num))
            cols <- c(weighted_sample(cand_cat, num_cat), weighted_sample(cand_num, num_num))
          } else if (t_name == "between_group_pca") {
            if (length(cand_num) < 2) next
            num_num <- min(sample(2:5, 1), length(cand_num))
            cols <- c(weighted_sample(cand_cat, 1), weighted_sample(cand_num, num_num))
          } else {
            col_cat <- weighted_sample(cand_cat, 1)
            col_num <- weighted_sample(cand_num, 1)
            cols <- c(col_cat, col_num)
          }
        } else if (t_def$type %in% c("unary", "supervised_unary")) {
          cols <- weighted_sample(available_cols, 1)
        } else if (t_def$type %in% c("binary", "supervised_binary")) {
          allow_rep <- if (t_name %in% c("subtract", "divide", "date_diff", "groupby_nunique", "cat_interaction_target_encode", "pair_target_encode", "pair_freq_encode")) FALSE else TRUE
          if (!allow_rep && length(available_cols) < 2) next
          cols <- weighted_sample(available_cols, 2, replace = allow_rep)
        } else if (t_def$type %in% c("multivariate", "supervised_multivariate")) {
          if (length(available_cols) < 2) next
          max_cols <- transformer_max_cols(t_name, length(available_cols), is_multi = TRUE, mode = "add")
          num_cols <- if (max_cols == 2) 2 else sample(2:max_cols, 1)
          allow_rep <- if (!is.null(t_def$allow_replace)) t_def$allow_replace else FALSE
          if (!allow_rep) {
            cols <- weighted_sample(available_cols, min(num_cols, length(available_cols)), replace = FALSE)
          } else {
            cols <- weighted_sample(available_cols, num_cols, replace = TRUE)
          }
        } else {
          cols <- weighted_sample(available_cols, 1)
        }

        # If the transformer is multi-component, add all components
        new_genes_to_add <- list()
        if (t_name %in% c("pca", "truncated_svd", "umap", "pacmap", "dae_embed", "mca", "famd", "between_group_pca", "genie_centroid_dist", "lumbermark_centroid_dist", "claris_score", "supervised_bgpca", "supervised_mca", "supervised_famd", "fourier_basis")) {
          C <- if (t_name %in% c("genie_centroid_dist", "lumbermark_centroid_dist")) {
            sample(2:5, 1)
          } else if (t_name == "claris_score") {
            length(.CLARIS_SCORE_NAMES)
          } else if (t_name == "dae_embed") {
            max(2L, min(6L, as.integer(round(log2(length(cols)))) + 1L)) + 1L
          } else if (t_name %in% c("supervised_bgpca", "supervised_mca", "supervised_famd")) {
            if (identical(task, "classification")) {
              1L
            } else {
              c_cap <- if (t_name == "supervised_bgpca") {
                min(max(2L, as.integer(round(log2(length(cols))))), if (identical(task, "regression")) 3L else 5L)
              } else if (identical(task, "regression")) {
                3L
              } else {
                5L
              }
              if (c_cap <= 1L) 1L else sample(seq_len(c_cap), 1L)
            }
          } else if (t_name == "between_group_pca") {
            c_cap <- max(2L, as.integer(round(log2(max(2L, length(cols) - 1L)))))
            sample(2:max(2L, c_cap), 1L)
          } else if (t_name %in% c("mca", "famd")) {
            sample(2:5, 1)
          } else if (t_name == "fourier_basis") {
            sample(c(4L, 6L, 8L), 1)
          } else {
            max(2L, as.integer(round(log2(length(cols)))))
          }
          
          gini_threshold <- if (t_name == "genie_centroid_dist") round(stats::runif(1, 0.1, 0.9), 2) else NULL
          n_neighbors <- if (t_name == "umap") {
            max(2L, stats::rpois(1, 15))
          } else if (t_name == "pacmap") {
            max(2L, stats::rpois(1, 10))
          } else if (t_name == "claris_score") {
            max(5L, stats::rpois(1, 15))
          } else {
            NULL
          }
          claris_k <- if (t_name == "claris_score") .sample_one(.transformer_discrete_param_space("claris_score", "k")) else NULL
          claris_est_k <- if (t_name == "claris_score") .sample_one(.transformer_discrete_param_space("claris_score", "estimate_k")) else NULL
          claris_emb <- if (t_name == "claris_score") .sample_one(.transformer_discrete_param_space("claris_score", "embedder")) else NULL
          dens_scale <- if (t_name == "umap") round(stats::runif(1, 0, 1), 2) else NULL
          mn_ratio <- if (t_name == "pacmap") .sample_one(.transformer_discrete_param_space("pacmap", "mn_ratio")) else NULL
          fp_ratio <- if (t_name == "pacmap") .sample_one(.transformer_discrete_param_space("pacmap", "fp_ratio")) else NULL
          dae_swap <- if (t_name == "dae_embed") .sample_one(.transformer_discrete_param_space("dae_embed", "swap_prob")) else NULL
          fbr_scale <- if (t_name == "fourier_basis") sample(c(0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0), 1) else NULL
          fbr_phase <- if (t_name == "fourier_basis") sample(c(0, round(pi / 6, 4), round(pi / 4, 4), round(pi / 3, 4)), 1) else NULL
          
          for (comp in 1:C) {
            g <- create_gene(t_name, cols)
            g$params$comp_idx <- comp
            if (t_name %in% c("genie_centroid_dist", "lumbermark_centroid_dist")) {
              g$params$k <- C
              if (!is.null(gini_threshold)) g$params$gini_threshold <- gini_threshold
            } else if (t_name == "umap") {
              g$params$n_neighbors <- n_neighbors
              g$params$dens_scale <- dens_scale
            } else if (t_name == "pacmap") {
              g$params$n_neighbors <- n_neighbors
              g$params$mn_ratio <- mn_ratio
              g$params$fp_ratio <- fp_ratio
            } else if (t_name == "dae_embed") {
              g$params$swap_prob <- dae_swap
            } else if (t_name == "claris_score") {
              g$params$k <- claris_k
              g$params$estimate_k <- claris_est_k
              g$params$embedder <- claris_emb
              g$params$n_neighbors <- n_neighbors
            } else if (t_name == "fourier_basis") {
              g$params$scale <- fbr_scale
              g$params$phase <- fbr_phase
            }
            g$output_col <- t_def$name_generator(g)
            new_genes_to_add <- c(new_genes_to_add, list(g))
          }
        } else {
          new_gene <- create_gene(t_name, cols)
          new_genes_to_add <- list(new_gene)
        }
        
        # Avoid exact duplicates and add genes
        existing_out <- if (length(ind$genes) > 0L) vapply(ind$genes, function(gx) gx$output_col, character(1)) else character(0)
        added_any <- FALSE
        for (g in new_genes_to_add) {
          if (!(g$output_col %in% existing_out)) {
            ind$genes <- c(ind$genes, list(g))
            existing_out <- c(existing_out, g$output_col)
            added_any <- TRUE
            if (verbose) {
              message(sprintf("    [Mutation] Added gene: %s (%s)",
                              g$output_col, gene_to_formula(g)))
            }
          } else {
            if (verbose) {
              message(sprintf("    [Mutation] Attempted to add duplicate gene: %s (%s) (skipped)", g$output_col, gene_to_formula(g)))
            }
          }
        }
        if (added_any) {
          ind$fitness <- NA_real_
          mut_meta <- list(
            op = t_name,
            parent_fitness = orig_fitness,
            added_cols = vapply(new_genes_to_add, function(gx) gx$output_col, character(1L))
          )
          break
        }
      }
    }
  }
  orig_all_cols <- c(ind$all_numeric_cols, ind$all_categorical_cols, ind$all_datetime_cols)
  ind$genes <- topological_sort_genes(ind$genes, orig_all_cols)
  ind$genes <- .prune_tainted_unsupervised_genes(ind$genes, orig_all_cols)
  ind <- .ensure_min_active_mask(ind)
  if (is.na(ind$fitness)) {
    ind <- strip_loo_state(.clear_eval_artifacts(ind))
  }
  if (!is.null(transformer_bandit) && !is.null(mut_meta)) {
    attr(ind, "evo_mut_meta") <- mut_meta
  }
  ind
}
