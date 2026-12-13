# Suppress R CMD check NOTEs for data.table non-standard evaluation symbols
utils::globalVariables(c(
  ".",           # data.table's .() alias for list()
  ".N",          # data.table row count symbol
  ".SD",         # data.table Subset of Data symbol
  "b_idx",       # numeric_target_encode quantile bin index
  "c",           # data.table component index
  "cat",         # data.table category symbol
  "cat_q",       # groupby_quantile transformer
  "dist",        # mst_score transformer
  "dist_events", # woe_encode transformer
  "dist_nonevents", # woe_encode transformer
  "grp",         # groupby aggregations
  "mean_val",    # cat_zscore transformer
  "mean_y",      # target_encode transformer
  "N",           # freq_encode transformer
  "n",           # target_encode n column
  "n_events",    # woe_encode transformer
  "n_nonevents", # woe_encode transformer
  "node",        # mst_score transformer
  "score",       # mst_score transformer
  "sd_val",      # cat_zscore transformer
  "smoothed",    # target_encode fit/apply
  "sum_y",       # smoothed target_encode helper
  "val",         # cat_mean/cat_sd/cat_max/cat_min transformers
  "var",         # pooled_target_encode transformer
  "woe",         # woe_encode transformer
  "x",           # target_encode by column
  "x_key",       # numeric_target_encode exact key column
  "x_num",       # numeric_target_encode numeric key column
  "j_id",        # pairwise integer-code joint key column
  "x_joint",     # cat_interaction_target_encode
  "y",           # target_encode target column
  # transformers_encodings_target.R data.table NSE symbols
  "f", "fg_sum", "fg_n", "g_oof", "y_clean", "y_obs", "f_sum", "f_n",
  "i.sum_y", "i.n", "i.g_oof", "oof_sum", "oof_n", "oof_val",
  ".y", ".cnt", ".sum_y", "fb_sum", "fb_n", "oof_b_sum", "oof_b_n",
  "bin_oof", "i.bin_oof", "fe_sum", "fe_n", "yc", "yc_clean",
  "sum_yc", "sum_yc2", "raw_sd", "f_s1", "f_s2", "i.sum_yc", "i.sum_yc2",
  "oof_s1", "oof_s2", "g_sd_oof", "i.g_sd_oof", "sd_oof",
  "f_tot_ev", "f_tot_nev", "f_ev", "f_nev", "i.n_events", "i.n_nonevents",
  "oof_ev", "oof_nev", "i.f_tot_ev", "i.f_tot_nev", "oof_tot_ev", "oof_tot_nev",
  "oof_woe", "ev", "nev", "g", "ote", "otn"
))
