# Datetime transformers: component extraction, cyclic encoding, date differences.
# Split out of transformers.R; loaded after it (alphabetical file order).

.DATETIME_TRY_FORMATS <- c(
  "%Y-%m-%d %H:%M:%S", "%Y-%m-%d",
  "%m/%d/%Y %H:%M", "%m/%d/%Y",
  "%Y/%m/%d %H:%M:%S", "%Y/%m/%d"
)

.to_posixlt <- function(x) {
  tryCatch({
    if (inherits(x, "POSIXlt")) {
      x
    } else if (inherits(x, c("POSIXct", "Date"))) {
      as.POSIXlt(x)
    } else {
      as.POSIXlt(as.character(x), tryFormats = .DATETIME_TRY_FORMATS)
    }
  }, error = function(e) {
    as.POSIXlt(rep(NA_character_, length(x)))
  })
}

# Deduplicating POSIXlt component evaluator: converts only unique Date / factor / repeated timestamps
# so 100k-1M row Date and character timestamp columns avoid N localtime_r / strptime C calls.
.eval_posixlt_fn <- function(x, fn) {
  n <- length(x)
  if (n == 0L) return(numeric(0))
  if (inherits(x, "POSIXlt")) {
    out <- fn(x, n)
    out[is.na(out) | !is.finite(out)] <- 0.0
    return(as.numeric(out))
  }
  if (is.factor(x)) {
    lvls <- levels(x)
    codes <- as.integer(x)
    if (length(lvls) == 0L) return(numeric(n))
    u_lt <- .to_posixlt(lvls)
    u_out <- as.numeric(fn(u_lt, length(lvls)))
    u_out[is.na(u_out) | !is.finite(u_out)] <- 0.0
    res <- u_out[codes]
    if (anyNA(codes)) res[is.na(codes)] <- 0.0
    return(as.numeric(res))
  }
  if (inherits(x, "Date") || is.character(x) || (inherits(x, "POSIXct") && n >= 1024L)) {
    u_x <- unique(x)
    if (length(u_x) <= 0.65 * n) {
      u_lt <- .to_posixlt(u_x)
      u_out <- as.numeric(fn(u_lt, length(u_x)))
      u_out[is.na(u_out) | !is.finite(u_out)] <- 0.0
      res <- u_out[match(x, u_x)]
      res[is.na(res)] <- 0.0
      return(as.numeric(res))
    }
  }
  lt <- .to_posixlt(x)
  out <- as.numeric(fn(lt, n))
  out[is.na(out) | !is.finite(out)] <- 0.0
  out
}

.to_posixct_fast <- function(x) {
  if (inherits(x, c("POSIXct", "Date"))) return(x)
  if (inherits(x, "POSIXlt")) return(as.POSIXct(x))
  if (is.factor(x)) {
    lvls <- levels(x)
    u_ct <- as.POSIXct(.to_posixlt(lvls))
    return(u_ct[as.integer(x)])
  }
  n <- length(x)
  if (n >= 256L) {
    u_x <- unique(x)
    if (length(u_x) <= 0.65 * n) {
      u_ct <- as.POSIXct(.to_posixlt(u_x))
      return(u_ct[match(x, u_x)])
    }
  }
  as.POSIXct(.to_posixlt(x))
}

.is_utc_datetime <- function(x) {
  if (inherits(x, "Date")) return(TRUE)
  if (inherits(x, "POSIXct")) {
    tz <- attr(x, "tzone", exact = TRUE)
    return(!is.null(tz) && length(tz) >= 1L && tz[1L] %in% c("UTC", "GMT", "Etc/UTC", "Etc/GMT"))
  }
  FALSE
}

# Exact Howard Hinnant proleptic Gregorian civil-from-days decomposition for Date and UTC POSIXct
# (zero C localtime_r calls and zero 11-vector POSIXlt allocations on 100k-1M row tables).
.utc_civil_components <- function(x, need = c("year", "mon", "mday", "hour", "wday", "yday")) {
  n <- length(x)
  raw_num <- as.double(unclass(x))
  fin <- is.finite(raw_num)
  is_date <- inherits(x, "Date")
  days <- if (is_date) floor(raw_num[fin]) else floor(raw_num[fin] / 86400.0)

  out <- list(fin = fin, n = n)
  if ("hour" %in% need) {
    hr <- numeric(n)
    if (!is_date && any(fin)) {
      sec_day <- raw_num[fin] - days * 86400.0
      hr[fin] <- floor(sec_day / 3600.0)
    }
    out$hour <- hr
  }
  if ("wday" %in% need) {
    wd <- rep(NA_real_, n)
    if (any(fin)) {
      wd[fin] <- (days + 4.0) %% 7.0
    }
    out$wday <- wd
  }
  if (any(c("year", "mon", "mday", "yday") %in% need)) {
    yr <- rep(NA_real_, n)
    mn0 <- rep(NA_real_, n)
    md <- rep(NA_real_, n)
    yd <- rep(NA_real_, n)
    if (any(fin)) {
      z <- days + 719468.0
      era <- floor(z / 146097.0)
      doe <- z - era * 146097.0
      yoe <- floor((doe - floor(doe / 1460.0) + floor(doe / 36524.0) - floor(doe / 146096.0)) / 365.0)
      y <- yoe + era * 400.0
      doy <- doe - (365.0 * yoe + floor(yoe / 4.0) - floor(yoe / 100.0))
      mp <- floor((5.0 * doy + 2.0) / 153.0)
      d <- doy - floor((153.0 * mp + 2.0) / 5.0) + 1.0
      m1 <- mp + 3.0 - 12.0 * as.double(mp >= 10.0)
      y_civ <- y + as.double(m1 <= 2.0)
      yr[fin] <- y_civ
      mn0[fin] <- m1 - 1.0
      md[fin] <- d
      if ("yday" %in% need) {
        yp <- y_civ - 1.0
        jan1 <- 365.0 * (y_civ - 1970.0) + floor((yp - 1968.0) / 4.0) - floor((yp - 1900.0) / 100.0) + floor((yp - 1600.0) / 400.0)
        yd[fin] <- days - jan1
      }
    }
    out$year <- yr
    out$mon <- mn0
    out$mday <- md
    out$yday <- yd
  }
  out
}

evo_transformers$datetime_extract <- create_transformer(
  name = "datetime_extract",
  type = "unary",
  input_type = "datetime",
  output_type = "numeric",
  apply_func = function(data, gene, state = NULL) {
    x <- data[[gene$input_cols[1]]]
    comp <- if (!is.null(gene$params$component)) gene$params$component else "month"
    if (.is_utc_datetime(x)) {
      n <- length(x)
      if (n == 0L) return(numeric(0))
      res <- switch(comp,
        year = .utc_civil_components(x, "year")$year,
        month = .utc_civil_components(x, "mon")$mon + 1.0,
        day = .utc_civil_components(x, "mday")$mday,
        hour = .utc_civil_components(x, "hour")$hour,
        day_of_week = .utc_civil_components(x, "wday")$wday + 1.0,
        weekend = {
          wd <- .utc_civil_components(x, "wday")$wday
          as.double(!is.na(wd) & (wd == 0.0 | wd == 6.0))
        },
        numeric(n)
      )
      res[is.na(res) | !is.finite(res)] <- 0.0
      return(as.numeric(res))
    }
    .eval_posixlt_fn(x, function(lt, m) {
      switch(comp,
        year = lt$year + 1900L,
        month = lt$mon + 1L,
        day = lt$mday,
        hour = lt$hour,
        day_of_week = lt$wday + 1L,
        weekend = as.integer(lt$wday %in% c(0L, 6L)),
        rep(0L, m)
      )
    })
  },
  name_generator = function(gene) .gene_col_name(gene, "dt")
)

# Date Difference (binary datetime -> numeric, stateless)
# Days elapsed between two datetime columns; sign encodes order.
evo_transformers$date_diff <- create_transformer(
  name = "date_diff",
  type = "binary",
  input_type = "datetime",
  output_type = "numeric",
  apply_func = function(data, gene, state = NULL) {
    input_cols <- gene$input_cols
    a <- .to_posixct_fast(data[[input_cols[1]]])
    b <- .to_posixct_fast(data[[input_cols[2]]])
    sec_a <- if (inherits(a, "Date")) as.double(unclass(a)) * 86400.0 else as.double(unclass(a))
    sec_b <- if (inherits(b, "Date")) as.double(unclass(b)) * 86400.0 else as.double(unclass(b))
    res <- (sec_a - sec_b) / 86400.0
    res[!is.finite(res)] <- 0.0
    res
  },
  name_generator = function(gene) .gene_col_name(gene, "ddiff")
)

# Datetime Cyclic Encoding
evo_transformers$datetime_cyclic <- create_transformer(
  name = "datetime_cyclic",
  type = "unary",
  input_type = "datetime",
  output_type = "numeric",
  apply_func = function(data, gene, state = NULL) {
    x <- data[[gene$input_cols[1]]]
    comp <- if (!is.null(gene$params$component)) gene$params$component else "hour_sin"
    if (.is_utc_datetime(x)) {
      n <- length(x)
      if (n == 0L) return(numeric(0))
      res <- switch(comp,
        hour_sin = sin(2 * pi * .utc_civil_components(x, "hour")$hour / 24),
        hour_cos = cos(2 * pi * .utc_civil_components(x, "hour")$hour / 24),
        wday_sin = sin(2 * pi * .utc_civil_components(x, "wday")$wday / 7),
        wday_cos = cos(2 * pi * .utc_civil_components(x, "wday")$wday / 7),
        month_sin = sin(2 * pi * .utc_civil_components(x, "mon")$mon / 12),
        month_cos = cos(2 * pi * .utc_civil_components(x, "mon")$mon / 12),
        yday_sin = sin(2 * pi * .utc_civil_components(x, "yday")$yday / 365.25),
        yday_cos = cos(2 * pi * .utc_civil_components(x, "yday")$yday / 365.25),
        numeric(n)
      )
      fin <- is.finite(as.double(unclass(x)))
      res[!fin | is.na(res) | !is.finite(res)] <- 0.0
      return(as.numeric(res))
    }
    .eval_posixlt_fn(x, function(lt, m) {
      switch(comp,
        hour_sin = sin(2 * pi * lt$hour / 24),
        hour_cos = cos(2 * pi * lt$hour / 24),
        wday_sin = sin(2 * pi * lt$wday / 7),
        wday_cos = cos(2 * pi * lt$wday / 7),
        month_sin = sin(2 * pi * lt$mon / 12),
        month_cos = cos(2 * pi * lt$mon / 12),
        yday_sin = sin(2 * pi * lt$yday / 365.25),
        yday_cos = cos(2 * pi * lt$yday / 365.25),
        rep(0, m)
      )
    })
  },
  name_generator = function(gene) .gene_col_name(gene, "dt_cyc")
)
