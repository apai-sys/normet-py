"""Shared spellings for normalisation entry points. Keep imports lightweight."""

INTEGRATION_METHODS = ("auto", "fast", "quantized", "exact", "mc")
CLI_INTEGRATION_METHODS = ("auto", "exact", "fast", "mc")
DO_ALL_ENGINES = ("tree", "crossfit", "dml", "world_model", "chronos", "shock_ssm", "iv")
CLIMATE_MODES = ("record", "static", "shifting", "dual_penalty")
SPLIT_METHODS = ("random", "ts", "blocked", "month_ts", "season_ts")
