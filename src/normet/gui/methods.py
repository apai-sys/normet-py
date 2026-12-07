"""File -> Methods Paragraph: what the session ran, written as a paper's Methods says it.

The paragraph is written from the
calls the window made -- each step's arguments as it ran, kept when it succeeded
(``ran``) -- never from the panel as it stands afterwards, and in the window's language
(English or Chinese). Only what was run is said; the numbers are the run's own. It cites
what the methods rest on: FLAML (Wang et al., 2021) or LightGBM (Ke et al., 2017), and
meteorological normalisation by resampling (Grange et al., 2018; Grange and Carslaw,
2019). Check it against what you did before it goes into a paper.
"""

from __future__ import annotations

from typing import Any

#: The calendar variables normet derives from the timestamps.
CALENDAR = ("date_unix", "day_julian", "weekday", "hour")

_CALENDAR_WORDS = {
    "en": ("trend", "day of year", "weekday", "hour"),
    "zh": ("趋势", "年内日序", "星期", "小时"),
}

REFERENCES = {
    "en": [
        "Grange, S. K., Carslaw, D. C., Lewis, A. C., Boleti, E. and Hueglin, C. (2018). "
        "Random forest meteorological normalisation models for Swiss PM10 trend analysis. "
        "Atmospheric Chemistry and Physics, 18, 6223–6239.",
        "Grange, S. K. and Carslaw, D. C. (2019). Using meteorological normalisation to "
        "detect interventions in air quality time series. Science of the Total Environment, "
        "653, 578–588.",
    ],
    "flaml": "Wang, C., Wu, Q., Weimer, M. and Zhu, E. (2021). FLAML: A fast and "
    "lightweight AutoML library. Proceedings of Machine Learning and Systems, 3, 434–447.",
    "lightgbm": "Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q. and Liu, "
    "T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. Advances "
    "in Neural Information Processing Systems, 30.",
}

_SPLITS = {
    "en": {
        "random": "drawn at random",
        "ts": "taken from the end of the record",
        "month_ts": "taken as one contiguous block within each calendar month",
        "season_ts": "taken as one contiguous block within each meteorological season",
    },
    "zh": {
        "random": "随机抽取",
        "ts": "取自记录末尾",
        "month_ts": "在每个日历月内取一段连续时段",
        "season_ts": "在每个气象季节内取一段连续时段",
    },
}


def _names(items: list[str], lang: str) -> str:
    if lang == "zh":
        return "、".join(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _met(covariates: list[str] | None) -> list[str]:
    return [c for c in (covariates or []) if c not in CALENDAR]


def _calendar_words(covariates: list[str] | None, lang: str) -> list[str]:
    """The calendar variables a model was given, in words.

    The macOS app lets each one be left out, and a paragraph must not claim a
    predictor the model never saw. A call that recorded no covariates keeps all four.
    """
    return [
        word
        for name, word in zip(CALENDAR, _CALENDAR_WORDS[lang], strict=True)
        if not covariates or name in covariates
    ]


def _pool_words(call: dict[str, Any], lang: str) -> str | None:
    """A resample dataset other than the record, in words; None for the record itself."""
    rows = call.get("resample_rows")
    if not rows:
        return None
    start, end = call.get("resample_start"), call.get("resample_end")
    if lang == "zh":
        span = f"，{start} 至 {end}" if start and end else ""
        return f"另一份数据集（{int(rows):,} 行{span}）"
    span = f", {start} to {end}" if start and end else ""
    return f"a separate dataset of {int(rows):,} rows{span}"


def _sampled(call: dict[str, Any], method: str = "method") -> bool:
    """Whether a tree normalisation drew weather at random.

    The default integrates it deterministically over strata, where the number of
    draws plays no part; naming Monte Carlo, or asking for something only it can
    do, samples. The conditions are those :func:`normet.normalise` routes on.
    """
    named = str(call.get(method) or "auto").lower()
    if named != "auto":
        return named == "mc"
    return bool(
        call.get("memory_save")
        or call.get("replace") is False
        or call.get("sampling") not in (None, "iid")
        or call.get("control_variates")
        or call.get("batch_size") is not None
        or call.get("return_mc_se")
        or call.get("aggregate") is False
        or call.get("block_hours") is not None
        or call.get("conditional_k") is not None
        or call.get("resample_pools")
        or call.get("stratify_by")
    )


def methods_paragraph(info: dict[str, Any], lang: str = "en") -> str | None:
    """The Methods paragraph of a session, or None when no model has been made.

    ``info``: ``version``; ``rows``, ``start``, ``end``, ``step`` (the record's time step
    in words: "hourly", "daily"...); ``target``; ``ran`` -- each step's call as it ran,
    by function name, its keyword arguments and ``args`` its positional ones (a
    ``build_model`` call marked ``out_of_fold`` had no train/test split, and a
    normalisation with ``resample_rows`` drew from a dataset other than the record);
    ``test`` --
    the held-out ``r2``, ``rmse`` and ``n``; ``chronos_pct`` -- the forecast's shift, as a
    share of the prediction, when the weather is shuffled (Chronos-2)."""
    ran: dict[str, dict[str, Any]] = info.get("ran") or {}
    zh = lang == "zh"
    # The chemistry engines fit their own models inside the call, so they carry
    # no separate build_model step.
    chemistry = "normalise_ox_frame" in ran or "normalise_regime_frame" in ran
    if "build_model" not in ran and "load_estimator" not in ran and not chemistry:
        return None
    target = info.get("target", "the target")
    out: list[str] = []
    cites: list[str] = []

    # -- the data --------------------------------------------------------------------
    if zh:
        out.append(
            f"气象归一化使用 normet {info.get('version', '')} 完成。记录包含 {target} 的 "
            f"{info.get('rows', 0):,} 个{info.get('step_zh', '')}观测值，"
            f"时间范围为 {info.get('start', '')} 至 {info.get('end', '')}。"
        )
    else:
        out.append(
            f"Meteorological normalisation was done with normet {info.get('version', '')}. "
            f"The record held {info.get('rows', 0):,} {info.get('step', '')} observations of "
            f"{target}, from {info.get('start', '')} to {info.get('end', '')}."
        )

    # -- the model -------------------------------------------------------------------
    test = info.get("test") or {}
    world = (ran.get("build_model") or {}).get("backend") == "world_model"
    if world:
        call = ran["build_model"]
        met = _met(call.get("covariates"))
        frac = float(call.get("train_fraction", 0.75))
        split = str(call.get("split_method", "random"))
        seed = call.get("seed")
        if zh:
            out.append(
                f"以全部数据行拟合了 {target} 的可分离潜空间世界模型（normet.world_model），"
                f"气象预测变量 {len(met)} 个（{_names(met, 'zh')}）；日历项由模型自身构造"
                "（趋势、日周期和周周期，记录不少于 180 天时另有年周期）。"
                + (
                    f"模型技能由另一次仅用 {frac:.0%} 数据行（{_SPLITS['zh'].get(split, split)}"
                    + (f"，随机种子 {seed}" if seed is not None else "")
                    + f"）的拟合评估，在其余行上 R² = {test['r2']:.2f}，"
                    f"RMSE = {test['rmse']:.2f}（n = {int(test['n']):,}）。"
                    if test
                    else ""
                )
            )
        else:
            out.append(
                f"A separable latent world model of {target} (normet.world_model) was fitted "
                f"to all rows on {len(met)} meteorological predictors ({_names(met, 'en')}), "
                "with calendar terms of its own (a trend, daily and weekly cycles and, for a "
                "record of 180 days or more, an annual cycle)."
                + (
                    f" Its skill was measured on a second fit to {frac:.0%} of the rows, "
                    f"{_SPLITS['en'].get(split, split)}"
                    + (f" (seed {seed})" if seed is not None else "")
                    + f", which reached R² = {test['r2']:.2f} and RMSE = {test['rmse']:.2f} "
                    f"on the rows held out (n = {int(test['n']):,})."
                    if test
                    else ""
                )
            )
    elif chemistry:
        call = ran.get("normalise_ox_frame") or ran.get("normalise_regime_frame") or {}
        backend = str(call.get("backend", "lightgbm"))
        met = _met(call.get("covariates"))
        if backend == "flaml":
            cites.append(REFERENCES["flaml"])
            how_en = "FLAML (Wang et al., 2021)"
            how_zh = "FLAML（Wang 等，2021）"
        else:
            cites.append(REFERENCES["lightgbm"])
            how_en = "LightGBM (Ke et al., 2017)"
            how_zh = "LightGBM（Ke 等，2017）"
        if zh:
            out.append(
                f"引擎以 {how_zh} 对物种逐折拟合自己的模型，每个时刻由未见过它的模型预测，"
                f"气象预测变量 {len(met)} 个（{_names(met, 'zh')}）。"
            )
        else:
            out.append(
                f"The engine fitted its own {how_en} models of the species fold by fold, each "
                f"point being predicted by a model that had not seen it, on {len(met)} "
                f"meteorological predictors ({_names(met, 'en')})."
            )
    elif "build_model" in ran:
        call = ran["build_model"]
        backend = call.get("backend", "flaml")
        met = _met(call.get("covariates"))
        cfg = call.get("model_config") or {}
        frac = float(call.get("train_fraction", 0.75))
        split = str(call.get("split_method", "random"))
        seed = call.get("seed")
        if backend == "flaml":
            ests = cfg.get("estimator_list") or ["lgbm"]
            trials = cfg.get("max_iter")
            seconds = cfg.get("time_budget")
            cites.append(REFERENCES["flaml"])
            if trials is not None:
                how_en = (
                    f"by an automated search with FLAML (Wang et al., 2021) over "
                    f"{_names([str(e) for e in ests], 'en')} with {trials} trials"
                )
                how_zh = f"用 FLAML（Wang 等，2021）对 {_names([str(e) for e in ests], 'zh')} 进行 {trials} 次试验的自动搜索"
            else:
                # A call recorded before the trial bound named a wall-clock budget.
                how_en = (
                    f"by an automated search with FLAML (Wang et al., 2021) over "
                    f"{_names([str(e) for e in ests], 'en')} within {seconds} s"
                )
                how_zh = f"用 FLAML（Wang 等，2021）在 {seconds} 秒内对 {_names([str(e) for e in ests], 'zh')} 进行自动搜索"
        else:
            trials = cfg.get("n_trials")
            cites.append(REFERENCES["lightgbm"])
            how_en = f"with LightGBM (Ke et al., 2017), its hyperparameters chosen by a random search of {trials} trials"
            how_zh = f"用 LightGBM（Ke 等，2017）构建，超参数经 {trials} 次随机搜索选定"
        words = _calendar_words(call.get("covariates"), "zh" if zh else "en")
        # DML fits a model per fold and holds no test set out.
        folded = bool(call.get("out_of_fold"))
        if zh:
            predictors = (
                f"和日历变量（{_names(words, 'zh')}）为预测变量"
                if words
                else "为预测变量（不含日历变量）"
            )
            fitted = (
                f"以 {len(met)} 个气象变量（{_names(met, 'zh')}）{predictors}，"
                f"{how_zh}，建立了 {target} 的梯度提升树模型"
            )
            if folded:
                out.append(f"{fitted}；模型逐折拟合，每个时刻由未见过它的模型预测。")
            else:
                out.append(
                    f"{fitted}。{frac:.0%} 的数据行（{_SPLITS['zh'].get(split, split)}"
                    + (f"，随机种子 {seed}" if seed is not None else "")
                    + "）用于训练，其余留作检验"
                    + (
                        f"，模型在留出集上的 R² = {test['r2']:.2f}，RMSE = {test['rmse']:.2f}"
                        f"（n = {int(test['n']):,}）。"
                        if test
                        else "。"
                    )
                )
        else:
            predictors = (
                f" and the calendar ({_names(words, 'en')})"
                if words
                else ", with no calendar predictors"
            )
            fitted = (
                f"A gradient-boosted tree model of {target} was trained {how_en}, on "
                f"{len(met)} meteorological predictors ({_names(met, 'en')}){predictors}"
            )
            if folded:
                out.append(
                    f"{fitted}; it was fitted fold by fold, each point being predicted by a "
                    "model that had not seen it."
                )
            else:
                out.append(
                    f"{fitted}. {frac:.0%} of the rows, "
                    f"{_SPLITS['en'].get(split, split)}"
                    + (f" (seed {seed})" if seed is not None else "")
                    + ", were used for training and the rest held out"
                    + (
                        f"; on the held-out rows the model reached R² = {test['r2']:.2f} and "
                        f"RMSE = {test['rmse']:.2f} (n = {int(test['n']):,})."
                        if test
                        else "."
                    )
                )
    else:
        call = ran["load_estimator"]
        args = call.get("args") or []
        met = list(args[3]) if len(args) > 3 else []
        pct = info.get("chronos_pct")
        if zh:
            out.append(
                f"未训练模型，而是以预训练时间序列基础模型 Chronos-2 零样本使用，"
                f"气象变量（{_names(met, 'zh')}）经其协变量通道输入"
                + (f"；打乱未来天气使预测中位数平均偏移预测值的 {pct:.1f}%。" if pct else "。")
            )
        else:
            out.append(
                "No model was trained: the pretrained Chronos-2 time-series foundation model "
                f"was used zero-shot, the meteorology ({_names(met, 'en')}) entering through "
                "its covariate channel"
                + (
                    f"; shuffling the future weather moved its median forecast by "
                    f"{pct:.1f}% of the prediction."
                    if pct
                    else "."
                )
            )

    # -- normalisation ---------------------------------------------------------------
    if "normalise" in ran:
        call = ran["normalise"]
        n = call.get("n_samples")
        res = list(call.get("variables_resample") or [])
        q = call.get("return_quantiles")
        pool = _pool_words(call, "zh" if zh else "en")
        sampled = _sampled(call)
        strata = int(call.get("n_strata") or 160)
        if zh:
            source = pool or "记录本身"
            kept = "，并保留预测的 5%、25%、75% 和 95% 分位数。" if q else "。"
            if sampled:
                out.append(
                    f"归一化序列为 {n} 次预测的平均：每次将 {_names(res, 'zh')} 整体替换为从"
                    f"{source}中随机（有放回）抽取的一行，其余预测变量保持观测值（Grange 等，"
                    "2018；Grange 和 Carslaw，2019）" + kept
                )
            elif world:
                out.append(
                    f"归一化序列是模型在各行日期上的预测对天气取平均：{_names(res, 'zh')} 的"
                    f"整体效应在{source}的取值分布上以 64 点分位数求积积分，不做随机抽样"
                    "（Grange 等，2018；Grange 和 Carslaw，2019）" + kept
                )
            else:
                out.append(
                    f"归一化序列是每一行的预测对天气取平均：{_names(res, 'zh')} 整体替换为"
                    f"{source}中代表行的取值，其余预测变量保持观测值（Grange 等，2018；"
                    "Grange 和 Carslaw，2019）" + kept + "代表行并非随机抽取：各行按模型对其"
                    f"响应排序后分为 {strata} 层（两端更细），每层取一行并按该层所占比例加权"
                    f"（行数不超过 {strata} 时逐行全算）。"
                )
        else:
            source = pool or "the record itself"
            kept = (
                "; the 5th, 25th, 75th and 95th percentiles of the predictions were kept."
                if q
                else "."
            )
            if sampled:
                out.append(
                    f"The normalised series was the mean of {n} predictions, in each of which "
                    f"{_names(res, 'en')} were replaced together by a row drawn at random, with "
                    f"replacement, from {source}, the other predictors keeping their observed "
                    "values (Grange et al., 2018; Grange and Carslaw, 2019)" + kept
                )
            elif world:
                out.append(
                    "The normalised series was the model's prediction at each row's date "
                    f"averaged over the weather: the joint effect of {_names(res, 'en')} was "
                    f"integrated over its values in {source} by 64-point quantile quadrature, "
                    "without random draws (Grange et al., 2018; Grange and Carslaw, 2019)" + kept
                )
            else:
                out.append(
                    "The normalised series was each row's prediction averaged over the "
                    f"weather: {_names(res, 'en')} were replaced together by those of "
                    f"representative rows of {source}, the other predictors keeping their "
                    "observed values (Grange et al., 2018; Grange and Carslaw, 2019)"
                    + kept
                    + " The rows were not drawn at random: they were ranked by the model's "
                    f"response to them and split into {strata} strata, finer in the tails, and "
                    "one row of each stratum was weighted by the stratum's share (every row "
                    f"where there were no more than {strata})."
                )
    elif "deweather" in ran:
        call = ran["deweather"]
        args = call.get("args") or []
        n = args[4] if len(args) > 4 else None
        method = call.get("method") or "deweather"
        if method == "icn":
            estimate = call.get("estimate") or "level"
            met = [str(m) for m in (args[2] if len(args) > 2 else [])]
            if zh:
                out.append(
                    f"归一化序列来自 Chronos-2 的上下文内归一化（ICN，{estimate} 估计）："
                    f"{_names(met, 'zh')} 在仅干预未来的设计下以 {n} 次共享随机数抽样重采样。"
                )
            else:
                out.append(
                    "The normalised series came from Chronos-2 in-context normalisation "
                    f"(ICN, {estimate} estimate): {_names(met, 'en')} were resampled with "
                    f"{n} common-random-number draws under a future-only intervention."
                )
        elif zh:
            out.append(f"归一化序列为 {n} 次对气象重采样后 Chronos-2 预测的平均。")
        else:
            out.append(
                f"The normalised series was the mean of {n} Chronos-2 forecasts, each with "
                "the meteorology resampled from the record."
            )

    elif "world_model_frame" in ran:
        call = ran["world_model_frame"]
        args = call.get("args") or []
        n = call.get("n_samples")
        met = [str(m) for m in (args[2] if len(args) > 2 else [])]
        # The torch coordinate map has no quadrature, so "auto" samples there.
        sampled = call.get("method") == "mc" or call.get("model_backend") == "torch"
        if zh:
            how = f"按 {n} 次抽样重采样" if sampled else "以分位数求积确定性地积分"
            out.append(
                f"归一化序列来自可分离潜空间世界模型：气象动作（{_names(met, 'zh')}）在潜空间中"
                f"拟合并{how}，模型同时给出事实基线。"
            )
        else:
            how = (
                f"resampled over {n} draws"
                if sampled
                else "integrated deterministically by quantile quadrature"
            )
            out.append(
                "The normalised series came from the separable latent world model: the "
                f"meteorological action ({_names(met, 'en')}) was fitted in latent space "
                f"and {how}, with the factual baseline returned beside it."
            )
    elif "normalise_ox_frame" in ran:
        call = ran["normalise_ox_frame"]
        n = call.get("n_samples")
        if zh:
            out.append(
                "归一化序列来自守恒 Ox–NOx 去气象化：Ox = O3 + NO2 与 NOx = NO + NO2 分别"
                f"去气象化，再按气象边缘化的 NO2 比例重新分配 Ox（{n} 次抽样）。"
            )
        else:
            out.append(
                "The normalised series was the conserved Ox–NOx de-weathering: Ox = O3 + NO2 "
                "and NOx = NO + NO2 were de-weathered and Ox was repartitioned by the "
                f"meteorology-marginalised NO2 fraction ({n} draws)."
            )
    elif "normalise_regime_frame" in ran:
        call = ran["normalise_regime_frame"]
        args = call.get("args") or []
        n = call.get("n_samples")
        target = args[1] if len(args) > 1 else info.get("target")
        precursors = [str(p) for p in (args[2] if len(args) > 2 else [])]
        if zh:
            out.append(
                f"归一化序列为体制条件化的：在 {_names(precursors, 'zh')} 的去气象化轨迹"
                f"固定的条件下对 {target} 去气象化（{n} 次抽样）。"
            )
        else:
            out.append(
                f"The normalised series was regime-conditioned: {target} was de-weathered "
                f"with the de-weathered trajectories of {_names(precursors, 'en')} held "
                f"fixed ({n} draws)."
            )
    elif "dml_normalise_frame" in ran:
        call = ran["dml_normalise_frame"]
        n = call.get("n_samples")
        # A call that named neither ran with the engine's defaults.
        cutoff = call.get("cutoff_days", 30.0)
        splits = call.get("n_splits", 5)
        pool = _pool_words(call, "zh" if zh else "en")
        sampled = _sampled(call)
        if zh:
            how = f"共 {n} 次抽样" if sampled else "天气在代表性分层上确定性地取平均"
            out.append(
                f"归一化序列来自 Double-ML 归一化：低频干扰基（cutoff {cutoff} 天）被"
                f"partial out，{splits} 个连续块各自样本外预测，{how}。"
                + (f"重采样变量取自{pool}。" if pool else "")
            )
        else:
            how = (
                f"over {n} draws"
                if sampled
                else "the weather averaged deterministically over representative strata"
            )
            out.append(
                "The normalised series was the Double-ML normalisation: a low-frequency "
                f"nuisance basis (cutoff {cutoff} d) was partialled out and each of {splits} "
                f"contiguous blocks predicted out of fold, {how}."
                + (f" The resampled variables were drawn from {pool}." if pool else "")
            )
    elif "crossfit_normalise" in ran:
        call = ran["crossfit_normalise"]
        n = call.get("n_samples")
        # A call that named neither ran with the engine's defaults.
        splits = call.get("n_splits", 5)
        embargo = call.get("embargo", 24)
        pool = _pool_words(call, "zh" if zh else "en")
        sampled = _sampled(call)
        if zh:
            how = f"共 {n} 次抽样" if sampled else "天气在代表性分层上确定性地取平均"
            out.append(
                f"归一化序列来自时序分块、带隔离带的样本外归一化：{splits} 个连续块各自"
                f"由块外模型（两侧各隔离 {embargo} 行）预测，{how}。"
                + (f"重采样变量取自{pool}。" if pool else "")
            )
        else:
            how = (
                f"over {n} draws"
                if sampled
                else "the weather averaged deterministically over representative strata"
            )
            out.append(
                "The normalised series was the temporally blocked, embargoed out-of-fold "
                f"normalisation: each of {splits} contiguous blocks was predicted by a model "
                f"fitted outside it (with an embargo of {embargo} rows on each side), {how}."
                + (f" The resampled variables were drawn from {pool}." if pool else "")
            )

    # -- decomposition ---------------------------------------------------------------
    if "icn_decompose_frame" in ran:
        call = ran["icn_decompose_frame"]
        met = [str(m) for m in (call.get("met_features") or [])]
        if zh:
            out.append(
                f"分解用的是 Chronos-2 上下文内分组 Shapley，气象变量为 {_names(met, 'zh')}。"
            )
        else:
            out.append(
                "The decomposition was the in-context group-Shapley decomposition with "
                f"Chronos-2 over the meteorology ({_names(met, 'en')})."
            )
    elif "shapley_interactions_frame" in ran:
        if zh:
            out.append("气象归因被拆成主效应与两两 Shapley 交互，闭合到 met_explained。")
        else:
            out.append(
                "Meteorological attribution was split into main effects and pairwise "
                "Shapley interactions, closing to met_explained row by row."
            )
    elif "decompose" in ran:
        call = ran["decompose"]
        n = call.get("n_samples")
        if call.get("method") == "emission":
            sampled = _sampled(call, "normalise_method")
            if zh:
                how = f"每次 {n} 次抽样" if sampled else "天气每次在代表性分层上确定性地取平均"
                if world:
                    how = "天气与其余日历项每次以分位数求积确定性地取平均"
                out.append(
                    f"排放分解通过嵌套归一化（{how}）将归一化序列分为趋势、季节、"
                    "星期、日变化和短期分量：依次将趋势、年内日序、星期和小时保持为观测值。"
                )
            else:
                how = (
                    f"each of {n} draws"
                    if sampled
                    else "each averaging the weather deterministically over representative strata"
                )
                if world:
                    how = (
                        "each averaging the weather and the remaining calendar terms by "
                        "quantile quadrature"
                    )
                out.append(
                    f"The normalised series was split by nested normalisation, {how}, into "
                    "trend, seasonal, weekly, diurnal and short-term components, the trend, "
                    "the day of year, the weekday and the hour being held at their observed "
                    "values in turn."
                )
        else:
            groups = call.get("groups")
            how = call.get("attribution") or ("shapley" if groups else "sequential")
            parts = (
                [f"{k} ({_names(list(v), lang)})" for k, v in groups.items()]
                if isinstance(groups, dict)
                else _met(call.get("covariates"))
            )
            if zh:
                how_zh = "Shapley 值" if how == "shapley" else "顺序"
                each = "分位数求积确定性地完成" if world else f" {n} 次抽样"
                out.append(
                    f"天气的影响（观测 − 归一化）以{how_zh}归因分摊到"
                    f"{'各分组' if groups else '各气象变量'}：{_names(parts, 'zh')}，"
                    f"每次归一化{'以' if world else ''}{each}。"
                )
            else:
                how_en = "Shapley values" if how == "shapley" else "sequential attribution"
                each = "by quantile quadrature" if world else f"of {n} draws"
                out.append(
                    "The weather's influence (observed − normalised) was split by "
                    f"{how_en} among {'groups' if groups else 'the meteorological variables'}: "
                    f"{_names(parts, 'en')}, each normalisation {each}."
                )

    # -- rolling, multi-scale, PDP ---------------------------------------------------
    if "rolling" in ran:
        call = ran["rolling"]
        w, s, n = call.get("window_days"), call.get("rolling_every"), call.get("n_samples")
        sampled = _sampled(call)
        if zh:
            how = f"每个窗口 {n} 次抽样" if sampled else "每个窗口在代表性分层上确定性地取平均"
            out.append(f"滚动归一化使用 {w} 天的窗口，每 {s} 天开始一个，{how}，天气只取自窗口内。")
        else:
            how = (
                f"{n} draws each"
                if sampled
                else "each averaging deterministically over representative strata"
            )
            out.append(
                f"A rolling normalisation used {w}-day windows started every {s} days, "
                f"{how}, the weather taken from within each window only."
            )
    if "compute_multiscale" in ran:
        call = ran["compute_multiscale"]
        f, m, s = call.get("fast_days"), call.get("meso_days"), call.get("slow_days")
        if zh:
            out.append(
                f"多尺度分解对 {f}、{m} 和 {s} 天宽度的滚动归一化逐级求差，并与全记录归一化相比。"
            )
        else:
            out.append(
                f"A multi-scale decomposition differenced rolling normalisations {f}, {m} and "
                f"{s} days wide against one another and against the full-record one."
            )
    if "pdp" in ran:
        call = ran["pdp"]
        vs = list(call.get("var_list") or [])
        g = call.get("grid_points")
        if zh:
            out.append(f"对 {_names(vs, 'zh')} 计算了部分依赖曲线（{g} 个网格点）。")
        else:
            out.append(
                f"Partial-dependence curves were computed for {_names(vs, 'en')} ({g} grid points)."
            )
    if "trend_call" in ran:
        call = ran["trend_call"]
        seq = "seasonal (Sen 1968)" if call.get("seasonal_period") else "classical"
        nm = call.get("series_name") or (call.get("args") or ["the series"])[1]
        if zh:
            out.append(
                f"趋势分析（Mann–Kendall 与 Theil–Sen，残差自相关时以块自助法校正）施加于{nm}，"
                f"采用{seq}形式。"
            )
        else:
            out.append(
                f"A Mann-Kendall test with a Theil-Sen slope, corrected by a moving-block "
                f"bootstrap where the residuals are autocorrelated (normet.trend), was "
                f"applied to {nm}, in its {seq} form."
            )
    if "trend_breaks_call" in ran:
        call = ran["trend_breaks_call"]
        nm = call.get("series_name") or (call.get("args") or ["the series"])[1]
        k = call.get("max_segments", 2)
        if zh:
            out.append(
                f"分段趋势分析（每个分量以 Theil–Sen 拟合，断点以块自助法在全部候选位置下检验，"
                f"normet.detect_trend_breaks，最多 {k} 段）施加于{nm}。"
            )
        else:
            out.append(
                f"A segmented trend analysis (normet.detect_trend_breaks, up to {k} segments, "
                f"each segment fitted with Theil-Sen, the break's position gated against "
                f"the same search under a block bootstrap) was applied to {nm}."
            )

    # -- the uncertainty's attribution -----------------------------------------
    if "decompose_uncertainty" in ran:
        call = ran["decompose_uncertainty"]
        n = call.get("n_samples")
        k = call.get("n_models")
        backend = call.get("backend", "lightgbm")
        cite = REFERENCES["lightgbm"] if backend == "lightgbm" else REFERENCES["flaml"]
        cites.append(cite)
        if zh:
            out.append(
                f"不确定度分解（normet.decompose_uncertainty）将总方差按来源分摊：以 "
                f"{k} 个成员，各用 {backend} 在各自种子上训练，共同使用同一组 {n} 次"
                f"气象重采样，逐时刻的响应被正交地拆为气象、模型形式与二者交互三项。"
            )
        else:
            out.append(
                "The total per-date spread was attributed to its sources "
                "(normet.decompose_uncertainty): an ensemble of "
                f"{k} {backend} members, each trained on its own seed, predicts the same "
                f"{n} met resamples shared across members, and each timestamp's response "
                "is split orthogonally into the weather, the model form and their "
                "interaction."
            )

    refs = sorted(set(cites)) + (
        REFERENCES["en"] if any(k in ran for k in ("normalise", "deweather")) else []
    )
    head = "参考文献" if zh else "References"
    return " ".join(out) + ("\n\n" + head + "\n" + "\n".join(refs) if refs else "")
