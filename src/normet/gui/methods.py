"""Generate a reproducible Methods paragraph (EN/ZH) from recorded session calls."""

from __future__ import annotations

from typing import Any

CALENDAR = ("date_unix", "day_julian", "weekday", "hour")
_CALENDAR_WORDS = {
    "en": ("trend", "day of year", "weekday", "hour"),
    "zh": ("趋势", "年内日序", "星期", "小时"),
}
REFERENCES = {
    "en": [
        "Grange, S. K., Carslaw, D. C., Lewis, A. C., Boleti, E. and Hueglin, C. (2018). Random forest meteorological normalisation models for Swiss PM10 trend analysis. Atmospheric Chemistry and Physics, 18, 6223–6239.",
        "Grange, S. K. and Carslaw, D. C. (2019). Using meteorological normalisation to detect interventions in air quality time series. Science of the Total Environment, 653, 578–588.",
    ],
    "flaml": "Wang, C., Wu, Q., Weimer, M. and Zhu, E. (2021). FLAML: A fast and lightweight AutoML library. Proceedings of Machine Learning and Systems, 3, 434–447.",
    "lightgbm": "Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q. and Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. Advances in Neural Information Processing Systems, 30.",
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


def _fmt_metric(v: Any) -> str:
    """Format a scale-dependent metric (e.g. RMSE) without losing significant figures."""
    x = float(v)
    if x == 0.0:
        return "0"
    ax = abs(x)
    if ax < 1.0:
        return f"{x:.3g}"
    if ax < 100.0:
        return f"{x:.2f}"
    if ax < 1000.0:
        return f"{x:.1f}"
    return f"{x:,.0f}"


def _fmt_pct(frac: float) -> str:
    """Format a fraction (0–1) as a clean percentage without rounding away half-percents."""
    pct = float(frac) * 100.0
    if abs(pct - round(pct)) < 1e-9:
        return f"{round(pct)}%"
    return f"{pct:.3g}%"


def _fmt_small_pct(pct: float) -> str:
    """Format a percentage magnitude (0–100+) without printing 0.0% for positive values."""
    x = float(pct)
    if 0.0 < abs(x) < 0.05:
        return "<0.1%"
    return f"{x:.1f}%"


def _fmt_param(v: Any) -> str:
    """Format a numeric parameter cleanly (e.g. 30.0 -> '30', 30.5 -> '30.5')."""
    try:
        return f"{float(v):g}"
    except (TypeError, ValueError):
        return str(v)


def _names(items: list[str], lang: str) -> str:
    return (
        "、".join(items)
        if lang == "zh"
        else ("".join(items) if len(items) <= 1 else ", ".join(items[:-1]) + " and " + items[-1])
    )


def _met(covariates: list[str] | None) -> list[str]:
    return [c for c in (covariates or []) if c not in CALENDAR]


def _calendar_words(covariates: list[str] | None, lang: str) -> list[str]:
    return [
        w
        for name, w in zip(CALENDAR, _CALENDAR_WORDS[lang], strict=True)
        if not covariates or name in covariates
    ]


def _pool_words(call: dict[str, Any], lang: str) -> str | None:
    if not (rows := call.get("resample_rows")):
        return None
    start, end = call.get("resample_start"), call.get("resample_end")
    return (
        f"另一份数据集（{int(rows):,} 行{f'，{start} 至 {end}' if start and end else ''}）"
        if lang == "zh"
        else f"a separate dataset of {int(rows):,} rows{f', {start} to {end}' if start and end else ''}"
    )


def _sampled(call: dict[str, Any], method: str = "method") -> bool:
    if (named := str(call.get(method) or "auto").lower()) != "auto":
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
    """Build a paper-ready Methods paragraph from session metadata and recorded calls."""
    ran: dict[str, dict[str, Any]] = info.get("ran") or {}
    zh, code = lang == "zh", "zh" if lang == "zh" else "en"
    chemistry = "normalise_ox_frame" in ran or "normalise_regime_frame" in ran
    # Engines that need no trained model: what they did is said where the series is.
    alone = any(
        k in ran
        for k in ("normalise_tracer_frame", "normalise_path_frame", "simex_deweather_frame")
    )
    chronos = "load_estimator" in ran or "load_saved_session" in ran
    if not ("build_model" in ran or chronos or chemistry or alone):
        return None
    target, out, cites, test = info.get("target", "the target"), [], [], info.get("test") or {}
    world = (ran.get("build_model") or {}).get("backend") == "world_model"

    def say(z: str, e: str) -> None:
        out.append(z if zh else e)

    say(
        f"气象归一化使用 normet {info.get('version', '')} 完成。记录包含 {target} 的 {info.get('rows', 0):,} 个{info.get('step_zh', '')}观测值，时间范围为 {info.get('start', '')} 至 {info.get('end', '')}。",
        f"Meteorological normalisation was done with normet {info.get('version', '')}. The record held {info.get('rows', 0):,} {info.get('step', '')} observations of {target}, from {info.get('start', '')} to {info.get('end', '')}.",
    )

    if world:
        call = ran["build_model"]
        met, frac, split, seed = (
            _met(call.get("covariates")),
            float(call.get("train_fraction", 0.75)),
            str(call.get("split_method", "random")),
            call.get("seed"),
        )
        say(
            f"以全部数据行拟合了 {target} 的可分离潜空间世界模型（normet.world_model），气象预测变量 {len(met)} 个（{_names(met, 'zh')}）；日历项由模型自身构造（趋势、日周期和周周期，记录不少于 180 天时另有年周期）。"
            + (
                f"模型技能由另一次仅用 {_fmt_pct(frac)} 数据行（{_SPLITS['zh'].get(split, split)}{f'，随机种子 {seed}' if seed is not None else ''}）的拟合评估，在其余行上 R² = {test['r2']:.2f}，RMSE = {_fmt_metric(test['rmse'])}（n = {int(test['n']):,}）。"
                if test
                else ""
            ),
            f"A separable latent world model of {target} (normet.world_model) was fitted to all rows on {len(met)} meteorological predictors ({_names(met, 'en')}), with calendar terms of its own (a trend, daily and weekly cycles and, for a record of 180 days or more, an annual cycle)."
            + (
                f" Its skill was measured on a second fit to {_fmt_pct(frac)} of the rows, {_SPLITS['en'].get(split, split)}{f' (seed {seed})' if seed is not None else ''}, which reached R² = {test['r2']:.2f} and RMSE = {_fmt_metric(test['rmse'])} on the rows held out (n = {int(test['n']):,})."
                if test
                else ""
            ),
        )
    elif chemistry:
        call = ran.get("normalise_ox_frame") or ran.get("normalise_regime_frame") or {}
        backend, met = str(call.get("backend", "lightgbm")), _met(call.get("covariates"))
        cites.append(REFERENCES["flaml" if backend == "flaml" else "lightgbm"])
        how_z, how_e = (
            ("FLAML（Wang 等，2021）", "FLAML (Wang et al., 2021)")
            if backend == "flaml"
            else ("LightGBM（Ke 等，2017）", "LightGBM (Ke et al., 2017)")
        )
        say(
            f"引擎以 {how_z} 对物种逐折拟合自己的模型，每个时刻由未见过它的模型预测，气象预测变量 {len(met)} 个（{_names(met, 'zh')}）。",
            f"The engine fitted its own {how_e} models of the species fold by fold, each point being predicted by a model that had not seen it, on {len(met)} meteorological predictors ({_names(met, 'en')}).",
        )
    elif "build_model" in ran:
        call = ran["build_model"]
        backend, met, cfg = (
            call.get("backend", "flaml"),
            _met(call.get("covariates")),
            call.get("model_config") or {},
        )
        frac, split, seed = (
            float(call.get("train_fraction", 0.75)),
            str(call.get("split_method", "random")),
            call.get("seed"),
        )
        if backend == "flaml":
            ests, trials, seconds = (
                cfg.get("estimator_list") or ["lgbm"],
                cfg.get("max_iter"),
                cfg.get("time_budget"),
            )
            cites.append(REFERENCES["flaml"])
            en_e, zh_e = _names([str(e) for e in ests], "en"), _names([str(e) for e in ests], "zh")
            how_e = f"by an automated search with FLAML (Wang et al., 2021) over {en_e} " + (
                f"with {trials} trials" if trials is not None else f"within {_fmt_param(seconds)} s"
            )
            how_z = "用 FLAML（Wang 等，2021）" + (
                f"对 {zh_e} 进行 {trials} 次试验的自动搜索"
                if trials is not None
                else f"在 {_fmt_param(seconds)} 秒内对 {zh_e} 进行自动搜索"
            )
        else:
            trials = cfg.get("n_trials")
            cites.append(REFERENCES["lightgbm"])
            how_e, how_z = (
                f"with LightGBM (Ke et al., 2017), its hyperparameters chosen by a random search of {trials} trials",
                f"用 LightGBM（Ke 等，2017）构建，超参数经 {trials} 次随机搜索选定",
            )
        words, folded = _calendar_words(call.get("covariates"), code), bool(call.get("out_of_fold"))
        if zh:
            pred = (
                f"和日历变量（{_names(words, 'zh')}）为预测变量"
                if words
                else "为预测变量（不含日历变量）"
            )
            fit = f"以 {len(met)} 个气象变量（{_names(met, 'zh')}）{pred}，{how_z}，建立了 {target} 的梯度提升树模型"
            out.append(
                f"{fit}；模型逐折拟合，每个时刻由未见过它的模型预测。"
                if folded
                else f"{fit}。{_fmt_pct(frac)} 的数据行（{_SPLITS['zh'].get(split, split)}{f'，随机种子 {seed}' if seed is not None else ''}）用于训练，其余留作检验"
                + (
                    f"，模型在留出集上的 R² = {test['r2']:.2f}，RMSE = {_fmt_metric(test['rmse'])}（n = {int(test['n']):,}）。"
                    if test
                    else "。"
                )
            )
        else:
            pred = (
                f" and the calendar ({_names(words, 'en')})"
                if words
                else ", with no calendar predictors"
            )
            fit = f"A gradient-boosted tree model of {target} was trained {how_e}, on {len(met)} meteorological predictors ({_names(met, 'en')}){pred}"
            out.append(
                f"{fit}; it was fitted fold by fold, each point being predicted by a model that had not seen it."
                if folded
                else f"{fit}. {_fmt_pct(frac)} of the rows, {_SPLITS['en'].get(split, split)}{f' (seed {seed})' if seed is not None else ''}, were used for training and the rest held out"
                + (
                    f"; on the held-out rows the model reached R² = {test['r2']:.2f} and RMSE = {_fmt_metric(test['rmse'])} (n = {int(test['n']):,})."
                    if test
                    else "."
                )
            )
    elif chronos:
        saved = "load_estimator" not in ran
        call = ran["load_saved_session" if saved else "load_estimator"]
        args, at = call.get("args") or [], 2 if saved else 3
        met, pct = (
            [m for m in (args[at] or []) if m not in CALENDAR] if len(args) > at else [],
            info.get("chronos_pct"),
        )
        tuned = "finetune" in ran
        # A checkpoint loaded from disk may have been tuned on anything: say where it came from.
        how_z, how_e = (
            (
                "在本记录上微调了预训练时间序列基础模型 Chronos",
                "The pretrained Chronos time-series foundation model was fine-tuned on this record",
            )
            if tuned
            else (
                "使用了从已保存的检查点载入的时间序列基础模型 Chronos（本次未再训练）",
                "The Chronos time-series foundation model was loaded from a saved checkpoint and not trained further",
            )
            if saved
            else (
                "未训练模型，而是以预训练时间序列基础模型 Chronos 零样本使用",
                "No model was trained: the pretrained Chronos time-series foundation model was used zero-shot",
            )
        )
        say(
            f"{how_z}，气象变量（{_names(met, 'zh')}）经其协变量通道输入"
            + (
                f"；打乱未来天气使预测中位数平均偏移预测值的 {_fmt_small_pct(pct)}。"
                if pct
                else "。"
            ),
            f"{how_e}, the meteorology ({_names(met, 'en')}) entering through its covariate channel"
            + (
                f"; shuffling the future weather moved its median forecast by {_fmt_small_pct(pct)} of the prediction."
                if pct
                else "."
            ),
        )

    if "normalise" in ran:
        call = ran["normalise"]
        n, res, q, pool, sampled, strata = (
            call.get("n_samples"),
            list(call.get("variables_resample") or []),
            call.get("return_quantiles"),
            _pool_words(call, code),
            _sampled(call),
            int(call.get("n_strata") or 160),
        )
        # How the weather was averaged, as normalise recorded it (absent in older sessions).
        integ = call.get("integration") or {}
        route = integ.get("route")
        if route == "monte_carlo":
            sampled = True
        elif route in ("exact", "quadrature", "single_pass"):
            sampled = False
            strata = int(integ.get("n_strata") or strata)
        anchors = int(integ.get("n_anchors") or 0) if route == "quadrature" else 0
        if zh:
            src, kept = (
                pool or "记录本身",
                ("，并保留预测的 5%、25%、75% 和 95% 分位数。" if q else "。"),
            )
            out.append(
                f"归一化序列为 {n} 次预测的平均：每次将 {_names(res, 'zh')} 整体替换为从{src}中随机（有放回）抽取的一行，其余预测变量保持观测值（Grange 等，2018；Grange 和 Carslaw，2019）{kept}"
                if sampled
                else f"归一化序列是模型在各行日期上的预测对天气取平均：{_names(res, 'zh')} 的整体效应在{src}的取值分布上以 64 点分位数求积积分，不做随机抽样（Grange 等，2018；Grange 和 Carslaw，2019）{kept}"
                if world
                else "归一化序列是模型在观测预测变量上的预测：没有变量被重抽样。"
                if route == "single_pass"
                else f"归一化序列是每一行的预测对天气取平均：{_names(res, 'zh')} 依次整体替换为{src}中每一行的取值，其余预测变量保持观测值（Grange 等，2018；Grange 和 Carslaw，2019）{kept}平均是精确的，不做随机抽样。"
                if route == "exact"
                else f"归一化序列是每一行的预测对天气取平均：{_names(res, 'zh')} 整体替换为{src}中代表行的取值，其余预测变量保持观测值（Grange 等，2018；Grange 和 Carslaw，2019）{kept}代表行并非随机抽取：各行按模型对其响应排序后分为 {strata} 层（两端更细），每层取一行并按该层所占比例加权"
                + ("。" if route else f"（行数不超过 {strata} 时逐行全算）。")
                + (
                    f"某行自身的预测变量改变其天气响应时，分层会留下误差；为此按各行在各层上的响应聚类选出 {anchors} 行，在{src}的每一行上精确求平均，每行取其所在簇这一行的精确均值，加上分层对两者之差的估计。"
                    if anchors
                    else ""
                )
            )
        else:
            src, kept = (
                pool or "the record itself",
                (
                    "; the 5th, 25th, 75th and 95th percentiles of the predictions were kept."
                    if q
                    else "."
                ),
            )
            out.append(
                f"The normalised series was the mean of {n} predictions, in each of which {_names(res, 'en')} were replaced together by a row drawn at random, with replacement, from {src}, the other predictors keeping their observed values (Grange et al., 2018; Grange and Carslaw, 2019){kept}"
                if sampled
                else f"The normalised series was the model's prediction at each row's date averaged over the weather: the joint effect of {_names(res, 'en')} was integrated over its values in {src} by 64-point quantile quadrature, without random draws (Grange et al., 2018; Grange and Carslaw, 2019){kept}"
                if world
                else "The normalised series was the model's prediction at the observed predictors: no variable was resampled."
                if route == "single_pass"
                else f"The normalised series was each row's prediction averaged over the weather: {_names(res, 'en')} were replaced together by those of every row of {src} in turn, the other predictors keeping their observed values (Grange et al., 2018; Grange and Carslaw, 2019){kept} The average was exact, without random draws."
                if route == "exact"
                else f"The normalised series was each row's prediction averaged over the weather: {_names(res, 'en')} were replaced together by those of representative rows of {src}, the other predictors keeping their observed values (Grange et al., 2018; Grange and Carslaw, 2019){kept} The rows were not drawn at random: they were ranked by the model's response to them and split into {strata} strata, finer in the tails, and one row of each stratum was weighted by the stratum's share"
                + ("." if route else f" (every row where there were no more than {strata}).")
                + (
                    f" Where a row's own predictors change its response to the weather, the strata leave an error; to remove it, {anchors} rows, chosen by clustering the rows' responses across the strata, were averaged over every row of {src}, and each row took the exact mean of its cluster's row plus the strata's estimate of its difference from it."
                    if anchors
                    else ""
                )
            )
    elif "deweather" in ran:
        call = ran["deweather"]
        args = call.get("args") or []
        n, method = (args[4] if len(args) > 4 else None), (call.get("method") or "deweather")
        if method == "icn":
            met = [str(m) for m in (args[2] if len(args) > 2 else [])]
            say(
                f"归一化序列来自 Chronos 的上下文内归一化（ICN）：{_names(met, 'zh')} 在仅干预未来的设计下以 {n} 次共享随机数抽样重采样；paired 列把观测值按同一天气响应移动，保留事件。",
                f"The normalised series came from Chronos in-context normalisation (ICN): {_names(met, 'en')} were resampled with {n} common-random-number draws under a future-only intervention. The paired column moves each observation by the same weather response, which keeps events.",
            )
        else:
            say(
                f"归一化序列为 {n} 次对气象重采样后 Chronos 预测的平均。",
                f"The normalised series was the mean of {n} Chronos forecasts, each with the meteorology resampled from the record.",
            )
    elif "world_model_frame" in ran:
        call = ran["world_model_frame"]
        args, n = call.get("args") or [], call.get("n_samples")
        met, sampled = (
            [str(m) for m in (args[2] if len(args) > 2 else [])],
            call.get("method") == "mc" or call.get("model_backend") == "torch",
        )
        if integration := call.get("integration"):
            sampled = integration.get("route") == "monte_carlo"
            n = integration.get("n_samples", n)
        say(
            f"归一化序列来自可分离潜空间世界模型：气象动作（{_names(met, 'zh')}）在潜空间中拟合并{f'按 {n} 次抽样重采样' if sampled else '以分位数求积确定性地积分'}，模型同时给出事实基线{'；paired 列另加回每小时自身的残差' if call.get('paired') else ''}。",
            f"The normalised series came from the separable latent world model: the meteorological action ({_names(met, 'en')}) was fitted in latent space and {f'resampled over {n} draws' if sampled else 'integrated deterministically by quantile quadrature'}, with the factual baseline returned beside it{'; the paired series puts each hour’s own residual back' if call.get('paired') else ''}.",
        )
    elif "normalise_ox_frame" in ran:
        n = ran["normalise_ox_frame"].get("n_samples")
        say(
            f"归一化序列来自守恒 Ox–NOx 去气象化：Ox = O3 + NO2 与 NOx = NO + NO2 分别去气象化，再按气象边缘化的 NO2 比例重新分配 Ox（{n} 次抽样）。",
            f"The normalised series was the conserved Ox–NOx de-weathering: Ox = O3 + NO2 and NOx = NO + NO2 were de-weathered and Ox was repartitioned by the meteorology-marginalised NO2 fraction ({n} draws).",
        )
    elif "normalise_regime_frame" in ran:
        call = ran["normalise_regime_frame"]
        args, n = call.get("args") or [], call.get("n_samples")
        tgt, pre = (
            (args[1] if len(args) > 1 else info.get("target")),
            [str(p) for p in (args[2] if len(args) > 2 else [])],
        )
        say(
            f"归一化序列为体制条件化的：在 {_names(pre, 'zh')} 的去气象化轨迹固定的条件下对 {tgt} 去气象化（{n} 次抽样）。",
            f"The normalised series was regime-conditioned: {tgt} was de-weathered with the de-weathered trajectories of {_names(pre, 'en')} held fixed ({n} draws).",
        )
    elif "dml_normalise_frame" in ran:
        call = ran["dml_normalise_frame"]
        n, cutoff, splits, pool, sampled = (
            call.get("n_samples"),
            call.get("cutoff_days", 30.0),
            call.get("n_splits", 5),
            _pool_words(call, code),
            _sampled(call),
        )
        say(
            f"归一化序列来自 Double-ML 归一化：低频干扰基（cutoff {_fmt_param(cutoff)} 天）被partial out，{splits} 个连续块各自样本外预测，{f'共 {n} 次抽样' if sampled else '天气确定性地取平均，不做随机抽样'}。"
            + (f"重采样变量取自{pool}。" if pool else ""),
            f"The normalised series was the Double-ML normalisation: a low-frequency nuisance basis (cutoff {_fmt_param(cutoff)} d) was partialled out and each of {splits} contiguous blocks predicted out of fold, {f'over {n} draws' if sampled else 'the weather averaged deterministically, without random draws'}."
            + (f" The resampled variables were drawn from {pool}." if pool else ""),
        )
    elif "crossfit_normalise" in ran:
        call = ran["crossfit_normalise"]
        n, splits, embargo, pool, sampled = (
            call.get("n_samples"),
            call.get("n_splits", 5),
            call.get("embargo", 24),
            _pool_words(call, code),
            _sampled(call),
        )
        say(
            f"归一化序列来自时序分块、带隔离带的样本外归一化：{splits} 个连续块各自由块外模型（两侧各隔离 {embargo} 行）预测，{f'共 {n} 次抽样' if sampled else '天气确定性地取平均，不做随机抽样'}。"
            + (f"重采样变量取自{pool}。" if pool else ""),
            f"The normalised series was the temporally blocked, embargoed out-of-fold normalisation: each of {splits} contiguous blocks was predicted by a model fitted outside it (with an embargo of {embargo} rows on each side), {f'over {n} draws' if sampled else 'the weather averaged deterministically, without random draws'}."
            + (f" The resampled variables were drawn from {pool}." if pool else ""),
        )

    elif "normalise_tracer_frame" in ran:
        call = ran["normalise_tracer_frame"]
        args, disp = call.get("args") or [], _met(call.get("dispersion_vars"))
        tracer = str(args[2]) if len(args) > 2 else "the tracer"
        bg = str(call.get("bg_mode") or "quantile")
        bg_z = "不扣除背景" if bg == "0.0" else f"背景按 {bg} 方法估计并扣除"
        bg_e = (
            "without subtracting a background"
            if bg == "0.0"
            else f"after subtracting a background estimated by the {bg} method"
        )
        say(
            f"归一化序列来自示踪物比值法（normet.normalise_tracer_ratio）：以保守示踪物 {tracer} 的稀释代表扩散，{bg_z}"
            + (f"，扩散变量为 {_names(disp, 'zh')}。" if disp else "。"),
            f"The normalised series came from the tracer-ratio method (normet.normalise_tracer_ratio): the dilution of the conservative tracer {tracer} stood for dispersion, {bg_e}"
            + (f", with the dispersion variables {_names(disp, 'en')}." if disp else "."),
        )
    elif "normalise_path_frame" in ran:
        call = ran["normalise_path_frame"]
        args, n = call.get("args") or [], call.get("n_samples")
        disp, thermal = (
            [str(c) for c in (args[2] if len(args) > 2 else [])],
            [str(c) for c in (args[3] if len(args) > 3 else [])],
        )
        backend = str(call.get("backend", "lightgbm"))
        cites.append(REFERENCES["flaml" if backend == "flaml" else "lightgbm"])
        logged = call.get("log_transform", True)
        say(
            f"归一化序列来自路径条件归一化（normet.normalise_path_conditional）：用 {backend} 在{'对数' if logged else '原始'}尺度上拟合，只对扩散变量（{_names(disp, 'zh')}）取平均，热力变量（{_names(thermal, 'zh')}）保持观测值，因为它们也影响排放（n_samples = {n}）。",
            f"The normalised series came from path-conditional normalisation (normet.normalise_path_conditional): a {backend} model fitted on the {'log' if logged else 'original'} scale was averaged over the dispersion variables only ({_names(disp, 'en')}), while the thermal ones ({_names(thermal, 'en')}), which also act on emissions, kept their observed values (n_samples = {n}).",
        )
    elif "simex_deweather_frame" in ran:
        call = ran["simex_deweather_frame"]
        args = call.get("args") or []
        met = [str(c) for c in (args[2] if len(args) > 2 else [])]
        noisy, sd = (
            str(args[3]) if len(args) > 3 else "one covariate",
            _fmt_param(args[4]) if len(args) > 4 else "?",
        )
        mode, ext, n_sim = (
            str(call.get("noise_mode", "multiplicative")),
            str(call.get("extrapolant", "quadratic")),
            call.get("n_sim", 8),
        )
        mode_z = {"multiplicative": "乘性", "additive": "加性"}.get(mode, mode)
        say(
            f"归一化序列来自 SIMEX 误差校正去气象化（normet.simex_deweather）：以潜空间世界模型在 {_names(met, 'zh')} 上去气象化，{noisy} 带有标准差 {sd} 的{mode_z}误差；逐级加入更多误差（每级 {n_sim} 次），再以 {ext} 形式外推到无误差。",
            f"The normalised series came from SIMEX, which corrects for error in a covariate (normet.simex_deweather): the latent world model was fitted on {_names(met, 'en')}, with {noisy} taken to carry a {mode} error of standard deviation {sd}; more error was added in steps ({n_sim} replicates each) and the series extrapolated to none with the {ext} form.",
        )

    if "icn_decompose_frame" in ran:
        met = [str(m) for m in (ran["icn_decompose_frame"].get("met_features") or [])]
        say(
            f"分解用的是 Chronos 上下文内分组 Shapley，气象变量为 {_names(met, 'zh')}。",
            f"The decomposition was the in-context group-Shapley decomposition with Chronos over the meteorology ({_names(met, 'en')}).",
        )
    elif "shapley_interactions_frame" in ran:
        say(
            "气象归因被拆成主效应与两两 Shapley 交互，闭合到 met_explained。",
            "Meteorological attribution was split into main effects and pairwise Shapley interactions, closing to met_explained row by row.",
        )
    elif "decompose" in ran:
        call = ran["decompose"]
        n = call.get("n_samples")
        if call.get("method") == "emission":
            sampled = _sampled(call, "normalise_method")
            how_z = (
                "天气与其余日历项每次以分位数求积确定性地取平均"
                if world
                else (f"每次 {n} 次抽样" if sampled else "天气每次确定性地取平均，不做随机抽样")
            )
            how_e = (
                "each averaging the weather and the remaining calendar terms by quantile quadrature"
                if world
                else (
                    f"each of {n} draws"
                    if sampled
                    else "each averaging the weather deterministically, without random draws"
                )
            )
            say(
                f"排放分解通过嵌套归一化（{how_z}）将归一化序列分为趋势、季节、星期、日变化和短期分量：依次将趋势、年内日序、星期和小时保持为观测值。",
                f"The normalised series was split by nested normalisation, {how_e}, into trend, seasonal, weekly, diurnal and short-term components, the trend, the day of year, the weekday and the hour being held at their observed values in turn.",
            )
        else:
            groups = call.get("groups")
            how = call.get("attribution") or ("shapley" if groups else "sequential")
            parts = (
                [f"{k} ({_names(list(v), lang)})" for k, v in groups.items()]
                if isinstance(groups, dict)
                else _met(call.get("covariates"))
            )
            # Its normalisations draw only on Monte Carlo or when the draws are kept;
            # otherwise they average the weather exactly or by quadrature.
            sampled = _sampled(call, "normalise_method") or bool(call.get("return_uncertainty"))
            each_z = (
                "以分位数求积确定性地完成"
                if world
                else (f" {n} 次抽样" if sampled else "都确定性地对天气取平均，不做随机抽样")
            )
            each_e = (
                "by quantile quadrature"
                if world
                else (
                    f"of {n} draws"
                    if sampled
                    else "averaging the weather deterministically, without random draws"
                )
            )
            say(
                f"天气的影响（观测 − 归一化）以{'Shapley 值' if how == 'shapley' else '顺序'}归因分摊到{'各分组' if groups else '各气象变量'}：{_names(parts, 'zh')}，每次归一化{each_z}。",
                f"The weather's influence (observed − normalised) was split by {'Shapley values' if how == 'shapley' else 'sequential attribution'} among {'groups' if groups else 'the meteorological variables'}: {_names(parts, 'en')}, each normalisation {each_e}.",
            )

    if "rolling" in ran:
        call = ran["rolling"]
        w, s, n, sampled = (
            call.get("window_days"),
            call.get("rolling_every"),
            call.get("n_samples"),
            _sampled(call),
        )
        say(
            f"滚动归一化使用 {w} 天的窗口，每 {s} 天开始一个，{f'每个窗口 {n} 次抽样' if sampled else '每个窗口确定性地取平均，不做随机抽样'}，天气只取自窗口内。",
            f"A rolling normalisation used {w}-day windows started every {s} days, {f'{n} draws each' if sampled else 'each averaging the weather deterministically, without random draws'}, the weather taken from within each window only.",
        )
    if "compute_multiscale" in ran:
        call = ran["compute_multiscale"]
        f, m, s = call.get("fast_days"), call.get("meso_days"), call.get("slow_days")
        say(
            f"多尺度分解对 {f}、{m} 和 {s} 天宽度的滚动归一化逐级求差，并与全记录归一化相比。",
            f"A multi-scale decomposition differenced rolling normalisations {f}, {m} and {s} days wide against one another and against the full-record one.",
        )
    if "pdp" in ran:
        call = ran["pdp"]
        vs, g = list(call.get("var_list") or []), call.get("grid_points")
        say(
            f"对 {_names(vs, 'zh')} 计算了部分依赖曲线（{g} 个网格点）。",
            f"Partial-dependence curves were computed for {_names(vs, 'en')} ({g} grid points).",
        )
    if "trend_call" in ran:
        call = ran["trend_call"]
        seq, nm = (
            ("seasonal (Sen 1968)" if call.get("seasonal_period") else "classical"),
            call.get("series_name") or (call.get("args") or ["the series"])[1],
        )
        say(
            f"趋势分析（Mann–Kendall 与 Theil–Sen，残差自相关时以块自助法校正）施加于{nm}，采用{seq}形式。",
            f"A Mann-Kendall test with a Theil-Sen slope, corrected by a moving-block bootstrap where the residuals are autocorrelated (normet.trend), was applied to {nm}, in its {seq} form.",
        )
    if "trend_breaks_call" in ran:
        call = ran["trend_breaks_call"]
        nm, k = (
            call.get("series_name") or (call.get("args") or ["the series"])[1],
            call.get("max_segments", 2),
        )
        say(
            f"分段趋势分析（每个分量以 Theil–Sen 拟合，断点以块自助法在全部候选位置下检验，normet.detect_trend_breaks，最多 {k} 段）施加于{nm}。",
            f"A segmented trend analysis (normet.detect_trend_breaks, up to {k} segments, each segment fitted with Theil-Sen, the break's position gated against the same search under a block bootstrap) was applied to {nm}.",
        )
    if "decompose_uncertainty" in ran:
        call = ran["decompose_uncertainty"]
        n, k, backend = call.get("n_samples"), call.get("n_models"), call.get("backend", "lightgbm")
        cites.append(REFERENCES["lightgbm" if backend == "lightgbm" else "flaml"])
        say(
            f"不确定度分解（normet.decompose_uncertainty）将总方差按来源分摊：以 {k} 个成员，各用 {backend} 在各自种子上训练，共同使用同一组 {n} 次气象重采样，逐时刻的响应被正交地拆为气象、模型形式与二者交互三项。",
            f"The total per-date spread was attributed to its sources (normet.decompose_uncertainty): an ensemble of {k} {backend} members, each trained on its own seed, predicts the same {n} met resamples shared across members, and each timestamp's response is split orthogonally into the weather, the model form and their interaction.",
        )

    refs = sorted(set(cites)) + (
        REFERENCES["en"] if any(k in ran for k in ("normalise", "deweather")) else []
    )
    return " ".join(out) + (
        "\n\n" + ("参考文献" if zh else "References") + "\n" + "\n".join(refs) if refs else ""
    )
