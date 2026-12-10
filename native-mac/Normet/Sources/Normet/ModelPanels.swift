import Charts
import SwiftUI
import UniformTypeIdentifiers

// MARK: - World model

struct WorldModelPanel: View {
    @Bindable var model: AppModel

    private var language: Language { model.language }

    var body: some View {
        Page {
            if model.table == nil {
                NeedsTableCard(model: model)
            } else {
                setup
                if model.worldModelPath != nil || model.worldRolloutPath != nil
                    || model.completed.contains("world-model")
                {
                    rolloutCard
                }
                if model.completed.contains("world-model"), let series = model.series {
                    SeriesCard(
                        title: language.text("Normalised by the world model", "世界模型归一化结果"),
                        payload: series,
                        names: series.drawable(["observed", "normalised", "factual"]),
                        language: language)
                    ReadingCard(
                        title: language.text("Separability and diagnostics", "可分离性与诊断"),
                        text: model.reading, language: language)
                }
            }
        }
    }

    private var setup: some View {
        Card(
            language.text("Separable world model", "可分离世界模型"),
            subtitle: language.text(
                "A meteorological action in latent space normalises the target, with its separability certificate.",
                "在潜空间中拟合气象动作，对目标归一化并给出可分离性证书。")
        ) {
            FormRow(language.text("Action head", "气象头")) {
                Segments(
                    label: language.text("Action head", "气象头"), selection: $model.metHead,
                    options: [
                        ("gam", "GAM"), ("linear", language.text("Linear", "线性")),
                        ("poly", language.text("Polynomial", "多项式")),
                        ("tree", language.text("Tree", "树")),
                    ])
            }
            FormRow(
                language.text("Species", "物种"),
                help: language.text(
                    "A comma-separated list fits the species jointly; empty fits the page's target alone.",
                    "逗号分隔的物种列表进行联合拟合；留空只拟合本页目标。")
            ) {
                TextField(
                    model.target.isEmpty ? "NO2" : model.target, text: $model.worldTargets
                )
                .textFieldStyle(.roundedBorder)
                .font(.callout.monospaced())
                .frame(maxWidth: 260)
            }
            FormRow(
                language.text("Model", "模型"),
                help: language.text(
                    "Separable is the audited latent model; torch is the neural action head. Auto picks the normalisation route.",
                    "Separable 是经审计的潜模型；torch 为神经气象头。归一化路径可自动选择。")
            ) {
                HStack(spacing: 10) {
                    Segments(
                        label: language.text("Model", "模型"),
                        selection: $model.worldModelBackend,
                        options: [
                            ("separable", language.text("Separable", "可分离")), ("torch", "Torch"),
                        ])
                    Segments(
                        label: language.text("Normalisation", "归一化"),
                        selection: $model.worldModelMethod,
                        options: [
                            ("auto", language.text("Auto", "自动")),
                            ("exact", language.text("Exact", "精确")), ("mc", "MC"),
                        ])
                }
            }
            FormRow(
                language.text("Draws and seed", "抽样与随机种子"),
                help: language.text(
                    "The Monte-Carlo draw count and random seed; 0 keeps the engine's own.",
                    "蒙特卡洛抽样次数与随机种子；0 使用引擎默认值。")
            ) {
                HStack(spacing: 10) {
                    NumberStepper(
                        label: language.text("Draws", "抽样"),
                        value: $model.worldModelSamples, range: 0...2000, step: 50)
                    NumberStepper(
                        label: language.text("Seed", "种子"),
                        value: $model.worldModelSeed, range: 0...9_999_999, step: 1)
                }
            }
            FormRow(
                language.text("Background", "本底扣除"),
                help: language.text(
                    "Optional additive background C_bg subtracted before the separable log/power warp (auto minimizes multiplicative residual interaction).",
                    "在可分离对数/幂变换前扣除的加性本底 C_bg（auto 自动搜索使乘性残差交互最小的本底值）。")
            ) {
                Segments(
                    label: language.text("Background", "本底扣除"),
                    selection: $model.worldModelBackground,
                    options: [
                        ("none", language.text("None", "无")),
                        ("auto", language.text("Auto", "自动")),
                        ("quantile", language.text("5% quantile", "5% 分位")),
                    ])
            }
            HStack(spacing: 10) {
                ToggleChip(
                    text: language.text("Meteorological interactions", "气象交互项"),
                    on: model.worldModelInteractions,
                    help: language.text(
                        "Adds second-order meteorological terms to the action head.",
                        "在气象头中加入二阶气象项。")
                ) { model.worldModelInteractions.toggle() }
                ToggleChip(
                    text: language.text("Unpaired", "非配对"),
                    on: model.worldModelUnpaired,
                    help: language.text(
                        "Use the level series instead of the paired/ratio pairing.",
                        "使用水平序列而非配对/比值。")
                ) { model.worldModelUnpaired.toggle() }
            }
            ValueRow(
                label: language.text("Target", "目标"),
                value: model.target.isEmpty ? "—" : model.target, mono: true)
            ValueRow(
                label: language.text("Meteorology", "气象变量"),
                value: model.covariateList.isEmpty
                    ? "—" : model.covariateList.joined(separator: ", "), mono: true)
            Rule()
            ActionRow(
                title: language.text("Fit the world model", "拟合世界模型"),
                hint: model.busy
                    ? language.text("A job is running", "有任务正在运行")
                    : (model.covariateList.isEmpty
                        ? language.text("Choose covariates on Model", "请在“模型”页选择协变量") : ""),
                running: model.busy,
                disabled: !model.canFit
            ) {
                Task { await model.runWorldModel() }
            }
        }
    }

    /// The fitted model holds the calendar, the weather action and the
    /// resident disturbance separately. Rolling one window with the
    /// disturbance kept or removed is the what-if the separation buys: the
    /// counterfactual is the record, the weather-only trajectory, or a
    /// shifted one.
    private var rolloutCard: some View {
        Card(
            language.text("Counterfactual rollout", "反事实滚动"),
            subtitle: language.text(
                "Roll the fitted model over one window: keep the disturbance (the counterfactual is the record), remove it to see the weather alone, shift one variable, or change a precursor.",
                "在窗口上滚动已拟合模型：保留扰动（反事实即记录）、移除扰动看纯气象轨迹、平移单个变量，或改变前体浓度。")
        ) {
            FormRow(
                language.text("Window", "窗口"),
                help: language.text(
                    "Inclusive; the rollout reads the record's own timestamps. The window can sit anywhere in the table, not just an episode.",
                    "含端点；滚动按记录自身的时间戳读取。窗口可位于表内任意时段，而不必是事件段。")
            ) {
                HStack(spacing: 8) {
                    TextField("YYYY-MM-DD", text: $model.worldRolloutStart)
                        .textFieldStyle(.roundedBorder)
                        .monospacedDigit()
                        .frame(maxWidth: 150)
                    Text("→").foregroundStyle(.secondary)
                    TextField("YYYY-MM-DD", text: $model.worldRolloutEnd)
                        .textFieldStyle(.roundedBorder)
                        .monospacedDigit()
                        .frame(maxWidth: 150)
                }
            }
            FormRow(
                language.text("Scenario weather", "情景气象"),
                help: language.text(
                    "Optional CSV with a date column and the model's meteorological variables; it replaces the window's weather. Leave empty to use the record.",
                    "可选 CSV：含 date 列与模型的气象变量，用来替换窗口气象；留空使用记录本身。")
            ) {
                FilePickRow(
                    button: language.text("Choose…", "选择…"),
                    path: model.worldRolloutScenario.isEmpty ? nil : model.worldRolloutScenario,
                    placeholder: language.text(
                        "Optional: date + meteorological columns", "可选：date 与气象列")
                ) {
                    if let path = chooseFile([.commaSeparatedText]) {
                        model.worldRolloutScenario = path
                    }
                }
            }
            FormRow(
                language.text("What-ifs", "情景设定"),
                help: language.text(
                    "1 keeps the fitted disturbance, 0 removes it. Shifts use the column's own name: ws=*1.2 dilutes the wind, temp=+2 warms it; a species scale changes the weather-only level of that species.",
                    "1 保留拟合扰动，0 移除扰动。平移按列名：ws=*1.2 稀释风速、temp=+2 升温；物种缩放改变该物种的纯气象水平。")
            ) {
                HStack(spacing: 10) {
                    DecimalField(
                        label: language.text("Disturbance", "扰动"),
                        value: $model.worldRolloutScale)
                    TextField(
                        language.text("Shifts, e.g. ws=*1.2, temp=+2", "平移，如 ws=*1.2, temp=+2"),
                        text: $model.worldRolloutShifts
                    )
                    .textFieldStyle(.roundedBorder)
                    .frame(maxWidth: 220)
                    TextField(
                        language.text("Species, e.g. NO2=0.8", "物种，如 NO2=0.8"),
                        text: $model.worldRolloutSpeciesScale
                    )
                    .textFieldStyle(.roundedBorder)
                    .frame(maxWidth: 190)
                }
            }
            FormRow(
                language.text("Draws and carryover", "抽样与遗留"),
                help: language.text(
                    "A moving-block bootstrap around the counterfactual (0 draws no band) and its block length; the AR carryover seeds the first step from the record's last residuals.",
                    "围绕反事实的移动块自助（0 不画带）及其块长；AR 遗留用记录末尾残差给第一步定初值。")
            ) {
                HStack(spacing: 10) {
                    NumberStepper(
                        label: language.text("Bootstrap", "自助"),
                        value: $model.worldRolloutBoots, range: 0...500, step: 20)
                    NumberStepper(
                        label: language.text("Block h", "块长 h"),
                        value: $model.worldRolloutBlockHours, range: 1...168, step: 1)
                    ToggleChip(
                        text: language.text("AR carryover", "AR 遗留"),
                        on: model.worldRolloutCarryover,
                        help: language.text(
                            "Seed the rollout from the residuals just before the window.",
                            "用窗口前最后一段残差为滚动定初值。")
                    ) { model.worldRolloutCarryover.toggle() }
                }
            }
            ActionRow(
                title: language.text("Roll the counterfactual", "滚动反事实"),
                symbol: "point.forward.to.point.dashed",
                hint: rolloutHint,
                running: model.busy,
                disabled: model.worldRolloutParams() == nil || model.busy
            ) {
                Task { await model.runWorldRollout() }
            }
            if let series = model.worldRolloutSeries {
                RolloutChart(
                    series: series, species: model.worldRolloutSpecies, language: language)
                TileGrid(minimum: 170) {
                    StatTile(
                        label: language.text("Window steps", "窗口步数"),
                        value: "\(model.worldRolloutSteps)")
                    StatTile(
                        label: language.text("Primary species", "主物种"),
                        value: model.worldRolloutPrimary.isEmpty ? "—" : model.worldRolloutPrimary)
                    StatTile(
                        label: language.text("Mean difference", "平均差"),
                        value: model.worldRolloutMeanDiff.map { String(format: "%+.3f", $0) }
                            ?? "—")
                    StatTile(
                        label: language.text("Change", "变化"),
                        value: model.worldRolloutPct.map { String(format: "%+.1f %%", $0) }
                            ?? "—")
                }
                Text(rolloutCertificateText)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                if let path = model.worldRolloutPath {
                    PathChip(
                        path: path, revealLabel: language.text("Show in Finder", "在访达中显示"))
                }
                if let table = model.worldRolloutTable {
                    PreviewGrid(columns: table.columns, rows: table.preview, language: language)
                }
            }
        }
    }

    private var rolloutHint: String {
        if model.busy { return language.text("A job is running", "有任务正在运行") }
        if model.worldModelPath == nil {
            return language.text(
                "Fit a separable model first; the torch and tree heads keep no archive.",
                "请先拟合可分离模型；torch 与 tree 头不保存归档。")
        }
        if model.worldRolloutParams() == nil {
            return language.text("Name the window", "请填写窗口")
        }
        return ""
    }

    private var rolloutCertificateText: String {
        let rho = model.worldRolloutCertRho.map { String(format: "%.3f", $0) } ?? "—"
        let rc = model.worldRolloutCertRC.map { String(format: "%.3f", $0) } ?? "—"
        let reduction =
            model.worldRolloutCertReduction.map { String(format: "%+.1f %%", 100 * $0) } ?? "—"
        let verdict = model.worldRolloutCertReliable
            ? language.text("separable", "可分离")
            : language.text("read jointly", "按联合读取")
        return language.text(
            "latent ρ = \(rho), RC = \(rc), rho_lb reduction \(reduction) · \(verdict).",
            "潜空间 ρ = \(rho)，RC = \(rc)，rho_lb 降幅 \(reduction) · \(verdict)。")
    }
}

/// Actual and counterfactual as one trajectory, the bootstrap edges dashed.
struct RolloutChart: View {
    let series: SeriesPayload
    let species: [String]
    let language: Language

    var body: some View {
        let actuals = series.drawable(species.map { "\($0)_actual" })
        let counterfactuals = series.drawable(species.map { "\($0)_counterfactual" })
        let bands = series.drawable(species.flatMap { ["\($0)_p10", "\($0)_p90"] })
        SeriesChart(
            payload: series, names: actuals + counterfactuals + bands,
            language: language, context: Set(actuals), dashed: Set(bands))
    }
}

// MARK: - Network

struct NetworkPanel: View {
    @Bindable var model: AppModel

    private var language: Language { model.language }

    var body: some View {
        Page {
            Card(
                language.text("Station network", "站点网络"),
                subtitle: language.text(
                    "One latent model per site, then the panel split into a shared regional plume and station-local residuals.",
                    "每站一个潜模型，再把面板分解为共享区域羽流与站点局地残差。")
            ) {
                FormRow(language.text("Pooled table", "面板表格")) {
                    FilePickRow(
                        button: language.text("Choose…", "选择…"),
                        path: model.networkPanelPath,
                        placeholder: language.text(
                            "Columns date, ID, value; one row per station and time",
                            "含 date、ID、value 列；每行一个站点与时间")
                    ) {
                        if let path = chooseFile([.commaSeparatedText]) {
                            model.useNetworkPanel(path)
                        }
                    }
                }
                FormRow(
                    language.text("Columns", "列名"),
                    help: language.text(
                        "The pooled table's date, unit and value columns; empty keeps date, ID and value.",
                        "面板表格的日期、单元与数值列；留空用 date、ID、value。")
                ) {
                    HStack(spacing: 8) {
                        TextField("date", text: $model.networkDateCol)
                        TextField("ID", text: $model.networkUnitCol)
                        TextField("value", text: $model.networkValueCol)
                    }
                    .textFieldStyle(.roundedBorder)
                    .font(.callout.monospaced())
                    .frame(maxWidth: 360)
                }
                FormRow(language.text("Draws", "抽样次数")) {
                    Stepper(
                        "\(model.networkSamples)", value: $model.networkSamples, in: 10...300,
                        step: 10
                    )
                    .monospacedDigit()
                }
                FormRow(
                    language.text("Regional factors", "区域因子数"),
                    help: language.text(
                        "The rank of the shared regional plume; the station-local residuals carry the rest.",
                        "共享区域羽流的秩；其余由站点局地残差承载。")
                ) {
                    NumberStepper(
                        label: language.text("Regional factors", "区域因子数"),
                        value: $model.networkFactors, range: 1...6)
                }
                FormRow(
                    language.text("Meteorology", "气象变量"),
                    help: language.text(
                        "Each site is fitted on the covariates ticked on Model.",
                        "逐站拟合使用“模型”页勾选的协变量。")
                ) {
                    if model.covariateList.isEmpty {
                        Pill(
                            text: language.text("none chosen", "未选择"), tone: .warning)
                    } else {
                        Flow {
                            ForEach(model.covariateList, id: \.self) { Chip(text: $0) }
                        }
                    }
                }
                Rule()
                ActionRow(
                    title: language.text("Fit the network", "拟合网络"),
                    symbol: Panel.network.symbol,
                    hint: model.networkPanelPath == nil
                        ? language.text("Choose a pooled table", "请选择面板表格")
                        : (model.covariateList.isEmpty
                            ? language.text(
                                "Tick meteorology on Model", "请在“模型”页勾选气象变量") : ""),
                    disabled: model.networkPanelPath == nil || model.covariateList.isEmpty
                        || model.busy
                ) {
                    Task { await model.runNetwork() }
                }
            }
            if let payload = model.networkSites, !payload.sites.isEmpty {
                shares(payload)
            }
            embeddingCard
            if model.embedSites > 0 {
                embeddingGeometry
            }
        }
    }

    /// The diagnostics answer "how many groups of behaviour are there" without
    /// choosing one: a curve to read and a layout to look at.
    private var embeddingCard: some View {
        Card(
            language.text("Site embedding diagnostics", "站点嵌入诊断"),
            subtitle: language.text(
                "Embeds each site's dynamics with Chronos, then reads how separated the space is: the silhouette curve against the number of groups, and the projection of the sites for the eye. No grouping is chosen for you.",
                "用 Chronos 嵌入各站点的动力学，再读取该空间的分离程度：轮廓系数随组数的曲线，以及站点投影图。分组由你判断。")
        ) {
            FormRow(language.text("Pooled table", "面板表格")) {
                Text(model.networkPanelPath ?? language.text("choose it above", "请在上方选择"))
                    .font(.callout.monospaced())
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .foregroundStyle(model.networkPanelPath == nil ? .secondary : .primary)
            }
            FormRow(
                language.text("Columns", "列名"),
                help: language.text(
                    "The network card's date, site and value columns; empty falls back to date, ID and value.",
                    "沿用网络卡的日期、站点与数值列；留空用 date、ID、value。")
            ) {
                Text(embedSchema)
                    .font(.callout.monospaced())
                    .foregroundStyle(.secondary)
            }
            FormRow(
                language.text("Context", "上下文长度"),
                help: language.text(
                    "The window each site's vector summarises; 0 takes the record's own length, capped at Chronos's 2048.",
                    "每个站点向量概括的窗口；0 取记录自身长度，上限为 Chronos 的 2048。")
            ) {
                HStack(spacing: 8) {
                    NumberStepper(
                        label: language.text("Context", "上下文长度"),
                        value: $model.embedContextLength, range: 0...4096, step: 256)
                    Text(
                        model.embedContextLength == 0
                            ? language.text("auto", "自动") : "points"
                    )
                    .font(.caption)
                    .foregroundStyle(.secondary)
                }
            }
            FormRow(
                language.text("Group column", "分组列"),
                help: language.text(
                    "Optional: one label per site, used only to colour the projection. A site with two labels is refused.",
                    "可选：每个站点一个标签，仅用于投影着色。同一站点有多个标签时会报错。")
            ) {
                TextField(
                    language.text("kind (optional)", "类型（可选）"),
                    text: $model.embedGroupCol
                )
                .textFieldStyle(.roundedBorder)
                .font(.callout.monospaced())
                .frame(maxWidth: 220)
            }
            FormRow(
                language.text("Groups scored", "评分的组数"),
                help: language.text(
                    "The curve scores the silhouette at each group count from the first to the last, inclusive.",
                    "曲线对从首到末（含）的每个组数计算轮廓系数。")
            ) {
                HStack(spacing: 8) {
                    NumberStepper(
                        label: language.text("From", "从"),
                        value: $model.embedKMin, range: 2...50)
                    Text("–").foregroundStyle(.secondary)
                    NumberStepper(
                        label: language.text("To", "到"),
                        value: $model.embedKMax, range: 2...50)
                }
            }
            FormRow(
                language.text("Distance", "距离"),
                help: language.text(
                    "The metric the silhouette measures. Cosine suits vectors that were normalised first.",
                    "轮廓系数使用的距离。先归一化的向量适合余弦距离。")
            ) {
                Segments(
                    label: language.text("Distance", "距离"),
                    selection: $model.embedMetric,
                    options: [
                        ("euclidean", language.text("Euclidean", "欧氏")),
                        ("cosine", language.text("Cosine", "余弦")),
                    ])
            }
            FormRow(
                language.text("Projection", "投影"),
                help: language.text(
                    "PCA adds no dependency; UMAP keeps local neighbourhoods better, and needs umap-learn.",
                    "PCA 无需额外依赖；UMAP 更好地保留局地邻域，需要 umap-learn。")
            ) {
                Segments(
                    label: language.text("Projection", "投影"),
                    selection: $model.embedProjection,
                    options: [
                        ("pca", "PCA"),
                        ("umap", "UMAP"),
                    ])
            }
            FormRow(language.text("Seed", "随机种子")) {
                NumberStepper(
                    label: language.text("Seed", "随机种子"),
                    value: $model.embedSeed, range: 0...9999)
            }
            Rule()
            ActionRow(
                title: language.text("Embed the sites", "嵌入站点"),
                symbol: Panel.network.symbol,
                hint: embedHint,
                disabled: model.embedSitesParams() == nil || model.busy
            ) {
                Task { await model.runEmbedSites() }
            }
        }
    }

    private var embedSchema: String {
        let date = model.networkDateCol.isEmpty ? "date" : model.networkDateCol
        let unit = model.networkUnitCol.isEmpty ? "ID" : model.networkUnitCol
        let value = model.networkValueCol.isEmpty ? "value" : model.networkValueCol
        return "\(date) · \(unit) · \(value)"
    }

    private var embedHint: String {
        if model.networkPanelPath == nil {
            return language.text("Choose a pooled table above", "请先在上方选择面板表格")
        }
        if model.embedKMax <= model.embedKMin {
            return language.text(
                "The last group count must exceed the first", "末组数必须大于首组数")
        }
        return ""
    }

    private var embeddingGeometry: some View {
        Card(
            language.text("Embedding geometry", "嵌入几何"),
            subtitle: language.text(
                "The projection is a view of the vectors, not a statistic: component signs may mirror between runs, while distances and neighbourhoods do not. The curve's peak is a reading, not a verdict.",
                "投影是向量的视图而不是统计量：分量的正负可能在不同运行间镜像，距离与邻域不变。曲线峰值仅供解读，不是结论。")
        ) {
            TileGrid {
                StatTile(
                    label: language.text("Sites", "站点"),
                    value: model.embedSites.formatted())
                StatTile(
                    label: language.text("Dimensions", "维度"),
                    value: model.embedDims.formatted())
                StatTile(
                    label: language.text("Groups scored", "评分组数"),
                    value: model.embedKScores.formatted())
                StatTile(
                    label: language.text("Context", "上下文"),
                    value: model.embedContextUsed.formatted(),
                    detail: language.text("points", "个点"))
            }
            Text(language.text("Projection", "投影"))
                .font(.callout.weight(.semibold))
            EmbeddingScatter(points: model.embedPoints, groups: model.embedGroups)
            if let curve = model.embedSilhouette {
                Text(language.text("Silhouette against group count", "轮廓系数随组数"))
                    .font(.callout.weight(.semibold))
                SeriesChart(
                    payload: curve,
                    names: curve.drawable(["silhouette"], limit: 1),
                    language: language,
                    context: [])
            }
            if let path = model.embedVectorsPath {
                PathChip(path: path)
            }
            if let path = model.embedProjectionPath {
                PathChip(path: path)
            }
            if let path = model.embedSilhouettePath {
                PathChip(path: path)
            }
        }
    }

    private func shares(_ payload: NetworkPayload) -> some View {
        Card(
            language.text("Regional share of variance", "区域方差份额"),
            subtitle: payload.varianceRatio.map {
                String(
                    format: language.text(
                        "Regional factor 1 carries %.0f %% of the panel.",
                        "第一区域因子承担面板的 %.0f %%。"), 100 * $0)
            }
        ) {
            Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 8) {
                GridRow {
                    Text(language.text("Site", "站点"))
                    Text(language.text("Share of the plume", "羽流份额"))
                        .gridColumnAlignment(.leading)
                    Text("")
                    Text(language.text("Regional var.", "区域方差"))
                        .gridColumnAlignment(.trailing)
                    Text(language.text("Local var.", "局地方差"))
                        .gridColumnAlignment(.trailing)
                }
                .font(.caption.weight(.semibold))
                .foregroundStyle(Theme.mutedText)
                Divider().gridCellUnsizedAxes(.horizontal)
                ForEach(payload.sites) { site in
                    GridRow {
                        Text(site.site).fontWeight(.medium)
                        ShareBar(fraction: site.regionalShare)
                            .frame(minWidth: 160)
                        Text(String(format: "%.0f %%", 100 * site.regionalShare))
                            .monospacedDigit()
                            .gridColumnAlignment(.trailing)
                        Text(variance(site.regionalVariance)).monospacedDigit()
                        Text(variance(site.localVariance)).monospacedDigit()
                    }
                }
            }
        }
    }

    private func variance(_ value: Double?) -> String {
        guard let value else { return "—" }
        return String(format: "%.3g", value)
    }
}

/// The sites' projection: one point per site, coloured by the analyst's own
/// grouping when the table carried one, each annotated with its name while
/// the panel is small enough to read.
private struct EmbeddingScatter: View {
    let points: [EmbedPoint]
    let groups: [String]

    private func color(_ group: String?) -> Color {
        guard let group, let index = groups.firstIndex(of: group) else {
            return Theme.series1
        }
        let palette = [Theme.series1, Theme.series2, Theme.series3]
        return palette[index % palette.count]
    }

    /// The points' own extent, with a margin: the names above the marks are
    /// annotations, not data, so they must not stretch the axis.
    private var xDomain: ClosedRange<Double> { padded(points.map(\.x)) }
    private var yDomain: ClosedRange<Double> { padded(points.map(\.y)) }

    private func padded(_ values: [Double]) -> ClosedRange<Double> {
        guard let low = values.min(), let high = values.max() else { return -1...1 }
        if low == high { return (low - 1)...(high + 1) }
        let pad = (high - low) * 0.1
        return (low - pad)...(high + pad)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if groups.count > 1 {
                Flow {
                    ForEach(groups, id: \.self) { name in
                        HStack(spacing: 5) {
                            Circle()
                                .fill(color(name))
                                .frame(width: 8, height: 8)
                            Text(name)
                                .font(.caption)
                                .foregroundStyle(Theme.mutedText)
                        }
                    }
                }
            }
            Chart(points) { point in
                PointMark(
                    x: .value("component 1", point.x),
                    y: .value("component 2", point.y)
                )
                .foregroundStyle(color(point.group))
                .symbolSize(52)
                .annotation(position: .top, spacing: 2) {
                    if points.count <= 20 {
                        Text(point.site)
                            .font(.caption2)
                            .foregroundStyle(Theme.mutedText)
                    }
                }
            }
            .chartXAxis {
                AxisMarks(values: .automatic(desiredCount: 5)) { _ in
                    AxisGridLine(stroke: StrokeStyle(lineWidth: 1))
                        .foregroundStyle(Theme.gridline)
                    AxisValueLabel()
                        .font(.caption2.monospacedDigit())
                }
            }
            .chartYAxis {
                AxisMarks(position: .leading, values: .automatic(desiredCount: 5)) { _ in
                    AxisGridLine(stroke: StrokeStyle(lineWidth: 1))
                        .foregroundStyle(Theme.gridline)
                    AxisValueLabel()
                        .font(.caption2.monospacedDigit())
                }
            }
            .chartXScale(domain: xDomain)
            .chartYScale(domain: yDomain)
            .chartXAxisLabel("component 1")
            .chartYAxisLabel("component 2")
        }
    }
}

/// A share of one as a thin bar on its track.
struct ShareBar: View {
    let fraction: Double
    var color: Color = Theme.series1

    var body: some View {
        GeometryReader { geometry in
            ZStack(alignment: .leading) {
                Capsule().fill(Theme.accentWash)
                Capsule()
                    .fill(color)
                    .frame(width: geometry.size.width * min(max(fraction, 0), 1))
            }
        }
        .frame(height: 8)
        .accessibilityElement()
        .accessibilityValue(String(format: "%.0f %%", 100 * fraction))
    }
}

// MARK: - Transport

struct TransportPanel: View {
    @Bindable var model: AppModel

    private var language: Language { model.language }

    var body: some View {
        Page {
            Card(
                language.text("Joint footprint inversion", "多受体足迹联合反演"),
                subtitle: language.text(
                    "One source field fitted to every receptor's series at once. One footprint per line, written NAME=path.",
                    "一个源场同时拟合各受体的序列。每行一个足迹，写作 NAME=path。")
            ) {
                FormRow(language.text("Footprints", "足迹文件")) {
                    VStack(alignment: .leading, spacing: 8) {
                        ZStack(alignment: .topLeading) {
                            TextEditor(text: $model.footprintSpecs)
                                .font(.callout.monospaced())
                                .scrollContentBackground(.hidden)
                                .padding(6)
                            if model.footprintSpecs.isEmpty {
                                Text("MY1=/path/to/MY1_footprint.nc")
                                    .font(.callout.monospaced())
                                    .foregroundStyle(.tertiary)
                                    .padding(.horizontal, 11)
                                    .padding(.vertical, 6)
                                    .allowsHitTesting(false)
                            }
                        }
                        .frame(height: 110)
                        .well()
                        Button {
                            addFootprint()
                        } label: {
                            Label(
                                language.text("Add a footprint file…", "添加足迹文件…"),
                                systemImage: "plus")
                        }
                        .controlSize(.small)
                    }
                }
                FormRow(language.text("Series", "观测序列")) {
                    FilePickRow(
                        button: language.text("Choose…", "选择…"),
                        path: model.transportSeries,
                        placeholder: language.text(
                            "Wide CSV: one column per receptor", "宽表 CSV：每个受体一列")
                    ) {
                        if let path = chooseFile([.commaSeparatedText]) {
                            model.transportSeries = path
                        }
                    }
                }
                FormRow(
                    language.text("Panel columns", "面板列名"),
                    help: language.text(
                        "A long table's date, unit, value and region columns; a wide table needs only the date. Empty detects them from the header.",
                        "长表的日期、单元、数值与区域列；宽表只需日期列。留空则按表头识别。")
                ) {
                    HStack(spacing: 8) {
                        TextField("date", text: $model.invertDateCol)
                        TextField("unit", text: $model.invertUnitCol)
                        TextField("value", text: $model.invertValueCol)
                        TextField(
                            language.text("regions", "区域"), text: $model.invertRegionCols)
                    }
                    .textFieldStyle(.roundedBorder)
                    .font(.callout.monospaced())
                    .frame(maxWidth: 460)
                }
                FormRow(
                    language.text("Spatial penalty", "空间惩罚"),
                    help: language.text(
                        "Pulls neighbouring regions' coefficients together over a Haversine graph Laplacian; α 0 fits each region on its own.",
                        "用 Haversine 图拉普拉斯把相邻区域的系数拉近；α 为 0 时各区域独立拟合。")
                ) {
                    HStack(spacing: 8) {
                        Text("α")
                            .font(.callout)
                            .foregroundStyle(.secondary)
                        DecimalField(
                            label: language.text("Spatial alpha", "空间 α"),
                            value: $model.invertSpatialAlpha)
                        DecimalField(
                            label: language.text("Neighbour scale, km", "邻域尺度（千米）"),
                            value: $model.invertSpatialScaleKm)
                        Text(language.text("km", "千米"))
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        if model.invertSpatialAlpha == 0 {
                            Text(language.text("independent regions", "区域独立"))
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                }
                FormRow(
                    language.text("Bootstrap", "自助抽样"),
                    help: language.text(
                        "Resamples for the coefficient intervals; 0 skips them, and the seed makes a run reproducible.",
                        "系数区间的重抽样次数；0 表示跳过，种子保证结果可重复。")
                ) {
                    HStack(spacing: 8) {
                        caption(language.text("resamples", "重抽样"))
                        NumberStepper(
                            label: language.text("Replicates", "重复次数"),
                            value: $model.invertBootstraps, range: 0...1000)
                        caption(language.text("seed", "种子"))
                        NumberStepper(
                            label: language.text("Seed", "种子"),
                            value: $model.invertSeed, range: 0...999_999)
                    }
                }
                Rule()
                ActionRow(
                    title: language.text("Invert", "反演"),
                    symbol: Panel.transport.symbol,
                    hint: model.footprintSpecs.isEmpty
                        ? language.text("Add at least one footprint", "请至少添加一个足迹")
                        : (model.transportSeries == nil
                            ? language.text("Choose the observed series", "请选择观测序列") : ""),
                    running: model.busy,
                    disabled: model.transportSeries == nil || model.footprintSpecs.isEmpty
                        || model.busy
                ) {
                    Task { await model.runInversion() }
                }
            }
            ReadingCard(
                title: language.text("The engine's reading", "引擎的解读"),
                text: model.inversionText, language: language)
            hysplitCard
            physicsCard
            trajectoryFeaturesCard
            receptorGridCard
            footprintMatrixCard
            sourceInversionCard
            clusterCard
            if model.completed.contains("cluster"), let summary = model.clusterSummary {
                TrajectoryClustersCard(
                    summary: summary, centroids: model.clusterCentroids, language: language)
            }
        }
    }

    /// The Qt trajectory window's Generate step: run hyts_std itself, so the
    /// cards below have tdump files to read without leaving the app.
    private var hysplitCard: some View {
        Card(
            language.text("HYSPLIT back-trajectories", "HYSPLIT 后向轨迹"),
            subtitle: language.text(
                "Runs a local hyts_std over ARL meteorology for one or more receptors: every step-hour between the two dates becomes a back-trajectory, and the tdump files the cards below read are left in the work folder.",
                "调用本机 hyts_std 与 ARL 气象文件生成一个或多个受体的后向轨迹：两个日期之间每个步长小时一条，tdump 文件留在工作目录供下方卡片读取。")
        ) {
            FormRow(
                language.text("Receptor", "受体"),
                help: language.text(
                    "The trajectory ends here; height is metres above ground level.",
                    "轨迹终点在此；高度为离地米数。")
            ) {
                HStack(spacing: 8) {
                    caption(language.text("lat", "纬度"))
                    TextField("46.9", text: $model.hysplitLat)
                        .textFieldStyle(.roundedBorder)
                        .font(.callout.monospaced())
                        .frame(width: 70)
                    caption(language.text("lon", "经度"))
                    TextField("7.4", text: $model.hysplitLon)
                        .textFieldStyle(.roundedBorder)
                        .font(.callout.monospaced())
                        .frame(width: 70)
                    caption(language.text("height", "高度"))
                    DecimalField(
                        label: language.text("Height", "高度"), value: $model.hysplitHeight)
                    caption(language.text("m AGL", "米（离地）"))
                    caption(language.text("multi-heights", "多高度"))
                    TextField("100, 500, 1000", text: $model.hysplitHeights)
                        .textFieldStyle(.roundedBorder)
                        .font(.callout.monospaced())
                        .frame(width: 110)
                }
            }
            FormRow(
                language.text("More receptors", "更多受体"),
                help: language.text(
                    "One NAME, lat, lon per line. Each site runs in its own folder and is tagged in the features table; empty uses the lat/lon above, and the heights apply to every site.",
                    "每行 NAME, lat, lon。每个站点在各自目录运行并在特征表中标记；留空使用上方经纬度，多高度对所有站点生效。")
            ) {
                ZStack(alignment: .topLeading) {
                    TextEditor(text: $model.hysplitSiteList)
                        .font(.callout.monospaced())
                        .scrollContentBackground(.hidden)
                        .padding(6)
                    if model.hysplitSiteList.isEmpty {
                        Text("Barcelona, 41.39, 2.17")
                            .font(.callout.monospaced())
                            .foregroundStyle(.tertiary)
                            .padding(.horizontal, 11)
                            .padding(.vertical, 6)
                            .allowsHitTesting(false)
                    }
                }
                .frame(height: 54)
                .well()
            }
            FormRow(
                language.text("Record diagnostics", "记录诊断量"),
                help: language.text(
                    "Along-trajectory meteorology hyts_std writes into tdump — these feed the rain, BLH, RH, pressure and temperature feature columns. None ticked writes SETUP.CFG with no diagnostics.",
                    "hyts_std 写入 tdump 的沿途气象——供降雨、BLH、RH、气压与温度特征列使用。全不勾选时 SETUP.CFG 不写诊断量。")
            ) {
                Flow(spacing: 6) {
                    ToggleChip(
                        text: language.text("Pressure", "气压"), on: model.hysplitDiagPressure,
                        help: language.text("traj_pressure_mean", "traj_pressure_mean")
                    ) { model.hysplitDiagPressure.toggle() }
                    ToggleChip(
                        text: language.text("Rainfall", "降雨"), on: model.hysplitDiagRainfall,
                        help: language.text("traj_rain_sum", "traj_rain_sum")
                    ) { model.hysplitDiagRainfall.toggle() }
                    ToggleChip(
                        text: language.text("BLH", "BLH"), on: model.hysplitDiagBLH,
                        help: language.text("traj_blh_mean", "traj_blh_mean")
                    ) { model.hysplitDiagBLH.toggle() }
                    ToggleChip(
                        text: language.text("RH", "RH"), on: model.hysplitDiagRH,
                        help: language.text("traj_rh_mean", "traj_rh_mean")
                    ) { model.hysplitDiagRH.toggle() }
                    ToggleChip(
                        text: language.text("Temp", "温度"), on: model.hysplitDiagTemp,
                        help: language.text("traj_temp_mean", "traj_temp_mean")
                    ) { model.hysplitDiagTemp.toggle() }
                }
            }
            FormRow(
                language.text("Times", "时刻"),
                help: language.text(
                    "Arrival times run from the first date to the second; the backward window needs meteorology from the first arrival time minus the back hours.",
                    "到达时刻从第一个日期到第二个日期；后向窗口需要从首个到达时刻回溯相应小时数的气象数据。")
            ) {
                HStack(spacing: 8) {
                    TextField("2020-01-01", text: $model.hysplitFrom)
                        .textFieldStyle(.roundedBorder)
                        .font(.callout.monospaced())
                        .frame(width: 96)
                    caption("→")
                    TextField("2020-01-07", text: $model.hysplitTo)
                        .textFieldStyle(.roundedBorder)
                        .font(.callout.monospaced())
                        .frame(width: 96)
                    caption(language.text("step h", "步长 时"))
                    NumberStepper(
                        label: language.text("Step", "步长"),
                        value: $model.hysplitStepH, range: 1...48)
                    caption(language.text("back h", "后向 时"))
                    NumberStepper(
                        label: language.text("Backward hours", "后向小时"),
                        value: $model.hysplitHoursBack, range: 1...240, step: 6)
                    caption(language.text("workers", "并行"))
                    NumberStepper(
                        label: language.text("Workers", "并行数"),
                        value: $model.hysplitWorkers, range: 1...8)
                }
            }
            FormRow(
                language.text("hyts_std", "hyts_std"),
                help: language.text(
                    "The HYSPLIT executable; the app only writes CONTROL/SETUP.CFG and runs it.",
                    "HYSPLIT 可执行文件；应用只写 CONTROL/SETUP.CFG 并调用它。")
            ) {
                HStack(spacing: 10) {
                    Button {
                        if let path = chooseFile([.data]) { model.hysplitExec = path }
                    } label: {
                        Label(language.text("Choose…", "选择…"), systemImage: "folder")
                    }
                    if let exe = model.hysplitExec {
                        PathChip(path: exe)
                        Button(language.text("Clear", "清除")) { model.hysplitExec = nil }
                            .controlSize(.small)
                    } else {
                        Text(language.text("not set", "未设置"))
                            .font(.callout)
                            .foregroundStyle(.secondary)
                    }
                    Spacer(minLength: 0)
                }
            }
            FormRow(
                language.text("Meteorology", "气象文件"),
                help: language.text(
                    "The ARL/GDAS1 folder: every file in it is offered to HYSPLIT, and the coverage check lists the weekly files a run would still need.",
                    "ARL/GDAS1 目录：其中的文件都会提供给 HYSPLIT，覆盖检查会列出仍缺的周文件。")
            ) {
                HStack(spacing: 10) {
                    Button {
                        if let path = chooseFolder() { model.hysplitMetDir = path }
                    } label: {
                        Label(language.text("Choose…", "选择…"), systemImage: "folder")
                    }
                    if let dir = model.hysplitMetDir {
                        PathChip(path: dir)
                        Button(language.text("Clear", "清除")) { model.hysplitMetDir = nil }
                            .controlSize(.small)
                    } else {
                        Text(language.text("not set", "未设置"))
                            .font(.callout)
                            .foregroundStyle(.secondary)
                    }
                    Spacer(minLength: 0)
                }
            }
            FormRow(
                language.text("Work folder", "工作目录"),
                help: language.text(
                    "Where CONTROL files and tdumps are written (one subfolder per run site); the engine's own folder when left empty.",
                    "CONTROL 文件与 tdump 的写入位置（每个站点一个子目录）；留空则用引擎目录。")
            ) {
                HStack(spacing: 10) {
                    Button {
                        if let path = chooseFolder() { model.hysplitWorkDir = path }
                    } label: {
                        Label(language.text("Choose…", "选择…"), systemImage: "folder")
                    }
                    if let dir = model.hysplitWorkDir {
                        PathChip(path: dir)
                        Button(language.text("Clear", "清除")) { model.hysplitWorkDir = nil }
                            .controlSize(.small)
                    } else {
                        Text(language.text("engine folder", "引擎目录"))
                            .font(.callout)
                            .foregroundStyle(.secondary)
                    }
                    Spacer(minLength: 0)
                }
            }
            ActionRow(
                title: language.text("Check the meteorology", "检查气象覆盖"),
                symbol: "checkmark.circle",
                hint: model.hysplitMissingParams() == nil
                    ? language.text("Name the dates and folder", "请填写日期与目录") : "",
                running: model.busy,
                disabled: model.hysplitMissingParams() == nil || model.busy
            ) {
                Task { await model.runHysplitMissing() }
            }
            if !model.gdasKnown {
                Text(
                    language.text(
                        "A file's name hides the dates it covers, so coverage cannot be judged.",
                        "有文件名不含日期，无法判断覆盖范围。")
                )
                .font(.caption)
                .foregroundStyle(.secondary)
            } else if !model.gdasMissing.isEmpty {
                TileGrid(minimum: 170) {
                    StatTile(
                        label: language.text("Missing weeks", "缺少周文件"),
                        value: model.gdasMissing.count.formatted(),
                        detail: language.text(
                            "\(model.gdasHave) cached files", "已缓存 \(model.gdasHave) 个文件"))
                }
                Text(
                    model.gdasMissing.prefix(6).joined(separator: ", ")
                        + (model.gdasMissing.count > 6 ? ", …" : "")
                )
                .font(.caption.monospaced())
                .foregroundStyle(.secondary)
            } else if model.gdasHave > 0 {
                TileGrid(minimum: 170) {
                    StatTile(
                        label: language.text("Cached weeks", "已缓存周文件"),
                        value: model.gdasHave.formatted(),
                        detail: language.text("no week missing", "没有缺少的周"))
                }
            }
            ActionRow(
                title: language.text("Download GDAS1", "下载 GDAS1"),
                symbol: "arrow.down.circle",
                hint: model.gdasFetchParams() == nil
                    ? language.text("Name the dates and folder", "请填写日期与目录") : "",
                running: model.busy,
                disabled: model.gdasFetchParams() == nil || model.busy
            ) {
                Task { await model.runGDASDownload() }
            }
            ActionRow(
                title: language.text("Run back-trajectories", "运行后向轨迹"),
                symbol: "wind",
                hint: model.backTrajectoryParams() == nil
                    ? language.text(
                        "Name the receptor, dates, executable and folder",
                        "请填写受体、日期、可执行文件与气象目录")
                    : "",
                running: model.busy,
                disabled: model.backTrajectoryParams() == nil || model.busy
            ) {
                Task { await model.runBackTrajectories() }
            }
            if let table = model.hysplitFeaturesTable {
                TileGrid(minimum: 170) {
                    StatTile(
                        label: language.text("Receptor times", "受体时刻"),
                        value: model.hysplitFeaturesRows.formatted())
                    StatTile(
                        label: language.text("Features", "特征"),
                        value: model.hysplitFeaturesCount.formatted())
                    StatTile(
                        label: language.text("Sites", "站点"),
                        value: model.hysplitSites.formatted())
                    StatTile(
                        label: language.text("Tdump files", "tdump 文件"),
                        value: model.hysplitTdumps.formatted())
                }
                PreviewGrid(columns: table.columns, rows: table.preview, language: language)
                if let path = model.hysplitFeaturesPath {
                    PathChip(
                        path: path,
                        revealLabel: language.text("Show in Finder", "在访达中显示"))
                }
            }
        }
    }

    /// The shared physical weighting: one form, as the Qt window has one,
    /// applied to generation, the feature build, the footprint matrix and
    /// the receptor grid alike.
    private var physicsCard: some View {
        Card(
            language.text("Trajectory physics", "轨迹物理"),
            subtitle: language.text(
                "One set of Layer-1 dials, applied to every card below: the generated trajectories, the feature build, the footprint matrix and the receptor grid.",
                "一组第一层物理参数，作用于下方所有卡片：轨迹生成、特征构建、足迹矩阵与受体网格。")
        ) {
            FormRow(
                language.text("Coupling", "耦合"),
                help: language.text(
                    "Boundary-layer coupling scales each endpoint's weight by its contact with the mixed layer, lifted by the factor and floored by the minimum mixing depth; the fallback height weights an endpoint whose BLH is missing (switch it off to leave such endpoints unweighted).",
                    "边界层耦合按端点与混合层的接触缩放权重，乘以系数并以最小混合层厚度为下限；回退高度用于缺少 BLH 的端点（关闭则不参与加权）。")
            ) {
                Flow(spacing: 10) {
                    ToggleChip(
                        text: language.text("BLH coupling", "边界层耦合"),
                        on: model.footprintBLHCoupled,
                        help: language.text(
                            "Weight endpoints by the ratio of mixing depth to release height.",
                            "按混合层厚度与释放高度之比加权端点。")
                    ) { model.footprintBLHCoupled.toggle() }
                    caption(language.text("factor", "系数"))
                    TextField("1", text: $model.physicsBLHFactor)
                        .textFieldStyle(.roundedBorder)
                        .monospacedDigit()
                        .frame(width: 64)
                    caption(language.text("min BLH m", "最小 BLH 米"))
                    TextField("100", text: $model.physicsMinBLH)
                        .textFieldStyle(.roundedBorder)
                        .monospacedDigit()
                        .frame(width: 64)
                    ToggleChip(
                        text: language.text("Fallback height", "回退高度"),
                        on: model.physicsFallbackOn,
                        help: language.text(
                            "Weight an endpoint whose boundary layer is missing as if it sat at this height; off passes null.",
                            "边界层缺失的端点按该高度加权；关闭时传 null。")
                    ) { model.physicsFallbackOn.toggle() }
                    DecimalField(
                        label: language.text("Fallback height", "回退高度"),
                        value: $model.physicsFallbackHeight)
                    caption("m")
                }
            }
            FormRow(
                language.text("Loss and horizons", "损失与时域"),
                help: language.text(
                    "Decay and scavenging add first-order loss along the path; the multi-scale horizons summarise the physics over the fixed 0–12 / 12–36 / 36–72 h windows (their columns are per horizon).",
                    "衰减与清除加入沿路径的一阶损失；多时域在固定的 0–12 / 12–36 / 36–72 小时窗口内汇总物理量（列按窗口区分）。")
            ) {
                Flow(spacing: 10) {
                    caption(language.text("decay h", "衰减 h"))
                    TextField("—", text: $model.footprintDecayHours)
                        .textFieldStyle(.roundedBorder)
                        .monospacedDigit()
                        .frame(width: 64)
                    caption(language.text("scavenging", "清除"))
                    TextField("—", text: $model.footprintScavenging)
                        .textFieldStyle(.roundedBorder)
                        .monospacedDigit()
                        .frame(width: 64)
                    ToggleChip(
                        text: language.text("Multi-scale horizons", "多时域"),
                        on: model.physicsHorizons,
                        help: language.text(
                            "Add the 0–12, 12–36 and 36–72 h summaries beside the whole-path physics columns.",
                            "在全路径物理列之外加入 0–12、12–36、36–72 小时的汇总列。")
                    ) { model.physicsHorizons.toggle() }
                }
            }
        }
    }

    /// The Qt trajectory window's Build step: each tdump trajectory
    /// collapsed to one row of transport and residence features.
    private var trajectoryFeaturesCard: some View {
        Card(
            language.text("Trajectory features", "轨迹特征"),
            subtitle: language.text(
                "Each back-trajectory collapsed to distance, inflow bearing, along-path weather and per-region residence — the table other models train on. Uses the trajectories named on the cluster card.",
                "每条后向轨迹压缩为距离、来向、沿途气象与各区域停留分数——供模型训练的表。使用聚类卡上填写的轨迹。")
        ) {
            FormRow(
                language.text("Columns", "列"),
                help: language.text(
                    "Physics adds straightness, BLH contact, rain and the weighted per-region footprint; the prefix names every column.",
                    "物理列加入顺直度、边界层接触、降雨与加权区域足迹；前缀命名所有列。")
            ) {
                HStack(spacing: 10) {
                    ToggleChip(
                        text: language.text("Physics columns", "物理列"),
                        on: model.trajPhysics,
                        help: language.text(
                            "Layer-1 transport descriptors beside the historical column set.",
                            "在历史列之外加入第一层输运描述符。")
                    ) { model.trajPhysics.toggle() }
                    caption(language.text("prefix", "前缀"))
                    TextField("traj_", text: $model.trajPrefix)
                        .textFieldStyle(.roundedBorder)
                        .font(.callout.monospaced())
                        .frame(maxWidth: 100)
                    caption(language.text("shortest", "最短"))
                    NumberStepper(
                        label: language.text("Shortest path", "最短路径"),
                        value: $model.trajMinHours, range: 0...720, step: 6)
                    Text(
                        model.trajMinHours > 0
                            ? language.text("hours", "小时")
                            : language.text("every path", "全部路径")
                    )
                    .font(.caption)
                    .foregroundStyle(.secondary)
                }
            }
            FormRow(
                language.text("Regions file", "区域文件"),
                help: language.text(
                    "Optional GeoJSON or Shapefile of named source regions; residence is counted point-in-polygon rather than by bounding box.",
                    "可选：命名源区的 GeoJSON 或 Shapefile；按点在多边形内精确统计停留，而非外接框。")
            ) {
                HStack(spacing: 10) {
                    Button {
                        if let path = chooseFile([.json, .data]) { model.trajRegionFile = path }
                    } label: {
                        Label(language.text("Choose…", "选择…"), systemImage: "folder")
                    }
                    if let path = model.trajRegionFile {
                        PathChip(path: path)
                        Button(language.text("Clear", "清除")) { model.trajRegionFile = nil }
                            .controlSize(.small)
                    } else {
                        Text(language.text("bounding boxes only", "仅外接框"))
                            .font(.callout)
                            .foregroundStyle(.secondary)
                    }
                    Spacer(minLength: 0)
                }
            }
            FormRow(
                language.text("More region files", "更多区域文件"),
                help: language.text(
                    "One NAME=path (or bare path) per line, merged with the file above. A single-region file takes its row's name; a multi-region file keeps its feature names prefixed by the row's name.",
                    "每行 NAME=path（或仅路径），与上方文件合并。单区域文件采用行名；多区域文件保留其要素名并以行名为前缀。")
            ) {
                ZStack(alignment: .topLeading) {
                    TextEditor(text: $model.trajRegionFiles)
                        .font(.callout.monospaced())
                        .scrollContentBackground(.hidden)
                        .padding(6)
                    if model.trajRegionFiles.isEmpty {
                        Text("belt=/path/to/regions.geojson")
                            .font(.callout.monospaced())
                            .foregroundStyle(.tertiary)
                            .padding(.horizontal, 11)
                            .padding(.vertical, 6)
                            .allowsHitTesting(false)
                    }
                }
                .frame(height: 54)
                .well()
            }
            ActionRow(
                title: language.text("Build the features", "生成特征"),
                symbol: "square.stack.3d.down.right",
                hint: model.trajectoryFeaturesParams() == nil
                    ? language.text(
                        "Name the tdump files on the cluster card", "请在聚类卡上填写 tdump 文件")
                    : "",
                running: model.busy,
                disabled: model.trajectoryFeaturesParams() == nil || model.busy
            ) {
                Task { await model.runTrajectoryFeatures() }
            }
            if let table = model.trajectoryFeaturesTable {
                TileGrid(minimum: 170) {
                    StatTile(
                        label: language.text("Receptor times", "受体时刻"),
                        value: model.trajectoryFeaturesRows.formatted())
                    StatTile(
                        label: language.text("Features", "特征数"),
                        value: "\(model.trajectoryFeaturesCount)")
                }
                PreviewGrid(columns: table.columns, rows: table.preview, language: language)
            }
        }
    }

    /// The Qt trajectory window's receptor map: tdump endpoints weighted by
    /// BLH contact and matched to a target series at arrival time.
    private var receptorGridCard: some View {
        Card(
            language.text("Receptor grid", "受体网格"),
            subtitle: language.text(
                "Trajectory endpoints weighted by boundary-layer contact and mapped onto a lat/lon grid, matched to a target series at each arrival time.",
                "按边界层接触加权的轨迹端点映射到经纬网格，并按到达时刻匹配目标序列。")
        ) {
            FormRow(language.text("Target series", "目标序列")) {
                FilePickRow(
                    button: language.text("Choose…", "选择…"),
                    path: model.receptorSeries,
                    placeholder: language.text(
                        "CSV with a date and one value column", "含日期列与一个数值列的 CSV")
                ) {
                    if let path = chooseFile([.commaSeparatedText]) {
                        model.receptorSeries = path
                    }
                }
            }
            FormRow(
                language.text("Columns", "列名"),
                help: language.text(
                    "The target table's value and date columns; the method is WCWT (concentration weighted) or WPSCF (potential source contribution).",
                    "目标表的数值与日期列；方法为 WCWT（浓度加权）或 WPSCF（潜在源贡献）。")
            ) {
                HStack(spacing: 8) {
                    TextField("value", text: $model.receptorValueCol)
                    TextField("date", text: $model.invertDateCol)
                    Segments(
                        label: language.text("Method", "方法"),
                        selection: $model.receptorMethod,
                        options: [("wcwt", "WCWT"), ("wpscf", "WPSCF")])
                }
                .textFieldStyle(.roundedBorder)
                .font(.callout.monospaced())
                .frame(maxWidth: 460)
            }
            FormRow(
                language.text("Grid", "网格"),
                help: language.text(
                    "Cell size in degrees, and how many distinct trajectories a cell needs before its weighted value is kept.",
                    "单元格度数，以及保留加权值所需的不同轨迹数。")
            ) {
                HStack(spacing: 10) {
                    caption(language.text("cell °", "格宽 °"))
                    DecimalField(
                        label: language.text("Cell size", "格宽"), value: $model.receptorGridRes)
                    caption(language.text("min trajectories", "最少轨迹"))
                    NumberStepper(
                        label: language.text("Minimum trajectories", "最少轨迹"),
                        value: $model.receptorMinCount, range: 1...100)
                }
            }
            ActionRow(
                title: language.text("Map the receptor grid", "绘制受体网格"),
                symbol: "map",
                hint: model.receptorGridParams() == nil
                    ? language.text(
                        "Name the tdump files and choose a target series",
                        "请填写 tdump 文件并选择目标序列")
                    : "",
                running: model.busy,
                disabled: model.receptorGridParams() == nil || model.busy
            ) {
                Task { await model.runReceptorGrid() }
            }
            if let table = model.receptorGridTable {
                TileGrid(minimum: 170) {
                    StatTile(
                        label: language.text("Method", "方法"),
                        value: model.receptorGridMethodDone.uppercased())
                    StatTile(
                        label: language.text("Trajectories matched", "匹配轨迹"),
                        value: model.receptorGridMatched.formatted())
                    StatTile(
                        label: language.text("Grid cells", "网格数"),
                        value: model.receptorGridCells.formatted())
                }
                PreviewGrid(columns: table.columns, rows: table.preview, language: language)
            }
        }
    }

    /// The time x region footprint matrix: endpoint weights aggregated per
    /// release time and named source region, the regressor of a source
    /// inversion.
    private var footprintMatrixCard: some View {
        Card(
            language.text("Footprint matrix", "足迹矩阵"),
            subtitle: language.text(
                "Every trajectory endpoint weighted by boundary-layer contact and its residence in each named source region, averaged per release time — the matrix a source inversion regresses on.",
                "按边界层接触与各命名源区停留对每个轨迹端点加权，并按释放时刻平均——源反演回归所用的矩阵。")
        ) {
            ActionRow(
                title: language.text("Build the matrix", "生成矩阵"),
                symbol: "square.grid.2x2",
                hint: model.footprintMatrixParams() == nil
                    ? language.text(
                        "Name the tdump files on the cluster card and choose a region file",
                        "请在聚类卡填写 tdump 文件并选择区域文件")
                    : "",
                running: model.busy,
                disabled: model.footprintMatrixParams() == nil || model.busy
            ) {
                Task { await model.runFootprintMatrix() }
            }
            if let table = model.footprintTable {
                TileGrid(minimum: 170) {
                    StatTile(
                        label: language.text("Release times", "释放时刻"),
                        value: model.footprintTimes.formatted())
                    StatTile(
                        label: language.text("Regions", "源区"),
                        value: "\(model.footprintRegions.count)")
                }
                if !model.footprintRegions.isEmpty {
                    Text(model.footprintRegions.joined(separator: " · "))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                PreviewGrid(columns: table.columns, rows: table.preview, language: language)
            }
        }
    }

    /// The single-receptor inversion: the matrix above regressed on an
    /// observed series, one intensity per region with its moving-block
    /// interval.
    private var sourceInversionCard: some View {
        Card(
            language.text("Source inversion", "源反演"),
            subtitle: language.text(
                "Regress an observed series on the time × region footprint matrix: each region's unit intensity, its moving-block interval and its share of the transported total.",
                "把观测序列回归到时间 × 源区足迹矩阵：给出每个源区的单位强度、移动块区间及其在输送总量中的份额。")
        ) {
            FormRow(language.text("Footprint matrix", "足迹矩阵")) {
                VStack(alignment: .leading, spacing: 8) {
                    FilePickRow(
                        button: language.text("Choose…", "选择…"),
                        path: model.inversionMatrix,
                        placeholder: language.text(
                            "Build the matrix above, or choose a matrix CSV",
                            "可先用上方矩阵卡生成，或选择矩阵 CSV")
                    ) {
                        if let path = chooseFile([.commaSeparatedText]) {
                            model.inversionMatrix = path
                        }
                    }
                    if let built = model.footprintPath, built != model.inversionMatrix {
                        Button(language.text("Use the built matrix", "使用已生成矩阵")) {
                            model.inversionMatrix = built
                        }
                        .controlSize(.small)
                    }
                }
            }
            FormRow(language.text("Observed series", "观测序列")) {
                VStack(alignment: .leading, spacing: 8) {
                    FilePickRow(
                        button: language.text("Choose…", "选择…"),
                        path: model.inversionSeries,
                        placeholder: language.text(
                            "CSV with a date and one value column", "含日期列与一个数值列的 CSV")
                    ) {
                        if let path = chooseFile([.commaSeparatedText]) {
                            model.inversionSeries = path
                        }
                    }
                    if let table = model.tablePath, table != model.inversionSeries {
                        Button(language.text("Use the working table", "使用当前工作表")) {
                            model.inversionSeries = table
                        }
                        .controlSize(.small)
                    }
                }
            }
            FormRow(
                language.text("Columns", "列名"),
                help: language.text(
                    "The series' date and value columns; an empty value box prefers normalised, then value, then observed.",
                    "序列的日期与数值列；数值留空时依次优先 normalised、value、observed。")
            ) {
                HStack(spacing: 8) {
                    TextField("date", text: $model.invertDateCol)
                    TextField(
                        language.text("value (auto)", "数值（自动）"),
                        text: $model.inversionValueCol)
                }
                .textFieldStyle(.roundedBorder)
                .font(.callout.monospaced())
                .frame(maxWidth: 360)
            }
            FormRow(
                language.text("Fit", "拟合"),
                help: language.text(
                    "The ridge penalty is 'auto' (blocked CV), one value or a candidate grid; the non-negative constraint keeps every intensity at zero or above.",
                    "岭惩罚可为 auto（分块交叉验证）、单值或候选网格；非负约束令每个强度不小于零。")
            ) {
                HStack(spacing: 10) {
                    caption(language.text("ridge α", "岭 α"))
                    TextField("auto", text: $model.inversionAlpha)
                        .textFieldStyle(.roundedBorder)
                        .monospacedDigit()
                        .frame(maxWidth: 120)
                    ToggleChip(
                        text: language.text("Non-negative", "非负"),
                        on: model.inversionNonNegative,
                        help: language.text(
                            "Constrain every region's intensity to zero or more.",
                            "把每个源区的强度约束为零或正。")
                    ) { model.inversionNonNegative.toggle() }
                }
            }
            FormRow(
                language.text("Intervals", "区间"),
                help: language.text(
                    "Resamples for the coefficient intervals (0 takes the engine's 200), and the sliding-window width in days — empty fits the whole record.",
                    "系数区间的重抽样次数（0 用引擎默认 200），以及滑动窗口天数——留空则拟合整段记录。")
            ) {
                HStack(spacing: 8) {
                    caption(language.text("resamples", "重抽样"))
                    NumberStepper(
                        label: language.text("Replicates", "重复次数"),
                        value: $model.inversionBootstraps, range: 0...1000)
                    caption(language.text("seed", "种子"))
                    NumberStepper(
                        label: language.text("Seed", "种子"),
                        value: $model.inversionSeed, range: 0...999_999)
                    caption(language.text("window d", "窗口 天"))
                    TextField("—", text: $model.inversionWindowDays)
                        .textFieldStyle(.roundedBorder)
                        .monospacedDigit()
                        .frame(maxWidth: 70)
                    caption(language.text("step d", "步长 天"))
                    TextField("—", text: $model.inversionStepDays)
                        .textFieldStyle(.roundedBorder)
                        .monospacedDigit()
                        .frame(maxWidth: 70)
                }
            }
            ActionRow(
                title: language.text("Invert the matrix", "反演矩阵"),
                symbol: "function",
                hint: model.sourceInversionParams() == nil
                    ? language.text(
                        "Choose the footprint matrix and the observed series",
                        "请选择足迹矩阵与观测序列")
                    : "",
                running: model.busy,
                disabled: model.sourceInversionParams() == nil || model.busy
            ) {
                Task { await model.runSourceInversion() }
            }
            if let series = model.sourceInversionSeries {
                TileGrid(minimum: 170) {
                    StatTile(
                        label: "R²",
                        value: model.sourceInversionR2.map { String(format: "%.3f", $0) }
                            ?? "—")
                    StatTile(
                        label: "RMSE",
                        value: model.sourceInversionRMSE.map { String(format: "%.2f", $0) }
                            ?? "—")
                    StatTile(
                        label: language.text("Regions", "源区"),
                        value: "\(model.sourceInversionRegionsCount)")
                    StatTile(
                        label: language.text("Largest share", "最大份额"),
                        value: model.sourceInversionTopShare.map {
                            String(format: "%.0f %%", 100 * $0)
                        } ?? "—")
                }
                if !model.sourceInversionTop.isEmpty {
                    Text(language.text("Most: ", "最大：") + model.sourceInversionTop)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                SeriesChart(
                    payload: series,
                    names: ["observed", "predicted", "background"],
                    language: language, context: ["observed"], dashed: ["background"])
                if let path = model.sourceInversionPath {
                    PathChip(path: path)
                }
            }
            if let table = model.sourceInversionTable {
                PreviewGrid(columns: table.columns, rows: table.preview, language: language)
            }
            if let rolling = model.sourceInversionRollingTable {
                Text(language.text("Rolling intensities", "滚动强度"))
                    .font(.caption.weight(.semibold))
                PreviewGrid(columns: rolling.columns, rows: rolling.preview, language: language)
            }
        }
    }

    /// The air-mass clustering: HYSPLIT trajectories grouped by their path in
    /// tangent-plane km (Ward) or by their directional angles.
    private var clusterCard: some View {
        Card(
            language.text("Air-mass clusters", "气团聚类"),
            subtitle: language.text(
                "HYSPLIT back-trajectories grouped by where the air came from; a target can be summarised within each group.",
                "按气团来向对 HYSPLIT 后向轨迹分组；可汇总每组内的目标值。")
        ) {
            FormRow(language.text("Trajectories", "轨迹文件")) {
                VStack(alignment: .leading, spacing: 8) {
                    TextField(
                        language.text(
                            "A tdump file or a glob, e.g. /data/tdump_*",
                            "单个 tdump 文件或通配符，如 /data/tdump_*"),
                        text: $model.clusterTdumps
                    )
                    .textFieldStyle(.plain)
                    .font(.callout.monospaced())
                    .padding(8)
                    .well()
                    Button {
                        chooseTrajectoryFile()
                    } label: {
                        Label(
                            language.text("Choose a tdump…", "选择 tdump 文件…"),
                            systemImage: "doc.badge.plus")
                    }
                    .controlSize(.small)
                }
            }
            FormRow(
                language.text("Linkage", "连接方式"),
                help: language.text(
                    "Ward clusters tangent-plane km positions; the angle path clusters the mean direction of each step (Sirois–Bottenheim).",
                    "Ward 聚类切平面千米位置；角度方式聚类各步的平均方向（Sirois–Bottenheim）。")
            ) {
                HStack(spacing: 10) {
                    Segments(
                        label: language.text("Linkage", "连接方式"),
                        selection: $model.clusterMetric,
                        options: [
                            ("euclidean", language.text("Ward (km)", "Ward（千米）")),
                            ("angle", language.text("Angle", "角度")),
                        ])
                    if model.clusterMetric == "angle" {
                        ToggleChip(
                            text: language.text("Rust kernel", "Rust 内核"),
                            on: model.clusterUseRust,
                            help: language.text(
                                "Needs the optional normet_rust extension; the result is identical.",
                                "需要可选的 normet_rust 扩展；结果完全一致。")
                        ) { model.clusterUseRust.toggle() }
                    }
                }
            }
            FormRow(
                language.text("Clusters", "聚类数"),
                help: language.text(
                    "0 takes the elbow of the total within-cluster variance.",
                    "0 表示按组内总方差肘部自动选择。")
            ) {
                HStack(spacing: 10) {
                    NumberStepper(
                        label: language.text("Clusters", "聚类数"),
                        value: $model.clusterCount, range: 0...12)
                    Text(
                        model.clusterCount > 1
                            ? "" : language.text("auto (elbow)", "自动（肘部）")
                    )
                    .font(.caption)
                    .foregroundStyle(.secondary)
                }
            }
            FormRow(
                language.text("Shortest path", "最短路径"),
                help: language.text(
                    "Trajectories reaching back less than this are dropped; 0 keeps every path.",
                    "回溯短于该值的轨迹将被丢弃；0 保留全部路径。")
            ) {
                HStack(spacing: 10) {
                    NumberStepper(
                        label: language.text("Shortest path", "最短路径"),
                        value: $model.clusterMinHours, range: 0...720, step: 6)
                    Text(
                        model.clusterMinHours > 0
                            ? language.text("hours", "小时")
                            : language.text("every path", "全部路径")
                    )
                    .font(.caption)
                    .foregroundStyle(.secondary)
                }
            }
            FormRow(
                language.text("Shape", "形状"),
                help: language.text(
                    "How each path is resampled and weighted: points per trajectory (0 keeps the shortest path's length), and height relative to horizontal km (0 ignores height). The site tags every endpoint for grouping.",
                    "每条轨迹的重采样点数（0 取最短路径长度），以及高度相对水平千米的权重（0 忽略高度）。站点名为每个端点打标签。")
            ) {
                HStack(spacing: 6) {
                    TextField(
                        language.text("Site (optional)", "站点（可选）"),
                        text: $model.clusterSite
                    )
                    .textFieldStyle(.roundedBorder)
                    .frame(maxWidth: 130)
                    caption(language.text("points", "点数"))
                    NumberStepper(
                        label: language.text("Points", "点数"),
                        value: $model.clusterPoints, range: 0...720, step: 12)
                    caption(language.text("max", "最大"))
                    NumberStepper(
                        label: language.text("Max clusters", "最大聚类数"),
                        value: $model.clusterMaxClusters, range: 0...24)
                    caption(language.text("z-scale", "z 权重"))
                    DecimalField(
                        label: language.text("z-scale", "z 权重"),
                        value: $model.clusterZScale)
                }
            }
            FormRow(
                language.text("Target summary", "目标汇总"),
                help: language.text(
                    "The open table's date and value columns matched to each trajectory's start; the tolerance names how far apart they may be, e.g. 30min or 1h.",
                    "把打开表格的日期与数值列匹配到每条轨迹的起点；容差给出允许的时间差，如 30min 或 1h。")
            ) {
                if model.tablePath != nil && !model.target.isEmpty {
                    VStack(alignment: .leading, spacing: 8) {
                        ToggleChip(
                            text: language.text(
                                "Summarise \(model.target) within each cluster",
                                "在各聚类内汇总 \(model.target)"),
                            on: model.clusterSummarise
                        ) { model.clusterSummarise.toggle() }
                        if model.clusterSummarise {
                            HStack(spacing: 8) {
                                TextField("date", text: $model.clusterDateCol)
                                TextField("1h", text: $model.clusterTolerance)
                            }
                            .textFieldStyle(.roundedBorder)
                            .font(.callout.monospaced())
                            .frame(maxWidth: 220)
                        }
                    }
                } else {
                    Pill(
                        text: language.text("open a table to summarise its target", "打开表格后可汇总目标"),
                        tone: .neutral)
                }
            }
            Rule()
            ActionRow(
                title: language.text("Cluster the trajectories", "对轨迹聚类"),
                symbol: Panel.transport.symbol,
                hint: model.clusterProblem?.0 ?? "",
                running: model.busy,
                disabled: !model.canCluster
            ) {
                Task { await model.runClusters() }
            }
        }
    }

    private func chooseTrajectoryFile() {
        if let path = chooseFile([.data]) { model.clusterTdumps = path }
    }

    /// A small inline caption for the compact number fields, whose own labels
    /// are hidden.
    private func caption(_ text: String) -> some View {
        Text(text)
            .font(.caption)
            .foregroundStyle(.secondary)
    }

    private func addFootprint() {
        guard let path = chooseFile([.data]) else { return }
        let name = ((path as NSString).lastPathComponent as NSString).deletingPathExtension
        var text = model.footprintSpecs
        if !text.isEmpty && !text.hasSuffix("\n") { text += "\n" }
        model.footprintSpecs = text + "\(name)=\(path)"
    }
}

/// The cluster result: each group's share and mean movement, and the mean path
/// the air took into the receptor (the path runs from the receptor back to the
/// origin, labelled at its far end).
struct TrajectoryClustersCard: View {
    let summary: ClusterSummaryPayload
    let centroids: ClusterCentroidPayload?
    let language: Language

    var body: some View {
        Card(
            language.text("Air-mass clusters", "气团聚类"),
            subtitle: language.text(
                "\(summary.totalTrajectories) trajectories in \(summary.rows.count) groups.",
                "\(summary.totalTrajectories) 条轨迹分为 \(summary.rows.count) 组。")
        ) {
            if let centroids, !centroids.paths.isEmpty {
                ClusterCentroidChart(paths: centroids.paths, shares: shares)
            }
            Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 8) {
                GridRow {
                    Text(language.text("Cluster", "聚类"))
                    Text(language.text("Share", "占比"))
                        .gridColumnAlignment(.trailing)
                    Text(language.text("Distance", "距离"))
                        .gridColumnAlignment(.trailing)
                    Text(language.text("Inflow", "来流"))
                        .gridColumnAlignment(.trailing)
                    Text(language.text("Height", "高度"))
                        .gridColumnAlignment(.trailing)
                    if summary.hasTarget {
                        Text(language.text("Target mean", "目标均值"))
                            .gridColumnAlignment(.trailing)
                    }
                }
                .font(.caption.weight(.semibold))
                .foregroundStyle(Theme.mutedText)
                Divider().gridCellUnsizedAxes(.horizontal)
                ForEach(summary.rows) { row in
                    GridRow {
                        Text("C\(row.cluster)").fontWeight(.medium).monospacedDigit()
                        Text(String(format: "%.0f %%", 100 * row.freq))
                            .monospacedDigit()
                            .gridColumnAlignment(.trailing)
                        Text(measure(row.distanceKm, "%.0f km"))
                            .monospacedDigit()
                            .gridColumnAlignment(.trailing)
                        Text(measure(row.inflowDeg, "%.0f°"))
                            .monospacedDigit()
                            .gridColumnAlignment(.trailing)
                        Text(measure(row.heightM, "%.0f m"))
                            .monospacedDigit()
                            .gridColumnAlignment(.trailing)
                        if summary.hasTarget {
                            Text(measure(row.targetMean, "%.2f"))
                                .monospacedDigit()
                                .gridColumnAlignment(.trailing)
                        }
                    }
                }
            }
        }
    }

    private var shares: [Int: Double] {
        Dictionary(uniqueKeysWithValues: summary.rows.map { ($0.cluster, $0.freq) })
    }

    private func measure(_ value: Double?, _ format: String) -> String {
        value.map { String(format: format, $0) } ?? "—"
    }
}

/// Each cluster's mean back-trajectory on a longitude–latitude plane.
struct ClusterCentroidChart: View {
    let paths: [ClusterPath]
    let shares: [Int: Double]

    var body: some View {
        Chart {
            ForEach(paths) { path in
                ForEach(path.points) { point in
                    LineMark(
                        x: .value("longitude", point.lon),
                        y: .value("latitude", point.lat),
                        series: .value("cluster", path.cluster)
                    )
                    .foregroundStyle(Theme.series1)
                    .lineStyle(StrokeStyle(lineWidth: 1.4, lineJoin: .round))
                }
                if let origin = path.points.last {
                    PointMark(
                        x: .value("longitude", origin.lon),
                        y: .value("latitude", origin.lat)
                    )
                    .foregroundStyle(Theme.series1)
                    .symbolSize(20)
                    .annotation(position: .top, spacing: 2) {
                        Text(label(path.cluster))
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(Theme.mutedText)
                    }
                }
            }
        }
        .chartXAxis {
            AxisMarks(values: .automatic(desiredCount: 5)) { _ in
                AxisGridLine(stroke: StrokeStyle(lineWidth: 1))
                    .foregroundStyle(Theme.gridline)
                AxisValueLabel()
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(Theme.mutedText)
            }
        }
        .chartYAxis {
            AxisMarks(position: .leading, values: .automatic(desiredCount: 5)) { _ in
                AxisGridLine(stroke: StrokeStyle(lineWidth: 1))
                    .foregroundStyle(Theme.gridline)
                AxisValueLabel()
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(Theme.mutedText)
            }
        }
        .frame(minHeight: 240)
        .accessibilityLabel(
            "mean back-trajectory of each air-mass cluster, longitude by latitude")
    }

    private func label(_ cluster: Int) -> String {
        guard let share = shares[cluster] else { return "C\(cluster)" }
        return String(format: "C%d %.0f %%", cluster, 100 * share)
    }
}

/// The donut-hole refits' ATT across exclusion radii: one line through the
/// specifications whose excluded pool could still be fitted.
struct DonutChart: View {
    let points: [SCMDonutPoint]

    private var fitted: [SCMDonutPoint] { points.filter { $0.att != nil } }

    var body: some View {
        Chart(fitted) { point in
            LineMark(
                x: .value("radius", point.radiusKm),
                y: .value("ATT", point.att ?? 0)
            )
            .foregroundStyle(Theme.series1)
            .lineStyle(StrokeStyle(lineWidth: 2))
            PointMark(
                x: .value("radius", point.radiusKm),
                y: .value("ATT", point.att ?? 0)
            )
            .foregroundStyle(Theme.series1)
            .symbolSize(28)
        }
        .chartXAxis {
            AxisMarks(values: .automatic(desiredCount: 5)) { _ in
                AxisGridLine(stroke: StrokeStyle(lineWidth: 1))
                    .foregroundStyle(Theme.gridline)
                AxisValueLabel()
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(Theme.mutedText)
            }
        }
        .chartYAxis {
            AxisMarks(position: .leading, values: .automatic(desiredCount: 5)) { _ in
                AxisGridLine(stroke: StrokeStyle(lineWidth: 1))
                    .foregroundStyle(Theme.gridline)
                AxisValueLabel()
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(Theme.mutedText)
            }
        }
        .frame(minHeight: 180)
        .accessibilityLabel("effect estimate across donut-hole exclusion radii")
    }
}

/// The HonestDiD sensitivity curve: the Imbens–Manski robust interval as a
/// band, the identified set as dashed edges and the zero line, so where the
/// band crosses zero — the breakdown magnitude — is read off directly.
struct HonestDiDChart: View {
    let points: [SCMHonestPoint]

    var body: some View {
        Chart {
            RuleMark(y: .value("zero", 0))
                .foregroundStyle(Theme.baseline)
                .lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 3]))
            ForEach(points) { point in
                AreaMark(
                    x: .value("M", point.m),
                    yStart: .value("ci low", point.ciLow),
                    yEnd: .value("ci high", point.ciHigh)
                )
                .foregroundStyle(Theme.series1.opacity(0.12))
                LineMark(
                    x: .value("M", point.m), y: .value("ci low", point.ciLow),
                    series: .value("edge", "ci low")
                )
                .foregroundStyle(Theme.series1)
                .lineStyle(StrokeStyle(lineWidth: 1.5, lineJoin: .round))
                LineMark(
                    x: .value("M", point.m), y: .value("ci high", point.ciHigh),
                    series: .value("edge", "ci high")
                )
                .foregroundStyle(Theme.series1)
                .lineStyle(StrokeStyle(lineWidth: 1.5, lineJoin: .round))
                LineMark(
                    x: .value("M", point.m), y: .value("id low", point.idLow),
                    series: .value("edge", "id low")
                )
                .foregroundStyle(Theme.series2)
                .lineStyle(StrokeStyle(lineWidth: 1.4, dash: [4, 3]))
                LineMark(
                    x: .value("M", point.m), y: .value("id high", point.idHigh),
                    series: .value("edge", "id high")
                )
                .foregroundStyle(Theme.series2)
                .lineStyle(StrokeStyle(lineWidth: 1.4, dash: [4, 3]))
            }
        }
        .chartXAxis {
            AxisMarks(values: .automatic(desiredCount: 5)) { _ in
                AxisGridLine(stroke: StrokeStyle(lineWidth: 1))
                    .foregroundStyle(Theme.gridline)
                AxisValueLabel()
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(Theme.mutedText)
            }
        }
        .chartYAxis {
            AxisMarks(position: .leading, values: .automatic(desiredCount: 5)) { _ in
                AxisGridLine(stroke: StrokeStyle(lineWidth: 1))
                    .foregroundStyle(Theme.gridline)
                AxisValueLabel()
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(Theme.mutedText)
            }
        }
        .frame(minHeight: 180)
        .accessibilityLabel("HonestDiD robust interval and identified set across M")
    }
}

/// The staggered design's pooled event study: the ATT per event time with
/// its cross-unit permutation band, and the cutoff's zero line.
struct StaggeredEventChart: View {
    let points: [StaggeredEventPoint]

    private var banded: [StaggeredEventPoint] {
        points.filter { $0.ciLow != nil && $0.ciHigh != nil }
    }

    var body: some View {
        Chart {
            RuleMark(x: .value("cutoff", 0))
                .foregroundStyle(Theme.baseline)
                .lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 3]))
            ForEach(banded) { point in
                AreaMark(
                    x: .value("event", point.eventTime),
                    yStart: .value("ci low", point.ciLow ?? 0),
                    yEnd: .value("ci high", point.ciHigh ?? 0)
                )
                .foregroundStyle(Theme.series1.opacity(0.12))
            }
            ForEach(points) { point in
                LineMark(x: .value("event", point.eventTime), y: .value("ATT", point.att))
                    .foregroundStyle(Theme.series1)
                    .lineStyle(StrokeStyle(lineWidth: 2, lineJoin: .round))
                PointMark(x: .value("event", point.eventTime), y: .value("ATT", point.att))
                    .foregroundStyle(Theme.series1)
                    .symbolSize(24)
            }
        }
        .chartXAxis {
            AxisMarks(values: .automatic(desiredCount: 5)) { _ in
                AxisGridLine(stroke: StrokeStyle(lineWidth: 1))
                    .foregroundStyle(Theme.gridline)
                AxisValueLabel()
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(Theme.mutedText)
            }
        }
        .chartYAxis {
            AxisMarks(position: .leading, values: .automatic(desiredCount: 5)) { _ in
                AxisGridLine(stroke: StrokeStyle(lineWidth: 1))
                    .foregroundStyle(Theme.gridline)
                AxisValueLabel()
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(Theme.mutedText)
            }
        }
        .frame(minHeight: 180)
        .accessibilityLabel("staggered design event study with permutation band")
    }
}

// MARK: - Synthetic control

struct SCMPanel: View {
    @Bindable var model: AppModel

    private var language: Language { model.language }

    var body: some View {
        Page {
            Card(
                language.text("Synthetic control", "合成控制"),
                subtitle: language.text(
                    "One row per unit and timestamp. The counterfactual is built from donor units before the cutoff, and the effect is read after it.",
                    "每行是一个单元与时间戳。反事实由断点前的供体构造，效应在断点后读取。")
            ) {
                FormRow(language.text("Panel table", "面板表格")) {
                    FilePickRow(
                        button: language.text("Choose…", "选择…"), path: model.panelPath,
                        placeholder: language.text(
                            "Columns date, ID (unit), value (outcome)",
                            "含 date、ID（单元）、value（结果）列")
                    ) {
                        if let path = chooseFile([.commaSeparatedText]) {
                            Task { await model.usePanel(path) }
                        }
                    }
                }
                FormRow(language.text("Treated unit", "处理单元")) {
                    TextField(
                        language.text("Unit name as in the table", "表中的单元名"),
                        text: $model.treatedUnit
                    )
                    .textFieldStyle(.roundedBorder)
                    .frame(maxWidth: 260)
                }
                FormRow(language.text("Cutoff date", "断点日期")) {
                    TextField("YYYY-MM-DD", text: $model.cutoff)
                        .textFieldStyle(.roundedBorder)
                        .monospacedDigit()
                        .frame(maxWidth: 160)
                }
                FormRow(
                    language.text("Estimator", "估计量"),
                    help: language.text(
                        "The counterfactual engine: the augmented/robust SCM family, difference-in-differences, matrix completion, the deweathered, transport-adjusted and JEPA latent-space variants, the Bayesian simplex fit (posterior credible bands, needs pymc), or Chronos.",
                        "反事实引擎：增强/稳健 SCM 族、双重差分、矩阵补全，去气象化、输运调整、JEPA 潜空间变体、贝叶斯单纯形拟合（后验可信区间，需要 pymc），或 Chronos。")
                ) {
                    Picker(
                        language.text("Estimator", "估计量"), selection: $model.scmBackend
                    ) {
                        ForEach(
                            [
                                "ascm", "scm", "mlscm", "abadie", "did", "mcnnm", "robust",
                                "sdid", "deweathered", "transport", "jepa", "bayes", "chronos",
                            ], id: \.self
                        ) { Text($0).tag($0) }
                    }
                    .labelsHidden()
                    .frame(maxWidth: 200)
                }
                if model.scmBackend == "bayes" {
                    FormRow(
                        language.text("Posterior draws", "后验抽样"),
                        help: language.text(
                            "Draws per chain for the simplex fit. Each refit of the checks re-runs the sampler, which is why the placebo and batch cards stay off under this engine.",
                            "单纯形拟合每条链的抽样数。各检查的重拟合都会重跑采样器，因此该引擎下安慰剂与批量卡片关闭。")
                    ) {
                        NumberStepper(
                            label: language.text("Draws", "抽样数"),
                            value: $model.scmBayesDraws, range: 100...10_000, step: 100)
                        Text(language.text("per chain", "每条链"))
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
                FormRow(
                    language.text("Donor pool", "供体池"),
                    help: language.text(
                        "Comma-separated donor units; empty uses every non-treated unit.",
                        "逗号分隔的供体单元；留空使用所有非处理单元。")
                ) {
                    TextField(
                        language.text("All non-treated units", "所有非处理单元"),
                        text: $model.scmDonors)
                        .textFieldStyle(.roundedBorder)
                        .frame(maxWidth: 300)
                }
                FormRow(
                    language.text("Columns", "列名"),
                    help: language.text(
                        "The panel's date, unit and outcome columns; empty keeps date, ID and value.",
                        "面板的日期、单元与结果列；留空用 date、ID、value。")
                ) {
                    HStack(spacing: 8) {
                        TextField("date", text: $model.scmDateCol)
                        TextField("ID", text: $model.scmUnitCol)
                        TextField("value", text: $model.scmOutcomeCol)
                        TextField(
                            language.text("lat", "纬度"), text: $model.scmLatCol
                        )
                        .help(
                            language.text(
                                "The panel's latitude column — the donor layout reads it.",
                                "面板的纬度列——供体布局读取它。"))
                        TextField(
                            language.text("lon", "经度"), text: $model.scmLonCol
                        )
                        .help(
                            language.text(
                                "The panel's longitude column — the donor layout reads it.",
                                "面板的经度列——供体布局读取它。"))
                    }
                    .textFieldStyle(.roundedBorder)
                    .font(.callout.monospaced())
                    .frame(maxWidth: 470)
                }
                if ["deweathered", "transport", "jepa"].contains(model.scmBackend) {
                    FormRow(
                        language.text("Covariates", "协变量"),
                        help: language.text(
                            "The meteorological columns the staged deweathering or the JEPA donor ranking reads.",
                            "分阶段去气象化或 JEPA 供体排序所用的气象列。")
                    ) {
                        TextField("ws, wd, temp, blh", text: $model.scmCovariates)
                            .textFieldStyle(.roundedBorder)
                            .frame(maxWidth: 320)
                    }
                }
                if model.scmBackend == "deweathered" {
                    FormRow(language.text("Stage 1", "第一阶段")) {
                        HStack(spacing: 10) {
                            Segments(
                                label: language.text("Deweather method", "去气象方法"),
                                selection: $model.scmDeweatherMethod,
                                options: [
                                    ("dml", "DML"), ("crossfit", "Cross-fit"),
                                    ("standard", "Standard"),
                                ])
                            TextField(
                                language.text("Resample variables", "重采样变量"),
                                text: $model.scmResampleVars
                            )
                            .textFieldStyle(.roundedBorder)
                            .frame(maxWidth: 200)
                        }
                    }
                }
                if model.scmBackend == "transport" {
                    FormRow(
                        language.text("Exposure column", "暴露列"),
                        help: language.text(
                            "The column carrying each donor's transport exposure F_j(t).",
                            "携带各供体输运暴露 F_j(t) 的列。")
                    ) {
                        TextField("exposure", text: $model.scmSpilloverColumn)
                            .textFieldStyle(.roundedBorder)
                            .frame(maxWidth: 240)
                    }
                }
                if model.scmBackend == "mlscm" {
                    FormRow(
                        language.text("AutoML", "AutoML"),
                        help: language.text(
                            "ML-SCM learns the donor mapping with AutoML. FLAML searches LightGBM configurations; a zero budget keeps the engine's own. The placebo, All Units and uncertainty refits reuse these settings.",
                            "ML-SCM 用 AutoML 学习供体映射。FLAML 搜索 LightGBM 配置；预算为零时沿用引擎默认。安慰剂、全部单元与不确定性重拟合共用这些设置。")
                    ) {
                        HStack(spacing: 10) {
                            Segments(
                                label: language.text("AutoML backend", "AutoML 后端"),
                                selection: $model.scmMLBackend,
                                options: [("flaml", "FLAML"), ("lightgbm", "LightGBM")])
                            NumberStepper(
                                label: language.text("Budget, iterations", "预算，迭代"),
                                value: $model.scmMLBudget, range: 0...10_000, step: 50)
                            Text(
                                language.text(
                                    model.scmMLBudget > 0 ? "iterations" : "engine default",
                                    model.scmMLBudget > 0 ? "次迭代" : "引擎默认")
                            )
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        }
                    }
                }
                Rule()
                ActionRow(
                    title: language.text("Fit the counterfactual", "拟合反事实"),
                    symbol: Panel.scm.symbol,
                    hint: missing,
                    running: model.busy,
                    disabled: !missing.isEmpty || model.busy
                ) {
                    Task { await model.runSCM() }
                }
            }
            preparePanelCard
            if let series = model.scmSeries {
                // The Bayesian fit carries its posterior predictive bands in
                // the same table; they are drawn dashed around the mean path.
                let names = series.drawable(
                    ["observed", "synthetic", "synthetic_low", "synthetic_high"], limit: 4)
                SeriesCard(
                    title: language.text("Observed and synthetic", "观测与合成对照"),
                    payload: series,
                    names: names,
                    language: language,
                    context: [], dashed: Set(names).subtracting(["observed"]))
            }
            placeboCard
            if let series = model.scmPlaceboSeries {
                SeriesCard(
                    title: language.text(
                        "The effect against the placebo band", "效应与安慰剂区间"),
                    payload: series,
                    names: series.drawable(placeboDrawable, limit: 6),
                    language: language,
                    context: [], dashed: Set(placeboDrawable.dropFirst()))
            }
            allUnitsCard
            staggeredCard
            inferenceCard
            honestDiDCard
            robustnessCard
            similarityCard
            screenCard
            spatialCard
            donutCard
            if !model.scmReadingText.isEmpty {
                ReadingCard(
                    title: language.text("The fit's diagnostics", "拟合诊断"),
                    text: model.scmReadingText, language: language)
            }
        }
    }

    /// Placebo-in-space: every donor refitted in turn, so the effect is ranked
    /// against a permutation reference instead of quoted on its own.
    private var placeboCard: some View {
        Card(
            language.text("Placebo test", "安慰剂检验"),
            subtitle: language.text(
                "The true effect ranked against placebo refits — in space, each donor treated in turn; in time, earlier pseudo-cutoffs.",
                "把真实效应与安慰剂重拟合排序——空间上依次把各供体当作处理单元；时间上改用更早的伪截断。")
        ) {
            FormRow(
                language.text("Placebo", "安慰剂"),
                help: language.text(
                    "In space, every donor is fitted as a pseudo-treated unit; in time, the fit is repeated at earlier pseudo-cutoffs before the real one.",
                    "空间：把每个供体依次当作处理单元重新拟合；时间：在真实截断之前的多个伪截断处重复拟合。")
            ) {
                HStack(spacing: 10) {
                    Segments(
                        label: language.text("Placebo", "安慰剂"),
                        selection: $model.scmPlaceboPlace,
                        options: [
                            ("space", language.text("In space", "空间")),
                            ("time", language.text("In time", "时间")),
                        ])
                    if model.scmPlaceboPlace == "time" {
                        NumberStepper(
                            label: language.text("Every, days", "间隔，天"),
                            value: $model.scmPlaceboEvery, range: 1...90)
                        Text(language.text("days", "天"))
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        NumberStepper(
                            label: language.text("Min pre-period", "最短前期"),
                            value: $model.scmPlaceboMinPre, range: 1...365)
                        Text(language.text("periods", "期"))
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
            }
            ActionRow(
                title: language.text("Run the placebo", "运行安慰剂检验"),
                symbol: "shuffle",
                hint: placeboMissing,
                running: model.busy,
                disabled: model.scmPlaceboParams() == nil || model.busy
            ) {
                Task { await model.runSCMPlacebo() }
            }
            if model.scmPlaceboSeries != nil {
                TileGrid(minimum: 170) {
                    StatTile(
                        label: language.text("Placebo p-value", "置换 p 值"),
                        value: model.scmPlaceboP.map { String(format: "%.3f", $0) } ?? "—")
                    StatTile(
                        label: language.text("Placebos", "安慰剂次数"),
                        value: "\(model.scmPlaceboCount)")
                    if let ratio = model.scmRmspeRatio {
                        StatTile(
                            label: language.text("RMSPE ratio", "RMSPE 比值"),
                            value: String(format: "%.2f", ratio),
                            detail: model.scmRmspeRank.map {
                                language.text(
                                    "rank \($0) of \(model.scmRmspeN + 1)",
                                    "排名 \($0) / \(model.scmRmspeN + 1)")
                            } ?? "")
                        StatTile(
                            label: language.text("Abadie p", "Abadie p 值"),
                            value: model.scmRmspeP.map { String(format: "%.3f", $0) } ?? "—",
                            detail: language.text(
                                "post/pre RMSPE, in space", "空间安慰剂的后/前 RMSPE"))
                    }
                }
            }
        }
    }

    /// A staggered design: several treated units, each with its own cutoff,
    /// pooled by the cross-unit permutation test with an event study.
    private var staggeredCard: some View {
        Card(
            language.text("Staggered adoption", "交错采纳"),
            subtitle: language.text(
                "Several treated units, each with its own cutoff: every unit is fitted against the units not yet treated, and the cross-unit permutation test pools them.",
                "多个处理单元，各有自己的断点：每个单元对尚未处理的单元拟合，再由跨单元置换检验汇总。")
        ) {
            FormRow(
                language.text("Treated units", "处理单元"),
                help: language.text(
                    "Comma-separated treated units. Every other unit is a donor unless still untreated at the focal cutoff and admitted below.",
                    "逗号分隔的处理单元。其余单元都是供体，除非在焦点断点仍未处理且下方允许纳入。")
            ) {
                TextField("T1, T2", text: $model.scmStaggeredTreated)
                    .textFieldStyle(.roundedBorder)
                    .frame(maxWidth: 300)
            }
            FormRow(
                language.text("Cutoffs", "断点"),
                help: language.text(
                    "One per treated unit: NAME=DATE pairs, or dates in the units' order when every unit has its own.",
                    "每个处理单元一个：NAME=DATE 对，或按单元顺序排列的日期。")
            ) {
                TextField(
                    language.text(
                        "T1=2020-01-01, T2=2021-03-01", "T1=2020-01-01, T2=2021-03-01"),
                    text: $model.scmStaggeredCutoffs
                )
                .textFieldStyle(.roundedBorder)
                .frame(maxWidth: 360)
            }
            FormRow(
                language.text("Design", "设计"),
                help: language.text(
                    "The pool may include later-treated units while they are still untreated; the horizon counts panel periods after each cutoff (0 keeps every point).",
                    "尚未处理的后续处理单元可进入供体池；视野按断点后的面板期计数（0 表示全部）。")
            ) {
                HStack(spacing: 10) {
                    ToggleChip(
                        text: language.text("Not-yet-treated donors", "尚未处理供体"),
                        on: model.scmStaggeredIncludeNYT,
                        help: language.text(
                            "Admit units whose own cutoff is still in the future.",
                            "允许自身断点尚在未来的单元入池。")
                    ) { model.scmStaggeredIncludeNYT.toggle() }
                    NumberStepper(
                        label: language.text("Horizon", "视野"),
                        value: $model.scmStaggeredHorizon, range: 0...1_000, step: 1)
                    Picker(
                        language.text("Engine", "引擎"), selection: $model.scmStaggeredBackend
                    ) {
                        ForEach(AppModel.scmStaggeredBackends, id: \.self) { Text($0).tag($0) }
                    }
                    .labelsHidden()
                    .frame(maxWidth: 130)
                }
            }
            ActionRow(
                title: language.text("Fit the staggered design", "拟合交错设计"),
                symbol: "person.3.sequence",
                hint: model.scmStaggeredParams() == nil
                    ? language.text(
                        "Name the treated units and their cutoffs", "请填写处理单元及其断点")
                    : "",
                running: model.busy,
                disabled: model.scmStaggeredParams() == nil || model.busy
            ) {
                Task { await model.runSCMStaggered() }
            }
            if !model.scmStaggeredPoints.isEmpty {
                StaggeredEventChart(points: model.scmStaggeredPoints)
                TileGrid(minimum: 170) {
                    StatTile(
                        label: language.text("Treated units", "处理单元"),
                        value: "\(model.scmStaggeredUnits)")
                    StatTile(
                        label: language.text("Pooled effect", "合并效应"),
                        value: model.scmStaggeredEffect.map { String(format: "%+.3f", $0) } ?? "—")
                    StatTile(
                        label: language.text("Permutation p", "置换 p 值"),
                        value: model.scmStaggeredP.map { String(format: "%.3f", $0) } ?? "—")
                    StatTile(
                        label: language.text("Median effect", "中位效应"),
                        value: model.scmStaggeredMedian.map { String(format: "%+.3f", $0) } ?? "—")
                }
                if let path = model.scmStaggeredEventsPath {
                    PathChip(
                        path: path, revealLabel: language.text("Show in Finder", "在访达中显示"))
                }
                if let table = model.scmStaggeredTable {
                    PreviewGrid(columns: table.columns, rows: table.preview, language: language)
                }
            }
        }
    }

    /// The effect's interval and donor-resampling bands: what the fit pins
    /// down and what it leaves to the donor pool.
    private var inferenceCard: some View {
        Card(
            language.text("Inference", "推断"),
            subtitle: language.text(
                "The effect's own interval, and how far the bands move when the donor pool is resampled.",
                "效应自身的区间，以及重采样供体池时区间带的移动幅度。")
        ) {
            FormRow(
                language.text("HAC interval", "HAC 区间"),
                help: language.text(
                    "The average post-cutoff effect with a Newey-West standard error. The permutation count sets only the p-value floor.",
                    "截断后平均效应，并用 Newey-West 标准误。置换次数只决定 p 值的下限。")
            ) {
                HStack(spacing: 10) {
                    NumberStepper(
                        label: language.text("Permutations", "置换次数"),
                        value: $model.scmConformalPerm, range: 100...100_000, step: 100)
                    Text(language.text("permutations", "次"))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    ToggleChip(
                        text: language.text("Refit at each null", "逐零效应重拟合"),
                        on: model.scmConformalRefit,
                        help: language.text(
                            "Re-estimate the synthetic control at every candidate null effect (the full conformal method) instead of holding the fitted weights. Slower, and needs the panel.",
                            "对每个候选零效应重新估计合成控制（完整共形方法），而不是沿用已拟合权重。更慢，且需要面板。")
                    ) {
                        model.scmConformalRefit.toggle()
                    }
                }
            }
            ActionRow(
                title: language.text("Conformal interval", "共形区间"),
                symbol: "function",
                hint: model.scmPath == nil
                    ? language.text("Fit the counterfactual first", "请先拟合反事实")
                    : model.scmConformalRefit && model.scmBackend == "bayes"
                        ? language.text(
                            "Refit mode re-runs the sampler every null; turn it off",
                            "重拟合模式会逐零重跑采样器；请关闭")
                        : "",
                running: model.busy,
                disabled: model.scmConformalParams() == nil || model.busy
            ) {
                Task { await model.runSCMConformal() }
            }
            if let att = model.scmConformalATT {
                TileGrid(minimum: 170) {
                    StatTile(
                        label: language.text("ATT", "ATT"),
                        value: String(format: "%+.3f", att))
                    StatTile(
                        label: language.text("95 % interval", "95% 区间"),
                        value: Self.intervalText(model.scmConformalLow, model.scmConformalHigh),
                        detail: model.scmConformalRefit
                            ? language.text("refit at each null", "逐零效应重拟合")
                            : language.text("fitted weights", "已拟合权重"))
                    StatTile(
                        label: language.text("p-value", "p 值"),
                        value: model.scmConformalP.map {
                            $0 < 0.001 ? "< 0.001" : String(format: "%.3f", $0)
                        } ?? "—",
                        detail: language.text(
                            "\(model.scmConformalPost) post-cutoff points",
                            "\(model.scmConformalPost) 个截断后点"))
                }
            }
            ActionRow(
                title: language.text("Event study", "事件研究"),
                symbol: "chart.xyaxis.line",
                hint: model.scmPath == nil
                    ? language.text("Fit the counterfactual first", "请先拟合反事实") : "",
                running: model.busy,
                disabled: model.scmEventStudyParams() == nil || model.busy
            ) {
                Task { await model.runSCMEventStudy() }
            }
            if let series = model.scmEventStudySeries, series.columns["effect"] != nil {
                SeriesChart(
                    payload: series, names: ["effect"], language: language, context: [])
                HStack(spacing: 8) {
                    PathChip(
                        path: series.path,
                        revealLabel: language.text("Show in Finder", "在访达中显示"))
                    Text(
                        language.text(
                            "\(model.scmEventStudyPre) pre-period, \(model.scmEventStudyPost) post-period points",
                            "前期 \(model.scmEventStudyPre) 点、后期 \(model.scmEventStudyPost) 点"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
                }
            }
            Rule()
            FormRow(
                language.text("Pre-trend level", "前期趋势水平"),
                help: language.text(
                    "The fit-checks slope test runs at this significance level; Qt's spin box allows 0.001 to 0.5.",
                    "拟合检查的斜率检验按此显著水平运行；Qt 的输入框允许 0.001 至 0.5。")
            ) {
                HStack(spacing: 10) {
                    DecimalField(
                        label: language.text("Level", "显著水平"), value: $model.scmPretrendAlpha)
                    Text(language.text("significance level", "显著水平"))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            ActionRow(
                title: language.text("Pre-trend test", "前期趋势检验"),
                symbol: "checkmark.seal",
                hint: model.scmPath == nil
                    ? language.text("Fit the counterfactual first", "请先拟合反事实") : "",
                running: model.busy,
                disabled: model.scmPretrendParams() == nil || model.busy
            ) {
                Task { await model.runSCMPretrend() }
            }
            if !model.scmPretrendVerdict.isEmpty {
                Text(model.scmPretrendVerdict)
                    .font(.callout)
                    .textSelection(.enabled)
                Text(
                    language.text(
                        "\(model.scmPretrendN) pre-period points; "
                            + "RMSPE drift \(Self.driftText(model.scmPretrendDrift))",
                        "前期 \(model.scmPretrendN) 点；RMSPE 漂移 \(Self.driftText(model.scmPretrendDrift))")
                )
                .font(.caption)
                .foregroundStyle(.secondary)
            }
            Rule()
            FormRow(
                language.text("Bands", "区间带"),
                help: language.text(
                    "Jackknife refits once per donor; bootstrap draws donor subsamples B times.",
                    "刀切法对每个供体各重拟合一次；自助法抽取 B 次供体子样本。")
            ) {
                HStack(spacing: 10) {
                    Segments(
                        label: language.text("Bands", "区间带"),
                        selection: $model.scmUncertaintyMethod,
                        options: [
                            ("jackknife", "Jackknife"), ("bootstrap", "Bootstrap"),
                        ])
                    if model.scmUncertaintyMethod == "bootstrap" {
                        NumberStepper(
                            label: language.text("Resamples", "重采样"),
                            value: $model.scmUncertaintyB, range: 20...2_000, step: 10)
                        Text(language.text("resamples", "次"))
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
            }
            ActionRow(
                title: language.text("Uncertainty bands", "不确定性区间带"),
                symbol: "waveform.path.ecg",
                hint: placeboMissing,
                running: model.busy,
                disabled: model.scmUncertaintyParams() == nil || model.busy
            ) {
                Task { await model.runSCMUncertainty() }
            }
            if model.scmUncertaintyPct != nil {
                TileGrid(minimum: 170) {
                    StatTile(
                        label: language.text("ATT", "ATT"),
                        value: model.scmUncertaintyATT.map { String(format: "%+.3f", $0) } ?? "—")
                    StatTile(
                        label: language.text("Bands exclude zero", "区间带不含零"),
                        value: model.scmUncertaintyPct.map { String(format: "%.0f%%", $0) } ?? "—",
                        detail: language.text(
                            "\(model.scmUncertaintyPost) post-cutoff points",
                            "\(model.scmUncertaintyPost) 个截断后点"))
                }
            }
        }
    }

    /// HonestDiD: how far the post-cutoff trend may depart from the
    /// pre-period trend before the effect is indistinguishable from zero.
    private var honestDiDCard: some View {
        Card(
            language.text("Trend-sensitivity bounds", "趋势敏感性界限"),
            subtitle: language.text(
                "Rambachan–Roth bounds: the departure magnitude M the estimated effect tolerates before zero enters its robust interval, so a conclusion resting on exact parallel trends can be read as fragile or firm.",
                "Rambachan–Roth 界限：估计效应在零进入稳健区间前可容忍的偏离幅度 M；依赖严格平行趋势的结论由此可判为脆弱或稳健。")
        ) {
            FormRow(
                language.text("Restriction", "约束类"),
                help: language.text(
                    "Relative magnitude bounds post-period first differences by M times the largest pre-period difference; level magnitude bounds level biases; smoothness bounds second differences, the class most plausible for a drifting trend.",
                    "相对幅度以 M 倍最大前期一阶差分约束后期一阶差分；水平幅度约束水平偏差；平滑度约束二阶差分，最适合漂移趋势。")
            ) {
                Segments(
                    label: language.text("Restriction", "约束类"),
                    selection: $model.scmHonestMethod,
                    options: [
                        ("relative_magnitude", language.text("Relative", "相对")),
                        ("level_magnitude", language.text("Level", "水平")),
                        ("smoothness", language.text("Smooth", "平滑")),
                    ])
            }
            FormRow(
                language.text("Grid", "网格"),
                help: language.text(
                    "The robust interval's level, how many post-cutoff points to read (0 keeps every point), and optional comma-separated M values; empty uses the restriction class's own scale.",
                    "稳健区间的置信水平、读取多少个截断后点（0 表示全部），以及可选的逗号分隔 M 值；留空用约束类自带的尺度。")
            ) {
                HStack(spacing: 10) {
                    DecimalField(
                        label: language.text("CI level", "置信水平"), value: $model.scmHonestCI)
                    NumberStepper(
                        label: language.text("Horizon", "视野"),
                        value: $model.scmHonestHorizon, range: 0...1_000, step: 1)
                    TextField(
                        language.text("M grid, e.g. 0,0.5,1", "M 网格，如 0,0.5,1"),
                        text: $model.scmHonestGrid
                    )
                    .textFieldStyle(.roundedBorder)
                    .frame(maxWidth: 180)
                }
            }
            ActionRow(
                title: language.text("Bound the trend sensitivity", "计算趋势敏感性界限"),
                symbol: "arrow.up.and.down.and.arrow.left.and.right",
                hint: model.scmPath == nil
                    ? language.text("Fit the counterfactual first", "请先拟合反事实") : "",
                running: model.busy,
                disabled: model.scmHonestParams() == nil || model.busy
            ) {
                Task { await model.runSCMHonestDiD() }
            }
            if !model.scmHonestPoints.isEmpty {
                HonestDiDChart(points: model.scmHonestPoints)
                TileGrid(minimum: 170) {
                    StatTile(
                        label: language.text("ATT", "ATT"),
                        value: model.scmHonestATT.map { String(format: "%+.3f", $0) } ?? "—")
                    StatTile(
                        label: language.text("HAC standard error", "HAC 标准误"),
                        value: model.scmHonestSE.map { String(format: "%.3f", $0) } ?? "—")
                    StatTile(
                        label: language.text("Breakdown M (robust CI)", "崩溃 M（稳健区间）"),
                        value: model.scmHonestBreakdownM.map { String(format: "%.3g", $0) } ?? "—")
                    StatTile(
                        label: language.text("Breakdown M (identified set)", "崩溃 M（识别集）"),
                        value: model.scmHonestBreakdownMID.map { String(format: "%.3g", $0) } ?? "—")
                }
                Text(
                    language.text(
                        "\(model.scmHonestPre) pre-period, \(model.scmHonestPost) post-period points; "
                            + "M is measured against a pre-period scale of "
                            + "\(model.scmHonestReference.map { String(format: "%.3g", $0) } ?? "—").",
                        "前期 \(model.scmHonestPre) 点、后期 \(model.scmHonestPost) 点；"
                            + "M 以前期尺度 \(model.scmHonestReference.map { String(format: "%.3g", $0) } ?? "—") 计量。")
                )
                .font(.caption)
                .foregroundStyle(.secondary)
                if let path = model.scmHonestPath {
                    PathChip(
                        path: path, revealLabel: language.text("Show in Finder", "在访达中显示"))
                }
                if let table = model.scmHonestTable {
                    PreviewGrid(columns: table.columns, rows: table.preview, language: language)
                }
            }
        }
    }

    /// Leave-one-donor-out: how far the remaining weights and the ATT move
    /// when any single donor is held out.
    private var robustnessCard: some View {
        Card(
            language.text("Donor robustness", "供体稳健性"),
            subtitle: language.text(
                "Each donor held out in turn: weight drift and the effect shift the pool carries.",
                "依次留出每个供体：其余权重的漂移与效应偏移。")
        ) {
            ActionRow(
                title: language.text("Leave one donor out", "留一供体"),
                symbol: "person.crop.circle.badge.minus",
                hint: placeboMissing,
                running: model.busy,
                disabled: model.scmLooParams() == nil || model.busy
            ) {
                Task { await model.runSCMLoo() }
            }
            if let table = model.scmLooTable {
                PreviewGrid(columns: table.columns, rows: table.preview, language: language)
            }
        }
    }

    /// Densify the panel before the fit: a ragged sensor network otherwise
    /// collapses the ridge fit's dense pre-period. The prepared long panel
    /// can become the page's panel in one action.
    private var preparePanelCard: some View {
        Card(
            language.text("Panel preparation", "面板预处理"),
            subtitle: language.text(
                "Screens donors by coverage, resamples onto a regular grid and interpolates the small gaps (split at the cutoff), so a ragged panel still has a dense pre-period.",
                "按覆盖率筛选供体，重采样到规则网格并插值小缺口（在断点处分段），让残缺面板仍有稠密的断点前段。")
        ) {
            FormRow(
                language.text("Smallest coverage", "最小覆盖率"),
                help: language.text(
                    "A donor must have at least this fraction of non-missing readings in both the pre- and post-cutoff windows; the treated unit is always kept.",
                    "供体在断点前、后两段都须达到该非缺失比例；处理单元始终保留。")
            ) {
                DecimalField(
                    label: language.text("Coverage", "覆盖率"),
                    value: $model.scmPrepareMinCoverage)
            }
            FormRow(
                language.text("Grid frequency", "网格频率"),
                help: language.text(
                    "The dense grid's pandas offset alias, as prepare_panel takes it (D, W, h, ...).",
                    "稠密网格的 pandas 偏移别名，与 prepare_panel 一致（D、W、h 等）。")
            ) {
                TextField("D", text: $model.scmPrepareFreq)
                    .textFieldStyle(.roundedBorder)
                    .monospacedDigit()
                    .frame(maxWidth: 100)
            }
            ActionRow(
                title: language.text("Prepare the panel", "预处理面板"),
                symbol: "square.grid.3x3",
                hint: model.scmPrepareParams() == nil ? missing : "",
                running: model.busy,
                disabled: model.scmPrepareParams() == nil || model.busy
            ) {
                Task { await model.runSCMPREPARE() }
            }
            if let table = model.scmPreparedTable {
                HStack(spacing: 12) {
                    Text(
                        language.text(
                            "\(model.scmPreparedUnits) units · \(model.scmPreparedRowsPerUnit) rows/unit",
                            "\(model.scmPreparedUnits) 个单元 · 每单元 \(model.scmPreparedRowsPerUnit) 行")
                    )
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    Text(
                        model.scmPreparedDonorRatio.map {
                            String(format: language.text("donor ratio %.2f", "供体比 %.2f"), $0)
                        } ?? "—"
                    )
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    Button(language.text("Use as the panel", "用作面板")) {
                        model.usePreparedPanel()
                    }
                    .disabled(model.scmPreparedPath == nil || model.busy)
                }
                PreviewGrid(columns: table.columns, rows: table.preview, language: language)
            }
        }
    }

    /// Screen the donor pool for SUTVA: close neighbours, distant units and
    /// excluded compass sectors are dropped with reasons, and the survivors
    /// can become the fit's pool in one action.
    private var screenCard: some View {
        Card(
            language.text("Donor screen", "供体筛选"),
            subtitle: language.text(
                "Drops donors inside the minimum distance, beyond the maximum distance or in excluded compass sectors — the pool the counterfactual may borrow from.",
                "剔除过近、过远或位于被排除罗盘扇区的供体——反事实可借用的池。")
        ) {
            FormRow(
                language.text("Distance window", "距离窗口"),
                help: language.text(
                    "Minimum and maximum great-circle distance in km; an empty field keeps that bound open.",
                    "最小与最大大圆距离（公里）；留空则该边界不限。")
            ) {
                HStack(spacing: 8) {
                    TextField(language.text("min km", "最小 km"), text: $model.scmScreenMinKm)
                    TextField(language.text("max km", "最大 km"), text: $model.scmScreenMaxKm)
                }
                .textFieldStyle(.roundedBorder)
                .monospacedDigit()
                .frame(maxWidth: 220)
            }
            FormRow(
                language.text("Excluded sectors", "排除扇区"),
                help: language.text(
                    "Comma-separated compass sectors (N, NE, E, …); the sector count labels them, 8 gives the compass names.",
                    "逗号分隔的罗盘扇区（N、NE、E……）；扇区数量决定标签，8 使用罗盘名称。")
            ) {
                HStack(spacing: 10) {
                    TextField("N, NE", text: $model.scmScreenSectors)
                        .textFieldStyle(.roundedBorder)
                        .frame(maxWidth: 140)
                    NumberStepper(
                        label: language.text("Sectors", "扇区数"),
                        value: $model.scmScreenNSectors, range: 4...16)
                }
            }
            ActionRow(
                title: language.text("Screen the donor pool", "筛选供体池"),
                symbol: "line.3.horizontal.decrease.circle",
                hint: model.scmScreenParams() == nil ? screenMissing : "",
                running: model.busy,
                disabled: model.scmScreenParams() == nil || model.busy
            ) {
                Task { await model.runSCMSCREEN() }
            }
            if model.scmScreenTable != nil {
                HStack(spacing: 12) {
                    Text(
                        language.text(
                            "Kept \(model.scmScreenKept.count) · dropped \(model.scmScreenDropped.count)",
                            "保留 \(model.scmScreenKept.count) · 剔除 \(model.scmScreenDropped.count)")
                    )
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    Button(language.text("Use kept as donors", "保留项用作供体")) {
                        model.useScreenedDonors()
                    }
                    .disabled(model.scmScreenKept.isEmpty || model.busy)
                }
                if let table = model.scmScreenTable {
                    PreviewGrid(columns: table.columns, rows: table.preview, language: language)
                }
            }
        }
    }

    /// Why the donor screen is off: the screen is geometric, so it needs the
    /// coordinates; the rest is the fit's own schema.
    private var screenMissing: String {
        if model.scmLatCol.isEmpty || model.scmLonCol.isEmpty {
            return language.text(
                "Name the panel's latitude and longitude columns first",
                "请先填写面板的纬度与经度列")
        }
        return missing
    }

    /// Donor similarity: Chronos embeddings of the pre-period, or the
    /// deweathered JEPA latent dynamics (which read the covariates field);
    /// the ranking can become the donor pool in one action.
    private var similarityCard: some View {
        Card(
            language.text("Donor similarity", "供体相似度"),
            subtitle: language.text(
                "Units ranked by how their pre-cutoff dynamics resemble the treated unit's — Chronos embeddings, or the deweathered JEPA latent dynamics read off the meteorological covariates.",
                "按截断前动态与处理单元的相似度排序——Chronos 嵌入，或从气象协变量读取的去气象化 JEPA 潜动态。")
        ) {
            FormRow(
                language.text("Rank by", "排序依据"),
                help: language.text(
                    "Embeddings compare the pre-period series directly; the JEPA ranking fits latent dynamics on the meteorological covariates, so it needs the covariates field below the donor pool.",
                    "嵌入直接比较截断前序列；JEPA 排序在气象协变量上拟合潜动态，因此需要供体池下方的协变量字段。")
            ) {
                Segments(
                    label: language.text("Rank by", "排序依据"),
                    selection: $model.scmSimilarityMethod,
                    options: [
                        ("embedding", language.text("Embeddings", "嵌入")),
                        ("jepa", "JEPA"),
                    ])
            }
            ActionRow(
                title: language.text("Rank the units", "排序所有单元"),
                symbol: "square.stack.3d.up",
                hint: model.scmSimilarityMethod == "jepa" ? similarityJepaMissing : placeboMissing,
                running: model.busy,
                disabled: model.scmSimilarityParams() == nil || model.busy
            ) {
                Task { await model.runSCMSimilarity() }
            }
            if let table = model.scmSimilarityTable {
                HStack(spacing: 10) {
                    NumberStepper(
                        label: language.text("Keep the top", "保留前"),
                        value: $model.scmSimilarityKeep, range: 1...500)
                    Text(language.text("most similar", "个最相似"))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Button(language.text("Use as donors", "用作供体")) {
                        model.useSimilarDonors()
                    }
                    .disabled(model.scmSimilarityUnits.isEmpty || model.busy)
                }
                PreviewGrid(columns: table.columns, rows: table.preview, language: language)
            }
        }
    }

    /// The JEPA ranking's own precondition: both its latent model and its
    /// deweathering read the meteorological columns, which no engine default
    /// supplies, so the covariates field must name them.
    private var similarityJepaMissing: String {
        if model.scmCovariates.trimmingCharacters(in: .whitespaces).isEmpty {
            return language.text(
                "Name the meteorological covariates first", "请先填写气象协变量")
        }
        return placeboMissing
    }

    /// Donut-hole sensitivity: refit the chosen engine after excluding every
    /// donor inside each radius, so the effect's dependence on its nearest
    /// neighbours is measured rather than assumed.
    private var donutCard: some View {
        Card(
            language.text("Donut-hole sensitivity", "甜甜圈敏感性"),
            subtitle: language.text(
                "Refits the estimator after dropping donors inside each exclusion radius (km) — does the effect survive without its nearest neighbours?",
                "按每个排除半径（公里）剔除近邻供体后重拟合——效应在失去最近邻后是否仍然成立？")
        ) {
            FormRow(
                language.text("Exclusion radii", "排除半径"),
                help: language.text(
                    "Comma-separated kilometres; 0 keeps the full pool. An empty line takes 0, 25, 50, 100.",
                    "逗号分隔的公里数；0 表示保留全部供体。留空使用 0、25、50、100。")
            ) {
                TextField("0,25,50,100", text: $model.scmDonutRadii)
                    .textFieldStyle(.roundedBorder)
                    .monospacedDigit()
                    .frame(maxWidth: 200)
            }
            FormRow(
                language.text("Smallest pool", "最小池规模"),
                help: language.text(
                    "A specification whose excluded pool falls below this many donors reports no fit.",
                    "剔除后供体数少于此值的规格不给出拟合。")
            ) {
                NumberStepper(
                    label: language.text("Donors", "供体"), value: $model.scmDonutMinDonors,
                    range: 1...50)
            }
            ActionRow(
                title: language.text("Refit across the radii", "跨半径重拟合"),
                symbol: "circle.dashed",
                hint: model.scmDonutParams() == nil ? donutMissing : "",
                running: model.busy,
                disabled: model.scmDonutParams() == nil || model.busy
            ) {
                Task { await model.runSCMDONUT() }
            }
            if model.scmDonutPoints.contains(where: { $0.att != nil }) {
                DonutChart(points: model.scmDonutPoints)
            }
            if let table = model.scmDonutTable {
                PreviewGrid(columns: table.columns, rows: table.preview, language: language)
            }
        }
    }

    /// Why the donut refits are off: each radius refits the estimator, so
    /// the page can only promise the classic engines, and the hole is
    /// geometric, so it needs the coordinates.
    private var donutMissing: String {
        if !AppModel.scmDonutBackends.contains(model.scmBackend) {
            return language.text(
                "Switch the estimator: each radius refits it",
                "请换用其他估计量：每个半径都要重拟合")
        }
        if model.scmLatCol.isEmpty || model.scmLonCol.isEmpty {
            return language.text(
                "Name the panel's latitude and longitude columns first",
                "请先填写面板的纬度与经度列")
        }
        return placeboMissing
    }

    /// Where the donor pool sits around the treated unit: distance, bearing
    /// and compass coverage, which the weights alone do not say.
    private var spatialCard: some View {
        Card(
            language.text("Donor layout", "供体布局"),
            subtitle: language.text(
                "Each donor placed by great-circle distance and bearing from the treated unit — where the counterfactual is borrowed from.",
                "按与处理单元的大圆距离和方位角放置每个供体——反事实从哪里借来。")
        ) {
            ActionRow(
                title: language.text("Show the layout", "显示布局"),
                symbol: "location.north.line",
                hint: model.scmSpatialParams() == nil
                    ? language.text(
                        "Name the panel's latitude and longitude columns first",
                        "请先填写面板的纬度与经度列") : "",
                running: model.busy,
                disabled: model.scmSpatialParams() == nil || model.busy
            ) {
                Task { await model.runSCMSpatial() }
            }
            if model.scmSpatialTable != nil {
                TileGrid(minimum: 170) {
                    StatTile(
                        label: language.text("Placed", "已定位"),
                        value: "\(model.scmSpatialPlaced) / \(model.scmSpatialPlaced + model.scmSpatialMissing)")
                    StatTile(
                        label: language.text("Pool centroid", "池质心"),
                        value: model.scmSpatialOffsetKm.map { String(format: "%.0f km", $0) } ?? "—",
                        detail: model.scmSpatialBearing.map {
                            String(format: language.text("%.0f° from north", "北偏 %.0f°"), $0)
                        } ?? "")
                    StatTile(
                        label: language.text("Compass coverage", "罗盘覆盖"),
                        value: model.scmSpatialFraction.map { String(format: "%.0f%%", $0 * 100) } ?? "—")
                }
                if let table = model.scmSpatialTable {
                    PreviewGrid(columns: table.columns, rows: table.preview, language: language)
                }
            }
        }
    }

    /// "low to high" for a tile, tolerating a one-sided or missing interval.
    private static func intervalText(_ low: Double?, _ high: Double?) -> String {
        guard let low, let high else { return "—" }
        return String(format: "%+.3f to %+.3f", low, high)
    }

    /// The pre-trend drift, shown to two decimals like the engine's verdict.
    private static func driftText(_ drift: Double?) -> String {
        guard let drift else { return "—" }
        return String(format: "%.2f", drift)
    }

    /// Every unit fitted in turn: the treated effect ranked against the
    /// pseudo-effects, the Qt window's All Units tab.
    private var allUnitsCard: some View {
        Card(
            language.text("All units", "所有单元"),
            subtitle: language.text(
                "Every unit fitted in turn as the treated unit — the true effect ranked against the pseudo-effects.",
                "依次把每个单元当作处理单元拟合——把真实效应与伪效应排序。")
        ) {
            ActionRow(
                title: language.text("Fit every unit", "拟合所有单元"),
                symbol: "list.number",
                hint: placeboMissing,
                running: model.busy,
                disabled: model.scmAllParams() == nil || model.busy
            ) {
                Task { await model.runSCMAll() }
            }
            if let table = model.scmAllTable {
                TileGrid(minimum: 170) {
                    StatTile(
                        label: language.text("Pseudo-p", "伪 p 值"),
                        value: model.scmAllPseudoP.map { String(format: "%.3f", $0) } ?? "—")
                    StatTile(
                        label: language.text("Rank", "排名"),
                        value: model.scmAllRank.map { "\($0) / \(model.scmAllUnits)" } ?? "—")
                }
                PreviewGrid(columns: table.columns, rows: table.preview, language: language)
            }
        }
    }

    /// The lines the placebo chart draws: the in-space band has a mean line,
    /// the in-time band only its quantiles.
    /// The pivotal-inversion band (`lower`/`upper`) replaces the raw 2.5/97.5
    /// placebo quantiles on the chart; both stay in the CSV. The space run
    /// adds the placebo mean, which the time run does not have.
    private var placeboDrawable: [String] {
        model.scmPlaceboPlace == "time"
            ? ["effect", "p10", "p90", "lower", "upper"]
            : ["effect", "mean", "p10", "p90", "lower", "upper"]
    }

    private var placeboMissing: String {
        if model.scmBackend == "bayes" {
            return language.text(
                "Switch the estimator: the Bayesian fit bands itself",
                "请换用其他估计量：贝叶斯拟合自带区间")
        }
        if model.panelPath == nil { return language.text("Choose a panel table", "请选择面板表格") }
        if model.treatedUnit.isEmpty {
            return language.text("Name the treated unit", "请填写处理单元")
        }
        if model.cutoff.isEmpty {
            return language.text("Give the cutoff date", "请填写截断日期")
        }
        return ""
    }

    private var missing: String {
        if model.panelPath == nil { return language.text("Choose a panel table", "请选择面板表格") }
        if model.treatedUnit.isEmpty {
            return language.text("Name the treated unit", "请填写处理单元")
        }
        if model.cutoff.isEmpty { return language.text("Give the cutoff date", "请填写断点日期") }
        return ""
    }
}
