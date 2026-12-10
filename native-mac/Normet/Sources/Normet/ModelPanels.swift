import Charts
import SwiftUI
import UniformTypeIdentifiers

// MARK: - World model

struct WorldModelPanel: View {
    @Bindable var model: AppModel
    private var L: Language { model.language }
    var body: some View {
        if model.table == nil {
            Page { NeedsTableCard(model: model) }
        } else {
            WorkbenchSplit(model: model) {
                setup
                if model.worldModelPath != nil || model.worldRolloutPath != nil || model.completed.contains("world-model") { rolloutControls }
            } results: {
                if model.completed.contains("world-model"), let series = model.series {
                    SeriesCard(title: L.text("Normalised by the world model", "世界模型归一化结果"), payload: series, names: series.drawable(["observed", "normalised", "factual"]), language: L,
                               onPrintFigure: model.availableFigureKinds.contains("separability-landscape")
                                   ? { model.openPrintFigure(kind: "separability-landscape") }
                                   : (model.availableFigureKinds.contains("normalise") ? { model.openPrintFigure(kind: "normalise") } : nil))
                    if let rSeries = model.worldRolloutSeries { rolloutResults(rSeries) }
                    ReadingCard(title: L.text("Separability and diagnostics", "可分离性与诊断"), text: model.reading, language: L)
                } else if let rSeries = model.worldRolloutSeries {
                    rolloutResults(rSeries)
                } else {
                    EmptyCard(L.text("No world-model fit yet", "尚未拟合世界模型"), symbol: Panel.worldModel.symbol,
                              message: L.text("Configure the action head and background on the left, then click Fit the world model (⌘↩).", "在左侧设置气象头与本底扣除，点击「拟合世界模型」（或按 ⌘↩）。"))
                }
            }
        }
    }

    private var setup: some View {
        Card(L.text("Separable world model", "可分离世界模型"), subtitle: L.text("A meteorological action in latent space normalises the target, with its separability certificate.", "在潜空间中拟合气象动作，对目标归一化并给出可分离性证书。")) {
            SegmentRow(label: L.text("Action head", "气象头"), selection: $model.metHead, options: [("gam", "GAM"), ("linear", L.text("Linear", "线性")), ("poly", L.text("Polynomial", "多项式")), ("tree", L.text("Tree", "树"))])
            TextRow(label: L.text("Species", "物种"), placeholder: model.target.isEmpty ? "NO2" : model.target, text: $model.worldTargets,
                    help: L.text("A comma-separated list fits the species jointly; empty fits the page's target alone.", "逗号分隔的物种列表进行联合拟合；留空只拟合本页目标。"), mono: true, width: 260)
            FormRow(L.text("Model", "模型"), help: L.text("Separable is the audited latent model; torch is the neural action head. Auto picks the normalisation route.", "Separable 是经审计的潜模型；torch 为神经气象头。归一化路径可自动选择。")) {
                HStack(spacing: 10) {
                    Segments(label: L.text("Model", "模型"), selection: $model.worldModelBackend, options: [("separable", L.text("Separable", "可分离")), ("torch", "Torch")])
                    Segments(label: L.text("Normalisation", "归一化"), selection: $model.worldModelMethod, options: [("auto", L.text("Auto", "自动")), ("exact", L.text("Exact", "精确")), ("mc", "MC")])
                }
            }
            FormRow(L.text("Draws and seed", "抽样与随机种子"), help: L.text("The Monte-Carlo draw count and random seed; 0 keeps the engine's own.", "蒙特卡洛抽样次数与随机种子；0 使用引擎默认值。")) {
                HStack(spacing: 10) {
                    NumberStepper(label: L.text("Draws", "抽样"), value: $model.worldModelSamples, range: 0...2000, step: 50)
                    NumberStepper(label: L.text("Seed", "种子"), value: $model.worldModelSeed, range: 0...9_999_999)
                }
            }
            SegmentRow(label: L.text("Background", "本底扣除"), help: L.text("Optional additive background C_bg subtracted before the separable log/power warp (auto minimizes multiplicative residual interaction).", "在可分离对数/幂变换前扣除的加性本底 C_bg（auto 自动搜索使乘性残差交互最小的本底值）。"),
                       selection: $model.worldModelBackground, options: [("none", L.text("None", "无")), ("auto", L.text("Auto", "自动")), ("quantile", L.text("5% quantile", "5% 分位"))])
            HStack(spacing: 10) {
                ToggleChip(L.text("Meteorological interactions", "气象交互项"), isOn: $model.worldModelInteractions, help: L.text("Adds second-order meteorological terms to the action head.", "在气象头中加入二阶气象项。"))
                ToggleChip(L.text("Unpaired", "非配对"), isOn: $model.worldModelUnpaired, help: L.text("Use the level series instead of the paired/ratio pairing.", "使用水平序列而非配对/比值。"))
            }
            ValueRow(label: L.text("Target", "目标"), value: model.target.isEmpty ? "—" : model.target, mono: true)
            ValueRow(label: L.text("Meteorology", "气象变量"), value: model.covariateList.isEmpty ? "—" : model.covariateList.joined(separator: ", "), mono: true)
            Rule()
            ActionRow(title: L.text("Fit the world model", "拟合世界模型"),
                      hint: model.busy ? L.text("A job is running", "有任务正在运行") : (model.covariateList.isEmpty ? L.text("Choose covariates on Model", "请在“模型”页选择协变量") : ""),
                      running: model.busy, disabled: !model.canFit, task: model.runWorldModel)
        }
    }

    private var rolloutControls: some View {
        Card(L.text("Counterfactual rollout", "反事实滚动"),
             subtitle: L.text("Roll the fitted model over one window with shifts or disturbance scaling.", "在窗口上滚动已拟合模型：调节扰动、平移气象或缩放物种。")) {
            FormRow(L.text("Window", "窗口"), help: L.text("Inclusive dates from the table.", "含端点的记录日期。")) {
                HStack(spacing: 6) {
                    TextField("YYYY-MM-DD", text: $model.worldRolloutStart).textFieldStyle(.roundedBorder).monospacedDigit()
                    Text("→").foregroundStyle(.secondary)
                    TextField("YYYY-MM-DD", text: $model.worldRolloutEnd).textFieldStyle(.roundedBorder).monospacedDigit()
                }
            }
            FormRow(L.text("Scenario weather", "情景气象")) {
                FilePickRow(language: L, path: model.worldRolloutScenario.isEmpty ? nil : model.worldRolloutScenario, placeholder: L.text("Optional CSV", "可选 CSV")) {
                    if let p = chooseFile([.commaSeparatedText]) { model.worldRolloutScenario = p }
                }
            }
            FormRow(L.text("What-ifs", "情景设定"), help: L.text("Disturbance 1=keep, 0=remove; shifts e.g. ws=*1.2, temp=+2.", "扰动 1=保留、0=移除；平移如 ws=*1.2, temp=+2。")) {
                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 8) {
                        Caption(L.text("Disturbance", "扰动"))
                        DecimalField(label: L.text("Disturbance", "扰动"), value: $model.worldRolloutScale)
                    }
                    TextField(L.text("Shifts, e.g. ws=*1.2, temp=+2", "平移，如 ws=*1.2, temp=+2"), text: $model.worldRolloutShifts).textFieldStyle(.roundedBorder)
                    TextField(L.text("Species, e.g. NO2=0.8", "物种，如 NO2=0.8"), text: $model.worldRolloutSpeciesScale).textFieldStyle(.roundedBorder)
                }
            }
            FormRow(L.text("Draws and carryover", "抽样与遗留")) {
                Flow(spacing: 8) {
                    DialStepper(label: L.text("Boot", "自助"), value: $model.worldRolloutBoots, range: 0...500, step: 20)
                    DialStepper(label: L.text("Block h", "块长 h"), value: $model.worldRolloutBlockHours, range: 1...168)
                    ToggleChip(L.text("AR carryover", "AR 遗留"), isOn: $model.worldRolloutCarryover, help: L.text("Seed the rollout from the residuals just before the window.", "用窗口前最后一段残差为滚动定初值。"))
                }
            }
            ActionRow(title: L.text("Roll the counterfactual", "滚动反事实"), symbol: "point.forward.to.point.dashed",
                      hint: model.busy ? L.text("A job is running", "有任务正在运行") : (model.worldModelPath == nil ? L.text("Fit a separable model first.", "请先拟合可分离模型。") : (model.worldRolloutParams() == nil ? L.text("Name the window", "请填写窗口") : "")),
                      running: model.busy, disabled: model.worldRolloutParams() == nil || model.busy, task: model.runWorldRollout)
        }
    }

    private func rolloutResults(_ series: SeriesPayload) -> some View {
        Card(L.text("Counterfactual rollout", "反事实滚动结果")) {
            RolloutChart(series: series, species: model.worldRolloutSpecies, language: L)
            TileGrid(minimum: 150) {
                StatTile(label: L.text("Window steps", "窗口步数"), value: "\(model.worldRolloutSteps)")
                StatTile(label: L.text("Primary species", "主物种"), value: model.worldRolloutPrimary.isEmpty ? "—" : model.worldRolloutPrimary)
                StatTile(label: L.text("Mean difference", "平均差"), value: fmtVal(model.worldRolloutMeanDiff, "%+.3f"))
                StatTile(label: L.text("Change", "变化"), value: fmtVal(model.worldRolloutPct, "%+.1f %%"))
            }
            let rho = fmtVal(model.worldRolloutCertRho), rc = fmtVal(model.worldRolloutCertRC), red = fmtVal(model.worldRolloutCertReduction, "%+.1f %%", scale: 100)
            let verdict = model.worldRolloutCertReliable ? L.text("separable", "可分离") : L.text("read jointly", "按联合读取")
            Caption(L.text("latent ρ = \(rho), RC = \(rc), rho_lb reduction \(red) · \(verdict).", "潜空间 ρ = \(rho)，RC = \(rc)，rho_lb 降幅 \(red) · \(verdict)。"))
            if let p = model.worldRolloutPath { PathChip(path: p, revealLabel: L.text("Show in Finder", "在访达中显示")) }
            if let t = model.worldRolloutTable { PreviewGrid(columns: t.columns, rows: t.preview, language: L) }
        } accessory: {
            PrintFigureButton(model: model, kind: "world-rollout")
        }
    }
}

struct RolloutChart: View {
    let series: SeriesPayload; let species: [String]; let language: Language
    var body: some View {
        let act = series.drawable(species.map { "\($0)_actual" }), cf = series.drawable(species.map { "\($0)_counterfactual" }), bands = series.drawable(species.flatMap { ["\($0)_p10", "\($0)_p90"] })
        SeriesChart(payload: series, names: act + cf + bands, language: language, context: Set(act), dashed: Set(bands))
    }
}

// MARK: - Network

struct NetworkPanel: View {
    @Bindable var model: AppModel
    private var L: Language { model.language }
    var body: some View {
        Page {
            Card(L.text("Station network", "站点网络"), subtitle: L.text("One latent model per site, then the panel split into a shared regional plume and station-local residuals.", "每站一个潜模型，再把面板分解为共享区域羽流与站点局地残差。")) {
                FormRow(L.text("Pooled table", "面板表格")) {
                    FilePickRow(language: L, path: model.networkPanelPath, placeholder: L.text("Columns date, ID, value; one row per station and time", "含 date、ID、value 列；每行一个站点与时间")) {
                        if let p = chooseFile([.commaSeparatedText]) { model.useNetworkPanel(p) }
                    }
                }
                FormRow(L.text("Columns", "列名"), help: L.text("The pooled table's date, unit and value columns; empty keeps date, ID and value.", "面板表格的日期、单元与数值列；留空用 date、ID、value。")) {
                    HStack(spacing: 8) { TextField("date", text: $model.networkDateCol); TextField("ID", text: $model.networkUnitCol); TextField("value", text: $model.networkValueCol) }
                        .textFieldStyle(.roundedBorder).font(.callout.monospaced()).frame(maxWidth: 360)
                }
                FormRow(L.text("Draws", "抽样次数")) { Stepper("\(model.networkSamples)", value: $model.networkSamples, in: 10...300, step: 10).monospacedDigit() }
                StepperRow(label: L.text("Regional factors", "区域因子数"), value: $model.networkFactors, range: 1...6, help: L.text("The rank of the shared regional plume; the station-local residuals carry the rest.", "共享区域羽流的秩；其余由站点局地残差承载。"))
                FormRow(L.text("Meteorology", "气象变量"), help: L.text("Each site is fitted on the covariates ticked on Model.", "逐站拟合使用“模型”页勾选的协变量。")) {
                    if model.covariateList.isEmpty { Pill(text: L.text("none chosen", "未选择"), tone: .warning) } else { Flow { ForEach(model.covariateList, id: \.self) { Chip(text: $0) } } }
                }
                Rule()
                ActionRow(title: L.text("Fit the network", "拟合网络"), symbol: Panel.network.symbol,
                          hint: model.networkPanelPath == nil ? L.text("Choose a pooled table", "请选择面板表格") : (model.covariateList.isEmpty ? L.text("Tick meteorology on Model", "请在“模型”页勾选气象变量") : ""),
                          disabled: model.networkPanelPath == nil || model.covariateList.isEmpty || model.busy, task: model.runNetwork)
            }
            if let payload = model.networkSites, !payload.sites.isEmpty { shares(payload) }
            embeddingCard
            if model.embedSites > 0 { embeddingGeometry }
        }
    }

    private var embeddingCard: some View {
        let schema = "\(model.networkDateCol.isEmpty ? "date" : model.networkDateCol) · \(model.networkUnitCol.isEmpty ? "ID" : model.networkUnitCol) · \(model.networkValueCol.isEmpty ? "value" : model.networkValueCol)"
        return Card(L.text("Site embedding diagnostics", "站点嵌入诊断"),
                    subtitle: L.text("Embeds each site's dynamics with Chronos, then reads how separated the space is: the silhouette curve against the number of groups, and the projection of the sites for the eye. No grouping is chosen for you.", "用 Chronos 嵌入各站点的动力学，再读取该空间的分离程度：轮廓系数随组数的曲线，以及站点投影图。分组由你判断。")) {
            FormRow(L.text("Pooled table", "面板表格")) {
                Text(model.networkPanelPath ?? L.text("choose it above", "请在上方选择")).font(.callout.monospaced()).lineLimit(1).truncationMode(.middle).foregroundStyle(model.networkPanelPath == nil ? .secondary : .primary)
            }
            FormRow(L.text("Columns", "列名"), help: L.text("The network card's date, site and value columns; empty falls back to date, ID and value.", "沿用网络卡的日期、站点与数值列；留空用 date、ID、value。")) { Text(schema).font(.callout.monospaced()).foregroundStyle(.secondary) }
            StepperRow(label: L.text("Context", "上下文长度"), value: $model.embedContextLength, range: 0...4096, step: 256, unit: model.embedContextLength == 0 ? L.text("auto", "自动") : "points",
                       help: L.text("The window each site's vector summarises; 0 takes the record's own length, capped at Chronos's 2048.", "每个站点向量概括的窗口；0 取记录自身长度，上限为 Chronos 的 2048。"))
            TextRow(label: L.text("Group column", "分组列"), placeholder: L.text("kind (optional)", "类型（可选）"), text: $model.embedGroupCol,
                    help: L.text("Optional: one label per site, used only to colour the projection. A site with two labels is refused.", "可选：每个站点一个标签，仅用于投影着色。同一站点有多个标签时会报错。"), mono: true, width: 220)
            FormRow(L.text("Groups scored", "评分的组数"), help: L.text("The curve scores the silhouette at each group count from the first to the last, inclusive.", "曲线对从首到末（含）的每个组数计算轮廓系数。")) {
                HStack(spacing: 8) { NumberStepper(label: L.text("From", "从"), value: $model.embedKMin, range: 2...50); Text("–").foregroundStyle(.secondary); NumberStepper(label: L.text("To", "到"), value: $model.embedKMax, range: 2...50) }
            }
            SegmentRow(label: L.text("Distance", "距离"), help: L.text("The metric the silhouette measures. Cosine suits vectors that were normalised first.", "轮廓系数使用的距离。先归一化的向量适合余弦距离。"),
                       selection: $model.embedMetric, options: [("euclidean", L.text("Euclidean", "欧氏")), ("cosine", L.text("Cosine", "余弦"))])
            SegmentRow(label: L.text("Projection", "投影"), help: L.text("PCA adds no dependency; UMAP keeps local neighbourhoods better, and needs umap-learn.", "PCA 无需额外依赖；UMAP 更好地保留局地邻域，需要 umap-learn。"),
                       selection: $model.embedProjection, options: [("pca", "PCA"), ("umap", "UMAP")])
            StepperRow(label: L.text("Seed", "随机种子"), value: $model.embedSeed, range: 0...9999)
            Rule()
            ActionRow(title: L.text("Embed the sites", "嵌入站点"), symbol: Panel.network.symbol,
                      hint: model.networkPanelPath == nil ? L.text("Choose a pooled table above", "请先在上方选择面板表格") : (model.embedKMax <= model.embedKMin ? L.text("The last group count must exceed the first", "末组数必须大于首组数") : ""),
                      disabled: model.embedSitesParams() == nil || model.busy, task: model.runEmbedSites)
        }
    }

    private var embeddingGeometry: some View {
        Card(L.text("Embedding geometry", "嵌入几何"),
             subtitle: L.text("The projection is a view of the vectors, not a statistic: component signs may mirror between runs, while distances and neighbourhoods do not. The curve's peak is a reading, not a verdict.", "投影是向量的视图而不是统计量：分量的正负可能在不同运行间镜像，距离与邻域不变。曲线峰值仅供解读，不是结论。")) {
            TileGrid {
                StatTile(label: L.text("Sites", "站点"), value: model.embedSites.formatted())
                StatTile(label: L.text("Dimensions", "维度"), value: model.embedDims.formatted())
                StatTile(label: L.text("Groups scored", "评分组数"), value: model.embedKScores.formatted())
                StatTile(label: L.text("Context", "上下文"), value: model.embedContextUsed.formatted(), detail: L.text("points", "个点"))
            }
            Text(L.text("Projection", "投影")).font(.callout.weight(.semibold))
            EmbeddingScatter(points: model.embedPoints, groups: model.embedGroups)
            if let curve = model.embedSilhouette {
                Text(L.text("Silhouette against group count", "轮廓系数随组数")).font(.callout.weight(.semibold))
                SeriesChart(payload: curve, names: curve.drawable(["silhouette"], limit: 1), language: L, context: [])
            }
            if let p = model.embedVectorsPath { PathChip(path: p) }
            if let p = model.embedProjectionPath { PathChip(path: p) }
            if let p = model.embedSilhouettePath { PathChip(path: p) }
        } accessory: {
            PrintFigureButton(model: model, kind: "embedding")
        }
    }

    private func shares(_ payload: NetworkPayload) -> some View {
        Card(L.text("Regional share of variance", "区域方差份额"), subtitle: payload.varianceRatio.map { String(format: L.text("Regional factor 1 carries %.0f %% of the panel.", "第一区域因子承担面板的 %.0f %%。"), 100 * $0) }) {
            Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 8) {
                GridRow {
                    Text(L.text("Site", "站点")); Text(L.text("Share of the plume", "羽流份额")).gridColumnAlignment(.leading); Text("")
                    Text(L.text("Regional var.", "区域方差")).gridColumnAlignment(.trailing); Text(L.text("Local var.", "局地方差")).gridColumnAlignment(.trailing)
                }.font(.caption.weight(.semibold)).foregroundStyle(Theme.mutedText)
                Divider().gridCellUnsizedAxes(.horizontal)
                ForEach(payload.sites) { s in
                    GridRow {
                        Text(s.site).fontWeight(.medium)
                        ShareBar(fraction: s.regionalShare).frame(minWidth: 160)
                        Text(String(format: "%.0f %%", 100 * s.regionalShare)).monospacedDigit().gridColumnAlignment(.trailing)
                        Text(fmtVal(s.regionalVariance, "%.3g")).monospacedDigit()
                        Text(fmtVal(s.localVariance, "%.3g")).monospacedDigit()
                    }
                }
            }
        }
    }
}

private struct EmbeddingScatter: View {
    let points: [EmbedPoint]; let groups: [String]
    private func color(_ g: String?) -> Color {
        guard let g, let i = groups.firstIndex(of: g) else { return Theme.series1 }
        let palette = [Theme.series1, Theme.series2, Theme.series3, Theme.series4, Theme.series5, Theme.series6]
        return palette[i % palette.count]
    }
    private func padded(_ vals: [Double]) -> ClosedRange<Double> {
        guard let lo = vals.min(), let hi = vals.max() else { return -1...1 }
        if lo == hi { return (lo - 1)...(hi + 1) }
        let p = (hi - lo) * 0.1; return (lo - p)...(hi + p)
    }
    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if groups.count > 1 { Flow { ForEach(groups, id: \.self) { g in HStack(spacing: 5) { Circle().fill(color(g)).frame(width: 8, height: 8); Text(g).font(.caption).foregroundStyle(Theme.mutedText) } } } }
            Chart(points) { p in
                PointMark(x: .value("component 1", p.x), y: .value("component 2", p.y)).foregroundStyle(color(p.group)).symbolSize(52)
                    .annotation(position: .top, spacing: 2) { if points.count <= 20 { Text(p.site).font(.caption2).foregroundStyle(Theme.mutedText) } }
            }
            .standardChartAxes(xCount: 5, yCount: 5, showXGrid: true)
            .chartXScale(domain: padded(points.map(\.x))).chartYScale(domain: padded(points.map(\.y)))
            .chartXAxisLabel("component 1").chartYAxisLabel("component 2")
        }
    }
}

struct ShareBar: View {
    let fraction: Double; var color: Color = Theme.series1
    var body: some View {
        GeometryReader { g in
            ZStack(alignment: .leading) { Capsule().fill(Theme.accentWash); Capsule().fill(color).frame(width: g.size.width * min(max(fraction, 0), 1)) }
        }.frame(height: 8).accessibilityElement().accessibilityValue(String(format: "%.0f %%", 100 * fraction))
    }
}

// MARK: - Transport

struct TransportPanel: View {
    @Bindable var model: AppModel
    private var L: Language { model.language }
    var body: some View {
        Page {
            jointInversionCard
            ReadingCard(title: L.text("The engine's reading", "引擎的解读"), text: model.inversionText, language: L)
            hysplitCard; physicsCard; trajectoryFeaturesCard; receptorGridCard; footprintMatrixCard; sourceInversionCard; clusterCard
            if model.completed.contains("cluster"), let s = model.clusterSummary { TrajectoryClustersCard(model: model, summary: s, centroids: model.clusterCentroids, language: L) }
        }
    }

    private var jointInversionCard: some View {
        Card(L.text("Joint footprint inversion", "多受体足迹联合反演"), subtitle: L.text("One source field fitted to every receptor's series at once. One footprint per line, written NAME=path.", "一个源场同时拟合各受体的序列。每行一个足迹，写作 NAME=path。")) {
            FormRow(L.text("Footprints", "足迹文件")) {
                VStack(alignment: .leading, spacing: 8) {
                    WellEditor(text: $model.footprintSpecs, placeholder: "MY1=/path/to/MY1_footprint.nc", height: 110)
                    Button {
                        guard let path = chooseFile([.data]) else { return }
                        let name = ((path as NSString).lastPathComponent as NSString).deletingPathExtension
                        let prefix = model.footprintSpecs.isEmpty || model.footprintSpecs.hasSuffix("\n") ? model.footprintSpecs : model.footprintSpecs + "\n"
                        model.footprintSpecs = prefix + "\(name)=\(path)"
                    } label: { Label(L.text("Add a footprint file…", "添加足迹文件…"), systemImage: "plus") }.controlSize(.small)
                }
            }
            FormRow(L.text("Series", "观测序列")) {
                FilePickRow(language: L, path: model.transportSeries, placeholder: L.text("Wide CSV: one column per receptor", "宽表 CSV：每个受体一列")) { if let p = chooseFile([.commaSeparatedText]) { model.transportSeries = p } }
            }
            FormRow(L.text("Panel columns", "面板列名"), help: L.text("A long table's date, unit, value and region columns; a wide table needs only the date. Empty detects them from the header.", "长表的日期、单元、数值与区域列；宽表只需日期列。留空则按表头识别。")) {
                HStack(spacing: 8) { TextField("date", text: $model.invertDateCol); TextField("unit", text: $model.invertUnitCol); TextField("value", text: $model.invertValueCol); TextField(L.text("regions", "区域"), text: $model.invertRegionCols) }
                    .textFieldStyle(.roundedBorder).font(.callout.monospaced()).frame(maxWidth: 460)
            }
            FormRow(L.text("Spatial penalty", "空间惩罚"), help: L.text("Pulls neighbouring regions' coefficients together over a Haversine graph Laplacian; α 0 fits each region on its own.", "用 Haversine 图拉普拉斯把相邻区域的系数拉近；α 为 0 时各区域独立拟合。")) {
                HStack(spacing: 8) {
                    Text("α").font(.callout).foregroundStyle(.secondary); DecimalField(label: L.text("Spatial alpha", "空间 α"), value: $model.invertSpatialAlpha)
                    DecimalField(label: L.text("Neighbour scale, km", "邻域尺度（千米）"), value: $model.invertSpatialScaleKm); Caption(L.text("km", "千米"))
                    if model.invertSpatialAlpha == 0 { Caption(L.text("independent regions", "区域独立")) }
                }
            }
            FormRow(L.text("Bootstrap", "自助抽样"), help: L.text("Resamples for the coefficient intervals; 0 skips them, and the seed makes a run reproducible.", "系数区间的重抽样次数；0 表示跳过，种子保证结果可重复。")) {
                HStack(spacing: 8) { DialStepper(label: L.text("resamples", "重抽样"), value: $model.invertBootstraps, range: 0...1000); DialStepper(label: L.text("seed", "种子"), value: $model.invertSeed, range: 0...999_999) }
            }
            Rule()
            ActionRow(title: L.text("Invert", "反演"), symbol: Panel.transport.symbol,
                      hint: model.footprintSpecs.isEmpty ? L.text("Add at least one footprint", "请至少添加一个足迹") : (model.transportSeries == nil ? L.text("Choose the observed series", "请选择观测序列") : ""),
                      running: model.busy, disabled: model.transportSeries == nil || model.footprintSpecs.isEmpty || model.busy, task: model.runInversion)
        }
    }

    private var hysplitCard: some View {
        Card(L.text("HYSPLIT back-trajectories", "HYSPLIT 后向轨迹"),
             subtitle: L.text("Runs a local hyts_std over ARL meteorology for one or more receptors: every step-hour between the two dates becomes a back-trajectory, and the tdump files the cards below read are left in the work folder.", "调用本机 hyts_std 与 ARL 气象文件生成一个或多个受体的后向轨迹：两个日期之间每个步长小时一条，tdump 文件留在工作目录供下方卡片读取。")) {
            FormRow(L.text("Receptor", "受体"), help: L.text("The trajectory ends here; height is metres above ground level.", "轨迹终点在此；高度为离地米数。")) {
                HStack(spacing: 8) {
                    Caption(L.text("lat", "纬度")); TextField("46.9", text: $model.hysplitLat).textFieldStyle(.roundedBorder).font(.callout.monospaced()).frame(width: 70)
                    Caption(L.text("lon", "经度")); TextField("7.4", text: $model.hysplitLon).textFieldStyle(.roundedBorder).font(.callout.monospaced()).frame(width: 70)
                    Caption(L.text("height", "高度")); DecimalField(label: L.text("Height", "高度"), value: $model.hysplitHeight); Caption(L.text("m AGL", "米（离地）"))
                    Caption(L.text("multi-heights", "多高度")); TextField("100, 500, 1000", text: $model.hysplitHeights).textFieldStyle(.roundedBorder).font(.callout.monospaced()).frame(width: 110)
                }
            }
            FormRow(L.text("More receptors", "更多受体"), help: L.text("One NAME, lat, lon per line. Each site runs in its own folder and is tagged in the features table; empty uses the lat/lon above, and the heights apply to every site.", "每行 NAME, lat, lon。每个站点在各自目录运行并在特征表中标记；留空使用上方经纬度，多高度对所有站点生效。")) {
                WellEditor(text: $model.hysplitSiteList, placeholder: "Barcelona, 41.39, 2.17", height: 54)
            }
            FormRow(L.text("Record diagnostics", "记录诊断量"), help: L.text("Along-trajectory meteorology hyts_std writes into tdump — these feed the rain, BLH, RH, pressure and temperature feature columns. None ticked writes SETUP.CFG with no diagnostics.", "hyts_std 写入 tdump 的沿途气象——供降雨、BLH、RH、气压与温度特征列使用。全不勾选时 SETUP.CFG 不写诊断量。")) {
                Flow(spacing: 6) {
                    ToggleChip(L.text("Pressure", "气压"), isOn: $model.hysplitDiagPressure, help: "traj_pressure_mean")
                    ToggleChip(L.text("Rainfall", "降雨"), isOn: $model.hysplitDiagRainfall, help: "traj_rain_sum")
                    ToggleChip("BLH", isOn: $model.hysplitDiagBLH, help: "traj_blh_mean")
                    ToggleChip("RH", isOn: $model.hysplitDiagRH, help: "traj_rh_mean")
                    ToggleChip(L.text("Temp", "温度"), isOn: $model.hysplitDiagTemp, help: "traj_temp_mean")
                }
            }
            FormRow(L.text("Times", "时刻"), help: L.text("Arrival times run from the first date to the second; the backward window needs meteorology from the first arrival time minus the back hours.", "到达时刻从第一个日期到第二个日期；后向窗口需要从首个到达时刻回溯相应小时数的气象数据。")) {
                HStack(spacing: 8) {
                    TextField("2020-01-01", text: $model.hysplitFrom).textFieldStyle(.roundedBorder).font(.callout.monospaced()).frame(width: 96)
                    Caption("→")
                    TextField("2020-01-07", text: $model.hysplitTo).textFieldStyle(.roundedBorder).font(.callout.monospaced()).frame(width: 96)
                    DialStepper(label: L.text("step h", "步长 时"), value: $model.hysplitStepH, range: 1...48)
                    DialStepper(label: L.text("back h", "后向 时"), value: $model.hysplitHoursBack, range: 1...240, step: 6)
                    DialStepper(label: L.text("workers", "并行"), value: $model.hysplitWorkers, range: 1...8)
                }
            }
            ClearablePathRow(label: "hyts_std", help: L.text("The HYSPLIT executable; the app only writes CONTROL/SETUP.CFG and runs it.", "HYSPLIT 可执行文件；应用只写 CONTROL/SETUP.CFG 并调用它。"), placeholder: L.text("not set", "未设置"), language: L, path: $model.hysplitExec) { chooseFile([.data]) }
            ClearablePathRow(label: L.text("Meteorology", "气象文件"), help: L.text("The ARL/GDAS1 folder: every file in it is offered to HYSPLIT, and the coverage check lists the weekly files a run would still need.", "ARL/GDAS1 目录：其中的文件都会提供给 HYSPLIT，覆盖检查会列出仍缺的周文件。"), placeholder: L.text("not set", "未设置"), language: L, path: $model.hysplitMetDir) { chooseFolder() }
            ClearablePathRow(label: L.text("Work folder", "工作目录"), help: L.text("Where CONTROL files and tdumps are written (one subfolder per run site); the engine's own folder when left empty.", "CONTROL 文件与 tdump 的写入位置（每个站点一个子目录）；留空则用引擎目录。"), placeholder: L.text("engine folder", "引擎目录"), language: L, path: $model.hysplitWorkDir) { chooseFolder() }
            ActionRow(title: L.text("Check the meteorology", "检查气象覆盖"), symbol: "checkmark.circle", hint: model.hysplitMissingParams() == nil ? L.text("Name the dates and folder", "请填写日期与目录") : "",
                      running: model.busy, disabled: model.hysplitMissingParams() == nil || model.busy, task: model.runHysplitMissing)
            if !model.gdasKnown { Caption(L.text("A file's name hides the dates it covers, so coverage cannot be judged.", "有文件名不含日期，无法判断覆盖范围。")) }
            else if !model.gdasMissing.isEmpty {
                TileGrid(minimum: 170) { StatTile(label: L.text("Missing weeks", "缺少周文件"), value: model.gdasMissing.count.formatted(), detail: L.text("\(model.gdasHave) cached files", "已缓存 \(model.gdasHave) 个文件")) }
                Text(model.gdasMissing.prefix(6).joined(separator: ", ") + (model.gdasMissing.count > 6 ? ", …" : "")).font(.caption.monospaced()).foregroundStyle(.secondary)
            } else if model.gdasHave > 0 {
                TileGrid(minimum: 170) { StatTile(label: L.text("Cached weeks", "已缓存周文件"), value: model.gdasHave.formatted(), detail: L.text("no week missing", "没有缺少的周")) }
            }
            ActionRow(title: L.text("Download GDAS1", "下载 GDAS1"), symbol: "arrow.down.circle", hint: model.gdasFetchParams() == nil ? L.text("Name the dates and folder", "请填写日期与目录") : "",
                      running: model.busy, disabled: model.gdasFetchParams() == nil || model.busy, task: model.runGDASDownload)
            ActionRow(title: L.text("Run back-trajectories", "运行后向轨迹"), symbol: "wind", hint: model.backTrajectoryParams() == nil ? L.text("Name the receptor, dates, executable and folder", "请填写受体、日期、可执行文件与气象目录") : "",
                      running: model.busy, disabled: model.backTrajectoryParams() == nil || model.busy, task: model.runBackTrajectories)
            if let table = model.hysplitFeaturesTable {
                TileGrid(minimum: 170) {
                    StatTile(label: L.text("Receptor times", "受体时刻"), value: model.hysplitFeaturesRows.formatted())
                    StatTile(label: L.text("Features", "特征"), value: model.hysplitFeaturesCount.formatted())
                    StatTile(label: L.text("Sites", "站点"), value: model.hysplitSites.formatted())
                    StatTile(label: L.text("Tdump files", "tdump 文件"), value: model.hysplitTdumps.formatted())
                }
                PreviewGrid(columns: table.columns, rows: table.preview, language: L)
                if let p = model.hysplitFeaturesPath { PathChip(path: p, revealLabel: L.text("Show in Finder", "在访达中显示")) }
            }
        }
    }

    private var physicsCard: some View {
        Card(L.text("Trajectory physics", "轨迹物理"), subtitle: L.text("One set of Layer-1 dials, applied to every card below: the generated trajectories, the feature build, the footprint matrix and the receptor grid.", "一组第一层物理参数，作用于下方所有卡片：轨迹生成、特征构建、足迹矩阵与受体网格。")) {
            FormRow(L.text("Coupling", "耦合"), help: L.text("Boundary-layer coupling scales each endpoint's weight by its contact with the mixed layer, lifted by the factor and floored by the minimum mixing depth; the fallback height weights an endpoint whose BLH is missing (switch it off to leave such endpoints unweighted).", "边界层耦合按端点与混合层的接触缩放权重，乘以系数并以最小混合层厚度为下限；回退高度用于缺少 BLH 的端点（关闭则不参与加权）。")) {
                Flow(spacing: 10) {
                    ToggleChip(L.text("BLH coupling", "边界层耦合"), isOn: $model.footprintBLHCoupled, help: L.text("Weight endpoints by the ratio of mixing depth to release height.", "按混合层厚度与释放高度之比加权端点。"))
                    Caption(L.text("factor", "系数")); TextField("1", text: $model.physicsBLHFactor).textFieldStyle(.roundedBorder).monospacedDigit().frame(width: 64)
                    Caption(L.text("min BLH m", "最小 BLH 米")); TextField("100", text: $model.physicsMinBLH).textFieldStyle(.roundedBorder).monospacedDigit().frame(width: 64)
                    ToggleChip(L.text("Fallback height", "回退高度"), isOn: $model.physicsFallbackOn, help: L.text("Weight an endpoint whose boundary layer is missing as if it sat at this height; off passes null.", "边界层缺失的端点按该高度加权；关闭时传 null。"))
                    DecimalField(label: L.text("Fallback height", "回退高度"), value: $model.physicsFallbackHeight); Caption("m")
                }
            }
            FormRow(L.text("Loss and horizons", "损失与时域"), help: L.text("Decay and scavenging add first-order loss along the path; the multi-scale horizons summarise the physics over the fixed 0–12 / 12–36 / 36–72 h windows (their columns are per horizon).", "衰减与清除加入沿路径的一阶损失；多时域在固定的 0–12 / 12–36 / 36–72 小时窗口内汇总物理量（列按窗口区分）。")) {
                Flow(spacing: 10) {
                    Caption(L.text("decay h", "衰减 h")); TextField("—", text: $model.footprintDecayHours).textFieldStyle(.roundedBorder).monospacedDigit().frame(width: 64)
                    Caption(L.text("scavenging", "清除")); TextField("—", text: $model.footprintScavenging).textFieldStyle(.roundedBorder).monospacedDigit().frame(width: 64)
                    ToggleChip(L.text("Multi-scale horizons", "多时域"), isOn: $model.physicsHorizons, help: L.text("Add the 0–12, 12–36 and 36–72 h summaries beside the whole-path physics columns.", "在全路径物理列之外加入 0–12、12–36、36–72 小时的汇总列。"))
                }
            }
        }
    }

    private var trajectoryFeaturesCard: some View {
        Card(L.text("Trajectory features", "轨迹特征"), subtitle: L.text("Each back-trajectory collapsed to distance, inflow bearing, along-path weather and per-region residence — the table other models train on. Uses the trajectories named on the cluster card.", "每条后向轨迹压缩为距离、来向、沿途气象与各区域停留分数——供模型训练的表。使用聚类卡上填写的轨迹。")) {
            FormRow(L.text("Columns", "列"), help: L.text("Physics adds straightness, BLH contact, rain and the weighted per-region footprint; the prefix names every column.", "物理列加入顺直度、边界层接触、降雨与加权区域足迹；前缀命名所有列。")) {
                HStack(spacing: 10) {
                    ToggleChip(L.text("Physics columns", "物理列"), isOn: $model.trajPhysics, help: L.text("Layer-1 transport descriptors beside the historical column set.", "在历史列之外加入第一层输运描述符。"))
                    Caption(L.text("prefix", "前缀")); TextField("traj_", text: $model.trajPrefix).textFieldStyle(.roundedBorder).font(.callout.monospaced()).frame(maxWidth: 100)
                    DialStepper(label: L.text("shortest", "最短"), value: $model.trajMinHours, range: 0...720, step: 6)
                    Caption(model.trajMinHours > 0 ? L.text("hours", "小时") : L.text("every path", "全部路径"))
                }
            }
            ClearablePathRow(label: L.text("Regions file", "区域文件"), help: L.text("Optional GeoJSON or Shapefile of named source regions; residence is counted point-in-polygon rather than by bounding box.", "可选：命名源区的 GeoJSON 或 Shapefile；按点在多边形内精确统计停留，而非外接框。"), placeholder: L.text("bounding boxes only", "仅外接框"), language: L, path: $model.trajRegionFile) { chooseFile([.json, .data]) }
            FormRow(L.text("More region files", "更多区域文件"), help: L.text("One NAME=path (or bare path) per line, merged with the file above. A single-region file takes its row's name; a multi-region file keeps its feature names prefixed by the row's name.", "每行 NAME=path（或仅路径），与上方文件合并。单区域文件采用行名；多区域文件保留其要素名并以行名为前缀。")) {
                WellEditor(text: $model.trajRegionFiles, placeholder: "belt=/path/to/regions.geojson", height: 54)
            }
            ActionRow(title: L.text("Build the features", "生成特征"), symbol: "square.stack.3d.down.right", hint: model.trajectoryFeaturesParams() == nil ? L.text("Name the tdump files on the cluster card", "请在聚类卡上填写 tdump 文件") : "",
                      running: model.busy, disabled: model.trajectoryFeaturesParams() == nil || model.busy, task: model.runTrajectoryFeatures)
            if let table = model.trajectoryFeaturesTable {
                TileGrid(minimum: 170) {
                    StatTile(label: L.text("Receptor times", "受体时刻"), value: model.trajectoryFeaturesRows.formatted())
                    StatTile(label: L.text("Features", "特征数"), value: "\(model.trajectoryFeaturesCount)")
                }
                PreviewGrid(columns: table.columns, rows: table.preview, language: L)
            }
        }
    }

    private var receptorGridCard: some View {
        Card(L.text("Receptor grid", "受体网格"), subtitle: L.text("Trajectory endpoints weighted by boundary-layer contact and mapped onto a lat/lon grid, matched to a target series at each arrival time.", "按边界层接触加权的轨迹端点映射到经纬网格，并按到达时刻匹配目标序列。")) {
            FormRow(L.text("Target series", "目标序列")) {
                FilePickRow(language: L, path: model.receptorSeries, placeholder: L.text("CSV with a date and one value column", "含日期列与一个数值列的 CSV")) { if let p = chooseFile([.commaSeparatedText]) { model.receptorSeries = p } }
            }
            FormRow(L.text("Columns", "列名"), help: L.text("The target table's value and date columns; the method is WCWT (concentration weighted) or WPSCF (potential source contribution).", "目标表的数值与日期列；方法为 WCWT（浓度加权）或 WPSCF（潜在源贡献）。")) {
                HStack(spacing: 8) {
                    TextField("value", text: $model.receptorValueCol); TextField("date", text: $model.invertDateCol)
                    Segments(label: L.text("Method", "方法"), selection: $model.receptorMethod, options: [("wcwt", "WCWT"), ("wpscf", "WPSCF")])
                }.textFieldStyle(.roundedBorder).font(.callout.monospaced()).frame(maxWidth: 460)
            }
            FormRow(L.text("Grid", "网格"), help: L.text("Cell size in degrees, and how many distinct trajectories a cell needs before its weighted value is kept.", "单元格度数，以及保留加权值所需的不同轨迹数。")) {
                HStack(spacing: 10) {
                    Caption(L.text("cell °", "格宽 °")); DecimalField(label: L.text("Cell size", "格宽"), value: $model.receptorGridRes)
                    DialStepper(label: L.text("min trajectories", "最少轨迹"), value: $model.receptorMinCount, range: 1...100)
                }
            }
            ActionRow(title: L.text("Map the receptor grid", "绘制受体网格"), symbol: "map", hint: model.receptorGridParams() == nil ? L.text("Name the tdump files and choose a target series", "请填写 tdump 文件并选择目标序列") : "",
                      running: model.busy, disabled: model.receptorGridParams() == nil || model.busy, task: model.runReceptorGrid)
            if let table = model.receptorGridTable {
                TileGrid(minimum: 170) {
                    StatTile(label: L.text("Method", "方法"), value: model.receptorGridMethodDone.uppercased())
                    StatTile(label: L.text("Trajectories matched", "匹配轨迹"), value: model.receptorGridMatched.formatted())
                    StatTile(label: L.text("Grid cells", "网格数"), value: model.receptorGridCells.formatted())
                }
                PreviewGrid(columns: table.columns, rows: table.preview, language: L)
            }
        } accessory: {
            if model.receptorGridTable != nil { PrintFigureButton(model: model, kind: "receptor-grid") }
        }
    }

    private var footprintMatrixCard: some View {
        Card(L.text("Footprint matrix", "足迹矩阵"), subtitle: L.text("Every trajectory endpoint weighted by boundary-layer contact and its residence in each named source region, averaged per release time — the matrix a source inversion regresses on.", "按边界层接触与各命名源区停留对每个轨迹端点加权，并按释放时刻平均——源反演回归所用的矩阵。")) {
            ActionRow(title: L.text("Build the matrix", "生成矩阵"), symbol: "square.grid.2x2", hint: model.footprintMatrixParams() == nil ? L.text("Name the tdump files on the cluster card and choose a region file", "请在聚类卡填写 tdump 文件并选择区域文件") : "",
                      running: model.busy, disabled: model.footprintMatrixParams() == nil || model.busy, task: model.runFootprintMatrix)
            if let table = model.footprintTable {
                TileGrid(minimum: 170) { StatTile(label: L.text("Release times", "释放时刻"), value: model.footprintTimes.formatted()); StatTile(label: L.text("Regions", "源区"), value: "\(model.footprintRegions.count)") }
                if !model.footprintRegions.isEmpty { Caption(model.footprintRegions.joined(separator: " · ")) }
                PreviewGrid(columns: table.columns, rows: table.preview, language: L)
            }
        }
    }

    private var sourceInversionCard: some View {
        Card(L.text("Source inversion", "源反演"), subtitle: L.text("Regress an observed series on the time × region footprint matrix: each region's unit intensity, its moving-block interval and its share of the transported total.", "把观测序列回归到时间 × 源区足迹矩阵：给出每个源区的单位强度、移动块区间及其在输送总量中的份额。")) {
            FormRow(L.text("Footprint matrix", "足迹矩阵")) {
                VStack(alignment: .leading, spacing: 8) {
                    FilePickRow(language: L, path: model.inversionMatrix, placeholder: L.text("Build the matrix above, or choose a matrix CSV", "可先用上方矩阵卡生成，或选择矩阵 CSV")) { if let p = chooseFile([.commaSeparatedText]) { model.inversionMatrix = p } }
                    if let built = model.footprintPath, built != model.inversionMatrix { Button(L.text("Use the built matrix", "使用已生成矩阵")) { model.inversionMatrix = built }.controlSize(.small) }
                }
            }
            FormRow(L.text("Observed series", "观测序列")) {
                VStack(alignment: .leading, spacing: 8) {
                    FilePickRow(language: L, path: model.inversionSeries, placeholder: L.text("CSV with a date and one value column", "含日期列与一个数值列的 CSV")) { if let p = chooseFile([.commaSeparatedText]) { model.inversionSeries = p } }
                    if let t = model.tablePath, t != model.inversionSeries { Button(L.text("Use the working table", "使用当前工作表")) { model.inversionSeries = t }.controlSize(.small) }
                }
            }
            FormRow(L.text("Columns", "列名"), help: L.text("The series' date and value columns; an empty value box prefers normalised, then value, then observed.", "序列的日期与数值列；数值留空时依次优先 normalised、value、observed。")) {
                HStack(spacing: 8) { TextField("date", text: $model.invertDateCol); TextField(L.text("value (auto)", "数值（自动）"), text: $model.inversionValueCol) }.textFieldStyle(.roundedBorder).font(.callout.monospaced()).frame(maxWidth: 360)
            }
            FormRow(L.text("Fit", "拟合"), help: L.text("The ridge penalty is 'auto' (blocked CV), one value or a candidate grid; the non-negative constraint keeps every intensity at zero or above.", "岭惩罚可为 auto（分块交叉验证）、单值或候选网格；非负约束令每个强度不小于零。")) {
                HStack(spacing: 10) {
                    Caption(L.text("ridge α", "岭 α")); TextField("auto", text: $model.inversionAlpha).textFieldStyle(.roundedBorder).monospacedDigit().frame(maxWidth: 120)
                    ToggleChip(L.text("Non-negative", "非负"), isOn: $model.inversionNonNegative, help: L.text("Constrain every region's intensity to zero or more.", "把每个源区的强度约束为零或正。"))
                }
            }
            FormRow(L.text("Intervals", "区间"), help: L.text("Resamples for the coefficient intervals (0 takes the engine's 200), and the sliding-window width in days — empty fits the whole record.", "系数区间的重抽样次数（0 用引擎默认 200），以及滑动窗口天数——留空则拟合整段记录。")) {
                HStack(spacing: 8) {
                    DialStepper(label: L.text("resamples", "重抽样"), value: $model.inversionBootstraps, range: 0...1000)
                    DialStepper(label: L.text("seed", "种子"), value: $model.inversionSeed, range: 0...999_999)
                    Caption(L.text("window d", "窗口 天")); TextField("—", text: $model.inversionWindowDays).textFieldStyle(.roundedBorder).monospacedDigit().frame(maxWidth: 70)
                    Caption(L.text("step d", "步长 天")); TextField("—", text: $model.inversionStepDays).textFieldStyle(.roundedBorder).monospacedDigit().frame(maxWidth: 70)
                }
            }
            ActionRow(title: L.text("Invert the matrix", "反演矩阵"), symbol: "function", hint: model.sourceInversionParams() == nil ? L.text("Choose the footprint matrix and the observed series", "请选择足迹矩阵与观测序列") : "",
                      running: model.busy, disabled: model.sourceInversionParams() == nil || model.busy, task: model.runSourceInversion)
            if let series = model.sourceInversionSeries {
                TileGrid(minimum: 170) {
                    StatTile(label: "R²", value: fmtVal(model.sourceInversionR2))
                    StatTile(label: "RMSE", value: fmtVal(model.sourceInversionRMSE, "%.2f"))
                    StatTile(label: L.text("Regions", "源区"), value: "\(model.sourceInversionRegionsCount)")
                    StatTile(label: L.text("Largest share", "最大份额"), value: fmtVal(model.sourceInversionTopShare, "%.0f %%", scale: 100))
                }
                if !model.sourceInversionTop.isEmpty { Caption(L.text("Most: ", "最大：") + model.sourceInversionTop) }
                SeriesChart(payload: series, names: ["observed", "predicted", "background"], language: L, context: ["observed"], dashed: ["background"],
                            onPrintFigure: model.availableFigureKinds.contains("footprints") ? { model.openPrintFigure(kind: "footprints") } : nil)
                if let p = model.sourceInversionPath { PathChip(path: p) }
            }
            if let t = model.sourceInversionTable { PreviewGrid(columns: t.columns, rows: t.preview, language: L) }
            if let r = model.sourceInversionRollingTable { Text(L.text("Rolling intensities", "滚动强度")).font(.caption.weight(.semibold)); PreviewGrid(columns: r.columns, rows: r.preview, language: L) }
        }
    }

    private var clusterCard: some View {
        Card(L.text("Air-mass clusters", "气团聚类"), subtitle: L.text("HYSPLIT back-trajectories grouped by where the air came from; a target can be summarised within each group.", "按气团来向对 HYSPLIT 后向轨迹分组；可汇总每组内的目标值。")) {
            FormRow(L.text("Trajectories", "轨迹文件")) {
                VStack(alignment: .leading, spacing: 8) {
                    TextField(L.text("A tdump file or a glob, e.g. /data/tdump_*", "单个 tdump 文件或通配符，如 /data/tdump_*"), text: $model.clusterTdumps).textFieldStyle(.plain).font(.callout.monospaced()).padding(8).well()
                    Button { if let p = chooseFile([.data]) { model.clusterTdumps = p } } label: { Label(L.text("Choose a tdump…", "选择 tdump 文件…"), systemImage: "doc.badge.plus") }.controlSize(.small)
                }
            }
            FormRow(L.text("Linkage", "连接方式"), help: L.text("Ward clusters tangent-plane km positions; the angle path clusters the mean direction of each step (Sirois–Bottenheim).", "Ward 聚类切平面千米位置；角度方式聚类各步的平均方向（Sirois–Bottenheim）。")) {
                HStack(spacing: 10) {
                    Segments(label: L.text("Linkage", "连接方式"), selection: $model.clusterMetric, options: [("euclidean", L.text("Ward (km)", "Ward（千米）")), ("angle", L.text("Angle", "角度"))])
                    if model.clusterMetric == "angle" { ToggleChip(L.text("Rust kernel", "Rust 内核"), isOn: $model.clusterUseRust, help: L.text("Needs the optional normet_rust extension; the result is identical.", "需要可选的 normet_rust 扩展；结果完全一致。")) }
                }
            }
            StepperRow(label: L.text("Clusters", "聚类数"), value: $model.clusterCount, range: 0...12, unit: model.clusterCount > 1 ? "" : L.text("auto (elbow)", "自动（肘部）"), help: L.text("0 takes the elbow of the total within-cluster variance.", "0 表示按组内总方差肘部自动选择。"))
            StepperRow(label: L.text("Shortest path", "最短路径"), value: $model.clusterMinHours, range: 0...720, step: 6, unit: model.clusterMinHours > 0 ? L.text("hours", "小时") : L.text("every path", "全部路径"), help: L.text("Trajectories reaching back less than this are dropped; 0 keeps every path.", "回溯短于该值的轨迹将被丢弃；0 保留全部路径。"))
            FormRow(L.text("Shape", "形状"), help: L.text("How each path is resampled and weighted: points per trajectory (0 keeps the shortest path's length), and height relative to horizontal km (0 ignores height). The site tags every endpoint for grouping.", "每条轨迹的重采样点数（0 取最短路径长度），以及高度相对水平千米的权重（0 忽略高度）。站点名为每个端点打标签。")) {
                HStack(spacing: 6) {
                    TextField(L.text("Site (optional)", "站点（可选）"), text: $model.clusterSite).textFieldStyle(.roundedBorder).frame(maxWidth: 130)
                    DialStepper(label: L.text("points", "点数"), value: $model.clusterPoints, range: 0...720, step: 12)
                    DialStepper(label: L.text("max", "最大"), value: $model.clusterMaxClusters, range: 0...24)
                    Caption(L.text("z-scale", "z 权重")); DecimalField(label: L.text("z-scale", "z 权重"), value: $model.clusterZScale)
                }
            }
            FormRow(L.text("Target summary", "目标汇总"), help: L.text("The open table's date and value columns matched to each trajectory's start; the tolerance names how far apart they may be, e.g. 30min or 1h.", "把打开表格的日期与数值列匹配到每条轨迹的起点；容差给出允许的时间差，如 30min 或 1h。")) {
                if model.tablePath != nil && !model.target.isEmpty {
                    VStack(alignment: .leading, spacing: 8) {
                        ToggleChip(L.text("Summarise \(model.target) within each cluster", "在各聚类内汇总 \(model.target)"), isOn: $model.clusterSummarise)
                        if model.clusterSummarise { HStack(spacing: 8) { TextField("date", text: $model.clusterDateCol); TextField("1h", text: $model.clusterTolerance) }.textFieldStyle(.roundedBorder).font(.callout.monospaced()).frame(maxWidth: 220) }
                    }
                } else { Pill(text: L.text("open a table to summarise its target", "打开表格后可汇总目标"), tone: .neutral) }
            }
            Rule()
            ActionRow(title: L.text("Cluster the trajectories", "对轨迹聚类"), symbol: Panel.transport.symbol, hint: model.clusterProblem?.0 ?? "", running: model.busy, disabled: !model.canCluster, task: model.runClusters)
        }
    }
}

struct TrajectoryClustersCard: View {
    @Bindable var model: AppModel
    let summary: ClusterSummaryPayload; let centroids: ClusterCentroidPayload?; let language: Language
    var body: some View {
        let shares = Dictionary(uniqueKeysWithValues: summary.rows.map { ($0.cluster, $0.freq) })
        Card(language.text("Air-mass clusters", "气团聚类"), subtitle: language.text("\(summary.totalTrajectories) trajectories in \(summary.rows.count) groups.", "\(summary.totalTrajectories) 条轨迹分为 \(summary.rows.count) 组。")) {
            if let c = centroids, !c.paths.isEmpty { ClusterCentroidChart(paths: c.paths, shares: shares) }
            Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 8) {
                GridRow {
                    Text(language.text("Cluster", "聚类")); Text(language.text("Share", "占比")).gridColumnAlignment(.trailing); Text(language.text("Distance", "距离")).gridColumnAlignment(.trailing)
                    Text(language.text("Inflow", "来流")).gridColumnAlignment(.trailing); Text(language.text("Height", "高度")).gridColumnAlignment(.trailing)
                    if summary.hasTarget { Text(language.text("Target mean", "目标均值")).gridColumnAlignment(.trailing) }
                }.font(.caption.weight(.semibold)).foregroundStyle(Theme.mutedText)
                Divider().gridCellUnsizedAxes(.horizontal)
                ForEach(summary.rows) { r in
                    GridRow {
                        Text("C\(r.cluster)").fontWeight(.medium).monospacedDigit()
                        Text(String(format: "%.0f %%", 100 * r.freq)).monospacedDigit().gridColumnAlignment(.trailing)
                        Text(fmtVal(r.distanceKm, "%.0f km")).monospacedDigit().gridColumnAlignment(.trailing)
                        Text(fmtVal(r.inflowDeg, "%.0f°")).monospacedDigit().gridColumnAlignment(.trailing)
                        Text(fmtVal(r.heightM, "%.0f m")).monospacedDigit().gridColumnAlignment(.trailing)
                        if summary.hasTarget { Text(fmtVal(r.targetMean, "%.2f")).monospacedDigit().gridColumnAlignment(.trailing) }
                    }
                }
            }
        } accessory: {
            PrintFigureButton(model: model, kind: "clusters")
        }
    }
}

struct ClusterCentroidChart: View {
    let paths: [ClusterPath]; let shares: [Int: Double]
    var body: some View {
        Chart {
            ForEach(paths) { path in
                ForEach(path.points) { LineMark(x: .value("longitude", $0.lon), y: .value("latitude", $0.lat), series: .value("cluster", path.cluster)).foregroundStyle(Theme.series1).lineStyle(StrokeStyle(lineWidth: 1.4, lineJoin: .round)) }
                if let o = path.points.last {
                    PointMark(x: .value("longitude", o.lon), y: .value("latitude", o.lat)).foregroundStyle(Theme.series1).symbolSize(20)
                        .annotation(position: .top, spacing: 2) { Text(shares[path.cluster].map { String(format: "C%d %.0f %%", path.cluster, 100 * $0) } ?? "C\(path.cluster)").font(.caption2.monospacedDigit()).foregroundStyle(Theme.mutedText) }
                }
            }
        }.standardChartAxes(xCount: 5, yCount: 5, showXGrid: true).frame(minHeight: 240).accessibilityLabel("mean back-trajectory of each air-mass cluster, longitude by latitude")
    }
}

struct DonutChart: View {
    let points: [SCMDonutPoint]
    var body: some View {
        Chart(points.filter { $0.att != nil }) { p in
            LineMark(x: .value("radius", p.radiusKm), y: .value("ATT", p.att ?? 0)).foregroundStyle(Theme.series1).lineStyle(StrokeStyle(lineWidth: 2))
            PointMark(x: .value("radius", p.radiusKm), y: .value("ATT", p.att ?? 0)).foregroundStyle(Theme.series1).symbolSize(28)
        }.standardChartAxes(xCount: 5, yCount: 5, showXGrid: true).frame(minHeight: 180).accessibilityLabel("effect estimate across donut-hole exclusion radii")
    }
}

struct HonestDiDChart: View {
    let points: [SCMHonestPoint]
    var body: some View {
        Chart {
            RuleMark(y: .value("zero", 0)).foregroundStyle(Theme.baseline).lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 3]))
            ForEach(points) { p in
                AreaMark(x: .value("M", p.m), yStart: .value("ci low", p.ciLow), yEnd: .value("ci high", p.ciHigh)).foregroundStyle(Theme.series1.opacity(0.12))
                LineMark(x: .value("M", p.m), y: .value("ci low", p.ciLow), series: .value("edge", "ci low")).foregroundStyle(Theme.series1).lineStyle(StrokeStyle(lineWidth: 1.5, lineJoin: .round))
                LineMark(x: .value("M", p.m), y: .value("ci high", p.ciHigh), series: .value("edge", "ci high")).foregroundStyle(Theme.series1).lineStyle(StrokeStyle(lineWidth: 1.5, lineJoin: .round))
                LineMark(x: .value("M", p.m), y: .value("id low", p.idLow), series: .value("edge", "id low")).foregroundStyle(Theme.series2).lineStyle(StrokeStyle(lineWidth: 1.4, dash: [4, 3]))
                LineMark(x: .value("M", p.m), y: .value("id high", p.idHigh), series: .value("edge", "id high")).foregroundStyle(Theme.series2).lineStyle(StrokeStyle(lineWidth: 1.4, dash: [4, 3]))
            }
        }.standardChartAxes(xCount: 5, yCount: 5, showXGrid: true).frame(minHeight: 180).accessibilityLabel("HonestDiD robust interval and identified set across M")
    }
}

struct StaggeredEventChart: View {
    let points: [StaggeredEventPoint]
    var body: some View {
        Chart {
            RuleMark(x: .value("cutoff", 0)).foregroundStyle(Theme.baseline).lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 3]))
            ForEach(points.filter { $0.ciLow != nil && $0.ciHigh != nil }) { AreaMark(x: .value("event", $0.eventTime), yStart: .value("ci low", $0.ciLow ?? 0), yEnd: .value("ci high", $0.ciHigh ?? 0)).foregroundStyle(Theme.series1.opacity(0.12)) }
            ForEach(points) { p in
                LineMark(x: .value("event", p.eventTime), y: .value("ATT", p.att)).foregroundStyle(Theme.series1).lineStyle(StrokeStyle(lineWidth: 2, lineJoin: .round))
                PointMark(x: .value("event", p.eventTime), y: .value("ATT", p.att)).foregroundStyle(Theme.series1).symbolSize(24)
            }
        }.standardChartAxes(xCount: 5, yCount: 5, showXGrid: true).frame(minHeight: 180).accessibilityLabel("staggered design event study with permutation band")
    }
}

// MARK: - Synthetic control

struct SCMPanel: View {
    @Bindable var model: AppModel
    private var L: Language { model.language }
    private static let estimators = ["ascm", "scm", "mlscm", "abadie", "did", "mcnnm", "robust", "sdid", "deweathered", "transport", "jepa", "bayes", "chronos"]
    var body: some View {
        Page {
            setupCard; preparePanelCard
            if let s = model.scmSeries {
                let names = s.drawable(["observed", "synthetic", "synthetic_low", "synthetic_high"], limit: 4)
                SeriesCard(title: L.text("Observed and synthetic", "观测与合成对照"), payload: s, names: names, language: L, context: [], dashed: Set(names).subtracting(["observed"]),
                           onPrintFigure: model.availableFigureKinds.contains("scm") ? { model.openPrintFigure(kind: "scm") } : nil)
            }
            placeboCard
            if let s = model.scmPlaceboSeries {
                SeriesCard(title: L.text("The effect against the placebo band", "效应与安慰剂区间"), payload: s, names: s.drawable(placeboDrawable, limit: 6), language: L, context: [], dashed: Set(placeboDrawable.dropFirst()),
                           onPrintFigure: model.availableFigureKinds.contains("scm-placebo") ? { model.openPrintFigure(kind: "scm-placebo") } : nil)
            }
            allUnitsCard; staggeredCard; inferenceCard; honestDiDCard; robustnessCard; similarityCard; screenCard; spatialCard; donutCard
            ReadingCard(title: L.text("The fit's diagnostics", "拟合诊断"), text: model.scmReadingText, language: L)
        }
    }

    private var setupCard: some View {
        Card(L.text("Synthetic control", "合成控制"), subtitle: L.text("One row per unit and timestamp. The counterfactual is built from donor units before the cutoff, and the effect is read after it.", "每行是一个单元与时间戳。反事实由断点前的供体构造，效应在断点后读取。")) {
            FormRow(L.text("Panel table", "面板表格")) {
                FilePickRow(language: L, path: model.panelPath, placeholder: L.text("Columns date, ID (unit), value (outcome)", "含 date、ID（单元）、value（结果）列")) { if let p = chooseFile([.commaSeparatedText]) { Task { await model.usePanel(p) } } }
            }
            TextRow(label: L.text("Treated unit", "处理单元"), placeholder: L.text("Unit name as in the table", "表中的单元名"), text: $model.treatedUnit, width: 260)
            FormRow(L.text("Cutoff date", "断点日期")) { TextField("YYYY-MM-DD", text: $model.cutoff).textFieldStyle(.roundedBorder).monospacedDigit().frame(maxWidth: 160) }
            ColumnMenuRow(label: L.text("Estimator", "估计量"),
                          help: L.text("The counterfactual engine: the augmented/robust SCM family, difference-in-differences, matrix completion, the deweathered, transport-adjusted and JEPA latent-space variants, the Bayesian simplex fit (posterior credible bands, needs pymc), or Chronos.", "反事实引擎：增强/稳健 SCM 族、双重差分、矩阵补全，去气象化、输运调整、JEPA 潜空间变体、贝叶斯单纯形拟合（后验可信区间，需要 pymc），或 Chronos。"),
                          selection: $model.scmBackend, columns: Self.estimators, width: 200)
            if model.scmBackend == "bayes" {
                StepperRow(label: L.text("Posterior draws", "后验抽样"), value: $model.scmBayesDraws, range: 100...10_000, step: 100, unit: L.text("per chain", "每条链"),
                           help: L.text("Draws per chain for the simplex fit. Each refit of the checks re-runs the sampler, which is why the placebo and batch cards stay off under this engine.", "单纯形拟合每条链的抽样数。各检查的重拟合都会重跑采样器，因此该引擎下安慰剂与批量卡片关闭。"))
            }
            TextRow(label: L.text("Donor pool", "供体池"), placeholder: L.text("All non-treated units", "所有非处理单元"), text: $model.scmDonors, help: L.text("Comma-separated donor units; empty uses every non-treated unit.", "逗号分隔的供体单元；留空使用所有非处理单元。"), width: 300)
            FormRow(L.text("Columns", "列名"), help: L.text("The panel's date, unit and outcome columns; empty keeps date, ID and value.", "面板的日期、单元与结果列；留空用 date、ID、value。")) {
                HStack(spacing: 8) {
                    TextField("date", text: $model.scmDateCol); TextField("ID", text: $model.scmUnitCol); TextField("value", text: $model.scmOutcomeCol)
                    TextField(L.text("lat", "纬度"), text: $model.scmLatCol).help(L.text("The panel's latitude column — the donor layout reads it.", "面板的纬度列——供体布局读取它。"))
                    TextField(L.text("lon", "经度"), text: $model.scmLonCol).help(L.text("The panel's longitude column — the donor layout reads it.", "面板的经度列——供体布局读取它。"))
                }.textFieldStyle(.roundedBorder).font(.callout.monospaced()).frame(maxWidth: 470)
            }
            if ["deweathered", "transport", "jepa"].contains(model.scmBackend) {
                TextRow(label: L.text("Covariates", "协变量"), placeholder: "ws, wd, temp, blh", text: $model.scmCovariates, help: L.text("The meteorological columns the staged deweathering or the JEPA donor ranking reads.", "分阶段去气象化或 JEPA 供体排序所用的气象列。"), width: 320)
            }
            if model.scmBackend == "deweathered" {
                FormRow(L.text("Stage 1", "第一阶段")) {
                    HStack(spacing: 10) {
                        Segments(label: L.text("Deweather method", "去气象方法"), selection: $model.scmDeweatherMethod, options: [("dml", "DML"), ("crossfit", "Cross-fit"), ("standard", "Standard")])
                        TextField(L.text("Resample variables", "重采样变量"), text: $model.scmResampleVars).textFieldStyle(.roundedBorder).frame(maxWidth: 200)
                    }
                }
            }
            if model.scmBackend == "transport" {
                TextRow(label: L.text("Exposure column", "暴露列"), placeholder: "exposure", text: $model.scmSpilloverColumn, help: L.text("The column carrying each donor's transport exposure F_j(t).", "携带各供体输运暴露 F_j(t) 的列。"), width: 240)
            }
            if model.scmBackend == "mlscm" {
                FormRow(L.text("AutoML", "AutoML"), help: L.text("ML-SCM learns the donor mapping with AutoML. FLAML searches LightGBM configurations; a zero budget keeps the engine's own. The placebo, All Units and uncertainty refits reuse these settings.", "ML-SCM 用 AutoML 学习供体映射。FLAML 搜索 LightGBM 配置；预算为零时沿用引擎默认。安慰剂、全部单元与不确定性重拟合共用这些设置。")) {
                    HStack(spacing: 10) {
                        Segments(label: L.text("AutoML backend", "AutoML 后端"), selection: $model.scmMLBackend, options: [("flaml", "FLAML"), ("lightgbm", "LightGBM")])
                        NumberStepper(label: L.text("Budget, iterations", "预算，迭代"), value: $model.scmMLBudget, range: 0...10_000, step: 50)
                        Caption(L.text(model.scmMLBudget > 0 ? "iterations" : "engine default", model.scmMLBudget > 0 ? "次迭代" : "引擎默认"))
                    }
                }
            }
            Rule()
            ActionRow(title: L.text("Fit the counterfactual", "拟合反事实"), symbol: Panel.scm.symbol, hint: missing, running: model.busy, disabled: !missing.isEmpty || model.busy, task: model.runSCM)
        }
    }

    private var placeboCard: some View {
        Card(L.text("Placebo test", "安慰剂检验"), subtitle: L.text("The true effect ranked against placebo refits — in space, each donor treated in turn; in time, earlier pseudo-cutoffs.", "把真实效应与安慰剂重拟合排序——空间上依次把各供体当作处理单元；时间上改用更早的伪截断。")) {
            FormRow(L.text("Placebo", "安慰剂"), help: L.text("In space, every donor is fitted as a pseudo-treated unit; in time, the fit is repeated at earlier pseudo-cutoffs before the real one.", "空间：把每个供体依次当作处理单元重新拟合；时间：在真实截断之前的多个伪截断处重复拟合。")) {
                HStack(spacing: 10) {
                    Segments(label: L.text("Placebo", "安慰剂"), selection: $model.scmPlaceboPlace, options: [("space", L.text("In space", "空间")), ("time", L.text("In time", "时间"))])
                    if model.scmPlaceboPlace == "time" {
                        NumberStepper(label: L.text("Every, days", "间隔，天"), value: $model.scmPlaceboEvery, range: 1...90); Caption(L.text("days", "天"))
                        NumberStepper(label: L.text("Min pre-period", "最短前期"), value: $model.scmPlaceboMinPre, range: 1...365); Caption(L.text("periods", "期"))
                    }
                }
            }
            ActionRow(title: L.text("Run the placebo", "运行安慰剂检验"), symbol: "shuffle", hint: placeboMissing, running: model.busy, disabled: model.scmPlaceboParams() == nil || model.busy, task: model.runSCMPlacebo)
            if model.scmPlaceboSeries != nil {
                TileGrid(minimum: 170) {
                    StatTile(label: L.text("Placebo p-value", "置换 p 值"), value: fmtVal(model.scmPlaceboP))
                    StatTile(label: L.text("Placebos", "安慰剂次数"), value: "\(model.scmPlaceboCount)")
                    if let ratio = model.scmRmspeRatio {
                        StatTile(label: L.text("RMSPE ratio", "RMSPE 比值"), value: String(format: "%.2f", ratio), detail: model.scmRmspeRank.map { L.text("rank \($0) of \(model.scmRmspeN + 1)", "排名 \($0) / \(model.scmRmspeN + 1)") } ?? "")
                        StatTile(label: L.text("Abadie p", "Abadie p 值"), value: fmtVal(model.scmRmspeP), detail: L.text("post/pre RMSPE, in space", "空间安慰剂的后/前 RMSPE"))
                    }
                }
            }
        }
    }

    private var staggeredCard: some View {
        Card(L.text("Staggered adoption", "交错采纳"), subtitle: L.text("Several treated units, each with its own cutoff: every unit is fitted against the units not yet treated, and the cross-unit permutation test pools them.", "多个处理单元，各有自己的断点：每个单元对尚未处理的单元拟合，再由跨单元置换检验汇总。")) {
            TextRow(label: L.text("Treated units", "处理单元"), placeholder: "T1, T2", text: $model.scmStaggeredTreated, help: L.text("Comma-separated treated units. Every other unit is a donor unless still untreated at the focal cutoff and admitted below.", "逗号分隔的处理单元。其余单元都是供体，除非在焦点断点仍未处理且下方允许纳入。"), width: 300)
            TextRow(label: L.text("Cutoffs", "断点"), placeholder: "T1=2020-01-01, T2=2021-03-01", text: $model.scmStaggeredCutoffs, help: L.text("One per treated unit: NAME=DATE pairs, or dates in the units' order when every unit has its own.", "每个处理单元一个：NAME=DATE 对，或按单元顺序排列的日期。"), width: 360)
            FormRow(L.text("Design", "设计"), help: L.text("The pool may include later-treated units while they are still untreated; the horizon counts panel periods after each cutoff (0 keeps every point).", "尚未处理的后续处理单元可进入供体池；视野按断点后的面板期计数（0 表示全部）。")) {
                Flow(spacing: 8) {
                    ToggleChip(L.text("Not-yet-treated donors", "尚未处理供体"), isOn: $model.scmStaggeredIncludeNYT, help: L.text("Admit units whose own cutoff is still in the future.", "允许自身断点尚在未来的单元入池。"))
                    NumberStepper(label: L.text("Horizon", "视野"), value: $model.scmStaggeredHorizon, range: 0...1_000)
                    Picker(L.text("Engine", "引擎"), selection: $model.scmStaggeredBackend) { ForEach(AppModel.scmStaggeredBackends, id: \.self) { Text($0).tag($0) } }.pickerStyle(.menu).labelsHidden().frame(maxWidth: 130, alignment: .leading)
                }
            }
            ActionRow(title: L.text("Fit the staggered design", "拟合交错设计"), symbol: "person.3.sequence", hint: model.scmStaggeredParams() == nil ? L.text("Name the treated units and their cutoffs", "请填写处理单元及其断点") : "",
                      running: model.busy, disabled: model.scmStaggeredParams() == nil || model.busy, task: model.runSCMStaggered)
            if !model.scmStaggeredPoints.isEmpty {
                StaggeredEventChart(points: model.scmStaggeredPoints)
                TileGrid(minimum: 170) {
                    StatTile(label: L.text("Treated units", "处理单元"), value: "\(model.scmStaggeredUnits)")
                    StatTile(label: L.text("Pooled effect", "合并效应"), value: fmtVal(model.scmStaggeredEffect, "%+.3f"))
                    StatTile(label: L.text("Permutation p", "置换 p 值"), value: fmtVal(model.scmStaggeredP))
                    StatTile(label: L.text("Median effect", "中位效应"), value: fmtVal(model.scmStaggeredMedian, "%+.3f"))
                }
                if let p = model.scmStaggeredEventsPath { PathChip(path: p, revealLabel: L.text("Show in Finder", "在访达中显示")) }
                if let t = model.scmStaggeredTable { PreviewGrid(columns: t.columns, rows: t.preview, language: L) }
            }
        }
    }

    private var inferenceCard: some View {
        Card(L.text("Inference", "推断"), subtitle: L.text("The effect's own interval, and how far the bands move when the donor pool is resampled.", "效应自身的区间，以及重采样供体池时区间带的移动幅度。")) {
            FormRow(L.text("HAC interval", "HAC 区间"), help: L.text("The average post-cutoff effect with a Newey-West standard error. The permutation count sets only the p-value floor.", "截断后平均效应，并用 Newey-West 标准误。置换次数只决定 p 值的下限。")) {
                HStack(spacing: 10) {
                    NumberStepper(label: L.text("Permutations", "置换次数"), value: $model.scmConformalPerm, range: 100...100_000, step: 100); Caption(L.text("permutations", "次"))
                    ToggleChip(L.text("Refit at each null", "逐零效应重拟合"), isOn: $model.scmConformalRefit, help: L.text("Re-estimate the synthetic control at every candidate null effect (the full conformal method) instead of holding the fitted weights. Slower, and needs the panel.", "对每个候选零效应重新估计合成控制（完整共形方法），而不是沿用已拟合权重。更慢，且需要面板。"))
                }
            }
            ActionRow(title: L.text("Conformal interval", "共形区间"), symbol: "function",
                      hint: model.scmPath == nil ? L.text("Fit the counterfactual first", "请先拟合反事实") : (model.scmConformalRefit && model.scmBackend == "bayes" ? L.text("Refit mode re-runs the sampler every null; turn it off", "重拟合模式会逐零重跑采样器；请关闭") : ""),
                      running: model.busy, disabled: model.scmConformalParams() == nil || model.busy, task: model.runSCMConformal)
            if let att = model.scmConformalATT {
                TileGrid(minimum: 170) {
                    StatTile(label: "ATT", value: String(format: "%+.3f", att))
                    StatTile(label: L.text("95 % interval", "95% 区间"), value: Self.intervalText(model.scmConformalLow, model.scmConformalHigh), detail: model.scmConformalRefit ? L.text("refit at each null", "逐零效应重拟合") : L.text("fitted weights", "已拟合权重"))
                    StatTile(label: L.text("p-value", "p 值"), value: model.scmConformalP.map { $0 < 0.001 ? "< 0.001" : String(format: "%.3f", $0) } ?? "—", detail: L.text("\(model.scmConformalPost) post-cutoff points", "\(model.scmConformalPost) 个截断后点"))
                }
            }
            ActionRow(title: L.text("Event study", "事件研究"), symbol: "chart.xyaxis.line", hint: model.scmPath == nil ? L.text("Fit the counterfactual first", "请先拟合反事实") : "",
                      running: model.busy, disabled: model.scmEventStudyParams() == nil || model.busy, task: model.runSCMEventStudy)
            if let s = model.scmEventStudySeries, s.columns["effect"] != nil {
                SeriesChart(payload: s, names: ["effect"], language: L, context: [],
                            onPrintFigure: model.availableFigureKinds.contains("scm-event-study") ? { model.openPrintFigure(kind: "scm-event-study") } : nil)
                HStack(spacing: 8) { PathChip(path: s.path, revealLabel: L.text("Show in Finder", "在访达中显示")); Caption(L.text("\(model.scmEventStudyPre) pre-period, \(model.scmEventStudyPost) post-period points", "前期 \(model.scmEventStudyPre) 点、后期 \(model.scmEventStudyPost) 点")) }
            }
            Rule()
            DecimalRow(label: L.text("Pre-trend level", "前期趋势水平"), value: $model.scmPretrendAlpha, unit: L.text("significance level", "显著水平"), help: L.text("The fit-checks slope test runs at this significance level; Qt's spin box allows 0.001 to 0.5.", "拟合检查的斜率检验按此显著水平运行；Qt 的输入框允许 0.001 至 0.5。"))
            ActionRow(title: L.text("Pre-trend test", "前期趋势检验"), symbol: "checkmark.seal", hint: model.scmPath == nil ? L.text("Fit the counterfactual first", "请先拟合反事实") : "",
                      running: model.busy, disabled: model.scmPretrendParams() == nil || model.busy, task: model.runSCMPretrend)
            if !model.scmPretrendVerdict.isEmpty {
                Text(model.scmPretrendVerdict).font(.callout).textSelection(.enabled)
                let drift = fmtVal(model.scmPretrendDrift, "%.2f")
                Caption(L.text("\(model.scmPretrendN) pre-period points; RMSPE drift \(drift)", "前期 \(model.scmPretrendN) 点；RMSPE 漂移 \(drift)"))
            }
            Rule()
            FormRow(L.text("Bands", "区间带"), help: L.text("Jackknife refits once per donor; bootstrap draws donor subsamples B times.", "刀切法对每个供体各重拟合一次；自助法抽取 B 次供体子样本。")) {
                HStack(spacing: 10) {
                    Segments(label: L.text("Bands", "区间带"), selection: $model.scmUncertaintyMethod, options: [("jackknife", "Jackknife"), ("bootstrap", "Bootstrap")])
                    if model.scmUncertaintyMethod == "bootstrap" { NumberStepper(label: L.text("Resamples", "重采样"), value: $model.scmUncertaintyB, range: 20...2_000, step: 10); Caption(L.text("resamples", "次")) }
                }
            }
            ActionRow(title: L.text("Uncertainty bands", "不确定性区间带"), symbol: "waveform.path.ecg", hint: placeboMissing, running: model.busy, disabled: model.scmUncertaintyParams() == nil || model.busy, task: model.runSCMUncertainty)
            if model.scmUncertaintyPct != nil {
                HStack(spacing: 8) {
                    Spacer(minLength: 0)
                    PrintFigureButton(model: model, kind: "scm-uncertainty")
                }
                TileGrid(minimum: 170) {
                    StatTile(label: "ATT", value: fmtVal(model.scmUncertaintyATT, "%+.3f"))
                    StatTile(label: L.text("Bands exclude zero", "区间带不含零"), value: fmtVal(model.scmUncertaintyPct, "%.0f%%"), detail: L.text("\(model.scmUncertaintyPost) post-cutoff points", "\(model.scmUncertaintyPost) 个截断后点"))
                }
            }
        }
    }

    private var honestDiDCard: some View {
        Card(L.text("Trend-sensitivity bounds", "趋势敏感性界限"), subtitle: L.text("Rambachan–Roth bounds: the departure magnitude M the estimated effect tolerates before zero enters its robust interval, so a conclusion resting on exact parallel trends can be read as fragile or firm.", "Rambachan–Roth 界限：估计效应在零进入稳健区间前可容忍的偏离幅度 M；依赖严格平行趋势的结论由此可判为脆弱或稳健。")) {
            SegmentRow(label: L.text("Restriction", "约束类"), help: L.text("Relative magnitude bounds post-period first differences by M times the largest pre-period difference; level magnitude bounds level biases; smoothness bounds second differences, the class most plausible for a drifting trend.", "相对幅度以 M 倍最大前期一阶差分约束后期一阶差分；水平幅度约束水平偏差；平滑度约束二阶差分，最适合漂移趋势。"),
                       selection: $model.scmHonestMethod, options: [("relative_magnitude", L.text("Relative", "相对")), ("level_magnitude", L.text("Level", "水平")), ("smoothness", L.text("Smooth", "平滑"))])
            FormRow(L.text("Grid", "网格"), help: L.text("The robust interval's level, how many post-cutoff points to read (0 keeps every point), and optional comma-separated M values; empty uses the restriction class's own scale.", "稳健区间的置信水平、读取多少个截断后点（0 表示全部），以及可选的逗号分隔 M 值；留空用约束类自带的尺度。")) {
                HStack(spacing: 10) {
                    DecimalField(label: L.text("CI level", "置信水平"), value: $model.scmHonestCI)
                    NumberStepper(label: L.text("Horizon", "视野"), value: $model.scmHonestHorizon, range: 0...1_000)
                    TextField(L.text("M grid, e.g. 0,0.5,1", "M 网格，如 0,0.5,1"), text: $model.scmHonestGrid).textFieldStyle(.roundedBorder).frame(maxWidth: 180)
                }
            }
            ActionRow(title: L.text("Bound the trend sensitivity", "计算趋势敏感性界限"), symbol: "arrow.up.and.down.and.arrow.left.and.right", hint: model.scmPath == nil ? L.text("Fit the counterfactual first", "请先拟合反事实") : "",
                      running: model.busy, disabled: model.scmHonestParams() == nil || model.busy, task: model.runSCMHonestDiD)
            if !model.scmHonestPoints.isEmpty {
                HonestDiDChart(points: model.scmHonestPoints)
                TileGrid(minimum: 170) {
                    StatTile(label: "ATT", value: fmtVal(model.scmHonestATT, "%+.3f"))
                    StatTile(label: L.text("HAC standard error", "HAC 标准误"), value: fmtVal(model.scmHonestSE))
                    StatTile(label: L.text("Breakdown M (robust CI)", "崩溃 M（稳健区间）"), value: fmtVal(model.scmHonestBreakdownM, "%.3g"))
                    StatTile(label: L.text("Breakdown M (identified set)", "崩溃 M（识别集）"), value: fmtVal(model.scmHonestBreakdownMID, "%.3g"))
                }
                let ref = fmtVal(model.scmHonestReference, "%.3g")
                Caption(L.text("\(model.scmHonestPre) pre-period, \(model.scmHonestPost) post-period points; M is measured against a pre-period scale of \(ref).", "前期 \(model.scmHonestPre) 点、后期 \(model.scmHonestPost) 点；M 以前期尺度 \(ref) 计量。"))
                if let p = model.scmHonestPath { PathChip(path: p, revealLabel: L.text("Show in Finder", "在访达中显示")) }
                if let t = model.scmHonestTable { PreviewGrid(columns: t.columns, rows: t.preview, language: L) }
            }
        } accessory: {
            if !model.scmHonestPoints.isEmpty { PrintFigureButton(model: model, kind: "honest-did") }
        }
    }

    private var robustnessCard: some View {
        Card(L.text("Donor robustness", "供体稳健性"), subtitle: L.text("Each donor held out in turn: weight drift and the effect shift the pool carries.", "依次留出每个供体：其余权重的漂移与效应偏移。")) {
            ActionRow(title: L.text("Leave one donor out", "留一供体"), symbol: "person.crop.circle.badge.minus", hint: placeboMissing, running: model.busy, disabled: model.scmLooParams() == nil || model.busy, task: model.runSCMLoo)
            if let t = model.scmLooTable { PreviewGrid(columns: t.columns, rows: t.preview, language: L) }
        }
    }

    private var preparePanelCard: some View {
        Card(L.text("Panel preparation", "面板预处理"), subtitle: L.text("Screens donors by coverage, resamples onto a regular grid and interpolates the small gaps (split at the cutoff), so a ragged panel still has a dense pre-period.", "按覆盖率筛选供体，重采样到规则网格并插值小缺口（在断点处分段），让残缺面板仍有稠密的断点前段。")) {
            DecimalRow(label: L.text("Smallest coverage", "最小覆盖率"), value: $model.scmPrepareMinCoverage, help: L.text("A donor must have at least this fraction of non-missing readings in both the pre- and post-cutoff windows; the treated unit is always kept.", "供体在断点前、后两段都须达到该非缺失比例；处理单元始终保留。"))
            FormRow(L.text("Grid frequency", "网格频率"), help: L.text("The dense grid's pandas offset alias, as prepare_panel takes it (D, W, h, ...).", "稠密网格的 pandas 偏移别名，与 prepare_panel 一致（D、W、h 等）。")) {
                TextField("D", text: $model.scmPrepareFreq).textFieldStyle(.roundedBorder).monospacedDigit().frame(maxWidth: 100)
            }
            ActionRow(title: L.text("Prepare the panel", "预处理面板"), symbol: "square.grid.3x3", hint: model.scmPrepareParams() == nil ? missing : "", running: model.busy, disabled: model.scmPrepareParams() == nil || model.busy, task: model.runSCMPREPARE)
            if let t = model.scmPreparedTable {
                HStack(spacing: 12) {
                    Caption(L.text("\(model.scmPreparedUnits) units · \(model.scmPreparedRowsPerUnit) rows/unit", "\(model.scmPreparedUnits) 个单元 · 每单元 \(model.scmPreparedRowsPerUnit) 行"))
                    Caption(model.scmPreparedDonorRatio.map { String(format: L.text("donor ratio %.2f", "供体比 %.2f"), $0) } ?? "—")
                    Button(L.text("Use as the panel", "用作面板")) { model.usePreparedPanel() }.disabled(model.scmPreparedPath == nil || model.busy)
                }
                PreviewGrid(columns: t.columns, rows: t.preview, language: L)
            }
        }
    }

    private var screenCard: some View {
        Card(L.text("Donor screen", "供体筛选"), subtitle: L.text("Drops donors inside the minimum distance, beyond the maximum distance or in excluded compass sectors — the pool the counterfactual may borrow from.", "剔除过近、过远或位于被排除罗盘扇区的供体——反事实可借用的池。")) {
            FormRow(L.text("Distance window", "距离窗口"), help: L.text("Minimum and maximum great-circle distance in km; an empty field keeps that bound open.", "最小与最大大圆距离（公里）；留空则该边界不限。")) {
                HStack(spacing: 8) { TextField(L.text("min km", "最小 km"), text: $model.scmScreenMinKm); TextField(L.text("max km", "最大 km"), text: $model.scmScreenMaxKm) }.textFieldStyle(.roundedBorder).monospacedDigit().frame(maxWidth: 220)
            }
            FormRow(L.text("Excluded sectors", "排除扇区"), help: L.text("Comma-separated compass sectors (N, NE, E, …); the sector count labels them, 8 gives the compass names.", "逗号分隔的罗盘扇区（N、NE、E……）；扇区数量决定标签，8 使用罗盘名称。")) {
                HStack(spacing: 10) { TextField("N, NE", text: $model.scmScreenSectors).textFieldStyle(.roundedBorder).frame(maxWidth: 140); NumberStepper(label: L.text("Sectors", "扇区数"), value: $model.scmScreenNSectors, range: 4...16) }
            }
            ActionRow(title: L.text("Screen the donor pool", "筛选供体池"), symbol: "line.3.horizontal.decrease.circle",
                      hint: model.scmScreenParams() == nil ? (model.scmLatCol.isEmpty || model.scmLonCol.isEmpty ? L.text("Name the panel's latitude and longitude columns first", "请先填写面板的纬度与经度列") : missing) : "",
                      running: model.busy, disabled: model.scmScreenParams() == nil || model.busy, task: model.runSCMSCREEN)
            if let t = model.scmScreenTable {
                HStack(spacing: 12) {
                    Caption(L.text("Kept \(model.scmScreenKept.count) · dropped \(model.scmScreenDropped.count)", "保留 \(model.scmScreenKept.count) · 剔除 \(model.scmScreenDropped.count)"))
                    Button(L.text("Use kept as donors", "保留项用作供体")) { model.useScreenedDonors() }.disabled(model.scmScreenKept.isEmpty || model.busy)
                }
                PreviewGrid(columns: t.columns, rows: t.preview, language: L)
            }
        }
    }

    private var similarityCard: some View {
        Card(L.text("Donor similarity", "供体相似度"), subtitle: L.text("Units ranked by how their pre-cutoff dynamics resemble the treated unit's — Chronos embeddings, or the deweathered JEPA latent dynamics read off the meteorological covariates.", "按截断前动态与处理单元的相似度排序——Chronos 嵌入，或从气象协变量读取的去气象化 JEPA 潜动态。")) {
            SegmentRow(label: L.text("Rank by", "排序依据"), help: L.text("Embeddings compare the pre-period series directly; the JEPA ranking fits latent dynamics on the meteorological covariates, so it needs the covariates field below the donor pool.", "嵌入直接比较截断前序列；JEPA 排序在气象协变量上拟合潜动态，因此需要供体池下方的协变量字段。"),
                       selection: $model.scmSimilarityMethod, options: [("embedding", L.text("Embeddings", "嵌入")), ("jepa", "JEPA")])
            let simHint = model.scmSimilarityMethod == "jepa" && model.scmCovariates.trimmingCharacters(in: .whitespaces).isEmpty ? L.text("Name the meteorological covariates first", "请先填写气象协变量") : placeboMissing
            ActionRow(title: L.text("Rank the units", "排序所有单元"), symbol: "square.stack.3d.up", hint: simHint, running: model.busy, disabled: model.scmSimilarityParams() == nil || model.busy, task: model.runSCMSimilarity)
            if let t = model.scmSimilarityTable {
                HStack(spacing: 10) {
                    NumberStepper(label: L.text("Keep the top", "保留前"), value: $model.scmSimilarityKeep, range: 1...500); Caption(L.text("most similar", "个最相似"))
                    Button(L.text("Use as donors", "用作供体")) { model.useSimilarDonors() }.disabled(model.scmSimilarityUnits.isEmpty || model.busy)
                }
                PreviewGrid(columns: t.columns, rows: t.preview, language: L)
            }
        }
    }

    private var donutCard: some View {
        Card(L.text("Donut-hole sensitivity", "甜甜圈敏感性"), subtitle: L.text("Refits the estimator after dropping donors inside each exclusion radius (km) — does the effect survive without its nearest neighbours?", "按每个排除半径（公里）剔除近邻供体后重拟合——效应在失去最近邻后是否仍然成立？")) {
            FormRow(L.text("Exclusion radii", "排除半径"), help: L.text("Comma-separated kilometres; 0 keeps the full pool. An empty line takes 0, 25, 50, 100.", "逗号分隔的公里数；0 表示保留全部供体。留空使用 0、25、50、100。")) {
                TextField("0,25,50,100", text: $model.scmDonutRadii).textFieldStyle(.roundedBorder).monospacedDigit().frame(maxWidth: 200)
            }
            StepperRow(label: L.text("Smallest pool", "最小池规模"), value: $model.scmDonutMinDonors, range: 1...50, help: L.text("A specification whose excluded pool falls below this many donors reports no fit.", "剔除后供体数少于此值的规格不给出拟合。"))
            let dHint = !AppModel.scmDonutBackends.contains(model.scmBackend) ? L.text("Switch the estimator: each radius refits it", "请换用其他估计量：每个半径都要重拟合") : (model.scmLatCol.isEmpty || model.scmLonCol.isEmpty ? L.text("Name the panel's latitude and longitude columns first", "请先填写面板的纬度与经度列") : placeboMissing)
            ActionRow(title: L.text("Refit across the radii", "跨半径重拟合"), symbol: "circle.dashed", hint: model.scmDonutParams() == nil ? dHint : "", running: model.busy, disabled: model.scmDonutParams() == nil || model.busy, task: model.runSCMDONUT)
            if model.scmDonutPoints.contains(where: { $0.att != nil }) { DonutChart(points: model.scmDonutPoints) }
            if let t = model.scmDonutTable { PreviewGrid(columns: t.columns, rows: t.preview, language: L) }
        }
    }

    private var spatialCard: some View {
        Card(L.text("Donor layout", "供体布局"), subtitle: L.text("Each donor placed by great-circle distance and bearing from the treated unit — where the counterfactual is borrowed from.", "按与处理单元的大圆距离和方位角放置每个供体——反事实从哪里借来。")) {
            ActionRow(title: L.text("Show the layout", "显示布局"), symbol: "location.north.line", hint: model.scmSpatialParams() == nil ? L.text("Name the panel's latitude and longitude columns first", "请先填写面板的纬度与经度列") : "",
                      running: model.busy, disabled: model.scmSpatialParams() == nil || model.busy, task: model.runSCMSpatial)
            if let t = model.scmSpatialTable {
                TileGrid(minimum: 170) {
                    StatTile(label: L.text("Placed", "已定位"), value: "\(model.scmSpatialPlaced) / \(model.scmSpatialPlaced + model.scmSpatialMissing)")
                    StatTile(label: L.text("Pool centroid", "池质心"), value: fmtVal(model.scmSpatialOffsetKm, "%.0f km"), detail: model.scmSpatialBearing.map { String(format: L.text("%.0f° from north", "北偏 %.0f°"), $0) } ?? "")
                    StatTile(label: L.text("Compass coverage", "罗盘覆盖"), value: fmtVal(model.scmSpatialFraction, "%.0f%%", scale: 100))
                }
                PreviewGrid(columns: t.columns, rows: t.preview, language: L)
            }
        }
    }

    private var allUnitsCard: some View {
        Card(L.text("All units", "所有单元"), subtitle: L.text("Every unit fitted in turn as the treated unit — the true effect ranked against the pseudo-effects.", "依次把每个单元当作处理单元拟合——把真实效应与伪效应排序。")) {
            ActionRow(title: L.text("Fit every unit", "拟合所有单元"), symbol: "list.number", hint: placeboMissing, running: model.busy, disabled: model.scmAllParams() == nil || model.busy, task: model.runSCMAll)
            if let t = model.scmAllTable {
                TileGrid(minimum: 170) {
                    StatTile(label: L.text("Pseudo-p", "伪 p 值"), value: fmtVal(model.scmAllPseudoP))
                    StatTile(label: L.text("Rank", "排名"), value: model.scmAllRank.map { "\($0) / \(model.scmAllUnits)" } ?? "—")
                }
                PreviewGrid(columns: t.columns, rows: t.preview, language: L)
            }
        }
    }

    private static func intervalText(_ lo: Double?, _ hi: Double?) -> String { guard let lo, let hi else { return "—" }; return String(format: "%+.3f to %+.3f", lo, hi) }
    private var placeboDrawable: [String] { model.scmPlaceboPlace == "time" ? ["effect", "p10", "p90", "lower", "upper"] : ["effect", "mean", "p10", "p90", "lower", "upper"] }
    private var placeboMissing: String { model.scmBackend == "bayes" ? L.text("Switch the estimator: the Bayesian fit bands itself", "请换用其他估计量：贝叶斯拟合自带区间") : missing }
    private var missing: String {
        if model.panelPath == nil { return L.text("Choose a panel table", "请选择面板表格") }
        if model.treatedUnit.isEmpty { return L.text("Name the treated unit", "请填写处理单元") }
        return model.cutoff.isEmpty ? L.text("Give the cutoff date", "请填写断点日期") : ""
    }
}
