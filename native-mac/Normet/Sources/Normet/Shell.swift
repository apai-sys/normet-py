import SwiftUI

// MARK: - Root

struct RootView: View {
    @Bindable var model: AppModel
    @State private var dropTargeted = false
    private var L: Language { model.language }

    var body: some View {
        NavigationSplitView {
            Sidebar(model: model).navigationSplitViewColumnWidth(min: 188, ideal: 204, max: 248)
        } detail: {
            DetailColumn(model: model)
                .navigationTitle((model.panel ?? .overview).title(L))
                .navigationSubtitle(model.table.map { ($0.source as NSString).lastPathComponent } ?? "")
                .frame(minWidth: 560, minHeight: 520)
        }
        .foregroundStyle(Theme.text).tint(Theme.accent)
        .inspector(isPresented: $model.showAssistant) {
            AssistantView(model: model).inspectorColumnWidth(min: 300, ideal: 360, max: 680)
        }
        .onChange(of: model.showAssistant) { _, shown in
            guard shown, let w = NSApp.keyWindow ?? NSApp.mainWindow else { return }
            // Mirror cume: on very compact windows (< 1220pt), auto-tuck the left parameter rail
            // so the center results canvas keeps generous room beside the AI inspector.
            if w.frame.width < 1220, model.activePanelSupportsSplit, model.showControlsRail {
                withAnimation(.easeInOut(duration: 0.16)) { model.showControlsRail = false }
            }
            guard w.frame.width < 1185 else { return }
            var f = w.frame; f.size.width = 1185; w.setFrame(f, display: true, animate: true)
        }
        .sheet(isPresented: $model.showPalette) { CommandPalette(model: model) }
        .sheet(item: $model.printFigureRequest) { req in PrintFigureView(model: model, initialKind: req.kind) }
        .toolbar {
            ToolbarItemGroup(placement: .primaryAction) {
                Menu {
                    Button { NormetFileActions.openDialog(model) } label: { Label(L.text("Open a table…", "打开表格…"), systemImage: "folder") }
                    if !model.examples.isEmpty {
                        Divider()
                        ForEach(model.examples) { ex in Button(ex.title) { Task { await model.load(example: ex.key) } } }
                    }
                } label: { Label(L.text("Data", "数据"), systemImage: "folder") }
                    .help(L.text("Open a table or bundled example (⌘O)", "打开数据表或内置示例（⌘O）"))
                if model.busy {
                    Button { Task { await model.cancelJob() } } label: {
                        Label(L.text("Stop", "停止"), systemImage: "stop.circle.fill").foregroundStyle(Theme.critical)
                    }.help(L.text("Cancel running job (⌘.)", "取消当前运行中的任务（⌘.）"))
                } else if let run = model.currentPanelRunInfo {
                    Button { Task { await model.runCurrentPanel() } } label: {
                        Label(run.title, systemImage: "play.fill")
                    }
                    .disabled(!run.enabled)
                    .help("\(run.title) (⌘↩)")
                }
                if !model.availableFigureKinds.isEmpty || model.currentResultPath != nil || model.tablePath != nil {
                    Menu {
                        Button {
                            model.openPrintFigure()
                        } label: {
                            Label(L.text("Publication figure… (⇧⌘P)", "导出出版级图件… (⇧⌘P)"), systemImage: "printer")
                        }
                        .disabled(model.availableFigureKinds.isEmpty)
                        Divider()
                        Button {
                            NormetFileActions.exportResultDialog(model)
                        } label: {
                            Label(L.text("Export current result… (⌘E)", "导出当前结果… (⌘E)"), systemImage: "doc.badge.arrow.up")
                        }
                        .disabled(model.currentResultPath == nil)
                        Button {
                            NormetFileActions.exportTableDialog(model)
                        } label: {
                            Label(L.text("Export working table…", "导出工作表格…"), systemImage: "tablecells")
                        }
                        .disabled(model.tablePath == nil)
                    } label: {
                        Label(L.text("Export", "导出"), systemImage: "square.and.arrow.up")
                    }
                    .help(L.text("Export publication figure (⇧⌘P) or data table (⌘E)", "导出出版级图件（⇧⌘P）或结果数据表（⌘E）"))
                }
                Button { model.showPalette = true } label: { Label(L.text("Command Palette…", "命令面板…"), systemImage: "magnifyingglass") }
                    .help(L.text("Command Palette (⌘K)", "命令面板（⌘K）"))
                Button { model.showAssistant.toggle() } label: { Label(L.text("AI assistant", "AI 助手"), systemImage: "sidebar.right") }
                    .help(model.showAssistant ? L.text("Hide the AI assistant (⌥⌘A)", "隐藏 AI 助手（⌥⌘A）") : L.text("Show the AI assistant (⌥⌘A)", "显示 AI 助手（⌥⌘A）"))
            }
        }
        .dropDestination(for: URL.self) { urls, _ in
            guard let first = urls.first(where: { NormetFileActions.isSupportedDropURL($0) }) else { return false }
            Task { await model.load(path: first.path) }; return true
        } isTargeted: { dropTargeted = $0 }
        .overlay { if dropTargeted { DropOverlay(language: L) } }
    }
}

struct DetailColumn: View {
    @Bindable var model: AppModel
    var body: some View {
        VStack(spacing: 0) {
            if (model.panel ?? .overview) != .assistant,
               model.activeWorkspace.panels.count > 1 || model.activePanelSupportsSplit {
                WorkspaceTabBar(model: model)
            }
            if let error = model.errorText {
                Notice(model.language.text("Something went wrong", "出错了"), message: error, tone: .critical,
                       closeLabel: model.language.text("Dismiss", "关闭"), onClose: { model.errorText = nil })
                    .padding(.horizontal, Theme.pagePadding).padding(.top, 12)
            }
            if let job = model.job, JobCard.shows(job, model: model) {
                JobCard(model: model, job: job).padding(.horizontal, Theme.pagePadding).padding(.top, 12)
            }
            PanelHost(model: model, panel: model.panel ?? .overview)
            StatusBar(model: model)
        }.background(Theme.canvas)
    }
}

/// Top horizontal workspace tab strip (1:1 parity with cume's `WorkspaceTabStrip`):
/// displays ONLY the sub-tabs belonging to the active sidebar workspace, eliminating duplication.
struct WorkspaceTabBar: View {
    @Bindable var model: AppModel
    private var L: Language { model.language }

    var body: some View {
        let tabs = model.activeWorkspace.panels
        VStack(spacing: 0) {
            HStack(spacing: 6) {
                if model.activePanelSupportsSplit {
                    Button {
                        withAnimation(.easeInOut(duration: 0.16)) { model.showControlsRail.toggle() }
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: model.showControlsRail ? "sidebar.left" : "sidebar.squares.left")
                                .font(.system(size: 11, weight: .medium))
                            Text(model.showControlsRail ? L.text("Parameters", "参数栏") : L.text("Show params", "展开参数"))
                                .font(.caption.weight(.medium)).lineLimit(1)
                        }
                        .foregroundStyle(model.showControlsRail ? Theme.text : Theme.mutedText)
                        .padding(.horizontal, 8).padding(.vertical, 4)
                        .background(model.showControlsRail ? Theme.accentWash : Theme.inset, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                        .overlay { RoundedRectangle(cornerRadius: 6, style: .continuous).strokeBorder(Theme.hairline, lineWidth: 0.75) }
                    }
                    .buttonStyle(.plain)
                    .help(model.showControlsRail ? L.text("Collapse parameter rail (⌘B)", "收起参数栏（⌘B）") : L.text("Expand parameter rail (⌘B)", "展开参数栏（⌘B）"))

                    if tabs.count > 1 {
                        Rectangle().fill(Theme.hairline).frame(width: 1, height: 16).padding(.horizontal, 2)
                    }
                }

                if tabs.count > 1 {
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 3) {
                            ForEach(tabs) { step in
                                let selected = (model.panel ?? .overview) == step
                                let state = model.stepState(for: step)
                                Button {
                                    model.lastPanelByWorkspace[step.workspace] = step
                                    model.panel = step
                                } label: {
                                    HStack(spacing: 5) {
                                        Image(systemName: step.symbol)
                                            .font(.system(size: 10.5))
                                            .foregroundStyle(selected ? Theme.accent : Theme.mutedText)
                                        Text(step.title(L))
                                            .font(.caption.weight(selected ? .semibold : .medium))
                                            .foregroundStyle(selected ? Theme.text : Theme.mutedText)
                                            .lineLimit(1)
                                        stepIndicator(state)
                                    }
                                    .padding(.horizontal, 8).padding(.vertical, 4)
                                    .background(selected ? Theme.accentWash : Color.clear, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                                    .overlay {
                                        if selected {
                                            RoundedRectangle(cornerRadius: 6, style: .continuous).strokeBorder(Theme.hairline, lineWidth: 0.75)
                                        }
                                    }
                                    .contentShape(Rectangle())
                                }
                                .buttonStyle(.plain)
                                .help(stepHelp(step, state: state))
                                .accessibilityAddTraits(selected ? .isSelected : [])
                            }
                        }
                    }
                } else {
                    Spacer(minLength: 0)
                }
            }
            .padding(.horizontal, 12).padding(.vertical, 6)
            .background(Theme.card)
            Rule()
        }
    }

    @ViewBuilder private func stepIndicator(_ state: PipelineStepState) -> some View {
        switch state {
        case .running:
            ProgressView().controlSize(.mini).scaleEffect(0.6).frame(width: 7, height: 7)
        case .done:
            Circle().fill(Theme.good).frame(width: 5.5, height: 5.5)
        case .stale:
            Circle().fill(Theme.warning).frame(width: 5.5, height: 5.5)
        case .idle:
            EmptyView()
        }
    }

    private func stepHelp(_ step: Panel, state: PipelineStepState) -> String {
        let key = step.shortcutNumber.map { " (⌘\($0))" } ?? ""
        let st: String = switch state {
        case .done: L.text("done", "已完成")
        case .stale: L.text("out of date — rerun recommended", "已过期，建议重新运行")
        case .running: L.text("running…", "运行中…")
        case .idle: L.text("not run yet", "尚未运行")
        }
        return "\(step.title(L))\(key) — \(st)"
    }
}

struct PanelHost: View {
    @Bindable var model: AppModel
    let panel: Panel
    var body: some View {
        switch panel {
        case .overview: OverviewPanel(model: model); case .data: DataPanel(model: model)
        case .model: ModelPanel(model: model); case .normalise: NormalisePanel(model: model)
        case .decompose: DecomposePanel(model: model); case .trend: TrendPanel(model: model)
        case .events: EventsPanel(model: model); case .worldModel: WorldModelPanel(model: model)
        case .rolling: RollingPanel(model: model); case .pdp: PDPPanel(model: model)
        case .uncertainty: UncertaintyPanel(model: model); case .scm: SCMPanel(model: model)
        case .benchmark: BenchmarkPanel(model: model); case .polar: PolarPanel(model: model)
        case .report: ReportPanel(model: model); case .network: NetworkPanel(model: model)
        case .transport: TransportPanel(model: model); case .dataStudio: DataStudioPanel(model: model)
        case .assistant: AssistantView(model: model); case .jobs: JobsPanel(model: model)
        case .methods: MethodsPanel(model: model); case .settings: SettingsPanel(model: model)
        }
    }
}

// MARK: - Sidebar (1:1 parity with cume: 5 primary workspaces + Jobs & Settings)

struct Sidebar: View {
    @Bindable var model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            VStack(alignment: .leading, spacing: 2) {
                Text(model.language.text("Workflow", "分析工作流"))
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(Theme.mutedText)
                    .padding(.horizontal, 10)
                    .padding(.top, 8)
                    .padding(.bottom, 4)

                ForEach(Workspace.primary) { workspace in
                    SidebarWorkspaceRow(
                        workspace: workspace,
                        title: workspace.title(model.language),
                        selected: model.activeWorkspace == workspace,
                        state: model.workspaceState(for: workspace),
                        busyJobs: false
                    ) {
                        model.selectWorkspace(workspace)
                    }
                }

                Rule()
                    .padding(.horizontal, 10)
                    .padding(.vertical, 8)

                ForEach(Workspace.utility) { workspace in
                    SidebarWorkspaceRow(
                        workspace: workspace,
                        title: workspace.title(model.language),
                        selected: model.activeWorkspace == workspace,
                        state: model.workspaceState(for: workspace),
                        busyJobs: workspace == .jobs && model.busy
                    ) {
                        model.selectWorkspace(workspace)
                    }
                }
            }
            .padding(.horizontal, 8)

            Spacer(minLength: 8)

            VStack(alignment: .leading, spacing: 6) {
                Rule()
                tableCard.padding(.horizontal, 10).padding(.top, 4)
            }
            .padding(.bottom, 10)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(Theme.sidebar.ignoresSafeArea())
    }

    @ViewBuilder private var tableCard: some View {
        let shape = RoundedRectangle(cornerRadius: 8, style: .continuous)
        Group {
            if let table = model.table {
                Button { model.panel = .data } label: {
                    HStack(spacing: 8) {
                        Image(systemName: "tablecells.fill").font(.system(size: 12)).foregroundStyle(Theme.accent)
                            .frame(width: 24, height: 24).background(Theme.accentWash, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                        VStack(alignment: .leading, spacing: 2) {
                            Text((table.source as NSString).lastPathComponent).font(.callout.weight(.medium)).foregroundStyle(Theme.text).lineLimit(1).truncationMode(.middle)
                            Text(model.language.text("\(table.rows.formatted()) rows", "\(table.rows.formatted()) 行") + (model.target.isEmpty ? "" : " · \(model.target)"))
                                .font(.caption2).monospacedDigit().foregroundStyle(Theme.mutedText).lineLimit(1)
                        }.frame(maxWidth: .infinity, alignment: .leading)
                    }.padding(.horizontal, 8).padding(.vertical, 7).contentShape(Rectangle())
                }
                .buttonStyle(.plain).help(table.source)
                .contextMenu { if let p = model.tablePath { Button(model.language.text("Show in Finder", "在访达中显示")) { revealInFinder(p) } } }
            } else {
                HStack(spacing: 6) {
                    Image(systemName: "tablecells").font(.caption).foregroundStyle(Theme.mutedText)
                    Text(model.language.text("No table open", "尚未打开表格")).font(.caption).foregroundStyle(Theme.mutedText)
                    Spacer(minLength: 0)
                }.padding(.horizontal, 9).padding(.vertical, 7)
            }
        }
        .background(Theme.inset, in: shape)
        .overlay { shape.strokeBorder(Theme.hairline, lineWidth: 0.75).allowsHitTesting(false) }
    }
}

private struct SidebarWorkspaceRow: View {
    let workspace: Workspace
    let title: String
    let selected: Bool
    let state: PipelineStepState
    let busyJobs: Bool
    let action: () -> Void
    @State private var hovering = false

    var body: some View {
        let shape = RoundedRectangle(cornerRadius: Theme.controlRadius, style: .continuous)
        Button(action: action) {
            HStack(spacing: 8) {
                Image(systemName: workspace.symbol)
                    .font(.system(size: 13, weight: selected ? .semibold : .regular))
                    .foregroundStyle(selected ? Theme.accent : Theme.mutedText)
                    .frame(width: 18, alignment: .center)
                Text(title)
                    .font(.callout.weight(selected ? .semibold : .regular))
                    .foregroundStyle(selected ? Theme.text : Theme.text.opacity(0.88))
                    .lineLimit(1)
                Spacer(minLength: 4)
                if busyJobs || state == .running {
                    ProgressView().controlSize(.mini).scaleEffect(0.65).frame(width: 8, height: 8)
                } else if state == .done && workspace != .overview {
                    Circle().fill(Theme.good).frame(width: 6, height: 6)
                } else if state == .stale {
                    Circle().fill(Theme.warning).frame(width: 6, height: 6)
                }
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 6.5)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(selected ? Theme.accentWash : (hovering ? Theme.hover : Color.clear), in: shape)
            .overlay {
                if selected {
                    shape.strokeBorder(Theme.hairline, lineWidth: 0.75)
                }
            }
            .contentShape(shape)
        }
        .buttonStyle(.plain)
        .onHover { hovering = $0 }
        .accessibilityAddTraits(selected ? .isSelected : [])
        .id(workspace)
    }
}

// MARK: - Status & job card

struct StatusBar: View {
    @Bindable var model: AppModel
    private var L: Language { model.language }
    var body: some View {
        VStack(spacing: 0) {
            Rule()
            HStack(spacing: 10) {
                if model.connecting {
                    ProgressView().controlSize(.mini); Text(L.text("Connecting…", "连接中…"))
                } else if let info = model.info {
                    Label { Text(L.text("Engine ", "引擎 ") + "normet \(info.version)").foregroundStyle(.secondary) }
                        icon: { Image(systemName: "checkmark.circle.fill").foregroundStyle(Theme.good) }
                } else {
                    Button { Task { await model.connect() } } label: { Label(L.text("Reconnect", "重新连接"), systemImage: "arrow.clockwise") }.buttonStyle(.link)
                }
                Spacer(minLength: 8)
                if let job = model.job, model.busy {
                    ProgressView().controlSize(.mini)
                    Text("\(job.label) · \(DurationText.short(job.elapsed))").monospacedDigit().lineLimit(1).help(job.command)
                    Button(L.text("Cancel", "取消")) { Task { await model.cancelJob() } }.controlSize(.small)
                } else {
                    if let job = model.job {
                        Label { Text("\(job.label) · \(DurationText.short(job.elapsed))").monospacedDigit().lineLimit(1) }
                            icon: { Image(systemName: Tone(jobState: job.state).symbol).foregroundStyle(Tone(jobState: job.state).color) }
                            .foregroundStyle(.secondary).help(job.command)
                        Text("·").foregroundStyle(.tertiary)
                    }
                    Text(L.text("\(model.coreCompletedCount)/7 steps", "已完成 \(model.coreCompletedCount)/7 步"))
                        .monospacedDigit().foregroundStyle(Theme.mutedText)
                    if let next = model.suggestedNextPanel, next != (model.panel ?? .overview) {
                        Button { model.panel = next } label: {
                            HStack(spacing: 3) {
                                Text(L.text("Next: \(next.title(L))", "下一步：\(next.title(L))"))
                                Image(systemName: "arrow.right").font(.system(size: 9, weight: .semibold))
                            }
                            .foregroundStyle(Theme.text)
                            .padding(.horizontal, 7).padding(.vertical, 2)
                            .background(Theme.card, in: Capsule())
                            .overlay { Capsule().strokeBorder(Theme.hairline, lineWidth: 0.75) }
                        }.buttonStyle(.plain)
                    }
                    Button { model.askAssistant(model.contextualAssistantPrompt()) } label: {
                        HStack(spacing: 3) {
                            Image(systemName: "sparkles").font(.system(size: 9.5))
                            Text(L.text("Ask AI", "问 AI"))
                        }
                        .foregroundStyle(Theme.mutedText)
                        .padding(.horizontal, 7).padding(.vertical, 2)
                        .background(Theme.inset, in: Capsule())
                        .overlay { Capsule().strokeBorder(Theme.hairline, lineWidth: 0.75) }
                    }.buttonStyle(.plain).help(L.text("Ask the AI assistant about this panel (⇧⌘A)", "就此面板询问 AI 助手（⇧⌘A）"))
                }
            }.font(.caption).padding(.horizontal, Theme.pagePadding).frame(minHeight: 30)
        }.background(Theme.sidebar)
    }
}

enum DurationText {
    static func short(_ seconds: Double?) -> String {
        guard let seconds, seconds.isFinite, seconds >= 0 else { return "—" }
        let whole = Int(seconds.rounded())
        if whole < 60 { return "\(whole) s" }
        if whole < 3600 { return String(format: "%d min %02d s", whole / 60, whole % 60) }
        return String(format: "%d h %02d min", whole / 3600, (whole % 3600) / 60)
    }
}

struct JobCard: View {
    @Bindable var model: AppModel
    let job: JobStatus

    @MainActor static func shows(_ job: JobStatus, model: AppModel) -> Bool {
        guard (model.panel ?? .overview) != .jobs else { return false }
        return model.busy || (job.state == "failed" && model.dismissedJobID != job.id)
    }

    var body: some View {
        let failed = job.state == "failed", L = model.language
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 12) {
                if failed { IconTile(symbol: "xmark.octagon.fill", size: 32, color: Theme.critical) }
                else {
                    ProgressView().controlSize(.small).frame(width: 32, height: 32)
                        .background(Theme.accentWash, in: RoundedRectangle(cornerRadius: 9, style: .continuous))
                }
                VStack(alignment: .leading, spacing: 2) {
                    Text(failed ? L.text("\(job.label) failed", "\(job.label) 失败") : L.text("Running \(job.label)", "正在运行 \(job.label)")).fontWeight(.semibold)
                    Text(job.command).font(.caption.monospaced()).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle).help(job.command)
                }
                Spacer(minLength: 8)
                Text(DurationText.short(job.elapsed)).font(.callout.monospacedDigit()).foregroundStyle(.secondary)
                if failed {
                    Button(L.text("Show folder", "打开目录")) { revealInFinder(job.folder) }
                    Button { model.dismissedJobID = job.id } label: { Image(systemName: "xmark") }
                        .buttonStyle(.borderless).helpAndLabel(L.text("Dismiss", "关闭"))
                } else { Button(L.text("Cancel", "取消")) { Task { await model.cancelJob() } } }
            }
            if !failed { ProgressView().progressViewStyle(.linear) }
            let tail = job.tail.trimmingCharacters(in: .whitespacesAndNewlines)
            if failed && !tail.isEmpty { MonoBlock(text: tail, maxHeight: 150, wraps: true) }
            else if !tail.isEmpty, let last = tail.split(separator: "\n").last {
                Text(String(last)).font(.caption.monospaced()).foregroundStyle(.secondary).lineLimit(1).truncationMode(.tail)
            }
        }.padding(12).surface()
    }
}

struct DropOverlay: View {
    let language: Language
    var body: some View {
        ZStack {
            RoundedRectangle(cornerRadius: Theme.cardRadius).fill(Theme.accentWash)
            RoundedRectangle(cornerRadius: Theme.cardRadius).strokeBorder(Theme.accent, style: StrokeStyle(lineWidth: 2, dash: [6]))
            VStack(spacing: 10) {
                IconTile(symbol: "arrow.down.doc", size: 56)
                Text(language.text("Drop a table to open it", "拖放表格即可打开")).font(.title3.weight(.semibold))
            }.padding(24).surface()
        }.padding(8).allowsHitTesting(false)
    }
}
