import Foundation
import Testing

@testable import Normet

@Suite("palette, chart lookup, and launch flags")
struct UXAndChartTests {
    @Test func palette_search_prefers_prefix_and_matches_bilingual_terms() {
        let cmds = [
            PaletteCommand(id: "a", title: "世界模型", altTitle: "World model", detail: "模型") { _ in },
            PaletteCommand(id: "b", title: "归一化", altTitle: "Normalise", detail: "工作流") { _ in },
            PaletteCommand(id: "c", title: "事件", altTitle: "Events", detail: "世界事件") { _ in },
        ]
        #expect(PaletteSearch.matches(cmds, query: "world").map(\.id) == ["a"])
        #expect(PaletteSearch.matches(cmds, query: "归一化").map(\.id) == ["b"])
        // Both "世界模型" (title prefix match) and "事件" (detail match) contain "世界",
        // and title prefix ranks first.
        #expect(PaletteSearch.matches(cmds, query: "世界").map(\.id) == ["a", "c"])
    }

    @Test @MainActor func the_palette_offers_the_new_finished_step_actions() {
        let model = AppModel()
        let ids = Set(PaletteCatalog.commands(model).map(\.id))
        // The QA/QC screen, lag diagnosis, trajectory clustering and print
        // figure are reachable from ⌘K, not only from their cards.
        #expect(
            ids.isSuperset(of: [
                "act-screen", "act-lag", "act-cluster", "act-figure", "act-export",
                "act-export-table",
            ]))
    }

    @Test @MainActor func the_palette_greys_the_commands_their_page_cannot_run() {
        let model = AppModel()
        let fresh = PaletteCatalog.commands(model)
        // An empty window lists the fit steps but greys them; opening a table
        // and the assistant actions are live without any input.
        #expect(fresh.first { $0.id == "act-train" }?.enabled == false)
        #expect(fresh.first { $0.id == "act-normalise" }?.enabled == false)
        #expect(fresh.first { $0.id == "act-export" }?.enabled == false)
        #expect(fresh.first { $0.id == "act-export-table" }?.enabled == false)
        #expect(fresh.first { $0.id == "act-open" }?.enabled == true)
        #expect(fresh.first { $0.id == "act-assistant" }?.enabled == true)
        // A table alone arms its export; a result export still waits for a result.
        model.tablePath = "/tmp/normet-palette-test.csv"
        let loaded = PaletteCatalog.commands(model)
        #expect(loaded.first { $0.id == "act-export-table" }?.enabled == true)
        #expect(loaded.first { $0.id == "act-export" }?.enabled == false)
    }

    @Test @MainActor func preview_grid_sorts_numbers_text_and_blanks() {
        let rows: [[String: JSONValue]] = [
            ["x": .string("b"), "n": .int(2)],
            ["x": .string("a"), "n": .double(10.5)],
            ["x": .null],
            ["x": .string("c"), "n": .int(1)],
        ]
        // Numbers order by value, not by their digits as text.
        #expect(
            PreviewGrid.ordered(rows, column: "n", ascending: true)
                .map { CellText.format($0["n"]) } == ["1", "2", "10.5", "—"])
        // A blank stays last whichever way the sort runs, as Finder keeps it.
        #expect(
            PreviewGrid.ordered(rows, column: "n", ascending: false)
                .map { CellText.format($0["n"]) } == ["10.5", "2", "1", "—"])
        #expect(
            PreviewGrid.ordered(rows, column: "x", ascending: true)
                .map { CellText.format($0["x"]) } == ["a", "b", "c", "—"])
    }

    @Test func chart_lookup_clamps_indices_and_formats_iso_readout() throws {
        let raw = try JSONDecoder().decode(
            JSONValue.self,
            from: Data(
                """
                {"path":"/tmp/n.csv","rows":3,"shown":3,
                 "x":["2023-01-01T00:00:00","2023-01-01T01:00:00","2023-01-01T02:00:00"],
                 "columns":{"observed":[10.5,20.0,30.25],"normalised":[12.0,18.5,25.0]}}
                """.utf8
            )
        )
        let payload = try #require(SeriesPayload(raw))
        #expect(SeriesChartLookup.nearestIndex(to: -4.2, count: 3) == 0)
        #expect(SeriesChartLookup.nearestIndex(to: 1.4, count: 3) == 1)
        #expect(SeriesChartLookup.nearestIndex(to: 99.0, count: 3) == 2)
        #expect(SeriesChartLookup.nearestIndex(to: .nan, count: 3) == nil)
        #expect(SeriesChartLookup.xLabel(payload, at: 1) == "2023-01-01 01:00")
        let readout = SeriesChartLookup.readout(payload, names: ["observed", "normalised"], at: 1)
        #expect(readout.contains("2023-01-01 01:00"))
        #expect(readout.contains("observed: 20"))
        #expect(readout.contains("normalised: 18.5"))
    }

    @Test func launch_options_parses_selftest_and_panel_flags() {
        let opts = LaunchOptions(arguments: [
            "Normet", "--panel", "worldModel", "--selftest", "/tmp/repo",
        ])
        #expect(opts.panel == .worldModel)
        #expect(opts.selftest)
        #expect(opts.selftestRepo == "/tmp/repo")

        let noRepo = LaunchOptions(arguments: ["Normet", "--selftest"])
        #expect(noRepo.selftest)
        #expect(noRepo.selftestRepo == nil)
    }

    @Test func file_drop_extension_filter_accepts_tabular_formats_only() {
        #expect(NormetFileActions.isSupportedDropURL(URL(fileURLWithPath: "/tmp/a.csv")))
        #expect(NormetFileActions.isSupportedDropURL(URL(fileURLWithPath: "/tmp/a.PARQUET")))
        #expect(!NormetFileActions.isSupportedDropURL(URL(fileURLWithPath: "/tmp/a.png")))
        #expect(!NormetFileActions.isSupportedDropURL(URL(string: "https://example.com/a.csv")!))
    }

    @Test func chart_resolution_aggregates_hourly_series_to_daily_and_monthly() {
        var xs: [String] = []
        var vals: [Double?] = []
        // 3 days x 24 hours = 72 hourly points across two months
        let dates = ["2024-01-30", "2024-01-31", "2024-02-01"]
        for (dIdx, day) in dates.enumerated() {
            for h in 0..<24 {
                xs.append(String(format: "%@T%02d:00:00", day, h))
                vals.append(Double((dIdx + 1) * 10))
            }
        }
        let payload = SeriesPayload(path: "/tmp/h.csv", rows: 72, shown: 72, x: xs, columns: ["observed": vals])
        #expect(SeriesChartLookup.supportsResolution(payload))

        let daily = SeriesChartLookup.aggregate(payload, names: ["observed"], resolution: .daily)
        #expect(daily.x == dates)
        #expect(daily.columns["observed"] == [10.0, 20.0, 30.0])

        let monthly = SeriesChartLookup.aggregate(payload, names: ["observed"], resolution: .monthly)
        #expect(monthly.x == ["2024-01", "2024-02"])
        #expect(monthly.columns["observed"] == [15.0, 30.0])

        let zoomed = payload.rows(["observed"], range: 24...47)
        #expect(zoomed.count == 24)
        #expect(zoomed.first?.value == 20.0)
    }

    @Test @MainActor func workbench_pipeline_stepping_and_status_tracking() {
        let model = AppModel()
        #expect(model.panel == .overview)
        #expect(!model.activePanelSupportsSplit)
        #expect(model.suggestedNextPanel == .data)

        model.stepWorkflow(by: 1)
        #expect(model.panel == .data)
        #expect(model.activePanelSupportsSplit)

        model.stepWorkflow(by: 1)
        #expect(model.panel == .model)

        model.stepWorkflow(by: -1)
        #expect(model.panel == .data)

        model.completed.insert("normalise")
        #expect(model.stepState(for: .normalise) == .done)
        #expect(model.workspaceState(for: .workbench) == .done)

        // Switching workspaces remembers the last active sub-tab per workspace (cume parity).
        model.selectWorkspace(.workbench)
        #expect(model.panel == .model)
        model.panel = .decompose
        model.selectWorkspace(.data)
        #expect(model.panel == .data)
        model.selectWorkspace(.workbench)
        #expect(model.panel == .decompose)
    }

    @Test func publication_chemical_formulas_and_gap_breaking() {
        #expect(ChemicalFormula.format("PM2.5") == "PM₂.₅")
        #expect(ChemicalFormula.format("NO2") == "NO₂")
        #expect(ChemicalFormula.format("SO42-") == "SO₄²⁻")
        #expect(ChemicalFormula.format("O3") == "O₃")
        #expect(ChemicalFormula.format("Hourly NO2 (µg/m³)") == "Hourly NO₂ (µg/m³)")
        // Compound identifiers stay intact rather than partially mutated.
        #expect(ChemicalFormula.format("no2_obs") == "no2_obs")

        let payload = SeriesPayload(
            path: "/tmp/gaps.csv", rows: 5, shown: 5,
            x: ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
            columns: ["NO2": [10.0, 12.0, nil, 15.0, 18.0]]
        )
        let rows = payload.rows(["NO2"])
        #expect(rows.count == 4)
        #expect(rows[0].segment == 0 && rows[1].segment == 0)
        #expect(rows[2].segment == 1 && rows[3].segment == 1)
        #expect(rows[0].seriesKey != rows[2].seriesKey)
    }

    @Test @MainActor func publication_print_studio_context_and_base_params() {
        let model = AppModel()
        model.tablePath = "/tmp/my1.csv"
        model.target = "no2"
        model.cycleColumn = "no2"
        model.polarValue = "no2"
        model.polarWindDirection = "wd"
        model.polarWindSpeed = "ws"
        model.panel = .data
        model.dataSubTab = "cycles"
        #expect(model.defaultPrintFigureKind == "cycles")

        model.dataSubTab = "wind"
        #expect(model.defaultPrintFigureKind == "roses")

        model.openPrintFigure(kind: "polar")
        #expect(model.printFigureRequest == PrintFigureRequest(kind: "polar"))

        let params = model.printFigureBaseParams(for: "polar")
        #expect(params?["input"] == .string("/tmp/my1.csv"))
        #expect(params?["kind"] == .string("polar"))
        #expect(params?["value_col"] == .string("no2"))
        #expect(params?["wd_col"] == .string("wd"))
        #expect(params?["ws_col"] == .string("ws"))
    }

    @Test @MainActor func training_cpu_cores_options_and_legacy_decode() throws {
        // Legacy sessions without `cores` decode cleanly to 0 (auto).
        let legacy = try JSONDecoder().decode(SplitSettings.self, from: Data(#"{"method":"ts","trainFraction":0.8,"seed":42}"#.utf8))
        #expect(legacy.cores == 0)
        #expect(legacy.method == "ts")

        let model = AppModel()
        #expect(model.split.cores == 0)
        #expect(model.trainingIsDefault)
        #expect(!model.fitSettings.options.contains("--n-cores"))
        #expect(!model.fitSettings.cvOptions.contains("--n-cores"))

        model.split.cores = 4
        #expect(!model.trainingIsDefault)
        let opts = model.fitSettings.options
        let idx = try #require(opts.firstIndex(of: "--n-cores"))
        #expect(opts[idx + 1] == "4")
        let cvOpts = model.fitSettings.cvOptions
        let cvIdx = try #require(cvOpts.firstIndex(of: "--n-cores"))
        #expect(cvOpts[cvIdx + 1] == "4")
        #expect(model.fitSettings.summary(.english).contains("4 cores"))

        // World model ignores --n-cores.
        model.backend = FitSettings.worldModel
        #expect(!model.fitSettings.options.contains("--n-cores"))

        model.backend = "lightgbm"
        model.restoreTrainingDefaults()
        #expect(model.split.cores == 0)
        #expect(model.trainingIsDefault)
    }

    @Test func pdp_xaxis_formatting_handles_unix_dates_calendar_and_magnitudes() {
        #expect(PDPChartFormat.xTick(1_585_699_200, variable: "date_unix", domain: 1_577_836_800...1_598_918_400) == "2020-04")
        #expect(PDPChartFormat.xTick(1.0, variable: "weekday", domain: 1.0...7.0) == "Mon")
        #expect(PDPChartFormat.xTick(7.0, variable: "weekday", domain: 1.0...7.0) == "Sun")
        #expect(PDPChartFormat.xTick(180.0, variable: "wd", domain: 0.0...360.0) == "180°")
        #expect(PDPChartFormat.xTick(101_000.0, variable: "atmos_pres", domain: 98_000.0...103_000.0) == "101k")
        #expect(PDPChartFormat.xTick(2_000_000.0, variable: "ssrd", domain: 0.0...3_000_000.0) == "2M")
    }
}
