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
}
