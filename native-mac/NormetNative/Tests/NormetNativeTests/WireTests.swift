import Foundation
import Testing

@testable import NormetNative

/// The wire vocabulary: a key renamed or a shape changed silently is a panel that
/// shows nothing, so these pin what the bridge's JSON decodes into.
@Suite("wire models")
struct WireTests {
    private func value(_ text: String) throws -> JSONValue {
        try JSONDecoder().decode(JSONValue.self, from: Data(text.utf8))
    }

    @Test func a_job_decodes_its_state_and_files() throws {
        let raw = try value("""
        {"id":"20261128-101010-ab12","state":"done","label":"do-all","command":"normet do-all x",
         "elapsed":12.5,"folder":"/tmp/j","files":["/tmp/j/normalised.csv"],"tail":""}
        """)
        let job = try #require(JobStatus(raw))
        #expect(job.state == "done")
        #expect(job.isFinished)
        #expect(job.outputPath == "/tmp/j/normalised.csv")
        #expect(job.elapsed == 12.5)
    }

    @Test func a_job_of_unknown_length_shows_a_dash_not_zero() throws {
        let raw = try value(#"{"id":"20261128-101010-ab12","state":"unknown","elapsed":null}"#)
        let job = try #require(JobStatus(raw))
        #expect(job.elapsed == nil)
        #expect(DurationText.short(job.elapsed) == "—")
    }

    @Test func a_table_summary_reads_roles_and_span() throws {
        let raw = try value("""
        {"source":"example:my1","rows":5793,"columns":["date","NO2","ws"],
         "span":["2020-01-01T00:00:00","2020-08-31T23:00:00"],
         "fields":[{"name":"date","numeric":false,"role":"time","missing":0},
                   {"name":"NO2","numeric":true,"role":"target","missing":3,"min":1.0,"max":90.0},
                   {"name":"ws","numeric":true,"role":"met","missing":0,"min":0.3,"max":12.0}],
         "preview":[]}
        """)
        let table = try #require(TableSummary(raw))
        #expect(table.rows == 5793)
        #expect(table.targetFields.map(\.name) == ["NO2"])
        #expect(table.metFields.map(\.name) == ["ws"])
        #expect(table.start?.prefix(10) == "2020-01-01")
    }

    @Test func a_series_is_drawn_by_file_index_with_gaps_kept() throws {
        let raw = try value("""
        {"path":"/tmp/n.csv","rows":4,"shown":4,"x":["","","",""],
         "columns":{"observed":[1.0,null,3.0,4.0],"normalised":[1.0,2.0,null,4.0]}}
        """)
        let series = try #require(SeriesPayload(raw))
        let rows = series.rows(["observed", "normalised"])
        #expect(rows.count == 6)
        // The gap is a missing point, not a shortened index: the last point keeps
        // its own position.
        #expect(rows.filter { $0.series == "observed" }.last?.index == 3)
        #expect(rows.filter { $0.series == "normalised" }.count == 3)
    }

    @Test func drawable_prefers_the_named_columns_and_falls_back() throws {
        let raw = try value("""
        {"path":"/tmp/n.csv","rows":2,"shown":2,"x":["a","b"],
         "columns":{"emi_total":[1.0,2.0],"observed":[1.0,2.0]}}
        """)
        let series = try #require(SeriesPayload(raw))
        #expect(series.drawable(["normalised", "observed"]) == ["observed"])
        #expect(SeriesPayload(raw)?.drawable([]).isEmpty == false)
    }

    @Test func optional_arguments_encode_null_for_the_engine_default() {
        #expect(JSONValue.optional(String?.none) == .null)
        #expect(JSONValue.optional(String?.some("x")) == .string("x"))
        #expect(JSONValue.optional(Int?.none) == .null)
    }
}
