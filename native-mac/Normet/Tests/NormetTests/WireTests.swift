import Foundation
import Testing

@testable import Normet

/// The wire vocabulary: a key renamed or a shape changed silently is a panel that
/// shows nothing, so these pin what the bridge's JSON decodes into.
@Suite("wire models")
struct WireTests {
    private func value(_ text: String) throws -> JSONValue {
        try JSONDecoder().decode(JSONValue.self, from: Data(text.utf8))
    }

    @Test func an_ask_stream_progress_line_decodes_as_an_event_object() throws {
        // The surviving ask_stream RPC writes a tool/model turn as an object beside
        // its stream number; typing `event` as String dropped the whole line.
        let line = #"{"event":{"type":"tool","name":"inspect_data","args":{}},"stream":7}"#
        let env = try #require(BridgeClient.envelope(from: line))
        #expect(env.stream == 7)
        #expect(env.event?.objectValue?["type"]?.stringValue == "tool")
        #expect(env.event?.objectValue?["name"]?.stringValue == "inspect_data")
    }

    @Test func an_assistant_push_still_decodes_as_a_string_event() throws {
        let line = #"{"event":"assistant","session_id":"s1"}"#
        let env = try #require(BridgeClient.envelope(from: line))
        #expect(env.event?.stringValue == "assistant")
        #expect(env.event?.objectValue == nil)
        #expect(env.sessionID == "s1")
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

    @Test func cycles_and_statistics_decode_their_arrays() throws {
        let raw = try value("""
        {"cycles":[{"cycle":"hour","label":"Hour of day","x":["0","1"],
          "series":[{"name":"NO2","mean":[1.0,null],"low":[0.5,null],"high":[1.5,null]}]}]}
        """)
        let first = try #require(raw["cycles"]?.arrayValue?.first)
        let profile = try #require(CycleProfile(first))
        #expect(profile.cycle == "hour" && profile.x == ["0", "1"])
        #expect(profile.series.first?.mean[0] == 1.0)
        #expect(profile.series.first?.mean[1] == nil)

        let stats = try value("""
        {"name":"NO2","values":3,"missing_pct":25.0,"numeric":true,
         "mean":3.7,"sd":1.0,"min":1.0,"q25":1.5,"median":2.0,"q75":5.0,"max":8.0}
        """)
        let column = try #require(ColumnStats(stats))
        #expect(column.median == 2.0 && column.missingPct == 25.0)
        #expect(column.mean == 3.7 && column.maximum == 8.0)
    }

    @Test func a_calibration_payload_keeps_the_bins_and_their_spread() throws {
        let raw = try value("""
        {"path":"/tmp/calibration.csv","rows":120,"bias_max":0.42,
         "points":[{"x":1.5,"y":1.8,"low":0.4,"high":3.2,"n":40,"bias":0.3,"rmse":1.1},
                   {"x":4.5,"y":4.0,"low":2.1,"high":6.0,"n":80,"bias":-0.5,"rmse":1.4}]}
        """)
        let payload = try #require(CalibrationPayload(raw))
        #expect(payload.path == "/tmp/calibration.csv")
        #expect(payload.rows == 120 && payload.biasMax == 0.42)
        #expect(payload.points.map(\.n) == [40, 80])
        #expect(payload.points[1].low == 2.1 && payload.points[1].high == 6.0)
        #expect(payload.points[0].bias == 0.3 && payload.points[1].bias == -0.5)
    }

    @Test func a_donut_point_reads_its_radius_pool_and_att() throws {
        let raw = try value("""
        {"spec":"donut>=25km","radius_km":25,"att":-2.6,"n_donors":2,"n_dropped":1}
        """)
        let point = try #require(SCMDonutPoint(raw))
        #expect(point.spec == "donut>=25km" && point.radiusKm == 25)
        #expect(point.att == -2.6)
        #expect(point.nDonors == 2 && point.nDropped == 1)

        // A specification whose pool fell below the floor reports no ATT.
        let skipped = try value("""
        {"spec":"donut>=100km","radius_km":100,"att":null,"n_donors":1,"n_dropped":2}
        """)
        let missing = try #require(SCMDonutPoint(skipped))
        #expect(missing.att == nil && missing.nDropped == 2)

        // A row without its spec cannot be placed on the axis.
        #expect(SCMDonutPoint(try value(#"{"radius_km":25}"#)) == nil)
    }

    @Test func an_honest_point_reads_its_sensitivity_row() throws {
        let raw = try value("""
        {"M":0.5,"id_low":-3.2,"id_high":-2.8,"ci_low":-3.4,"ci_high":-2.6,"contains_zero_id":false,"contains_zero_ci":false}
        """)
        let point = try #require(SCMHonestPoint(raw))
        #expect(point.m == 0.5)
        #expect(point.idLow == -3.2 && point.idHigh == -2.8)
        #expect(point.ciLow == -3.4 && point.ciHigh == -2.6)
        #expect(!point.containsZeroID && !point.containsZeroCI)

        // A row without M cannot be placed on the axis.
        #expect(SCMHonestPoint(try value(#"{"ci_low":-3.4}"#)) == nil)
    }

    @Test func a_staggered_point_reads_its_event_row() throws {
        let raw = try value("""
        {"event_time":0,"att":-2.0,"ci_low":-2.4,"ci_high":-1.6,"p_value":0.02,"n_units":2}
        """)
        let point = try #require(StaggeredEventPoint(raw))
        #expect(point.eventTime == 0 && point.att == -2.0)
        #expect(point.ciLow == -2.4 && point.ciHigh == -1.6)
        #expect(point.pValue == 0.02 && point.nUnits == 2)

        // Null bands (no permutations drawn) stay nil rather than zero.
        let bare = try value("""
        {"event_time":3,"att":-1.5,"ci_low":null,"ci_high":null,"p_value":null,"n_units":1}
        """)
        let sparse = try #require(StaggeredEventPoint(bare))
        #expect(sparse.ciLow == nil && sparse.pValue == nil)

        #expect(StaggeredEventPoint(try value(#"{"att":-2.0}"#)) == nil)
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

    @Test func an_exclusion_span_reads_its_endpoints_and_shortens_its_text() throws {
        let raw = try value(#"{"start":"2024-01-01T00:00:00","end":"2024-01-31T23:00:00"}"#)
        let span = try #require(ExclusionSpan(raw))
        #expect(span.text == "2024-01-01 00:00 .. 2024-01-31 23:00")
        #expect(ExclusionSpan(try value(#"{"start":"x"}"#)) == nil)
    }

    @Test func an_attachment_reads_what_it_added_and_how_much_it_covered() throws {
        let raw = try value("""
        {"path":"/tmp/attached/a.csv","met":"/tmp/met.csv","rows":100,"matched":90,
         "coverage":0.9,"added":["ws","temp"],"skipped":["NO2"]}
        """)
        let attachment = try #require(MetAttachment(raw))
        #expect(attachment.matched == 90)
        #expect(attachment.added == ["ws", "temp"])
        #expect(attachment.fileName == "met.csv")
    }

    @Test func a_trajectory_join_reads_what_it_added_and_covered() throws {
        let raw = try value("""
        {"path":"/tmp/joined/site-ab12.csv","features":"/tmp/traj/hysplit_features.csv",
         "rows":120,"matched":96,"coverage":0.8,
         "added":["traj_dist_km","traj_blh_mean"],"replaced":[]}
        """)
        let join = try #require(TrajectoryJoin(raw))
        #expect(join.matched == 96)
        #expect(join.added.count == 2)
        #expect(join.fileName == "hysplit_features.csv")
        #expect(TrajectoryJoin(try value(#"{"rows":1}"#)) == nil)
    }

    @Test func benchmark_scores_keep_every_metric_sorted_by_name() throws {
        let raw = try value("""
        {"path":"/tmp/j/benchmark/scores.json",
         "data":{"nrmse_pct":12.5,"event_recovery_pct":80.0,"pearson_r":0.9}}
        """)
        let scores = try #require(BenchmarkScores(raw))
        #expect(scores.rows.map(\.name) == ["event_recovery_pct", "nrmse_pct", "pearson_r"])
        #expect(ScoreText.value("nrmse_pct", 12.5) == "12.5 %")
        #expect(ScoreText.value("wrf_linear", 0.62) == "62.0 %")
        #expect(ScoreText.value("pearson_r", .nan) == "—")
    }

    @Test func a_segmented_trend_reads_its_regimes() throws {
        let raw = try value("""
        {"text":"…","n_segments":2,"p_value":0.01,"significant":true,
         "best_break":"2022-06-01","segments":[
           {"start":"2020-01-01","end":"2022-05-31","n":500,"slope":-0.2,
            "slope_per_year":-3.0,"ci_low":-0.3,"ci_high":-0.1},
           {"start":"2022-06-01","end":"2023-01-01","n":200,"slope":0.1,
            "slope_per_year":2.0,"ci_low":0.0,"ci_high":0.2}]}
        """)
        let segments = (raw["segments"]?.arrayValue ?? []).compactMap { TrendSegment($0) }
        #expect(segments.count == 2)
        #expect(segments[0].text == "2020-01-01 … 2022-05-31")
        #expect(segments[1].slopePerYear == 2.0)
        #expect(TrendSegment(try value(#"{"start":"x"}"#)) == nil)
    }

    @Test func a_multiscale_band_reads_its_sigma_and_a_metric_its_value() throws {
        let band = try #require(MultiscaleBand(try value(#"{"key":"D_fast","sigma":1.5}"#)))
        #expect(band.id == "D_fast")
        #expect(band.sigma == 1.5)
        let row = try #require(
            DiagnosticRow(try value(#"{"metric":"support_fraction","value":"0.98"}"#)))
        #expect(row.value == "0.98")
    }

    @Test func a_feature_addition_reads_the_columns_it_added() throws {
        let raw = try value("""
        {"path":"/tmp/j/features/a.csv","source":"/tmp/a.csv","rows":240,
         "added":["u_wind","ventilation_coef"]}
        """)
        let addition = try #require(FeatureAddition(raw))
        #expect(addition.added.count == 2)
        #expect(addition.rows == 240)
        #expect(FeatureAddition(try value(#"{"source":"x"}"#)) == nil)
    }

    @Test func optional_arguments_encode_null_for_the_engine_default() {
        #expect(JSONValue.optional(String?.none) == .null)
        #expect(JSONValue.optional(String?.some("x")) == .string("x"))
        #expect(JSONValue.optional(Int?.none) == .null)
    }
}

@Suite("cluster payloads")
struct ClusterPayloadTests {
    private func value(_ text: String) throws -> JSONValue {
        try JSONDecoder().decode(JSONValue.self, from: Data(text.utf8))
    }

    @Test func a_cluster_summary_reads_each_groups_share_and_target() throws {
        let raw = try value(
            """
            {"path":"/tmp/cluster_summary.csv","rows":2,"shown":2,"x":[],
             "columns":{"cluster":[1,2],"n_trajectories":[30,10],"freq":[0.75,0.25],
                        "mean_dist_km":[420.5,88.2],"mean_inflow_deg":[200.0,45.5],
                        "mean_height_m":[500.0,420.0],
                        "target_mean":[45.2,null],"target_p90":[80.0,null]}}
            """)
        let summary = try #require(ClusterSummaryPayload(raw))
        #expect(summary.rows.map(\.cluster) == [1, 2])
        #expect(summary.totalTrajectories == 40)
        #expect(summary.hasTarget)
        #expect(summary.rows[0].freq == 0.75)
        #expect(summary.rows[0].targetMean == 45.2)
        #expect(summary.rows[1].targetMean == nil)
    }

    @Test func centroid_rows_group_into_one_path_per_cluster() throws {
        let raw = try value(
            """
            {"path":"/tmp/cluster_centroids.csv","rows":4,"shown":4,"x":[],
             "columns":{"cluster":[1,1,2,2],"age_h":[0.0,-12.0,0.0,-12.0],
                        "lat":[51.5,51.2,51.5,52.0],"lon":[-0.1,-2.0,-0.1,3.0],
                        "height":[100.0,200.0,100.0,150.0]}}
            """)
        let centroids = try #require(ClusterCentroidPayload(raw))
        #expect(centroids.paths.map(\.cluster) == [1, 2])
        #expect(centroids.paths[0].points.count == 2)
        #expect(centroids.paths[0].points.last?.lon == -2.0)
        #expect(centroids.paths[1].points.last?.lat == 52.0)
    }
}

@Suite("data diagnostics payloads")
struct DataDiagnosticsPayloadTests {
    private func value(_ text: String) throws -> JSONValue {
        try JSONDecoder().decode(JSONValue.self, from: Data(text.utf8))
    }

    @Test func a_screen_summary_reads_each_checks_count() throws {
        let raw = try value(
            """
            {"target":"NO2","n_rows":100,"n_clean":98,
             "counts":{"flag_negative":2,"flag_above_max":1,"flag_flatline":8,
                       "flag_iqr_outlier":0,"flag_met_bounds":0,"flag_any":11},
             "negative_action":"nan"}
            """)
        let summary = try #require(ScreenSummary(raw))
        #expect(summary.rows == 100 && summary.clean == 98)
        #expect(summary.count("flag_negative") == 2)
        #expect(summary.count("flag_flatline") == 8)
        #expect(summary.count("flag_missing") == 0)
    }

    @Test func a_lag_summary_and_its_curve_decode() throws {
        let summaryRaw = try value(
            """
            {"target":"NO2","driver":"ws","n":5769,"alpha":0.05,
             "band":0.0258,"target_ar_lags":[1,2,24],"driver_lags":[0,21],
             "peak_lag":21,"prewhitened":true}
            """)
        let summary = try #require(LagSummary(summaryRaw))
        #expect(summary.driver == "ws" && summary.peakLag == 21)
        #expect(summary.targetARLags == [1, 2, 24])
        #expect(summary.prewhitened)

        let curve = try value(
            """
            {"path":"/tmp/ccf.csv","rows":1,"shown":1,"x":[],
             "columns":{"lag":[0],"value":[0.5]}}
            """)
        let points = LagPoint.decode(curve)
        #expect(points.map(\.lag) == [0])
        #expect(points.first?.value == 0.5)
    }
}

@Suite struct ComponentPayloadTests {
    private func payload(_ json: String) throws -> ComponentPayload {
        let raw = try JSONDecoder().decode(JSONValue.self, from: Data(json.utf8))
        return try #require(ComponentPayload(raw))
    }

    @Test func contributions_are_ranked_and_the_first_five_shown() throws {
        let names = ["a", "b", "c", "d", "e", "f"]
        let contributions = names.enumerated().map { place, name in
            """
            {"name":"\(name)","role":"contribution","sigma":\(6 - place),"level":false,
             "index":[0,4],"value":[-1.0,2.0],"time":["2023-01-01T00:00:00",""]}
            """
        }.joined(separator: ",")
        let parts = try payload("""
        {"path":"/tmp/d.csv","kind":"meteorology","rows":5,"cycles":[],"components":[
          {"name":"met_total","role":"total","sigma":9,"index":[0],"value":[1.0],"time":[""]},
          \(contributions),
          {"name":"met_noise","role":"remainder","sigma":0,"index":[0],"value":[1.0],"time":[""]}
        ]}
        """)
        // A remainder that moves is ranked with the variables, by its spread.
        #expect(parts.ranked.map(\.name) == names)
        #expect(parts.defaultSelection == Set(names.prefix(5)))
        let first = parts.components[1]
        #expect(first.points.map(\.index) == [0, 4])
        #expect(first.points[0].readout.hasPrefix("2023-01-01 00:00"))
        #expect(first.points[1].readout.hasPrefix("#4"))
    }

    @Test func the_nearest_point_and_the_shared_scale() {
        let series = ComponentSeries(
            name: "ws", role: "contribution", sigma: 1,
            points: [0, 10, 11].map { ComponentPoint(index: $0, value: Double($0), time: "") })
        #expect(series.nearest(to: -3)?.index == 0)
        #expect(series.nearest(to: 4)?.index == 0)
        #expect(series.nearest(to: 6)?.index == 10)
        #expect(series.nearest(to: 99)?.index == 11)
        let domain = ComponentSeries.domain([series])
        #expect(domain.lowerBound < 0 && domain.upperBound > 11)
        // A level is not read against zero.
        var level = series
        level.level = true
        level.points = [ComponentPoint(index: 0, value: 20, time: ""),
                        ComponentPoint(index: 1, value: 30, time: "")]
        #expect(ComponentSeries.domain([level]).lowerBound > 19)
    }

    @Test func a_cycle_with_uneven_arrays_is_dropped() throws {
        let parts = try payload("""
        {"path":"/tmp/d.csv","kind":"emission","rows":2,"components":[],"cycles":[
          {"name":"hour","sigma":1,"bins":[0,1],"mean":[1,2],"low":[0,1],"high":[2,3]},
          {"name":"weekday","sigma":1,"bins":[0,1],"mean":[1],"low":[0,1],"high":[2,3]}
        ]}
        """)
        #expect(parts.cycles.map(\.name) == ["hour"])
        #expect(parts.cycles[0].nearestBin(to: 0.8) == 1)
    }
}

@Suite struct ComponentRankingTests {
    @Test func a_moving_remainder_is_ranked_by_its_spread() throws {
        let raw = try JSONDecoder().decode(JSONValue.self, from: Data("""
        {"path":"/tmp/d.csv","kind":"meteorology","rows":3,"components":[
          {"name":"met_total","role":"total","sigma":12,"index":[0],"value":[1.0],"time":[""]},
          {"name":"ws","role":"contribution","sigma":3,"index":[0],"value":[1.0],"time":[""]},
          {"name":"temp","role":"contribution","sigma":1,"index":[0],"value":[1.0],"time":[""]},
          {"name":"met_noise","role":"remainder","sigma":5,"index":[0],"value":[1.0],"time":[""]},
          {"name":"met_base","role":"remainder","sigma":0,"index":[0],"value":[1.0],"time":[""]}
        ]}
        """.utf8))
        let parts = try #require(ComponentPayload(raw))
        #expect(parts.ranked.map(\.name) == ["met_noise", "ws", "temp"])
        #expect(parts.defaultSelection == ["ws", "temp"])
    }
}
