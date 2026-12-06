import AppKit
import Foundation
import Testing

@testable import Normet

// MARK: - Assistant Markdown, suggestions and event application

@Test func markdownTableReadsAsCellsRowsAndAlignments() {
    let blocks = MarkdownText.blocks(of: """
    | block | predictors | R² |
    | :--- | ---: | ---: |
    | meteorology | temperature, RH, wind_speed | 0.58 |
    | calendar | weekday, hour | 0.13 |

    After the table.
    """)
    #expect(blocks.count == 2)
    guard blocks.count == 2, case let .table(header, rows, aligns) = blocks[0] else {
        Issue.record("the table read as \(blocks)")
        return
    }
    #expect(header == ["block", "predictors", "R²"])
    #expect(rows == [["meteorology", "temperature, RH, wind_speed", "0.58"],
                     ["calendar", "weekday, hour", "0.13"]])
    guard case .leading = aligns[0], case .trailing = aligns[1],
          case .trailing = aligns[2] else {
        Issue.record("alignments \(aligns)")
        return
    }
    guard case .paragraph(let after) = blocks[1] else {
        Issue.record("the line after read as \(blocks[1])")
        return
    }
    #expect(after == "After the table.")
}

@Test func markdownTablePadsTrimsAndKeepsEscapedPipes() {
    let blocks = MarkdownText.blocks(of: """
    a | b | c
    --- | :---: | --:
    1 | 2
    3 | 4 | 5 | 6
    x \\| y | z | w
    """)
    #expect(blocks.count == 1)
    guard blocks.count == 1, case let .table(header, rows, aligns) = blocks[0] else {
        Issue.record("the table read as \(blocks)")
        return
    }
    #expect(header == ["a", "b", "c"])
    #expect(rows == [["1", "2", ""], ["3", "4", "5"], ["x | y", "z", "w"]])
    guard case .center = aligns[1], case .trailing = aligns[2] else {
        Issue.record("alignments \(aligns)")
        return
    }
}

@Test func markdownPipesWithoutADelimiterRowStayAParagraph() {
    let blocks = MarkdownText.blocks(of: "a | b\nc | d")
    guard case .paragraph(let text) = blocks[0] else {
        Issue.record("\(blocks)")
        return
    }
    #expect(text == "a | b\nc | d")
}

@Test func nextSuggestionSplitsAndHidesTrailingPartialComment() {
    let livePartial = "Five predictors cover the record.\n<!-- next: Train this set"
    #expect(AssistantNextSuggestion.withoutPartial(livePartial)
            == "Five predictors cover the record.")

    let settled = "Five predictors cover the record.\n<!-- next:   Train this set-up  -->"
    let (clean, next) = AssistantNextSuggestion.split(settled)
    #expect(clean == "Five predictors cover the record.")
    #expect(next == "Train this set-up")
}

@Test func assistantTypographyCascadesHiraginoForCJKBalance() {
    let font = AssistantTypography.bodyNSFont(size: 13)
    let cascade = font.fontDescriptor.object(forKey: .cascadeList) as? [NSFontDescriptor]
    if NSFont(name: "HiraginoSansGB-W3", size: 13) != nil {
        #expect(cascade?.first?.postscriptName == "HiraginoSansGB-W3")
    }
}

@MainActor
@Test func inlineMathRendersSymbolsAndScriptsOutsideCodeSpans() {
    let rendered = MarkdownText.inline(
        "拟合 $R^2 = 0.71$，$PM_{2.5} = 14.2 \\pm 0.8\\,\\mu\\text{g/m}^3$，"
            + "$3 \\to 5$ 个预测变量")
    let plain = String(rendered.characters)
    #expect(!plain.contains("$"))
    #expect(plain.contains("R2 = 0.71"), "\(plain)")
    #expect(plain.contains("14.2 ± 0.8 μg/m3"), "\(plain)")
    #expect(plain.contains("3 → 5"), "\(plain)")
    #expect(rendered.runs.contains { ($0.baselineOffset ?? 0) < 0 })
    #expect(rendered.runs.contains { ($0.baselineOffset ?? 0) > 0 })

    // Currency and backtick code spans stay verbatim.
    let kept = String(MarkdownText.inline("Costs $5 and $10; env `$HOME` stays.").characters)
    #expect(kept.contains("$5 and $10"), "\(kept)")
    #expect(kept.contains("$HOME"), "\(kept)")
}

@MainActor
@Test func chatModelAppliesTurnEventsPairsStepsAndSettles() throws {
    let suite = "normet-chat-\(UUID().uuidString)"
    let store = try #require(UserDefaults(suiteName: suite))
    defer { UserDefaults().removePersistentDomain(forName: suite) }
    let app = AppModel(defaults: store)
    let chat = app.assistantChat

    chat.messages = [
        ChatMessage(role: .user, text: "Inspect the table"),
        ChatMessage(role: .assistant),
    ]
    let rawEvents = #"""
    [
      {"type": "step", "id": "c1", "name": "inspect_data", "args": "table"},
      {"type": "tool_result", "id": "c1", "name": "inspect_data", "text": "12,480 rows, 23 columns", "error": false},
      {"type": "note", "text": "The stream was interrupted; continuing (attempt 1 of 2)."},
      {"type": "usage", "input": 1840, "output": 312},
      {"type": "text", "text": "Five predictors cover the record.\n<!-- next: Train this set-up -->"},
      {"type": "proposal", "factors": 5, "target": "PM2.5", "predictors": ["temperature", "wind_speed", "weekday"], "confidence": "high", "reasons": "Meteorology explains most of the variance.", "change_if": "A wind_speed gap over 5 %", "carried_out": false},
      {"type": "done"}
    ]
    """#
    let events = try JSONDecoder().decode([AssistantEvent].self, from: Data(rawEvents.utf8))
    chat.apply(events, app)

    #expect(chat.usageIn == 1840)
    #expect(chat.usageOut == 312)
    #expect(chat.messages[1].text == "Five predictors cover the record.")
    #expect(chat.messages[1].notes
            == ["The stream was interrupted; continuing (attempt 1 of 2)."])
    #expect(chat.modelSuggestion == "Train this set-up")
    #expect(chat.messages[1].stepItems.count == 1)
    #expect(chat.messages[1].stepItems[0].callLine == "inspect_data(table)")
    #expect(chat.messages[1].stepItems[0].output == "12,480 rows, 23 columns")
    #expect(chat.messages[1].stepItems[0].completed)
    #expect(chat.messages[1].proposals.count == 1)
    #expect(chat.messages[1].proposals[0].target == "PM2.5")
    #expect(chat.messages[1].proposals[0].predictors
            == ["temperature", "wind_speed", "weekday"])
    #expect(chat.messages[1].proposals[0].changeIf == "A wind_speed gap over 5 %")

    let exported = chat.transcriptPlainText()
    #expect(exported.contains("› Inspect the table"))
    #expect(exported.contains("● inspect_data(table)"))
    #expect(exported.contains("Normet:\nFive predictors cover the record."))
}

@MainActor
@Test func chatModelCarriesOutAutomaticProposalIntoTheWindow() throws {
    let suite = "normet-chat-auto-\(UUID().uuidString)"
    let store = try #require(UserDefaults(suiteName: suite))
    defer { UserDefaults().removePersistentDomain(forName: suite) }
    let app = AppModel(defaults: store)
    let chat = app.assistantChat

    chat.messages = [ChatMessage(role: .assistant)]
    let rawEvents = #"""
    [
      {"type": "proposal", "factors": 5, "target": "PM2.5",
       "predictors": ["temperature", "wind_speed", "weekday", "hour"],
       "confidence": "high", "reasons": "Complete columns.", "change_if": "",
       "carried_out": true},
      {"type": "done"}
    ]
    """#
    let events = try JSONDecoder().decode([AssistantEvent].self, from: Data(rawEvents.utf8))
    chat.apply(events, app)

    // Full automatic applies the set-up the card names: target, meteorological
    // covariates and the calendar ticks; the chain's train step makes the fit.
    #expect(app.target == "PM2.5")
    #expect(app.covariates == ["temperature", "wind_speed"])
    #expect(app.timeVariables == ["weekday", "hour"])
    #expect(app.panel == .model)
    #expect(chat.messages[0].proposals[0].applied)
    #expect(chat.pendingNotes.count == 1)
    // The card does not claim training started: the chain's train step owns the fit,
    // so the same set-up is never trained twice.
    #expect(chat.pendingNotes[0].contains("chain's train step fits it"))
}

@MainActor
@Test func assistantColumnDefaultsOpenAndPersistsChoice() throws {
    let suite = "normet-show-assistant-\(UUID().uuidString)"
    let store = try #require(UserDefaults(suiteName: suite))
    defer { UserDefaults().removePersistentDomain(forName: suite) }
    let first = AppModel(defaults: store)
    #expect(first.showAssistant)
    first.showAssistant = false
    #expect(store.object(forKey: AppModel.showAssistantKey) as? Bool == false)
    let second = AppModel(defaults: store)
    #expect(!second.showAssistant)
}

@MainActor
@Test func assistantSettingsKeepFiftyTypedPromptsAndRememberTheRest() throws {
    let suite = "normet-chat-settings-\(UUID().uuidString)"
    let store = try #require(UserDefaults(suiteName: suite))
    defer { UserDefaults().removePersistentDomain(forName: suite) }
    let app = AppModel(defaults: store)
    let chat = app.assistantChat
    let typed = (0..<60).map { "\"question \($0)\"" }.joined(separator: ",")
    let raw = #"""
    {"model_spec": "cli:claude-code:sonnet", "effort": "high", "effort_api": "auto",
     "typed": [\#(typed)], "address": {"local": "http://127.0.0.1:8080/v1"},
     "servers": {"lab": {"address": "http://lab:8000/v1", "key": true}},
     "text_zoom": 2, "save_folder": "/tmp/normet-out", "has_key": {"deepseek": true}}
    """#
    let settings = try JSONDecoder().decode(AssistantSettingsPayload.self, from: Data(raw.utf8))
    chat.applySettingsPayload(settings)

    #expect(chat.typedHistory.count == 50)
    #expect(chat.typedHistory.first == "question 10")
    #expect(chat.typedHistory.last == "question 59")
    #expect(chat.savedAddresses["local"] == "http://127.0.0.1:8080/v1")
    #expect(chat.savedServers["lab"]?.key == true)
    #expect(chat.textZoom == 2)
    #expect(chat.saveFolder == "/tmp/normet-out")
    #expect(chat.hasSavedKey(for: "deepseek"))
}

@Test func assistantWireModelsAcceptTheNormetPayloads() throws {
    let modern = try JSONDecoder().decode(AssistantProviderList.self, from: Data(#"""
    {"providers": [
      {"id": "deepseek", "label": "DeepSeek", "kind": "api",
       "models": [{"name": "deepseek:deepseek-chat", "label": "DeepSeek Chat",
                   "efforts": ["low", "medium", "high"]}],
       "needs_key": true, "has_key": false, "key_env": "DEEPSEEK_API_KEY"}
    ],
    "agents": [
      {"id": "claude-code", "label": "Claude Code", "installed": true,
       "models": [{"name": "cli:claude-code:sonnet", "label": "Sonnet",
                   "efforts": ["low", "medium", "high"]}]}
    ],
    "selected": "deepseek:deepseek-chat"}
    """#.utf8))
    #expect(modern.providers.count == 1)
    #expect(modern.providers[0].keyNeeded)
    #expect(modern.providers[0].defaultModelName == "deepseek:deepseek-chat")
    #expect(modern.agents.count == 1)
    #expect(modern.agents[0].id == "cli:claude-code")
    #expect(modern.agents[0].isCLI)
    #expect(modern.merged.count == 2)
    #expect(modern.selected == "deepseek:deepseek-chat")

    let legacy = try JSONDecoder().decode(AssistantProvider.self, from: Data(#"""
    {"id": "openai-compat", "label": "OpenAI-Compatible API", "kind": "api",
     "installed": true, "key_set": false, "default_model": "gpt-4o-mini",
     "base_url": "https://api.openai.com/v1"}
    """#.utf8))
    #expect(legacy.label == "OpenAI-Compatible API")
    #expect(legacy.baseURL == "https://api.openai.com/v1")
    #expect(legacy.defaultModelName == "gpt-4o-mini")
    #expect(!legacy.hasStoredKey)

    let catalogue = try JSONDecoder().decode(AssistantModelList.self, from: Data(#"""
    {"provider": "deepseek", "kind": "api", "ok": false,
     "error": "connection refused",
     "models": [{"name": "deepseek:deepseek-chat", "alive": false, "detail": "67B"}]}
    """#.utf8))
    #expect(catalogue.provider == "deepseek")
    #expect(catalogue.ok == false)
    #expect(catalogue.error == "connection refused")
    #expect(catalogue.models.first?.alive == false)
    #expect(catalogue.models.first?.detail == "67B")

    let oldPoll = try JSONDecoder().decode(AssistantPoll.self, from: Data(#"""
    {"events": [], "running": false}
    """#.utf8))
    #expect(!oldPoll.active)
}

@MainActor
@Test func chatModelStreamsReasoningFiguresProgressAndConfirmationCards() throws {
    let suite = "normet-chat-stream-\(UUID().uuidString)"
    let store = try #require(UserDefaults(suiteName: suite))
    defer { UserDefaults().removePersistentDomain(forName: suite) }
    let app = AppModel(defaults: store)
    let chat = app.assistantChat

    chat.messages = [ChatMessage(role: .user, text: "Read the fit"),
                     ChatMessage(role: .assistant)]
    let rawEvents = #"""
    [
      {"type": "reasoning_delta", "text": "The scan's bend is "},
      {"type": "reasoning_delta", "text": "between 4 and 5, so I compare both."},
      {"type": "step", "id": "f1", "name": "view_figure", "args": "kind=normalised"},
      {"type": "progress", "job_id": "j1", "kind": "normalise",
       "text": "12,480 / 12,480 rows"},
      {"type": "figure", "kind": "normalised", "title": "Normalised series",
       "data_url": "data:image/png;base64,AAAA", "path": "/tmp/normalised.png"},
      {"type": "names", "names": ["Traffic", "Heating"], "carried_out": false},
      {"type": "interpretation", "text": "Traffic dominates the winter.", "lang": "en",
       "carried_out": false},
      {"type": "constraints", "profiles": ["HOA"], "a_value": 0.2,
       "spec": "F1 ~ HOA", "carried_out": false},
      {"type": "done"}
    ]
    """#
    let events = try JSONDecoder().decode([AssistantEvent].self, from: Data(rawEvents.utf8))
    chat.apply(events, app)

    let answer = chat.messages[1]
    #expect(answer.reasoning == "The scan's bend is between 4 and 5, so I compare both.")
    #expect(answer.stepItems.count == 1)
    #expect(answer.stepItems[0].progress == "12,480 / 12,480 rows")
    #expect(answer.figures.count == 1)
    #expect(answer.figures[0].title == "Normalised series")
    #expect(answer.figures[0].path == "/tmp/normalised.png")
    #expect(answer.namesProposals.first?.names == ["Traffic", "Heating"])
    #expect(answer.interpretations.first?.text == "Traffic dominates the winter.")
    #expect(answer.constraintProposals.first?.profiles == ["HOA"])
    #expect(answer.constraintProposals.first?.aValue == 0.2)
    #expect(answer.searchableText.contains("Traffic dominates"))
}

@MainActor
@Test func assistantHistoryRecordDecodesSlimFigureAndStep() throws {
    let raw = #"""
    {"session": {
      "id": "abc123", "title": "Read the fit", "created_at": 1.0, "updated_at": 2.0,
      "provider": "cli:claude-code", "model": "cli:claude-code:sonnet",
      "dataset": "example.csv", "results": "/tmp/run.joblib",
      "usage_in": 10, "usage_out": 4,
      "messages": [
        {"role": "user", "text": "Read the fit"},
        {"role": "assistant", "text": "Done.", "reasoning": "Checked the bend.",
         "steps": [{"name": "view_figure", "call": "view_figure(kind=normalised)", "error": false}],
         "figures": [{"kind": "normalised", "title": "Series",
                      "data_url": "", "path": "/tmp/normalised.png"}],
         "notes": ["Readings are summaries."]}
      ]}}
    """#
    let record = try JSONDecoder().decode(AssistantHistoryLoadResponse.self,
                                          from: Data(raw.utf8)).session
    #expect(record.id == "abc123")
    #expect(record.messages.count == 2)
    #expect(record.messages[1].reasoning == "Checked the bend.")
    #expect(record.messages[1].steps?.first?.call == "view_figure(kind=normalised)")
    #expect(record.messages[1].figures?.first?.path == "/tmp/normalised.png")
    #expect(record.messages[1].notes == ["Readings are summaries."])
}

@Test func slashCommandsMatchAndExpandInTheInterfaceLanguage() {
    #expect(AssistantSlashCommand.matching("/").count == AssistantSlashCommand.all.count)
    #expect(AssistantSlashCommand.matching("/tr").map(\.id) == ["/train"])
    #expect(AssistantSlashCommand.matching("hello").isEmpty)

    let (action, _) = AssistantSlashCommand.expand("/export", lang: .english)
    #expect(action == "export")
    let (newAction, _) = AssistantSlashCommand.expand("/new", lang: .chinese)
    #expect(newAction == "new")
    let (_, zh) = AssistantSlashCommand.expand("/train", lang: .chinese)
    #expect(zh.contains("训练"))
    let (_, custom) = AssistantSlashCommand.expand("/train now", lang: .english)
    #expect(custom.hasSuffix("now"))
}
