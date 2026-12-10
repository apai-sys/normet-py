import Foundation
import Testing

@testable import Normet

@Suite("assistant-v2")
@MainActor
struct AssistantV2Tests {
    @Test func claim_audit_event_decodes_and_attaches_to_assistant_message() throws {
        let json = """
        {
          "type": "claim_audit",
          "status": "warning",
          "checked": 3,
          "matched": 2,
          "summary": "2/3 metrics grounded; 1 unverified (R2=0.99)",
          "flagged": [
            {"metric": "R2", "claimed": "0.99", "reason": "R2=0.99 was not matched in this turn's tool outputs"}
          ]
        }
        """
        let ev = try JSONDecoder().decode(AssistantEvent.self, from: Data(json.utf8))
        #expect(ev.type == "claim_audit")
        #expect(ev.status == "warning")
        #expect(ev.checked == 3)
        #expect(ev.matched == 2)
        #expect(ev.flagged?.count == 1)
        #expect(ev.flagged?.first?.metric == "R2")

        let app = AppModel()
        let chat = app.assistantChat
        chat.messages = [ChatMessage(role: .assistant, text: "R2 = 0.99")]
        chat.apply([ev], app)
        let audit = try #require(chat.messages.first?.claimAudit)
        #expect(audit.status == "warning")
        #expect(audit.checked == 3)
        #expect(audit.matched == 2)
        #expect(audit.flagged.count == 1)
    }

    @Test func v2_slash_commands_expand_for_causal_physics_and_full_diagnosis() {
        for cmd in ["/diagnose", "/mediation", "/eiv", "/trend", "/publish"] {
            let en = AssistantSlashCommand.expand(cmd, lang: .english)
            let zh = AssistantSlashCommand.expand(cmd, lang: .chinese)
            #expect(en.localAction == nil)
            #expect(!en.prompt.isEmpty && en.prompt != cmd)
            #expect(!zh.prompt.isEmpty && zh.prompt != cmd)
        }
        #expect(AssistantSlashCommand.matching("/diag").contains(where: { $0.id == "/diagnose" }))
        #expect(AssistantSlashCommand.matching("/med").contains(where: { $0.id == "/mediation" }))
        #expect(AssistantSlashCommand.matching("/eiv").contains(where: { $0.id == "/eiv" }))
    }
}
