import SwiftUI

/// The window's shape, in one place: spacing, cards, section headers, empty states.
///
/// Every panel was written on its own, so the gaps between a heading and its
/// controls, the width text wraps at, and the way an empty panel looks all
/// differed screen to screen. These are the pieces each panel uses instead.
enum Design {
    /// The panel's outer padding: what the window gives every step.
    static let padding: CGFloat = 24
    /// Between a panel's blocks (heading, controls, chart, reading).
    static let sectionGap: CGFloat = 18
    /// Inside a card, between its label and its content.
    static let innerGap: CGFloat = 10
    /// The width text wraps at, so a caption does not run the window's full width.
    static let textWidth: CGFloat = 680
    static let corner: CGFloat = 10
}

/// A titled block: a card with a label, so a panel's parts read as parts.
struct Card<Content: View>: View {
    var title: String?
    var systemImage: String?
    @ViewBuilder var content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: Design.innerGap) {
            if let title {
                Label {
                    Text(title).font(.subheadline.weight(.semibold))
                } icon: {
                    if let systemImage {
                        Image(systemName: systemImage).foregroundStyle(.secondary)
                    }
                }
            }
            content
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.quaternary.opacity(0.35), in: RoundedRectangle(cornerRadius: Design.corner))
    }
}

/// A panel's opening: what this step is for, in one sentence.
struct PanelIntro: View {
    var text: String

    var body: some View {
        Text(text)
            .font(.callout)
            .foregroundStyle(.secondary)
            .lineSpacing(2)
            .frame(maxWidth: Design.textWidth, alignment: .leading)
            .fixedSize(horizontal: false, vertical: true)
    }
}

/// What a panel shows before it has anything: an icon, a line, and the action.
struct EmptyState: View {
    var systemImage: String
    var title: String
    var detail: String
    var action: (label: String, run: () -> Void)?

    var body: some View {
        VStack(spacing: 10) {
            Image(systemName: systemImage)
                .font(.system(size: 34, weight: .light))
                .foregroundStyle(.tertiary)
            Text(title).font(.headline)
            Text(detail)
                .font(.callout)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 460)
            if let action {
                Button(action.label, action: action.run)
                    .buttonStyle(.borderedProminent)
                    .padding(.top, 4)
            }
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 34)
    }
}

/// A chip: a small, quiet statement of state (the engine, the table, a job).
struct Chip: View {
    var text: String
    var systemImage: String?
    var tint: Color = .secondary

    var body: some View {
        HStack(spacing: 5) {
            if let systemImage { Image(systemName: systemImage) }
            Text(text).lineLimit(1)
        }
        .font(.caption)
        .foregroundStyle(tint)
        .padding(.horizontal, 8)
        .padding(.vertical, 3)
        .background(tint.opacity(0.12), in: Capsule())
    }
}
