import Foundation

struct LayoutLink: Equatable {
    let id: String
    init?(_ text: String) {
        let value = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard value.count <= 2048,
              let parts = URLComponents(string: value),
              parts.scheme?.lowercased() == "https",
              parts.host?.lowercased() == "link.clashofclans.com",
              parts.user == nil, parts.password == nil, parts.port == nil,
              parts.path.range(of: #"^/?([a-zA-Z]{2}([-_][a-zA-Z]{2})?/?)?$"#, options: .regularExpression) != nil,
              let query = parts.queryItems else { return nil }
        let actions = query.filter { $0.name == "action" }
        let ids = query.filter { $0.name == "id" }
        guard actions.count == 1, actions.first?.value == "OpenLayout",
              ids.count == 1, let token = ids.first?.value, Self.valid(token) else { return nil }
        id = token
    }

    static func valid(_ token: String) -> Bool {
        token.utf8.count == 40 &&
        token.range(of: #"^TH19:(HV|WB):[A-Za-z0-9_-]{32}$"#, options: .regularExpression) != nil
    }

    static func address(_ token: String) -> String {
        "https://link.clashofclans.com/en?action=OpenLayout&id=" +
        token.replacingOccurrences(of: ":", with: "%3A")
    }

    var url: URL { URL(string: Self.address(id))! }
    var kind: String { id.hasPrefix("TH19:WB:") ? "Kriegsbasis" : "Heimatdorf" }
}

struct Capture: Encodable {
    let format = "coc-ai-capture"
    let version = 1
    let layoutId: String
    let frames: [Frame]
    struct Frame: Encodable {
        let n: Int
        let src: String
    }

    init(link: LayoutLink, images: [Int: Data]) throws {
        guard images.isEmpty || images[0] != nil,
              images.keys.allSatisfy({ (0...3).contains($0) }),
              images.values.reduce(0, { $0 + $1.count }) <= 64 * 1024 * 1024 else {
            throw CocoaError(.fileWriteInvalidFileName)
        }
        layoutId = link.id
        frames = try images.keys.sorted().map { n in
            guard let data = images[n], data.starts(with:[137,80,78,71,13,10,26,10]) else {
                throw CocoaError(.fileReadCorruptFile)
            }
            return Frame(n:n, src:"data:image/png;base64," + data.base64EncodedString())
        }
    }

    func write(in directory: URL) throws -> URL {
        let file = directory.appendingPathComponent("RH19-\(layoutId.suffix(8))-\(UUID().uuidString.prefix(6)).coccapture.json")
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.withoutEscapingSlashes]
        try encoder.encode(self).write(to:file, options:.atomic)
        return file
    }
}
