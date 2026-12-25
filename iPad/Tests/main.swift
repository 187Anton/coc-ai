import Foundation

let base = "https://link.clashofclans.com/de?action=OpenLayout&id="
let token = "TH19:HV:AAAAVwAAAAH9ssxtQwLJs4UGBw1hyx6N"
let link = LayoutLink(base + token)!
precondition(LayoutLink(link.url.absoluteString) == link)
precondition(LayoutLink(base + token + "&id=another") == nil)
precondition(LayoutLink(base + token.replacingOccurrences(of:"TH19",with:"TH18")) == nil)
precondition(LayoutLink("https://example.com/?action=OpenLayout&id=" + token) == nil)
let test = URL(fileURLWithPath:CommandLine.arguments[1], isDirectory:true)
try FileManager.default.createDirectory(at:test,withIntermediateDirectories:true)
let noImages = try Capture(link:link,images:[:])
print(try noImages.write(in:test).path)
if CommandLine.arguments.count == 3 {
    let path = URL(fileURLWithPath:CommandLine.arguments[2], isDirectory:true)
    let id = "TH19:WB:" + String(repeating:"A", count:32)
    let sample = LayoutLink(base + id)!
    var images = [Int:Data]()
    for n in [2,0,3,1] {
        images[n] = try Data(contentsOf:path.appendingPathComponent("Base01_\(n*90).PNG"))
    }
    precondition((try? Capture(link:sample,images:[2:images[2]!])) == nil)
    let capture = try Capture(link:sample,images:images)
    precondition(capture.frames.map { $0.n } == [0,1,2,3])
    print(try capture.write(in:test).path)
}
