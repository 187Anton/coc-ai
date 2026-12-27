import SwiftUI
import PhotosUI
import UIKit

@main
struct LayoutBridge: App {
    var body: some Scene { WindowGroup { Collector() } }
}

private struct Entry: Identifiable {
    let id: String
    let title: String

    static func catalog() -> [Entry] {
        guard let file = Bundle.main.url(forResource:"open-layout-index", withExtension:"json", subdirectory:"Resources"),
              let data = try? Data(contentsOf:file),
              let index = try? JSONDecoder().decode([String:String].self, from:data) else { return [] }
        let labels = ["war":"War", "defence":"Defense", "farm":"Farm", "troll":"Troll"]
        return index.compactMap { id, path -> Entry? in
            let parts = URL(fileURLWithPath:path).deletingPathExtension().lastPathComponent.split(separator:"_")
            guard LayoutLink.valid(id), parts.count == 2, let label = labels[String(parts[0])],
                  let number = Int(parts[1]) else { return nil }
            return Entry(id:id, title:"\(label) \(number)")
        }.sorted { $0.title.localizedStandardCompare($1.title) == .orderedAscending }
    }
}

// Use the property wrapper on SDKs that also declare an external State macro.
private typealias ViewState<Value> = SwiftUI.State<Value>

private struct Collector: View {
    private static let entries = Entry.catalog()
    @AppStorage("currentLink") private var text = ""
    @ViewState private var images: [Int:Data] = [:]
    @ViewState private var selections = [PhotosPickerItem?](repeating:nil, count:4)
    @ViewState private var thumbnails: [Int:UIImage] = [:]
    @ViewState private var busy = false
    @ViewState private var file: URL?
    @ViewState private var error: String?
    @ViewState private var reset = false
    private var link: LayoutLink? { LayoutLink(text) }
    private var title: String {
        Self.entries.first { $0.id == link?.id }?.title ?? "Catalog (\(Self.entries.count))"
    }
    private let accent = Color(red:0.02, green:0.46, blue:0.41)

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment:.leading, spacing:22) {
                    Label("COC-AI  /  TH19", systemImage:"square.3.layers.3d")
                        .font(.subheadline.bold()).foregroundStyle(accent)
                    GroupBox {
                        VStack(alignment:.leading, spacing:14) {
                            if !Self.entries.isEmpty {
                                Menu {
                                    ForEach(Self.entries) { item in
                                        Button(item.title) { text = LayoutLink.address(item.id) }
                                    }
                                } label: { Label(title, systemImage:"list.bullet") }
                                .disabled(!images.isEmpty || busy)
                            }
                            TextField("Enter OpenLayout link", text:$text, axis:.vertical)
                                .font(.callout.monospaced()).lineLimit(2...5)
                                .textInputAutocapitalization(.never).autocorrectionDisabled()
                                .textFieldStyle(.roundedBorder).keyboardType(.URL)
                                .disabled(!images.isEmpty || busy)
                            if let link {
                                Link(destination:link.url) {
                                    Label("Open \(link.kind.lowercased()) in Clash", systemImage:"arrow.up.forward.app")
                                        .frame(maxWidth:.infinity)
                                }.buttonStyle(.borderedProminent).controlSize(.large)
                            } else if !text.isEmpty {
                                Text("Enter a complete TH19 link from link.clashofclans.com.").foregroundStyle(.secondary)
                            }
                        }.padding(.top,8)
                    } label: { Text("1   Choose base") }
                    GroupBox {
                        VStack(alignment:.leading, spacing:12) {
                            Text("Optional for known links. Otherwise capture the whole base in the game. Rotate the base clockwise for further views.")
                                .font(.subheadline).foregroundStyle(.secondary)
                            LazyVGrid(columns:[GridItem(.adaptive(minimum:135),spacing:12)],spacing:12) {
                                ForEach(0..<4, id: \.self) { n in slot(n) }
                            }
                            if busy { ProgressView("Processing capture …") }
                            if !images.isEmpty && images[0] == nil { Text("The 0° capture is missing.").foregroundStyle(.orange) }
                        }.padding(.top,6)
                    } label: { Text("2   Add screenshots") }
                    GroupBox {
                        VStack(alignment:.leading, spacing:12) {
                            Text(images.isEmpty ? "Only the layout ID. The Mac looks up its data in the catalog." :
                                 "\(images.count) capture(s) and layout ID. Load the file on the Mac with “Open JSON”.")
                                .foregroundStyle(.secondary).font(.subheadline)
                            if let file {
                                ShareLink(item:file) {
                                    Label("Share with AirDrop", systemImage:"square.and.arrow.up")
                                        .frame(maxWidth:.infinity)
                                }.buttonStyle(.borderedProminent).controlSize(.large)
                            } else {
                                Button(action:prepare) {
                                    Label("Prepare export",systemImage:"doc.badge.plus")
                                        .frame(maxWidth:.infinity)
                                }.buttonStyle(.borderedProminent).controlSize(.large)
                                    .disabled(link == nil || busy || (!images.isEmpty && images[0] == nil))
                            }
                            if let error { Text(error).foregroundStyle(.red) }
                        }.padding(.top,6)
                    } label: { Text("3   Transfer to the Mac") }
                    Text("Only the selected images and the layout ID are exported. The app has no access to your game account.").font(.footnote).foregroundStyle(.secondary)
                }.frame(maxWidth:730).padding(20).frame(maxWidth:.infinity)
            }
            .navigationTitle("Layout Bridge")
            .toolbar { Button("New base") { reset = true }.disabled(busy) }
            .confirmationDialog("Reset the selection?",isPresented:$reset,titleVisibility:.visible) {
                Button("Reset",role:.destructive) {
                    images = [:]; thumbnails = [:]; selections = Array(repeating:nil,count:4)
                    text = ""; file = nil; error = nil
                }
            }
            .onChange(of:text) { _,_ in file = nil; error = nil }
        }.tint(accent)
    }

    private func slot(_ n:Int) -> some View {
        VStack {
            PhotosPicker(selection:$selections[n],matching:.images,preferredItemEncoding:.current) {
                VStack(spacing:8) {
                    if let image = thumbnails[n] {
                        Image(uiImage:image).resizable().scaledToFit().frame(height:78)
                    } else {
                        Image(systemName:"photo.badge.plus").font(.title2).frame(height:78)
                    }
                    Text("\(n*90)°").font(.subheadline.bold())
                }.frame(maxWidth:.infinity).padding(8)
                    .background(Color.secondary.opacity(0.09),in:RoundedRectangle(cornerRadius:12))
            }.disabled(link == nil || busy)
             .onChange(of:selections[n]) { _,new in
                 guard let new else { return }
                 file = nil; busy = true; error = nil
                 Task { await receive(new, at:n) }
             }
            if images[n] != nil {
                Button("Remove") {
                    selections[n] = nil; images[n] = nil; thumbnails[n] = nil; file = nil
                }.font(.caption).disabled(busy)
            }
        }
    }

    @MainActor private func receive(_ item: PhotosPickerItem, at n:Int) async {
        defer { busy = false }
        do {
            guard let raw = try await item.loadTransferable(type:Data.self), let image = UIImage(data:raw),
                  image.size.width > image.size.height, image.size.width <= 6000,
                  image.size.width * image.size.height <= 18_000_000 else { throw CocoaError(.fileReadCorruptFile) }
            let format = UIGraphicsImageRendererFormat()
            format.scale = 1; format.opaque = true
            let png = UIGraphicsImageRenderer(size:image.size,format:format).pngData { _ in
                image.draw(in:CGRect(origin:.zero,size:image.size))
            }
            let preview = await image.byPreparingThumbnail(ofSize:CGSize(width:400,height:260))
            images[n] = png; thumbnails[n] = preview
        } catch {
            selections[n] = nil
            self.error = "Choose a readable screenshot in landscape format."
        }
    }

    private func prepare() {
        guard let link else { return }
        busy = true; error = nil
        let frames = images
        Task {
            defer { busy = false }
            do {
                file = try await Task.detached {
                    try Capture(link:link,images:frames).write(in:FileManager.default.temporaryDirectory)
                }.value
            } catch { self.error = "Export failed. Check the free storage and the image size (at most 64 MB in total)." }
        }
    }
}
