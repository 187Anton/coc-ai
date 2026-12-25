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
        let labels = ["war":"Krieg", "defence":"Verteidigung", "farm":"Farm", "troll":"Troll"]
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
        Self.entries.first { $0.id == link?.id }?.title ?? "Katalog (\(Self.entries.count))"
    }
    private let accent = Color(red:0.02, green:0.46, blue:0.41)

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment:.leading, spacing:22) {
                    Label("COC-AI  /  RH19", systemImage:"square.3.layers.3d")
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
                            TextField("OpenLayout-Link einfügen", text:$text, axis:.vertical)
                                .font(.callout.monospaced()).lineLimit(2...5)
                                .textInputAutocapitalization(.never).autocorrectionDisabled()
                                .textFieldStyle(.roundedBorder).keyboardType(.URL)
                                .disabled(!images.isEmpty || busy)
                            if let link {
                                Link(destination:link.url) {
                                    Label("\(link.kind) in Clash öffnen", systemImage:"arrow.up.forward.app")
                                        .frame(maxWidth:.infinity)
                                }.buttonStyle(.borderedProminent).controlSize(.large)
                            } else if !text.isEmpty {
                                Text("Bitte einen vollständigen RH19-Link von link.clashofclans.com einfügen.").foregroundStyle(.secondary)
                            }
                        }.padding(.top,8)
                    } label: { Text("1   Basis auswählen") }
                    GroupBox {
                        VStack(alignment:.leading, spacing:12) {
                            Text("Optional bei bekannten Links. Sonst die ganze Basis im Spiel aufnehmen. Für weitere Ansichten die Basis im Uhrzeigersinn drehen.")
                                .font(.subheadline).foregroundStyle(.secondary)
                            LazyVGrid(columns:[GridItem(.adaptive(minimum:135),spacing:12)],spacing:12) {
                                ForEach(0..<4, id: \.self) { n in slot(n) }
                            }
                            if busy { ProgressView("Aufnahme wird verarbeitet …") }
                            if !images.isEmpty && images[0] == nil { Text("Die 0°-Aufnahme fehlt.").foregroundStyle(.orange) }
                        }.padding(.top,6)
                    } label: { Text("2   Screenshots hinzufügen") }
                    GroupBox {
                        VStack(alignment:.leading, spacing:12) {
                            Text(images.isEmpty ? "Nur die Layout-ID. Der Mac sucht die zugehörigen Daten im Katalog." :
                                 "\(images.count) Aufnahme(n) und Layout-ID. Auf dem Mac mit „JSON öffnen“ laden.")
                                .foregroundStyle(.secondary).font(.subheadline)
                            if let file {
                                ShareLink(item:file) {
                                    Label("Per AirDrop teilen", systemImage:"square.and.arrow.up")
                                        .frame(maxWidth:.infinity)
                                }.buttonStyle(.borderedProminent).controlSize(.large)
                            } else {
                                Button(action:prepare) {
                                    Label("Export vorbereiten",systemImage:"doc.badge.plus")
                                        .frame(maxWidth:.infinity)
                                }.buttonStyle(.borderedProminent).controlSize(.large)
                                    .disabled(link == nil || busy || (!images.isEmpty && images[0] == nil))
                            }
                            if let error { Text(error).foregroundStyle(.red) }
                        }.padding(.top,6)
                    } label: { Text("3   Auf den Mac übertragen") }
                    Text("Nur ausgewählte Bilder und die Layout-ID werden exportiert. Die App hat keinen Zugriff auf dein Spielkonto.").font(.footnote).foregroundStyle(.secondary)
                }.frame(maxWidth:730).padding(20).frame(maxWidth:.infinity)
            }
            .navigationTitle("Layout Bridge")
            .toolbar { Button("Neue Basis") { reset = true }.disabled(busy) }
            .confirmationDialog("Auswahl zurücksetzen?",isPresented:$reset,titleVisibility:.visible) {
                Button("Zurücksetzen",role:.destructive) {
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
                Button("Entfernen") {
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
            self.error = "Bitte einen lesbaren Screenshot im Querformat auswählen."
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
            } catch { self.error = "Export fehlgeschlagen. Prüfe freien Speicher und die Bildgröße (maximal 64 MB insgesamt)." }
        }
    }
}
