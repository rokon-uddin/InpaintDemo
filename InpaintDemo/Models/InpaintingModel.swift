//
//  InpaintingModel.swift
//  InpaintDemo
//

import Photos
import SwiftUI

@Observable
@MainActor
final class InpaintingModel {

    var image: UIImage
    var undoStack: [UIImage] = []
    var isProcessing = false

    enum SaveStatus: Equatable {
        case idle, success, failure(String)
    }
    var saveStatus: SaveStatus = .idle

    private let lama = LaMaImageInpenting()

    init(image: UIImage) {
        self.image = image
    }

    // MARK: - Inpaint

    /// Returns `true` if inpainting succeeded and the image was updated.
    @discardableResult
    func inpaint(mask: UIImage, drawBounds: [CGRect]) async -> Bool {
        guard !drawBounds.isEmpty else { return false }
        isProcessing = true
        let source = image

        let result = await withCheckedContinuation { (cont: CheckedContinuation<UIImage?, Never>) in
            lama.inpent(image: source, mask: mask, inpaintingRects: drawBounds) { output, _ in
                cont.resume(returning: output)
            }
        }

        isProcessing = false
        guard let result else { return false }
        undoStack.append(source)
        image = result
        return true
    }

    // MARK: - Undo

    func undo() {
        guard let previous = undoStack.popLast() else { return }
        image = previous
    }

    // MARK: - Save

    func saveToPhotoLibrary() async {
        isProcessing = true
        do {
            try await PHPhotoLibrary.shared().performChanges {
                PHAssetChangeRequest.creationRequestForAsset(from: self.image)
            }
            saveStatus = .success
        } catch {
            saveStatus = .failure(error.localizedDescription)
        }
        isProcessing = false
    }

    func clearSaveStatus() {
        saveStatus = .idle
    }
}
