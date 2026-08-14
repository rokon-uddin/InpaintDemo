//
//  ContentView.swift
//  InpaintDemo
//
//  Minimal brush-mask + LaMa object removal flow: pick a photo, paint over
//  an object, tap Remove. See the companion blog post for how each piece works.
//

import PhotosUI
import SwiftUI

struct ContentView: View {
    @State private var photosItem: PhotosPickerItem?
    @State private var originalImage: UIImage?

    var body: some View {
        Group {
            if let originalImage {
                EditorView(image: originalImage) {
                    self.originalImage = nil
                }
            } else {
                emptyState
            }
        }
    }

    private var emptyState: some View {
        VStack(spacing: 16) {
            Image(systemName: "photo.badge.plus")
                .font(.system(size: 48))
                .foregroundStyle(.secondary)
            Text("Pick a photo to remove an object from it.")
                .foregroundStyle(.secondary)
            PhotosPicker(selection: $photosItem, matching: .images) {
                Label("Add Photo", systemImage: "plus")
                    .font(.headline)
                    .padding()
                    .background(.blue, in: Capsule())
                    .foregroundStyle(.white)
            }
        }
        .padding()
        .task(id: photosItem) {
            guard let photosItem else { return }
            guard let data = try? await photosItem.loadTransferable(type: Data.self),
                  let raw = UIImage(data: data) else { return }
            originalImage = raw.scaleToLimit(size: CGSize(width: 2048, height: 2048))
            self.photosItem = nil
        }
    }
}

private struct EditorView: View {
    let onDiscard: () -> Void

    @State private var inpaintingModel: InpaintingModel
    @State private var drawingModel = DrawingModel()
    @State private var isStrokeActive = false
    @State private var activeTask: Task<Void, Never>?
    @State private var canvasSize: CGSize = .zero
    @Environment(\.displayScale) private var displayScale

    init(image: UIImage, onDiscard: @escaping () -> Void) {
        _inpaintingModel = State(initialValue: InpaintingModel(image: image))
        self.onDiscard = onDiscard
    }

    var body: some View {
        VStack(spacing: 0) {
            topBar
            GeometryReader { geo in
                ZStack {
                    Image(uiImage: inpaintingModel.image)
                        .resizable()
                        .scaledToFit()
                    DrawingCanvasView(model: drawingModel, isProcessing: inpaintingModel.isProcessing)
                }
                .contentShape(Rectangle())
                .gesture(brushGesture(canvasSize: geo.size))
                .onAppear { canvasSize = geo.size }
                .onChange(of: geo.size) { _, newSize in canvasSize = newSize }
            }
            controls
        }
        .alert("Save failed", isPresented: saveFailedBinding) {
            Button("OK", role: .cancel) { inpaintingModel.clearSaveStatus() }
        } message: {
            if case let .failure(message) = inpaintingModel.saveStatus {
                Text(message)
            }
        }
    }

    private var topBar: some View {
        HStack {
            Button("Discard", role: .destructive, action: onDiscard)
            Spacer()
            if inpaintingModel.saveStatus == .success {
                Label("Saved", systemImage: "checkmark.circle.fill")
                    .foregroundStyle(.green)
                    .font(.subheadline)
            }
        }
        .padding()
    }

    private var controls: some View {
        VStack(spacing: 12) {
            HStack {
                Image(systemName: "paintbrush.pointed")
                Slider(value: $drawingModel.brushSize, in: 10...80)
                Image(systemName: "paintbrush.pointed.fill")
            }

            HStack(spacing: 12) {
                Button {
                    withAnimation { drawingModel.undoLast() }
                } label: {
                    Label("Undo Stroke", systemImage: "arrow.uturn.backward")
                }
                .disabled(!drawingModel.canUndo)

                Button {
                    withAnimation { inpaintingModel.undo() }
                } label: {
                    Label("Undo Remove", systemImage: "arrow.uturn.backward.circle")
                }
                .disabled(inpaintingModel.undoStack.isEmpty)
            }
            .buttonStyle(.bordered)

            HStack(spacing: 12) {
                Button {
                    runInpaint()
                } label: {
                    Label("Remove", systemImage: "eraser")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .disabled(drawingModel.isEmpty || inpaintingModel.isProcessing)

                Button {
                    Task { await inpaintingModel.saveToPhotoLibrary() }
                } label: {
                    Label("Save", systemImage: "square.and.arrow.down")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
                .disabled(inpaintingModel.isProcessing)
            }
        }
        .padding()
    }

    private var saveFailedBinding: Binding<Bool> {
        Binding(
            get: {
                if case .failure = inpaintingModel.saveStatus { return true }
                return false
            },
            set: { _ in inpaintingModel.clearSaveStatus() }
        )
    }

    private func brushGesture(canvasSize: CGSize) -> some Gesture {
        let imageRect = aspectFitRect(for: inpaintingModel.image.size, in: canvasSize)
        return DragGesture(minimumDistance: 3)
            .onChanged { value in
                let currentPoint = value.location
                if !isStrokeActive {
                    let startPoint = value.startLocation
                    guard imageRect.contains(startPoint) else { return }
                    isStrokeActive = true
                    drawingModel.beginStroke(at: startPoint)
                }
                let clamped = CGPoint(
                    x: currentPoint.x.clamped(to: imageRect.minX...imageRect.maxX),
                    y: currentPoint.y.clamped(to: imageRect.minY...imageRect.maxY)
                )
                drawingModel.continueStroke(to: clamped)
            }
            .onEnded { _ in
                guard isStrokeActive else { return }
                isStrokeActive = false
                drawingModel.endStroke()
            }
    }

    private func aspectFitRect(for imageSize: CGSize, in viewSize: CGSize) -> CGRect {
        guard viewSize.width > 0, viewSize.height > 0,
              imageSize.width > 0, imageSize.height > 0 else { return .zero }
        let scale = min(viewSize.width / imageSize.width, viewSize.height / imageSize.height)
        let w = imageSize.width * scale
        let h = imageSize.height * scale
        return CGRect(
            x: (viewSize.width - w) / 2,
            y: (viewSize.height - h) / 2,
            width: w,
            height: h
        )
    }

    private func runInpaint() {
        activeTask?.cancel()
        activeTask = Task {
            guard let mask = drawingModel.exportGrayscaleMask(viewSize: canvasSize, displayScale: displayScale)
            else { return }
            let bounds = drawingModel.drawBounds(displayScale: displayScale)
            let success = await inpaintingModel.inpaint(mask: mask, drawBounds: bounds)
            guard !Task.isCancelled, success else { return }
            drawingModel.clean()
        }
    }
}
