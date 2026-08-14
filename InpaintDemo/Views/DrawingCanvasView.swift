//
//  DrawingCanvasView.swift
//  InpaintDemo
//

import SwiftUI

/// Pure-rendering SwiftUI `Canvas` that displays brush strokes.
/// Gestures are handled by the parent view; this view is intentionally side-effect-free.
struct DrawingCanvasView: View {

    let model: DrawingModel
    var isProcessing: Bool = false

    var body: some View {
        if isProcessing {
            TimelineView(.animation) { timeline in
                let elapsed = timeline.date.timeIntervalSinceReferenceDate
                let phase = CGFloat(elapsed.truncatingRemainder(dividingBy: 1.5) / 1.5)
                mainCanvas(shimmerPhase: phase)
            }
        } else {
            mainCanvas(shimmerPhase: 0)
        }
    }

    private func mainCanvas(shimmerPhase: CGFloat) -> some View {
        Canvas { context, size in
            drawCompletedStrokes(context: &context)
            drawCurrentStroke(context: &context)
            if isProcessing {
                drawShimmer(context: &context, size: size, phase: shimmerPhase)
            }
        }
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }

    private func drawShimmer(context: inout GraphicsContext, size: CGSize, phase: CGFloat) {
        let bandWidth = size.width * 0.55
        let travel = size.width + bandWidth
        let x = -bandWidth + travel * phase

        let gradient = Gradient(stops: [
            .init(color: .clear, location: 0),
            .init(color: .white.opacity(0.9), location: 0.5),
            .init(color: .clear, location: 1)
        ])
        let bandRect = CGRect(x: x, y: 0, width: bandWidth, height: size.height)
        let bandPath = Path(bandRect)
        let fill = GraphicsContext.Shading.linearGradient(
            gradient,
            startPoint: CGPoint(x: x, y: 0),
            endPoint: CGPoint(x: x + bandWidth, y: 0)
        )

        // Blurred glow halo behind the shimmer band
        context.drawLayer { layerCtx in
            drawCompletedStrokes(context: &layerCtx)
            layerCtx.blendMode = .sourceAtop
            layerCtx.drawLayer { glowCtx in
                glowCtx.addFilter(.blur(radius: 18))
                glowCtx.fill(bandPath, with: fill)
            }
        }

        // Sharp shimmer band clipped to stroke shapes
        context.drawLayer { layerCtx in
            drawCompletedStrokes(context: &layerCtx)
            layerCtx.blendMode = .sourceAtop
            layerCtx.fill(bandPath, with: fill)
        }
    }

    private func drawCompletedStrokes(context: inout GraphicsContext) {
        for stroke in model.brushStrokes {
            let path = DrawingModel.smoothedPath(from: stroke.points)
            context.stroke(
                path,
                with: .color(Color.accentColor.opacity(0.55)),
                style: StrokeStyle(lineWidth: stroke.width, lineCap: .round, lineJoin: .round)
            )
        }
    }

    private func drawCurrentStroke(context: inout GraphicsContext) {
        guard !model.currentPoints.isEmpty else { return }
        let path = DrawingModel.smoothedPath(from: model.currentPoints)
        context.stroke(
            path,
            with: .color(Color.accentColor.opacity(0.55)),
            style: StrokeStyle(lineWidth: model.brushSize, lineCap: .round, lineJoin: .round)
        )
    }
}

#Preview {
    ZStack {
        Color.black
        DrawingCanvasView(model: DrawingModel())
            .frame(width: 300, height: 300)
    }
}
