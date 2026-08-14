//
//  DrawingModel.swift
//  InpaintDemo
//

import SwiftUI

@Observable
@MainActor
final class DrawingModel {

    struct BrushStroke {
        var points: [CGPoint]
        var width: CGFloat
    }

    var brushStrokes: [BrushStroke] = []
    var currentPoints: [CGPoint] = []
    var brushSize: CGFloat = 30
    private var history: [BrushStroke] = []
    private var redoStack: [BrushStroke] = []

    var isEmpty: Bool { brushStrokes.isEmpty }
    var canUndo: Bool { !brushStrokes.isEmpty }
    var canRedo: Bool { !redoStack.isEmpty }

    func beginStroke(at point: CGPoint) {
        currentPoints = [point]
    }

    func continueStroke(to point: CGPoint) {
        currentPoints.append(point)
    }

    func endStroke() {
        guard !currentPoints.isEmpty else { return }
        brushStrokes.append(BrushStroke(points: currentPoints, width: brushSize))
        currentPoints = []
        redoStack.removeAll()
    }

    func cancelStroke() {
        currentPoints = []
    }

    func undoLast() {
        guard let stroke = brushStrokes.popLast() else { return }
        redoStack.append(stroke)
    }

    func redo() {
        guard let stroke = redoStack.popLast() else { return }
        brushStrokes.append(stroke)
    }

    func clean() {
        brushStrokes.removeAll()
        currentPoints.removeAll()
        redoStack.removeAll()
    }

    // Bounding rect of all marks in screen pixels (scale already applied).
    func drawBounds(displayScale: CGFloat) -> [CGRect] {
        var rects: [CGRect] = []

        for stroke in brushStrokes {
            guard !stroke.points.isEmpty else { continue }
            let xs = stroke.points.map(\.x)
            let ys = stroke.points.map(\.y)
            guard let minX = xs.min(), let maxX = xs.max(),
                  let minY = ys.min(), let maxY = ys.max() else { continue }
            let pad = stroke.width / 2 + 1
            rects.append(CGRect(
                x: (minX - pad) * displayScale,
                y: (minY - pad) * displayScale,
                width: (maxX - minX + pad * 2) * displayScale,
                height: (maxY - minY + pad * 2) * displayScale
            ))
        }

        guard !rects.isEmpty else { return [] }
        return [rects.reduce(CGRect.null) { $0.union($1) }.insetBy(dx: -5, dy: -5)]
    }

    // Renders a white-on-black mask at screen resolution suitable for the LaMa pipeline.
    func exportGrayscaleMask(viewSize: CGSize, displayScale: CGFloat) -> UIImage? {
        let pixelSize = CGSize(
            width: viewSize.width * displayScale,
            height: viewSize.height * displayScale
        )
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        let renderer = UIGraphicsImageRenderer(size: pixelSize, format: format)

        return renderer.image { _ in
            UIColor.black.setFill()
            UIRectFill(CGRect(origin: .zero, size: pixelSize))

            for stroke in brushStrokes {
                guard !stroke.points.isEmpty else { continue }
                let scaled = stroke.points.map {
                    CGPoint(x: $0.x * displayScale, y: $0.y * displayScale)
                }
                let path = UIBezierPath()
                path.lineWidth = stroke.width * displayScale
                path.lineCapStyle = .round
                path.lineJoinStyle = .round
                path.move(to: scaled[0])
                for i in 1..<scaled.count {
                    let prev = scaled[i - 1]
                    let curr = scaled[i]
                    let mid = CGPoint(x: (prev.x + curr.x) / 2, y: (prev.y + curr.y) / 2)
                    path.addQuadCurve(to: mid, controlPoint: prev)
                }
                if scaled.count == 1 {
                    // Single-tap dot
                    let r = stroke.width * displayScale / 2
                    UIBezierPath(ovalIn: CGRect(x: scaled[0].x - r, y: scaled[0].y - r,
                                               width: r * 2, height: r * 2)).fill()
                }
                UIColor.white.setStroke()
                path.stroke()
            }
        }
    }

    // Builds a smooth Path from a series of points using quad-curve smoothing.
    static func smoothedPath(from points: [CGPoint]) -> Path {
        guard points.count >= 2 else {
            guard let p = points.first else { return Path() }
            return Path(ellipseIn: CGRect(x: p.x - 1, y: p.y - 1, width: 2, height: 2))
        }
        return Path { path in
            path.move(to: points[0])
            for i in 1..<points.count {
                let prev = points[i - 1]
                let curr = points[i]
                let mid = CGPoint(x: (prev.x + curr.x) / 2, y: (prev.y + curr.y) / 2)
                path.addQuadCurve(to: mid, control: prev)
            }
            path.addLine(to: points[points.count - 1])
        }
    }
}
