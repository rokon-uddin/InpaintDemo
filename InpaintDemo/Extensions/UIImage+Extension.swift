//
//  UIImage+Extension.swift
//  InpaintDemo
//

import UIKit
import CoreML

extension CVPixelBuffer {
    var uiImage: UIImage? {
        let ciImage = CIImage(cvPixelBuffer: self)
        let context = CIContext(options: nil)
        guard let cgImage = context.createCGImage(ciImage, from: ciImage.extent) else { return nil }
        return UIImage(cgImage: cgImage)
    }
}

extension UIImage {
    func crop(to rect: CGRect) -> UIImage {
        let renderer = UIGraphicsImageRenderer(size: rect.size)
        return renderer.image { _ in
            UIColor.black.setFill()
            UIRectFill(CGRect(origin: .zero, size: rect.size))
            draw(in: CGRect(x: -rect.origin.x, y: -rect.origin.y,
                            width: size.width, height: size.height))
        }
    }

    func scaleToLimit(size limitSize: CGSize) -> UIImage {
        let scale = min(limitSize.width / size.width, limitSize.height / size.height)
        let targetSize = scale < 1.0
            ? CGSize(width: size.width * scale, height: size.height * scale)
            : size
        // Always redraw so the returned image has orientation .up and a clean cgImage.
        return scaleTo(size: targetSize)
    }

    func scaleTo(size targetSize: CGSize) -> UIImage {
        guard size != targetSize else { return self }
        let format = UIGraphicsImageRendererFormat.default()
        format.scale = 1
        return UIGraphicsImageRenderer(size: targetSize, format: format).image { _ in
            draw(in: CGRect(origin: .zero, size: targetSize))
        }
    }
}
