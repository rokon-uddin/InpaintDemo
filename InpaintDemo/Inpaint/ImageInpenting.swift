//
//  ImageInpenting.swift
//  InpaintDemo
//

import UIKit
import CoreML
import CoreImage

protocol ImageInpenting {
    func inpent(image: UIImage, mask: UIImage, inpaintingRects: [CGRect], completion: @escaping (UIImage?, NSError?) -> Void)
}

class LaMaImageInpenting: ImageInpenting {

    let workQueue = DispatchQueue(label: "LaMaImageInpenting")

    lazy var config: MLModelConfiguration = {
        let config = MLModelConfiguration()
        // LaMa 1024 exceeds ANE memory limits; CPU+GPU gives full FP16 throughput without the failed ANE compile.
        config.computeUnits = .cpuAndGPU
        return config
    }()

    var lama: LaMaFP16_1024?

    public init() {
        preload()
    }

    func inpent(image: UIImage, mask: UIImage, inpaintingRects: [CGRect], completion: @escaping (UIImage?, NSError?) -> Void) {
        workQueue.async {
            guard let lama = self.lama else { return }
            let rect = inpaintingRects.largestBoundingRect()
            let imgs = image.processForInpainting(mask: mask, cropFrame: rect, targetSize: CGSize(width: kImageSize, height: kImageSize))
            guard let imgBuffer  = imgs.img.buffer,
                  let maskBuffer = imgs.mask.grayBuffer else {
                completion(nil, nil)
                return
            }
            do {
                let result = try lama.prediction(image: imgBuffer, mask: maskBuffer)
                guard let outImage = result.output.uiImage else {
                    completion(nil, nil)
                    return
                }
                let finalImage = imgs.transpose.writeBack(to: image, subImg: outImage)
                DispatchQueue.main.async { completion(finalImage, nil) }
            } catch {
                AppLogger.inpaint.error("LaMa prediction failed: \(error)")
                completion(nil, error as NSError)
            }
        }
    }

    func preload() {
        workQueue.async {
            do {
                self.lama = try LaMaFP16_1024(configuration: self.config)
            } catch {
                AppLogger.inpaint.fault("LaMa model load failed: \(error)")
            }
        }
    }
}

let kImageSize = 1024

// Shared GPU-accelerated CIContext for the entire inpainting pipeline.
// Reusing a single context avoids repeated GPU state allocation per operation.
private let lamaCIContext = CIContext(options: [.useSoftwareRenderer: false])

// MARK: - CVPixelBuffer / UIImage buffers

extension UIImage {
    var buffer: CVPixelBuffer? {
        guard let cg = cgImage else { return nil }
        return try? MLFeatureValue(cgImage: cg, pixelsWide: kImageSize, pixelsHigh: kImageSize,
                                   pixelFormatType: kCVPixelFormatType_32ARGB).imageBufferValue
    }

    var grayBuffer: CVPixelBuffer? {
        guard let cg = cgImage else { return nil }
        return try? MLFeatureValue(cgImage: cg, pixelsWide: kImageSize, pixelsHigh: kImageSize,
                                   pixelFormatType: kCVPixelFormatType_OneComponent8).imageBufferValue
    }
}

// MARK: - Hard write-back (fallback only)

extension UIImage {
    func writeBack(image: UIImage, to position: CGPoint) -> UIImage {
        UIGraphicsImageRenderer(size: size).image { _ in
            draw(at: .zero)
            image.draw(in: CGRect(origin: position, size: image.size))
        }
    }
}

// MARK: - CGRect arithmetic

extension CGRect {
    static func /= (lhs: inout CGRect, rhs: CGFloat) { lhs = lhs / rhs }
    static func /  (lhs: CGRect, rhs: CGFloat) -> CGRect {
        CGRect(x: lhs.origin.x / rhs, y: lhs.origin.y / rhs,
               width: lhs.size.width / rhs, height: lhs.size.height / rhs)
    }
    static func *= (lhs: inout CGRect, rhs: CGFloat) { lhs = lhs * rhs }
    static func *  (lhs: CGRect, rhs: CGFloat) -> CGRect {
        CGRect(x: lhs.origin.x * rhs, y: lhs.origin.y * rhs,
               width: lhs.size.width * rhs, height: lhs.size.height * rhs)
    }
}

// MARK: - Mask helpers

/// Expand white regions by `dilation` pixels then soften edges by `blur` pixels.
/// Both values are in the pixel space of the input mask image.
private func dilateAndFeather(_ mask: UIImage, dilation: CGFloat, blur: CGFloat) -> UIImage? {
    guard let ci = CIImage(image: mask) else { return nil }

    guard let morph = CIFilter(name: "CIMorphologyMaximum") else { return nil }
    morph.setValue(ci, forKey: kCIInputImageKey)
    morph.setValue(dilation, forKey: kCIInputRadiusKey)
    guard let dilated = morph.outputImage else { return nil }

    guard let gaussian = CIFilter(name: "CIGaussianBlur") else { return nil }
    gaussian.setValue(dilated, forKey: kCIInputImageKey)
    gaussian.setValue(blur, forKey: kCIInputRadiusKey)
    guard let blurred = gaussian.outputImage?.cropped(to: ci.extent) else { return nil }

    guard let cg = lamaCIContext.createCGImage(blurred, from: ci.extent) else { return nil }
    return UIImage(cgImage: cg)
}

/// Composites `inpainted` over `base` at `position` using `mask` to control opacity.
/// Where mask = white → inpainted pixel; where mask = black → original pixel.
/// CIImage y=0 is at bottom; UIKit y=0 is at top — the y coordinate is flipped accordingly.
private func maskedWriteBack(base: UIImage, inpainted: UIImage, mask: UIImage, at position: CGPoint) -> UIImage {
    guard let ciBase     = CIImage(image: base),
          let ciInpaint  = CIImage(image: inpainted),
          let ciMask     = CIImage(image: mask),
          let blend      = CIFilter(name: "CIBlendWithMask") else {
        return base.writeBack(image: inpainted, to: position)
    }

    // Flip y: UIKit measures from the top; CIImage measures from the bottom.
    let ciY = base.size.height - position.y - inpainted.size.height
    let t   = CGAffineTransform(translationX: position.x, y: ciY)

    blend.setValue(ciInpaint.transformed(by: t),  forKey: kCIInputImageKey)
    blend.setValue(ciBase,                         forKey: kCIInputBackgroundImageKey)
    blend.setValue(ciMask.transformed(by: t),      forKey: kCIInputMaskImageKey)

    guard let output = blend.outputImage else {
        return base.writeBack(image: inpainted, to: position)
    }

    guard let cg = lamaCIContext.createCGImage(output, from: ciBase.extent) else {
        return base.writeBack(image: inpainted, to: position)
    }
    return UIImage(cgImage: cg)
}

// MARK: - processForInpainting

extension UIImage {

    struct TransposeInfo {
        let position: CGPoint
        let originalSize: CGSize
        /// Original (pre-dilation) mask at 1024 × 1024 for use in the blend composite.
        let cropMask: UIImage

        /// Writes the LaMa output back into `img`, blending only the masked region.
        func writeBack(to img: UIImage, subImg: UIImage) -> UIImage {
            let scaledInpainted = subImg.scaleTo(size: originalSize)
            // Adaptive blend feather: targets ~10px of soft transition in original-image
            // pixel space. scaleToLama > 1 for small crops (padded to 1024),
            // < 1 for large crops — so the 1024-space radius scales accordingly.
            let scaleToLama   = CGFloat(kImageSize) / originalSize.width
            let blendDilation = min(20, max(6, 10 * scaleToLama))
            let blendBlur     = blendDilation * 0.8
            let expandedMask  = dilateAndFeather(cropMask, dilation: blendDilation, blur: blendBlur) ?? cropMask
            let blendMask     = expandedMask.scaleTo(size: originalSize)
            return maskedWriteBack(base: img, inpainted: scaledInpainted, mask: blendMask, at: position)
        }
    }

    func processForInpainting(mask: UIImage, cropFrame: CGRect, targetSize: CGSize) -> (img: UIImage, mask: UIImage, transpose: TransposeInfo) {
        var realCropFrame = cropFrame
        let widthScale  = mask.size.width  / size.width
        let heightScale = mask.size.height / size.height

        if widthScale > heightScale {
            realCropFrame.origin.x -= CGFloat(Int((mask.size.width - size.width * heightScale) / 2))
            realCropFrame /= heightScale
        } else {
            realCropFrame.origin.y -= CGFloat(Int((mask.size.height - size.height * widthScale) / 2))
            realCropFrame /= widthScale
        }
        realCropFrame = realCropFrame.ceil()

        var newCropFrame = realCropFrame
        if cropFrame.width < targetSize.width && cropFrame.height < targetSize.height {
            // Small object: pad to model size so LaMa sees full surrounding context.
            newCropFrame.size.width  = targetSize.width
            newCropFrame.size.height = targetSize.height
            newCropFrame.origin.x = realCropFrame.origin.x - CGFloat(Int((targetSize.width  - realCropFrame.size.width)  / 2))
            newCropFrame.origin.y = realCropFrame.origin.y - CGFloat(Int((targetSize.height - realCropFrame.size.height) / 2))
        } else {
            // Large object: make square, then expand by 20 % so LaMa has surrounding
            // texture to synthesise a believable fill beyond the tight boundary.
            let maxSide = max(newCropFrame.width, newCropFrame.height)
            newCropFrame.size = CGSize(width: maxSide, height: maxSide)
            let pad = maxSide * 0.20
            newCropFrame = newCropFrame.insetBy(dx: -pad, dy: -pad)
            // Clamp expanded size to image bounds before origin clamping below.
            newCropFrame.size.width  = min(newCropFrame.width,  size.width)
            newCropFrame.size.height = min(newCropFrame.height, size.height)
        }

        let imageSize = size
        if newCropFrame.origin.x < 0 {
            newCropFrame.origin.x = 0
        } else if newCropFrame.maxX > imageSize.width {
            newCropFrame.origin.x = imageSize.width - newCropFrame.width
        }
        if newCropFrame.origin.y < 0 {
            newCropFrame.origin.y = 0
        } else if newCropFrame.maxY > imageSize.height {
            newCropFrame.origin.y = imageSize.height - newCropFrame.height
        }
        newCropFrame = newCropFrame.ceil()

        let croppedImage = crop(to: newCropFrame)

        var maskCropFrame = newCropFrame
        if widthScale > heightScale {
            maskCropFrame *= heightScale
            maskCropFrame.origin.x += CGFloat(Int((mask.size.width - size.width * heightScale) / 2.0))
        } else {
            maskCropFrame *= widthScale
            maskCropFrame.origin.y += CGFloat(Int((mask.size.height - size.height * widthScale) / 2.0))
        }
        maskCropFrame = maskCropFrame.ceil()
        let croppedMask = mask.crop(to: maskCropFrame)

        // Scale the mask to the model input resolution.
        let rawMaskScaled = croppedMask.scaleTo(size: targetSize)

        // Adaptive dilation: targets ~12px coverage in original-image pixel space.
        // scaleToLama = 1024 / cropWidth:
        //   > 1 for small crops (padded to 1024) — dilation stays moderate (≥8px)
        //   < 1 for large crops (>1024px wide)   — dilation shrinks to avoid over-erasing background
        // Clamped to [8, 60] in 1024-space to guard against extreme aspect ratios.
        let scaleToLama   = targetSize.width / newCropFrame.width
        let adaptDilation = min(60, max(8, 12 * scaleToLama))
        let adaptBlur     = min(25, max(4, adaptDilation * 0.5))
        let lamaInputMask = dilateAndFeather(rawMaskScaled, dilation: adaptDilation, blur: adaptBlur) ?? rawMaskScaled

        let transposeInfo = TransposeInfo(
            position:     newCropFrame.origin,
            originalSize: newCropFrame.size,
            cropMask:     rawMaskScaled
        )
        return (img: croppedImage, mask: lamaInputMask, transpose: transposeInfo)
    }
}

// MARK: - CGRect array

extension Array where Element == CGRect {
    func largestBoundingRect() -> CGRect {
        guard !isEmpty else { return .zero }
        var minX = CGFloat.greatestFiniteMagnitude, minY = CGFloat.greatestFiniteMagnitude
        var maxX: CGFloat = 0, maxY: CGFloat = 0
        for rect in self {
            minX = Swift.min(minX, rect.minX); minY = Swift.min(minY, rect.minY)
            maxX = Swift.max(maxX, rect.maxX); maxY = Swift.max(maxY, rect.maxY)
        }
        return CGRect(x: minX, y: minY, width: maxX - minX, height: maxY - minY)
    }
}
