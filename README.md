# On-Device Object Removal: Brush Masks, Vision Segmentation, and LaMa in Core ML

Most "remove object from photo" features ship as a network call: upload the image, wait for a server-side model, download the result. This post walks through the alternative — a fully on-device pipeline, extracted from a shipping iOS app called PixPerfect, that removes objects from photos using nothing but Core ML, Vision, and Core Image. No server, no upload, no per-request cost, and it works in airplane mode.

The full pipeline in the shipping app supports three ways to select what to remove: a freehand brush, a lasso that snaps to detected objects, and a "magic" tap that runs automatic instance segmentation. That's a lot of surface area for one post, so this one narrows to the two things that matter most for understanding the system: **how a mask gets made**, and **how LaMa turns a mask into a convincing removal**. The companion repo (`/InpaintDemo` alongside this post) implements the brush path end to end — pick a photo, paint over an object, tap Remove. The automatic-segmentation machinery (Vision's instance masks, DeepLabV3 semantic segmentation) is real, shipping code that I'll walk through in detail, but it isn't wired into the demo — treat that section as the on-ramp for adding "smart" selection later.

The demo project bundles the actual 1024×1024 LaMa Core ML model (`LaMaFP16_1024.mlpackage`, ~99MB) used in production, so everything you read here is runnable, not illustrative.

## Architecture in three stages

Every inpainting request in this system passes through the same three-stage pipeline, regardless of how the mask was produced:

1. **Mask source** — something decides which pixels are "object" (white) and which are "background" (black). This can be a human dragging a finger (brush), a lasso intersected against a Vision instance mask, or an automatic detector.
2. **Mask rendering** (`DrawingModel`) — whatever produced the selection gets rasterized into a single grayscale `UIImage`, the same size as the on-screen canvas, plus a bounding rect of "what actually needs to be reprocessed."
3. **Inpainting** (`InpaintingModel` → `LaMaImageInpenting`) — crops the source image and mask down to a region the Core ML model can consume, runs LaMa, and blends the result back into the full-resolution photo.

Stage 3 has no idea whether the mask came from a brush stroke or a neural network — it just sees white pixels and black pixels. That decoupling is what makes it possible to swap mask sources without touching the inpainting code at all, and it's why the demo can drop the segmentation UI entirely and still produce identical inpainting quality to the full app.

## Two ways to make a mask

The demo implements the simplest possible mask source: a brush. The user drags a finger across the object; every point gets recorded, smoothed, and rasterized into a white stroke on a black canvas.

The full app also offers automatic segmentation — tap an object and Vision (or a DeepLabV3 fallback) finds its boundary for you. That machinery is genuinely interesting and worth understanding even if you don't ship it on day one, so the next section walks through it using the real production code. If you just want the brush-and-LaMa mechanics, skip to "The brush-based mask."

## Automatic segmentation background (not in the demo)

### Vision's built-in instance segmentation

iOS ships a request type purpose-built for this: `VNGenerateForegroundInstanceMaskRequest`. Point it at an image and it returns one mask per salient foreground object, no custom model required.

```swift
func detect(cgImage: CGImage, sourceImage: UIImage) throws -> [DetectedObject] {
    let request = VNGenerateForegroundInstanceMaskRequest()
    let hdl = VNImageRequestHandler(cgImage: cgImage, options: [:])
    try hdl.perform([request])
    guard let obs = request.results?.first, !obs.allInstances.isEmpty else { return [] }
    observation = obs
    handler = hdl
    return buildVisionThumbnails(obs: obs, sourceImage: sourceImage)
}
```

The result, a `VNInstanceMaskObservation`, doesn't hand you images directly — it hands you an `allInstances: IndexSet` of instance IDs and a `CVPixelBuffer` where each pixel's value is the ID of the instance that owns it (0 = background). To turn a set of selected IDs into an actual mask image, you call `generateScaledMaskForImage(forInstances:from:)`, which does the buffer-to-image work for you:

```swift
func generateMask(instances: IndexSet, displayRect: CGRect, viewSize: CGSize) throws -> MaskResult? {
    guard let obs = observation, let hdl = handler, !instances.isEmpty else { return nil }
    let buffer = try obs.generateScaledMaskForImage(forInstances: instances, from: hdl)
    return Self.buildVisionMask(from: buffer, displayRect: displayRect, viewSize: viewSize)
}
```

This is genuinely the easy case: no custom model, no post-processing, and Vision already gives you per-instance separation for free. The catch is that `VNGenerateForegroundInstanceMaskRequest` is a saliency model — it's good at "obvious foreground subject" and can come back empty on cluttered scenes, low-contrast objects, or backgrounds it doesn't judge as separable. That's the reason a fallback exists at all.

### DeepLabV3: semantic segmentation, and the problem with it

DeepLabV3 is a classic semantic segmentation CNN — for every pixel, it outputs a class index (person, car, dog, background, …) from the 20-class PASCAL VOC set. Running it through Vision looks like any other Core ML request:

```swift
func segmentWithDeepLab(cgImage: CGImage, imageSize: CGSize) async {
    await loadDeepLabIfNeeded()
    guard let model = deepLabModel else { return }
    let req = VNCoreMLRequest(model: model)
    req.imageCropAndScaleOption = .scaleFill
    let hdl = VNImageRequestHandler(cgImage: cgImage, options: [:])
    try? hdl.perform([req])
    guard let array = (req.results as? [VNCoreMLFeatureValueObservation])?
              .first?.featureValue.multiArrayValue else { return }
    let seg = await MainActor.run { SegmentationResultMLMultiArray(mlMultiArray: array) }
    segResult = seg
    buildComponentMap(seg: seg)
}
```

(`loadDeepLabIfNeeded` constructs the `VNCoreMLModel` on the main actor — `MLModelConfiguration`-backed model init has actor affinity requirements that make this necessary, not optional.)

Here's the problem semantic segmentation creates for an object-removal feature: the output is a per-pixel *class* map, not a per-*object* map. Two dogs standing next to each other come back as one undifferentiated "dog" blob, because the model was never asked to separate instances — only classes. If the user wants to erase one dog and keep the other, a raw DeepLab mask can't express that.

The fix is a connected-component flood fill over the class map: walk every pixel, and any 4-connected group of same-class pixels becomes its own labeled instance, independent of what other same-class regions exist elsewhere in the frame.

```swift
private func buildComponentMap(seg: SegmentationResultMLMultiArray) {
    let cols = seg.segmentationmapWidthSize
    let rows = seg.segmentationmapHeightSize
    var labels = [Int](repeating: 0, count: rows * cols)
    var nextLabel = 1
    let neighbours = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    for startRow in 0..<rows {
        for startCol in 0..<cols {
            let si = startRow * cols + startCol
            guard labels[si] == 0 else { continue }
            let cls = seg[startRow, startCol]
            guard cls > 0 else { continue }

            let label = nextLabel; nextLabel += 1
            labels[si] = label
            var queue = [(startRow, startCol)]
            var head = 0
            while head < queue.count {
                let (r, c) = queue[head]; head += 1
                for (dr, dc) in neighbours {
                    let nr = r + dr, nc = c + dc
                    guard nr >= 0, nr < rows, nc >= 0, nc < cols else { continue }
                    let ni = nr * cols + nc
                    guard labels[ni] == 0, seg[nr, nc] == cls else { continue }
                    labels[ni] = label
                    queue.append((nr, nc))
                }
            }
        }
    }
    componentLabels = labels
    // componentInfoMap[label] separately records each component's class, pixel count, and bbox
}
```

This is a textbook BFS flood fill, nothing exotic — but it's the piece that turns "a map of classes" into "a set of objects," and it's easy to miss if you only skim DeepLab tutorials that stop at visualizing the raw class map.

### Selecting instances under a lasso

Both segmentation paths need to answer the same question: "which detected object(s) does this freehand lasso path cover?" The naive approach — testing the lasso polygon against every pixel — is wasteful at full resolution, so both `instancesOverlapping(lasso:imageSize:)` (Vision) and `deepLabComponentsUnderLasso(lasso:imageSize:)` (DeepLab) use the same trick: sample a sparse ~100×100 grid inside the lasso's bounding box, tally which instance/component ID each sample point lands on, then keep only IDs that account for at least 20% of the hits:

```swift
let bounds = lasso.boundingBox
let stepX = max(1.0 / scaleX, bounds.width / 100)
let stepY = max(1.0 / scaleY, bounds.height / 100)
var hitCount: [Int: Int] = [:]
// ...walk the grid, lasso.contains(point), tally hitCount[instanceID] += 1...
let threshold = max(1, totalHits / 5)
return IndexSet(hitCount.filter { $0.value >= threshold }.map(\.key))
```

The DeepLab variant goes one step further: after finding "anchor" components the lasso directly touched, it computes the *dominant class* among the anchors and expands the search by a fixed margin around their union bounding box, picking up same-class fragments the sparse sampler might have skipped — without reaching into unrelated regions of the photo. It's a small piece of domain-specific heuristics that meaningfully improves lasso-selection accuracy without requiring dense per-pixel sampling.

### Upsampling a coarse mask without losing edges

DeepLabV3's output is a coarse ~513×513 grid, far lower resolution than the source photo. Naively scaling it up gives you blocky, inaccurate boundaries. The fix is `CIEdgePreserveUpsampleFilter`, a Core Image filter designed exactly for this: it upsamples a small image while using a full-resolution "guide" image to snap boundaries to real edges.

```swift
filter.setValue(ciGuide, forKey: kCIInputImageKey)       // full-res source photo
filter.setValue(ciMask,  forKey: "inputSmallImage")       // coarse 513×513 mask
filter.setValue(3.0,     forKey: "inputSpatialSigma")
filter.setValue(0.08,    forKey: "inputLumaSigma")
```

It's an underused filter — most people reach for a bilinear or Lanczos upscale and wonder why segmentation edges look mushy. Feeding the original photo as the guide is what makes this filter genuinely different from a generic upscale.

None of this — Vision instances, DeepLab, connected components, lasso sampling, edge-preserving upsampling — ships in the demo project. It's here because it's the natural next step once brush-and-remove is working, and because the code above is real and load-bearing in production, not a simplified teaching example.

## The brush-based mask (what the demo implements)

The demo's mask source is deliberately the simplest one available: `DrawingModel` records raw touch points as the user drags, and turns them into a mask image on demand.

```swift
struct BrushStroke {
    var points: [CGPoint]
    var width: CGFloat
}

var brushStrokes: [BrushStroke] = []
var currentPoints: [CGPoint] = []

func beginStroke(at point: CGPoint) { currentPoints = [point] }
func continueStroke(to point: CGPoint) { currentPoints.append(point) }
func endStroke() {
    guard !currentPoints.isEmpty else { return }
    brushStrokes.append(BrushStroke(points: currentPoints, width: brushSize))
    currentPoints = []
}
```

Undo is a plain array pop — no need for the "kind"-tagged history the full app uses to interleave brush strokes and vision masks in one undo stack, since the demo only has one kind of mark.

The one piece of real geometry here is stroke smoothing. Raw `DragGesture` samples are jagged — quantized to however often the touch driver fires — so both the on-screen preview and the exported mask apply the same quad-curve smoothing to each pair of consecutive points, curving toward their midpoint:

```swift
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
```

This exact function backs two different renderers: SwiftUI's `Canvas` draws it live as `Path` for the on-screen preview, and `exportGrayscaleMask` draws the equivalent curve as a `UIBezierPath` stroke onto an offscreen `UIGraphicsImageRenderer` to produce the actual mask fed to LaMa. Those two renderers must agree pixel-for-pixel on where the boundary falls — if the SwiftUI preview curves one way and the exported mask curves another, the user paints over an object and the erased region visibly doesn't match what they saw on screen. Duplicating the same math into both code paths, rather than trying to share a single `Path`-to-mask conversion, is what keeps them honest.

The other piece worth calling out is `drawBounds(displayScale:)` — it isn't used for rendering at all, it's an optimization signal for stage 3. It unions the bounding rects of every stroke, pads them slightly, and hands back a single `CGRect` in pixel space:

```swift
func drawBounds(displayScale: CGFloat) -> [CGRect] {
    var rects: [CGRect] = []
    for stroke in brushStrokes {
        // ...bounding box of stroke.points, padded by stroke.width / 2 + 1...
    }
    guard !rects.isEmpty else { return [] }
    return [rects.reduce(CGRect.null) { $0.union($1) }.insetBy(dx: -5, dy: -5)]
}
```

This is the difference between running LaMa on a 60×60 pixel scribble versus the entire photo. The next section covers exactly how that bounding rect gets used.

## The LaMa inpainting pipeline in depth

LaMa (Large Mask Inpainting) is a fully-convolutional CNN trained specifically to fill large missing regions convincingly — it's what makes the removed area look plausible instead of smeared. The Core ML port used here (`LaMaFP16_1024`) takes a 1024×1024 RGB image and a 1024×1024 single-channel mask, and returns a 1024×1024 inpainted RGB image.

### Compute unit choice, and why it needs an entitlement

```swift
lazy var config: MLModelConfiguration = {
    let config = MLModelConfiguration()
    // LaMa 1024 exceeds ANE memory limits; CPU+GPU gives full FP16 throughput
    // without the failed ANE compile.
    config.computeUnits = .cpuAndGPU
    return config
}()
```

The obvious choice for a Core ML model is `.all`, letting the OS pick the Apple Neural Engine when it can. LaMa at 1024×1024 resolution is large enough that the ANE compiler rejects it outright on some devices — the model exceeds ANE's working memory budget. Forcing `.cpuAndGPU` sidesteps the failed compile entirely and, in practice, still runs fast because the GPU handles the convolutions well. The tradeoff is memory pressure: running a model this size on CPU+GPU is hungry enough that the app needs the `com.apple.developer.kernel.increased-memory-limit` entitlement, or it risks getting jetsam-killed mid-inference on device.

The model itself is loaded lazily on a background queue at `InpaintingModel` init time, not on first use — a `preload()` call fires as soon as the editing session starts, so the multi-hundred-millisecond Core ML compile/load cost is absorbed before the user has even finished drawing their first stroke, rather than causing a visible hitch on the first "Remove" tap.

### UIImage to CVPixelBuffer, the short way

Core ML wants `CVPixelBuffer` inputs, not `UIImage`. The usual blog-post approach is manually calling `CVPixelBufferCreate` and drawing into a `CGContext`. There's a shorter path through `MLFeatureValue`:

```swift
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
```

`MLFeatureValue(cgImage:pixelsWide:pixelsHigh:pixelFormatType:)` does the resize-and-convert in one call, and `.imageBufferValue` hands back the pixel buffer directly. Two pixel formats are needed because the two inputs mean different things to the model: `32ARGB` for the full-color source image, `OneComponent8` (single 8-bit channel) for the mask, where each pixel is just an opacity value.

### Cropping intelligently instead of running on the full photo

Feeding LaMa the entire photo every time would be correct but slow, and would waste the model's fixed 1024×1024 input budget on background pixels that don't need reprocessing. `processForInpainting(mask:cropFrame:targetSize:)` decides what region to actually crop and feed the model, branching on how big the selection is relative to the model's input size:

```swift
if cropFrame.width < targetSize.width && cropFrame.height < targetSize.height {
    // Small object: pad to model size so LaMa sees full surrounding context.
    newCropFrame.size.width  = targetSize.width
    newCropFrame.size.height = targetSize.height
    newCropFrame.origin.x = realCropFrame.origin.x - CGFloat(Int((targetSize.width  - realCropFrame.size.width)  / 2))
    newCropFrame.origin.y = realCropFrame.origin.y - CGFloat(Int((targetSize.height - realCropFrame.size.height) / 2))
} else {
    // Large object: make square, then expand by 20% so LaMa has surrounding
    // texture to synthesise a believable fill beyond the tight boundary.
    let maxSide = max(newCropFrame.width, newCropFrame.height)
    newCropFrame.size = CGSize(width: maxSide, height: maxSide)
    let pad = maxSide * 0.20
    newCropFrame = newCropFrame.insetBy(dx: -pad, dy: -pad)
}
```

A small scribble (say, a 200×200px selection on a 2000px-wide photo) gets centered and padded out to a full 1024×1024 crop — LaMa gets a generous window of real surrounding texture to draw from, which is exactly what makes its fill convincing instead of a flat blur. A selection that's already larger than 1024px gets squared off and expanded by 20% instead, trading some surrounding context for coverage. Either way, the crop then gets clamped to stay inside the image bounds before the actual `crop(to:)` happens.

### Adaptive dilation and feathering, with real numbers

Both the mask fed *into* LaMa and the mask used to blend the result *back* need their edges softened — a hard-edged mask produces a visible seam. But the right amount of softening depends on how much the crop region was scaled to reach 1024px, so both radii are computed relative to `scaleToLama = targetSize.width / cropWidth`:

```swift
// Feeding LaMa: target ~12px of dilation in original-image pixel space
let scaleToLama = targetSize.width / newCropFrame.width
let adaptDilation = min(60, max(8, 12 * scaleToLama))
let adaptBlur = min(25, max(4, adaptDilation * 0.5))

// Blending the result back: target ~10px of feather, same idea
let scaleToLama2 = CGFloat(kImageSize) / originalSize.width
let blendDilation = min(20, max(6, 10 * scaleToLama2))
let blendBlur = blendDilation * 0.8
```

Worked example: a 2000px-wide selection gets `scaleToLama ≈ 1024/2000 ≈ 0.51` — the crop was *shrunk* to fit the model, so a 12px original-space dilation becomes roughly 6px in 1024-space (clamped up to the 8px floor). A tight 200px selection padded up to 1024 gets `scaleToLama ≈ 5.1` — the crop was heavily *enlarged*, so the same 12px target becomes ~61px in 1024-space (clamped down to the 60px ceiling). Without this scaling, a fixed dilation radius would look right at one crop size and wildly wrong at another — either barely touching the edge or eating half the surrounding photo.

Both dilation operations reuse the same small Core Image helper:

```swift
private func dilateAndFeather(_ mask: UIImage, dilation: CGFloat, blur: CGFloat) -> UIImage? {
    guard let ci = CIImage(image: mask) else { return nil }
    guard let morph = CIFilter(name: "CIMorphologyMaximum") else { return nil }
    morph.setValue(ci, forKey: kCIInputImageKey)
    morph.setValue(dilation, forKey: kCIInputRadiusKey)
    guard let dilated = morph.outputImage else { return nil }
    guard let gaussian = CIFilter(name: "CIGaussianBlur") else { return nil }
    gaussian.setValue(dilated, forKey: kCIInputImageKey)
    gaussian.setValue(blur, forKey: kCIInputRadiusKey)
    // ...crop and render to CGImage...
}
```

`CIMorphologyMaximum` expands white regions (dilation), then `CIGaussianBlur` softens the now-larger edge. The dilation matters beyond aesthetics: if the mask exactly traces the user's brush stroke with no expansion, LaMa is being asked to fill right up to the boundary of what it can see, with zero margin for the model's own uncertainty about where the object actually ends.

### Blending the result back, and the y-flip everyone hits once

LaMa's output is a small square crop; it needs to land back in the right position in the full-resolution photo, blended only within the (feathered) mask region:

```swift
private func maskedWriteBack(base: UIImage, inpainted: UIImage, mask: UIImage, at position: CGPoint) -> UIImage {
    guard let ciBase = CIImage(image: base),
          let ciInpaint = CIImage(image: inpainted),
          let ciMask = CIImage(image: mask),
          let blend = CIFilter(name: "CIBlendWithMask") else {
        return base.writeBack(image: inpainted, to: position)
    }
    // CIImage measures from the bottom-left; UIKit measures from the top-left.
    let ciY = base.size.height - position.y - inpainted.size.height
    let t = CGAffineTransform(translationX: position.x, y: ciY)
    blend.setValue(ciInpaint.transformed(by: t), forKey: kCIInputImageKey)
    blend.setValue(ciBase, forKey: kCIInputBackgroundImageKey)
    blend.setValue(ciMask.transformed(by: t), forKey: kCIInputMaskImageKey)
    // ...render blend.outputImage to CGImage...
}
```

The `ciY` line is the fix for a mistake that's easy to make exactly once: `CIImage` coordinates start at the bottom-left of the image, while `UIImage`/`UIKit` coordinates start at the top-left. Skip the flip and your inpainted patch lands mirrored vertically, or offset by a wildly wrong amount — a bug that's obvious in a screenshot but confusing to debug from the math alone, since none of the individual filter calls look wrong in isolation.

### Bridging a completion handler into async/await

`LaMaImageInpenting.inpent` is written as an old-style completion-handler API, dispatched onto a private serial queue. `InpaintingModel` wraps it with `withCheckedContinuation` so the call site can just `await` it:

```swift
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
```

`isProcessing` and `undoStack` bookkeeping happen on the `@MainActor`-isolated model, before and after the `await` — the actual Core ML work runs on `LaMaImageInpenting`'s private `DispatchQueue`, off the main thread, and the continuation is what stitches the two execution contexts back together into one `async` call the SwiftUI view can call directly from a `Task`.

## Wiring it into the demo app

The demo's `ContentView` reduces the whole flow to four calls, in the exact order `InpaintingModel` expects:

```swift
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
```

Export the mask, compute the crop-worthy bounding rect, await the inpaint, clear the strokes on success. The `drawBounds` call is what keeps this fast in practice — without it, every "Remove" tap would run LaMa on a crop sized to the whole photo instead of just the painted region, discarding the entire optimization described above.

The rest of the demo — the `PhotosPicker` import, the brush `DragGesture`, the Undo and Save buttons — is straightforward SwiftUI plumbing you can read directly in `ContentView.swift`; nothing there needs further explanation once the model layer above makes sense.

## Gotchas and lessons learned

- **ANE compile failures are silent until you profile.** `.all` compute units will happily fall back to CPU+GPU when the ANE rejects a model, but that fallback isn't obviously logged — you may not notice until you check Instruments and see zero ANE utilization on a model you expected to run there. Setting `.cpuAndGPU` explicitly for large models documents the decision instead of leaving it implicit.
- **The increased-memory-limit entitlement isn't optional for this model size.** Without it, LaMa 1024 at CPU+GPU compute units is a plausible jetsam-kill candidate on older devices under memory pressure.
- **Duplicated smoothing math is a trap if you forget why it's duplicated.** It's tempting to "clean up" `DrawingModel` by sharing one smoothing function between the live preview and the mask export. Don't, unless you also unify the `Path`-based and `UIBezierPath`-based renderers — otherwise you'll get subtle disagreement between what the user sees and what gets sent to the model.
- **The dilation/feather constants are empirically tuned, not derived.** The 8–60px and 4–25px clamp ranges came from eyeballing results on real photos, not from a formula. Expect to re-tune them if you swap in a different inpainting model with different receptive-field behavior.
- **A 99MB model file has real packaging costs.** It inflates repo size, clone time, and — more importantly — final IPA size on the App Store. Worth knowing going in, not discovering at submission time.
- **Simulator performance is not representative.** Core ML on the iOS Simulator runs on the host Mac's CPU/GPU, not through the same ANE/GPU scheduling path as a physical device. Treat simulator inpaint timing as "does it work," not "is it fast enough."

## Wrapping up

The interesting architectural decision in this whole pipeline isn't the LaMa model itself — it's that mask *production* and mask *consumption* are fully decoupled. `InpaintingModel.inpaint(mask:drawBounds:)` doesn't know or care whether the white pixels in that mask came from a finger dragging across the screen or from a DeepLabV3 connected-component flood fill. That's what makes it reasonable to start with the simplest possible mask source — a brush — and add smarter selection later without touching the inpainting code at all.

Full source for the brush + LaMa demo is in `/InpaintDemo` alongside this post — open `InpaintDemo.xcodeproj`, build for the iOS Simulator, and it runs as-is with the bundled model. If you build the Vision/DeepLabV3 selection layer on top of it, the `DrawingModel`/`InpaintingModel` boundary described above is exactly where it plugs in.
