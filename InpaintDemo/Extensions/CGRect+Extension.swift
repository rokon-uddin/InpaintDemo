//
//  CGRect+Extension.swift
//  InpaintDemo
//

import Foundation
internal import CoreGraphics


extension CGRect {
    func ceil() -> CGRect {
        return CGRect(x: Darwin.ceil(self.origin.x),
                      y: Darwin.ceil(self.origin.y),
                      width: Darwin.ceil(self.size.width),
                      height: Darwin.ceil(self.size.height))
    }
}

extension Comparable {
    func clamped(to range: ClosedRange<Self>) -> Self {
        Swift.min(Swift.max(self, range.lowerBound), range.upperBound)
    }
}