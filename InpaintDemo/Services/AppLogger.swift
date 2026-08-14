//
//  AppLogger.swift
//  InpaintDemo
//

import Foundation
import OSLog

/// Thin wrapper around `os.Logger`. Centralizes the subsystem so each module
/// just picks a category. Messages are emitted as public so Console.app stays
/// inspectable during development.
nonisolated
struct AppLogger: Sendable {
    private let logger: Logger

    init(category: String) {
        let subsystem = Bundle.main.bundleIdentifier ?? "com.example.InpaintDemo"
        self.logger = Logger(subsystem: subsystem, category: category)
    }

    func debug(_ message: String) {
        logger.debug("\(message, privacy: .public)")
    }

    func info(_ message: String) {
        logger.info("\(message, privacy: .public)")
    }

    func notice(_ message: String) {
        logger.notice("\(message, privacy: .public)")
    }

    func warning(_ message: String) {
        logger.warning("\(message, privacy: .public)")
    }

    func error(_ message: String) {
        logger.error("\(message, privacy: .public)")
    }

    func fault(_ message: String) {
        logger.fault("\(message, privacy: .public)")
    }
}

extension AppLogger {
    nonisolated static let inpaint = AppLogger(category: "Inpaint")
}
