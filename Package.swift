// swift-tools-version:6.0
import PackageDescription

let package = Package(
    name: "Motion",
    platforms: [.macOS("26.0"), .iOS("26.0")],
    products: [
        .library(name: "Motion", targets: ["Motion"]),
        .executable(name: "motion-bench", targets: ["motion-bench"]),
    ],
    targets: [
        .target(
            name: "Motion",
            path: "Sources/Motion",
            resources: [.copy("Resources")],
            linkerSettings: [
                .linkedFramework("Metal"),
                .linkedFramework("CoreML"),
                .linkedFramework("CoreVideo"),
                .linkedFramework("VideoToolbox"),
            ]
        ),
        .executableTarget(name: "motion-bench", dependencies: ["Motion"], path: "Sources/motion-bench"),
        .testTarget(name: "MotionTests", dependencies: ["Motion"], path: "Tests/MotionTests"),
    ],
    swiftLanguageModes: [.v5]
)
