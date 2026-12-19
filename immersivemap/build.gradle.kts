plugins {
    alias(libs.plugins.android.library)
    alias(libs.plugins.kotlin.compose)
}

// The ABIs the engine is built for: 64-bit devices, and the emulator of an Intel machine.
val engineAbis = listOf("arm64-v8a", "x86_64")
val engineDirectory = rootProject.layout.projectDirectory.dir("engine")
val rendererDirectory = rootProject.layout.projectDirectory.dir("renderer")
val engineLibraries = layout.buildDirectory.dir("engine/jniLibs")
val engineBinding = layout.buildDirectory.dir("generated/uniffi/kotlin")
val engineAssets = layout.buildDirectory.dir("generated/engine/assets")
val engineMetadata = layout.buildDirectory.file("engine/metadata.json")

android {
    namespace = "io.github.artembobkin.immersivemap"
    compileSdk {
        version = release(37) {
            minorApiLevel = 2
        }
    }
    ndkVersion = "28.2.13676358"

    defaultConfig {
        // Android 10: Vulkan 1.1 on every 64-bit device.
        minSdk = 29
        ndk {
            abiFilters += engineAbis
        }
    }

    buildFeatures {
        compose = true
    }

    sourceSets {
        getByName("main") {
            jniLibs.directories.add(engineLibraries.get().asFile.path)
            kotlin.directories.add(engineBinding.get().asFile.path)
            assets.directories.add(engineAssets.get().asFile.path)
        }
    }
}

// The engine is Rust (`engine/`), built for Android by cargo-ndk into the
// library's native libraries. `cargo install cargo-ndk` and the Rust targets
// of `engineAbis` are needed once (README.md).
// Gradle's daemon does not always inherit a shell's PATH: cargo is looked for where rustup puts it too.
val cargoPath = System.getProperty("user.home").let { home ->
    listOf("$home/.cargo/bin", "/opt/homebrew/opt/rustup/bin", System.getenv("PATH")).joinToString(":")
}
val buildEngine = tasks.register<Exec>("buildEngine") {
    description = "Builds the Rust engine for Android with cargo-ndk."
    group = "build"
    workingDir = engineDirectory.asFile
    inputs.dir(engineDirectory.dir("src"))
    inputs.file(engineDirectory.file("Cargo.toml"))
    inputs.file(engineDirectory.file("Cargo.lock"))
    inputs.dir(rendererDirectory.dir("src"))
    inputs.file(rendererDirectory.file("Cargo.toml"))
    outputs.dir(engineLibraries)
    environment("PATH", cargoPath)
    val ndkDirectory = androidComponents.sdkComponents.ndkDirectory
    doFirst {
        environment("ANDROID_NDK_HOME", ndkDirectory.get().asFile.absolutePath)
    }
    commandLine(
        listOf("cargo", "ndk") + engineAbis.flatMap { listOf("-t", it) } +
            listOf("--platform", "29", "-o", engineLibraries.get().asFile.path, "build", "--release"),
    )
}

// The Kotlin binding, which UniFFI generates from the built engine's
// interface (`engine/uniffi.toml` names its package), with the UniFFI the
// engine is built with.
val generateEngineBinding = tasks.register<Exec>("generateEngineBinding") {
    description = "Generates the engine's Kotlin binding with UniFFI."
    group = "build"
    dependsOn(buildEngine)
    workingDir = engineDirectory.asFile
    val library = engineLibraries.map { it.file("${engineAbis.first()}/libimmersive_map_engine.so") }
    inputs.file(library)
    inputs.file(engineDirectory.file("uniffi.toml"))
    outputs.dir(engineBinding)
    environment("PATH", cargoPath)
    doFirst {
        delete(engineBinding)
    }
    commandLine(
        "cargo", "run", "--quiet", "--features", "bindgen", "--bin", "uniffi-bindgen", "--",
        "generate", "--library", library.get().asFile.path, "--language", "kotlin",
        "--out-dir", engineBinding.get().asFile.path, "--no-format",
    )
}

// The core's assets the app ships (the overview archive of the globe, the
// label atlases and the POI sprites, the trees' models and zones) and the day's and the night's style
// files, written from the core the engine is pinned to (`map-assets`,
// `map-style-file`).
val writeEngineAssets = tasks.register<Exec>("writeEngineAssets") {
    description = "Writes the core's assets (the overview archive, the label images, the trees' models and zones, the style files) into the library's assets."
    group = "build"
    workingDir = engineDirectory.asFile
    inputs.file(engineDirectory.file("Cargo.toml"))
    inputs.file(engineDirectory.file("Cargo.lock"))
    inputs.file(engineDirectory.file("engine-assets.rs"))
    outputs.files(
        listOf("overview.pmtiles", "atlas.webp", "atlas.json", "atlas_thin.webp", "atlas_thin.json", "poi_sprites.webp", "poi_sprites.json", "tree_broadleaf.immtree", "tree_palm.immtree", "tree_conifer.immtree", "tree_umbrella_pine.immtree", "tree_acacia.immtree", "tree_zones.imtz", "day.imstyle", "night.imstyle")
            .map { name -> engineAssets.map { it.file("immersivemap/$name") } },
    )
    environment("PATH", cargoPath)
    commandLine(
        "cargo", "run", "--quiet", "--locked", "--features", "assets", "--bin", "engine-assets", "--",
        engineAssets.get().dir("immersivemap").asFile.path,
    )
}

// The engine's Rust crates as Cargo resolves them for the device: what the
// open source notices list.
val readEngineMetadata = tasks.register<Exec>("readEngineMetadata") {
    description = "Reads the engine's dependencies from Cargo."
    group = "build"
    workingDir = engineDirectory.asFile
    inputs.file(engineDirectory.file("Cargo.toml"))
    inputs.file(engineDirectory.file("Cargo.lock"))
    outputs.file(engineMetadata)
    environment("PATH", cargoPath)
    val output = engineMetadata.get().asFile
    doFirst {
        output.parentFile.mkdirs()
        standardOutput = output.outputStream()
    }
    commandLine("cargo", "metadata", "--format-version", "1", "--locked", "--filter-platform", "aarch64-linux-android")
}

// The open source notices the library ships (`ImmersiveMapNotices`): the
// map's data, the Java and Kotlin dependencies, and every Rust crate the
// engine links, with its licence, its source and its licence files' text.
val writeEngineNotices = tasks.register("writeEngineNotices") {
    description = "Writes the open source notices of the library and its engine."
    group = "build"
    dependsOn(readEngineMetadata)
    val metadata = engineMetadata.get().asFile
    val notices = engineAssets.map { it.file("immersivemap/NOTICES.txt") }.get().asFile
    val header = layout.projectDirectory.file("notices-header.txt").asFile
    inputs.file(metadata)
    inputs.file(header)
    outputs.file(notices)
    doLast {
        notices.parentFile.mkdirs()
        notices.writeText(engineNoticesText(header.readText(), metadata.readText()))
    }
}

tasks.named("preBuild") {
    dependsOn(generateEngineBinding, writeEngineAssets, writeEngineNotices)
}

dependencies {
    implementation(platform(libs.compose.bom))
    implementation(libs.compose.ui)
    implementation(libs.compose.foundation)
    implementation(libs.jna) { artifact { type = "aar" } }
    implementation(libs.androidx.annotation)
}

/**
 * The notices' text: the header as written, then every crate the engine
 * links on the device (its normal dependencies, walked from the engine),
 * with its version, licence and source, then the licence files the crates
 * ship, each text once with the crates that ship it.
 */
fun engineNoticesText(header: String, metadataJson: String): String {
    @Suppress("UNCHECKED_CAST")
    val metadata = groovy.json.JsonSlurper().parseText(metadataJson) as Map<String, Any?>
    @Suppress("UNCHECKED_CAST")
    val packages = (metadata["packages"] as List<Map<String, Any?>>).associateBy { it["id"] as String }
    @Suppress("UNCHECKED_CAST")
    val resolve = metadata["resolve"] as Map<String, Any?>
    @Suppress("UNCHECKED_CAST")
    val nodes = (resolve["nodes"] as List<Map<String, Any?>>).associateBy { it["id"] as String }
    val root = resolve["root"] as String
    val linked = sortedSetOf<String>()
    val pending = ArrayDeque(listOf(root))
    while (pending.isNotEmpty()) {
        val id = pending.removeFirst()
        if (!linked.add(id)) continue
        @Suppress("UNCHECKED_CAST")
        for (dependency in nodes.getValue(id)["deps"] as List<Map<String, Any?>>) {
            @Suppress("UNCHECKED_CAST")
            val kinds = dependency["dep_kinds"] as List<Map<String, Any?>>
            if (kinds.any { it["kind"] == null }) pending.addLast(dependency["pkg"] as String)
        }
    }
    linked.remove(root)
    val crates = linked.map(packages::getValue).sortedWith(compareBy({ it["name"] as String }, { it["version"] as String }))
    val licenceName = Regex("^(LICEN[CS]E|COPYING|NOTICE|UNLICENSE)([-._].*)?$", RegexOption.IGNORE_CASE)
    // Each licence text once, with the crates that ship it.
    val texts = linkedMapOf<String, MutableList<String>>()
    val list = StringBuilder()
    for (crate in crates) {
        val name = "${crate["name"]} ${crate["version"]}"
        val source = (crate["repository"] as String?) ?: "https://crates.io/crates/${crate["name"]}"
        list.append("- $name: ${crate["license"] ?: "see its source"}, $source\n")
        val folder = File(crate["manifest_path"] as String).parentFile
        val files = folder.listFiles { file -> file.isFile && licenceName.matches(file.name) }.orEmpty().sortedBy { it.name }
        for (file in files) texts.getOrPut(file.readText().trim()) { mutableListOf() }.add(name)
    }
    val out = StringBuilder(header.trimEnd()).append("\n\n")
    out.append("THE ENGINE'S RUST CRATES\n\n")
    out.append("The engine links these crates. A crate whose licence text is not below ships none in its package; its source has it.\n\n")
    out.append(list).append("\n")
    out.append("LICENCE TEXTS\n")
    for ((text, names) in texts) {
        out.append("\n").append("=".repeat(72)).append("\n")
        out.append(names.distinct().joinToString(", ")).append("\n")
        out.append("=".repeat(72)).append("\n\n").append(text).append("\n")
    }
    return out.toString()
}
