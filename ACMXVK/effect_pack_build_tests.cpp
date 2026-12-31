#include "app/effect_pack.hpp"
#include "app/effect_pack_build.hpp"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

    namespace fs = std::filesystem;

    constexpr int skipped = 77; // CTest SKIP_RETURN_CODE

    bool has_pack(const fs::path &directory) {
        const fs::path manifest = directory / "effect.json";
        if (fs::exists(manifest)) {
            return true;
        }
        std::cout << "Skipping effect pack with missing manifest: " << manifest << '\n';
        return false;
    }

    class TemporaryDirectory {
      public:
        TemporaryDirectory() {
            const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
            path = fs::temp_directory_path() / ("acmxvk-effect-pack-build-" + std::to_string(suffix));
            fs::create_directories(path);
        }

        ~TemporaryDirectory() {
            std::error_code error;
            fs::remove_all(path, error);
        }

        TemporaryDirectory(const TemporaryDirectory &) = delete;
        TemporaryDirectory &operator=(const TemporaryDirectory &) = delete;

        fs::path path;
    };

    void expect(bool condition, const std::string &message) {
        if (!condition) {
            throw std::runtime_error(message);
        }
    }

    void copy_directory(const fs::path &source, const fs::path &destination) {
        fs::create_directories(destination);
        fs::copy(source, destination, fs::copy_options::recursive | fs::copy_options::overwrite_existing);
    }

    void write_text(const fs::path &path, const std::string &text) {
        fs::create_directories(path.parent_path());
        std::ofstream output(path, std::ios::out | std::ios::trunc);
        if (!output) {
            throw std::runtime_error("unable to write effect-pack test file");
        }
        output << text;
    }

    std::string read_text(const fs::path &path) {
        std::ifstream input(path, std::ios::binary);
        return {std::istreambuf_iterator<char>(input), {}};
    }

} // namespace

int main() {
    try {
        const fs::path fixtures = fs::path(ACMXVK_EFFECT_PACK_FIXTURE_DIRECTORY);
        if (!has_pack(fixtures / "build-three")) {
            return skipped;
        }
        TemporaryDirectory temporary;
        const fs::path pack_root = temporary.path / "build-three";
        copy_directory(fixtures / "build-three", pack_root);

        const acmxvk::EffectPack pack = acmxvk::load_effect_pack(pack_root / "effect.json");
        const fs::path build_root = pack_root / ".acmxvk-build";
        write_text(build_root / "old.frag.spv.acmxvk-tmp-1", "temporary");
        write_text(build_root / ".editor-preview/preview.frag.spv", "temporary");

        acmxvk::EffectPackBuildOptions options;
        options.glslc_executable = ACMXVK_TEST_GLSLC_EXECUTABLE;
        options.parallel_jobs = 2;
        const acmxvk::EffectPackBuildResult first = acmxvk::build_effect_pack(pack, options);
        expect(first.compiled == 3 && first.current == 0, "initial effect-pack build did not compile all three passes");
        expect(first.removed_temporary_files == 2, "stale effect-pack temporary files were not removed");
        expect(fs::is_regular_file(first.build_root / "effect-cache.json"), "effect-pack cache manifest was not written");

        const acmxvk::EffectPackBuildResult second = acmxvk::build_effect_pack(pack, options);
        expect(second.compiled == 0 && second.current == 3, "unchanged effect-pack build was not incremental");
        const acmxvk::EffectPackBuildResult loaded = acmxvk::load_effect_pack_cache(pack);
        expect(loaded.current == 3 && loaded.compiled_passes == second.compiled_passes, "validated effect-pack cache did not preserve pass order");

        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        write_text(pack_root / "common.glsl",
                   "vec3 pack_tint(vec3 color) {\n"
                   "    return color * vec3(1.0, 0.9, 0.95);\n"
                   "}\n");
        bool rejected_stale_cache = false;
        try {
            static_cast<void>(acmxvk::load_effect_pack_cache(pack));
        } catch (const std::exception &error) {
            rejected_stale_cache = std::string(error.what()).find("incompatible") != std::string::npos || std::string(error.what()).find("missing or stale") != std::string::npos;
        }
        expect(rejected_stale_cache, "stale effect-pack cache was accepted for activation");
        const acmxvk::EffectPackBuildResult include_update = acmxvk::build_effect_pack(pack, options);
        expect(include_update.compiled == 1 && include_update.current == 2, "changing an include did not rebuild exactly its dependent pass");

        const fs::path cache_manifest = build_root / "effect-cache.json";
        std::string metadata = read_text(cache_manifest);
        const std::string abi = "acmxvk-effect-abi-1";
        const std::size_t abi_position = metadata.find(abi);
        expect(abi_position != std::string::npos, "cache ABI metadata is missing");
        metadata.replace(abi_position, abi.size(), "acmxvk-effect-abi-0");
        write_text(cache_manifest, metadata);
        bool rejected_abi = false;
        try {
            static_cast<void>(acmxvk::load_effect_pack_cache(pack));
        } catch (const std::exception &) {
            rejected_abi = true;
        }
        expect(rejected_abi, "incompatible cache ABI was accepted");
        const acmxvk::EffectPackBuildResult abi_update = acmxvk::build_effect_pack(pack, options);
        expect(abi_update.compiled == 3, "incompatible cache ABI did not rebuild all passes");

        metadata = read_text(cache_manifest);
        const std::string target = "vulkan1.0";
        const std::size_t target_position = metadata.find(target);
        expect(target_position != std::string::npos, "cache Vulkan target metadata is missing");
        metadata.replace(target_position, target.size(), "vulkan9.9");
        write_text(cache_manifest, metadata);
        bool rejected_target = false;
        try {
            static_cast<void>(acmxvk::load_effect_pack_cache(pack));
        } catch (const std::exception &) {
            rejected_target = true;
        }
        expect(rejected_target, "incompatible Vulkan target was accepted");
        const acmxvk::EffectPackBuildResult target_update = acmxvk::build_effect_pack(pack, options);
        expect(target_update.compiled == 3, "incompatible Vulkan target did not rebuild all passes");

        const fs::path source = pack_root / "shaders/first.frag";
        const fs::file_time_type original_time = fs::last_write_time(source);
        write_text(source, read_text(source) + "\n// cache hash must detect this change\n");
        fs::last_write_time(source, original_time);
        bool rejected_same_time_edit = false;
        try {
            static_cast<void>(acmxvk::load_effect_pack_cache(pack));
        } catch (const std::exception &) {
            rejected_same_time_edit = true;
        }
        expect(rejected_same_time_edit, "changed source with preserved timestamp was accepted");
        const acmxvk::EffectPackBuildResult hashed_update = acmxvk::build_effect_pack(pack, options);
        expect(hashed_update.compiled == 1 && hashed_update.current == 2, "source hash change did not rebuild only the affected pass");

        const fs::path repeated_root = temporary.path / "repeated-pass";
        copy_directory(fixtures / "build-three", repeated_root);
        write_text(repeated_root / "effect.json", R"({"format":"acmxvk-effect-pack","version":1,"id":"test.repeated","name":"Repeated","passes":["shaders/first.frag","shaders/first.frag","shaders/warp.comp","shaders/final.frag"],"requires":{"history":true,"original_frame":true}})");
        const acmxvk::EffectPack repeated = acmxvk::load_effect_pack(repeated_root / "effect.json");
        std::atomic<std::size_t> reported_total{0};
        options.progress = [&reported_total](std::size_t, std::size_t total) { reported_total = total; };
        const acmxvk::EffectPackBuildResult repeated_build = acmxvk::build_effect_pack(repeated, options);
        expect(repeated_build.compiled_passes.size() == 4 && repeated_build.compiled_passes[0] == repeated_build.compiled_passes[1], "repeated shader passes did not preserve their order");
        expect(reported_total == 3, "repeated shader pass was compiled more than once");
        options.progress = {};

        acmxvk::EffectPack invalid_requirements = pack;
        invalid_requirements.requirements.history = false;
        bool rejected_requirements = false;
        try {
            static_cast<void>(acmxvk::build_effect_pack(invalid_requirements, options));
        } catch (const std::exception &error) {
            rejected_requirements = std::string(error.what()).find("requires.history") != std::string::npos;
        }
        expect(rejected_requirements, "undeclared shader history requirement was accepted");

        const acmxvk::EffectPackCatalog catalog = acmxvk::discover_effect_packs({fixtures});
        expect(catalog.packs.size() == 3, "effect-pack discovery did not retain the three valid fixtures");
        expect(!catalog.diagnostics.empty(), "effect-pack discovery did not report invalid fixtures or the missing icon");

        const fs::path duplicates = temporary.path / "duplicates";
        const std::string duplicate_manifest = R"({"format":"acmxvk-effect-pack","version":1,"id":"test.duplicate","name":"Duplicate","passes":["shader.frag"]})";
        write_text(duplicates / "one/effect.json", duplicate_manifest);
        write_text(duplicates / "two/effect.json", duplicate_manifest);
        const acmxvk::EffectPackCatalog duplicate_catalog = acmxvk::discover_effect_packs({duplicates});
        expect(duplicate_catalog.packs.size() == 1, "duplicate effect-pack IDs were not collapsed");
        expect(duplicate_catalog.diagnostics.size() == 1 && duplicate_catalog.diagnostics.front().message.find("duplicate effect-pack ID") != std::string::npos, "duplicate effect-pack ID diagnostic is missing");

        bool missing_examples = false;
        for (const std::string name : {"prism-fold", "echo-mosaic", "spectrum-bloom", "dream-glass"}) {
            const fs::path source_root = fs::path(ACMXVK_EXAMPLE_EFFECT_PACK_DIRECTORY) / name;
            if (!has_pack(source_root)) {
                missing_examples = true;
                continue;
            }
            const fs::path example_root = temporary.path / name;
            copy_directory(source_root, example_root);
            const acmxvk::EffectPack example = acmxvk::load_effect_pack(example_root / "effect.json");
            const acmxvk::EffectPackBuildResult built = acmxvk::build_effect_pack(example, options);
            expect(built.compiled_passes.size() == example.passes.size(), "example pack did not build every pass: " + name);
            expect(acmxvk::load_effect_pack_cache(example).compiled_passes.size() == example.passes.size(), "example pack cache was rejected: " + name);
        }
        if (missing_examples) {
            return skipped;
        }
    } catch (const std::exception &error) {
        std::cerr << "effect-pack build test failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
