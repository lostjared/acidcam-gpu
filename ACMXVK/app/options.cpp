#include "options.hpp"

#include "../input_validation.hpp"
#include "../version_info.hpp"
#include "resource_paths.hpp"
#include <json/json.h>
#include <mxvk/mxvk.hpp>
#include <mxwrite.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <utility>

namespace acmxvk {
    namespace {
        constexpr int MAX_FRAME_DIMENSION = 16384;
        constexpr std::int64_t MAX_FRAME_PIXELS = 67108864;

        [[nodiscard]] std::int64_t parse_video_bitrate(std::string value, std::string_view option) {
            if (value.empty()) {
                throw std::runtime_error(std::string(option) + " requires a bitrate");
            }
            std::int64_t multiplier = 1;
            const char suffix = static_cast<char>(std::toupper(static_cast<unsigned char>(value.back())));
            if (suffix == 'K' || suffix == 'M' || suffix == 'G') {
                value.pop_back();
                multiplier = suffix == 'K' ? 1000LL : suffix == 'M' ? 1000000LL : 1000000000LL;
            }
            if (value.empty() || !std::ranges::all_of(value, [](unsigned char character) { return std::isdigit(character) != 0; })) {
                throw std::runtime_error("video bitrate must be an integer with an optional K, M, "
                                         "or G suffix (for example 10M)");
            }
            std::uint64_t amount = 0;
            try {
                amount = std::stoull(value);
            } catch (const std::exception &) {
                throw std::runtime_error("video bitrate is out of range");
            }
            constexpr std::uint64_t MAX_VIDEO_BITRATE = 100000000000ULL;
            if (amount == 0U || amount > MAX_VIDEO_BITRATE / static_cast<std::uint64_t>(multiplier)) {
                throw std::runtime_error("video bitrate must be between 1 bit/s and 100G");
            }
            return static_cast<std::int64_t>(amount * static_cast<std::uint64_t>(multiplier));
        }
    } // namespace

    [[nodiscard]] bool dimensions_supported(int width, int height) { return width > 0 && height > 0 && width <= MAX_FRAME_DIMENSION && height <= MAX_FRAME_DIMENSION && static_cast<std::int64_t>(width) * height <= MAX_FRAME_PIXELS; }

    [[nodiscard]] bool hasShaderManifest(const fs::path &directory) { return fs::is_regular_file(directory / "library.json") || fs::is_regular_file(directory / "index.txt"); }

    [[nodiscard]] std::string optionValue(int &index, int argc, char **argv, std::string_view option) {
        if (++index >= argc) {
            throw std::runtime_error("missing value for " + std::string(option));
        }
        const std::string value(argv[index]);
        input::validate_string(value, input::StringKind::Argument, std::string(option) + " value");
        return value;
    }

    void validateLocator(std::string_view value, std::string_view context, bool allow_empty = false) {
        if (value.empty() && allow_empty) {
            return;
        }
        const input::StringKind kind = value.find("://") == std::string_view::npos ? input::StringKind::Path : input::StringKind::Url;
        input::validate_string(value, kind, context, allow_empty);
    }

    void validateOptionStrings(const Options &options) {
        validateLocator(options.input_file, "--input", true);
        input::validate_string(options.graphic_file, input::StringKind::Path, "--graphic", true);
        input::validate_string(options.audio_file, input::StringKind::Path, "--audio-file", true);
        input::validate_string(options.output_file, input::StringKind::Path, "--output", true);
        input::validate_string(options.record_audio_file, input::StringKind::Path, "--record-audio", true);
        input::validate_string(options.resource_directory, input::StringKind::Path, "--path", true);
        input::validate_string(options.snapshot_directory, input::StringKind::Path, "--prefix");
        input::validate_string(options.shader_directory, input::StringKind::Path, "--shaders", true);
        input::validate_string(options.fragment_shader, input::StringKind::Path, "--fragment", true);
        input::validate_string(options.compute_shader, input::StringKind::Path, "--compute", true);
        input::validate_string(options.shader_file, input::StringKind::Path, "--shader-file", true);
        input::validate_string(options.timeline_keyframes, input::StringKind::Path, "--timeline-keyframes", true);
        input::validate_string(options.record_performance, input::StringKind::Path, "--record-performance", true);
        input::validate_string(options.model_file, input::StringKind::Path, "--model", true);
        input::validate_string(options.stable_diffusion_model, input::StringKind::Path, "--sd-model", true);
        input::validate_string(options.stable_diffusion_upscale_model, input::StringKind::Path, "--upscale-model", true);
        for (const StableDiffusionLora &lora : options.stable_diffusion_loras) {
            input::validate_string(lora.file, input::StringKind::Path, "--sd-lora");
        }
        for (const std::string &argument : options.stable_diffusion_server_arguments) {
            input::validate_string(argument, input::StringKind::Argument, "--sd-server-arg");
        }
        input::validate_string(options.stable_diffusion_server, input::StringKind::Path, "--sd-server");
        input::validate_string(options.stable_diffusion_prompt, input::StringKind::Argument, "--sd-prompt", true);
        input::validate_string(options.stable_diffusion_negative_prompt, input::StringKind::Argument, "--sd-negative-prompt", true);
        input::validate_string(options.stable_diffusion_sampler, input::StringKind::Token, "--sd-sampler");
        input::validate_string(options.stable_diffusion_scheduler, input::StringKind::Token, "--sd-scheduler");
        input::validate_string(options.playlist_file, input::StringKind::Path, "--playlist", true);
        input::validate_string(options.midi_map_file, input::StringKind::Path, "--midi-map", true);
        input::validate_string(options.edge_model, input::StringKind::Path, "--edge", true);
        input::validate_string(options.human_model, input::StringKind::Path, "--human", true);
        input::validate_string(options.onnx_configuration, input::StringKind::Path, "--onnx", true);
        input::validate_string(options.dream_model, input::StringKind::Path, "--dream-model", true);
        input::validate_string(options.dream_layer, input::StringKind::Token, "--dream-layer", true);

        for (const std::string &path : options.shader_pass_files) {
            input::validate_string(path, input::StringKind::Path, "--shader-pass-files entry");
        }
        for (const std::string &value : options.custom_uniform_overrides) {
            input::validate_string(value, input::StringKind::StructuredValue, "--uniform");
        }
        for (const std::string &value : options.midi_cc_mappings) {
            input::validate_string(value, input::StringKind::StructuredValue, "--midi-cc");
        }

        input::validate_string(options.encode_preset, input::StringKind::Token, "--encode-preset");
        input::validate_string(options.encode_tune, input::StringKind::Token, "--encode-tune", true);
        input::validate_string(options.encode_codec, input::StringKind::Token, "--encode-codec");
        input::validate_string(options.encode_params, input::StringKind::StructuredValue, "--encode-params", true);
        input::validate_string(options.list_encoder_options, input::StringKind::Token, "--list-encoder-options", true);
        input::validate_string(options.probe_hdr_file, input::StringKind::Path, "--probe-hdr", true);
        input::validate_string(options.watermark_text, input::StringKind::DisplayText, "--use-watermark", true);
    }

    [[nodiscard]] int parseInteger(std::string_view text, std::string_view option) {
        input::validate_string(text, input::StringKind::StructuredValue, option);
        std::size_t parsed = 0;
        int value = 0;
        try {
            value = std::stoi(std::string(text), &parsed);
        } catch (const std::exception &) {
            throw std::runtime_error("invalid integer for " + std::string(option) + ": " + std::string(text));
        }
        if (parsed != text.size()) {
            throw std::runtime_error("invalid integer for " + std::string(option) + ": " + std::string(text));
        }
        return value;
    }

    [[nodiscard]] double parseNumber(std::string_view text, std::string_view option) {
        input::validate_string(text, input::StringKind::StructuredValue, option);
        std::size_t parsed = 0;
        double value = 0.0;
        try {
            value = std::stod(std::string(text), &parsed);
        } catch (const std::exception &) {
            throw std::runtime_error("invalid number for " + std::string(option) + ": " + std::string(text));
        }
        if (parsed != text.size() || !std::isfinite(value)) {
            throw std::runtime_error("invalid number for " + std::string(option) + ": " + std::string(text));
        }
        return value;
    }

    [[nodiscard]] std::vector<int> parseIntegerList(std::string_view text, std::string_view option) {
        input::validate_string(text, input::StringKind::StructuredValue, option);
        if (text.empty()) {
            throw std::runtime_error("empty integer list for " + std::string(option));
        }
        std::vector<int> values;
        std::size_t start = 0;
        while (start <= text.size()) {
            const std::size_t separator = text.find(',', start);
            const std::size_t end = separator == std::string_view::npos ? text.size() : separator;
            if (end == start) {
                throw std::runtime_error("invalid integer list for " + std::string(option) + ": " + std::string(text));
            }
            values.push_back(parseInteger(text.substr(start, end - start), option));
            if (separator == std::string_view::npos) {
                break;
            }
            start = separator + 1;
        }
        return values;
    }

    [[nodiscard]] std::array<std::uint8_t, 3> parseColor(std::string_view text, std::string_view option) {
        const std::vector<int> components = parseIntegerList(text, option);
        if (components.size() != 3U) {
            throw std::runtime_error(std::string(option) + " requires r,g,b");
        }

        std::array<std::uint8_t, 3> color{};
        for (std::size_t index = 0; index < color.size(); ++index) {
            if (components[index] < 0 || components[index] > 255) {
                throw std::runtime_error(std::string(option) + " components must be between 0 and 255");
            }
            color[index] = static_cast<std::uint8_t>(components[index]);
        }
        return color;
    }

    void parseDimensions(std::string_view text, int &width, int &height, std::string_view option) {
        const std::size_t separator = text.find_first_of("xX");
        if (separator == std::string_view::npos) {
            throw std::runtime_error("invalid dimensions for " + std::string(option) + "; expected WidthxHeight");
        }

        width = parseInteger(text.substr(0, separator), option);
        height = parseInteger(text.substr(separator + 1), option);
        if (!dimensions_supported(width, height)) {
            throw std::runtime_error("dimensions are outside the supported range for " + std::string(option));
        }
    }

    [[nodiscard]] FrameRotation parseFrameRotation(std::string value) {
        input::validate_string(value, input::StringKind::Token, "--rotate");
        std::transform(value.begin(), value.end(), value.begin(), [](unsigned char character) { return static_cast<char>(std::tolower(character)); });
        if (value == "clockwise" || value == "cw" || value == "90" || value == "90cw") {
            return FrameRotation::Clockwise90;
        }
        if (value == "180") {
            return FrameRotation::Rotate180;
        }
        if (value == "counterclockwise" || value == "ccw" || value == "90ccw" || value == "270") {
            return FrameRotation::Counterclockwise90;
        }
        throw std::runtime_error("--rotate requires clockwise, 180, or counterclockwise");
    }

    [[nodiscard]] bool isUtilityRequest(const Options &options) { return options.show_help || options.list_audio_devices || options.list_camera_devices || options.list_monitors || options.check_audio || options.list_midi_devices || options.check_midi || options.list_gpu_filters || options.list_cuda_devices || options.check_cuda || options.check_dnn || options.check_deep_dream || options.check_stable_diffusion || !options.probe_hdr_file.empty() || options.enumerate_camera_device >= 0 || options.list_encoders || !options.list_encoder_options.empty(); }

    void applyResourceDefaults(Options &options) {
        if (isUtilityRequest(options)) {
            return;
        }

        std::string resource_source;
        if (!options.resource_directory.empty()) {
            resource_source = "--path";
        } else if (const char *environment = std::getenv("ACMXVK_PATH"); environment != nullptr && environment[0] != '\0') {
            input::validate_string(environment, input::StringKind::Path, "ACMXVK_PATH");
            options.resource_directory = environment;
            resource_source = "ACMXVK_PATH";
        } else if (const char *environment = std::getenv("ACMX2_PATH"); environment != nullptr && environment[0] != '\0') {
            input::validate_string(environment, input::StringKind::Path, "ACMX2_PATH");
            const fs::path compatibility_directory = fs::absolute(environment).lexically_normal();
            if (fs::is_directory(compatibility_directory)) {
                options.resource_directory = compatibility_directory.string();
                resource_source = "ACMX2_PATH compatibility fallback";
            } else {
                std::cerr << "acmxvk: ignoring unavailable ACMX2_PATH: " << compatibility_directory.string() << '\n';
            }
        }

        if (!options.resource_directory.empty()) {
            const fs::path directory = fs::absolute(options.resource_directory).lexically_normal();
            if (!fs::is_directory(directory)) {
                throw std::runtime_error(resource_source + " is not a readable resource directory: " + directory.string());
            }
            options.resource_directory = directory.string();
            std::cout << "acmxvk: resource path (" << resource_source << "): " << options.resource_directory << '\n';
        }

        if (!options.shader_directory.empty() || !options.fragment_shader.empty() || !options.compute_shader.empty()) {
            return;
        }

        if (const char *environment = std::getenv("ACMXVK_SHADER_PATH"); environment != nullptr && environment[0] != '\0') {
            input::validate_string(environment, input::StringKind::Path, "ACMXVK_SHADER_PATH");
            fs::path directory = fs::absolute(environment).lexically_normal();
            if (fs::is_regular_file(directory) && (directory.filename() == "library.json" || directory.filename() == "index.txt")) {
                directory = directory.parent_path();
            }
            if (!fs::is_directory(directory) || !hasShaderManifest(directory)) {
                throw std::runtime_error("ACMXVK_SHADER_PATH does not contain library.json or index.txt: " + directory.string());
            }
            options.shader_directory = directory.string();
            std::cout << "acmxvk: shader library (ACMXVK_SHADER_PATH): " << options.shader_directory << '\n';
            return;
        }

        for (const fs::path &resource_directory : resource_directories(options)) {
            const fs::path shader_directory = resource_directory / "shaders";
            if (hasShaderManifest(shader_directory)) {
                options.shader_directory = shader_directory.string();
                std::cout << "acmxvk: shader library (resource path): " << options.shader_directory << '\n';
                return;
            }
        }
    }

    void resolve_project_arguments(std::vector<std::string> &arguments, const fs::path &project_directory) {
        static constexpr std::array<std::string_view, 15> path_options = {"--input", "--graphic", "--audio-file", "--shaders", "--model", "--onnx", "--dream-model", "--sd-model", "--upscale-model", "--sd-lora", "--playlist", "--midi-map", "--edge", "--human", "--output"};
        for (std::size_t index = 0; index + 1 < arguments.size(); ++index) {
            const std::string_view option = arguments[index];
            if (option == "--prefix" || option == "--record-audio" || std::ranges::find(path_options, option) != path_options.end()) {
                fs::path value(arguments[index + 1]);
                if (value.is_relative()) {
                    arguments[index + 1] = (project_directory / value).lexically_normal().string();
                }
                ++index;
            }
        }
    }

    [[nodiscard]] Options parseOptions(int argc, char **argv) {
        if (argc < 0 || argv == nullptr || argc > 4096) {
            throw std::runtime_error("command line contains an invalid number of arguments");
        }
        std::vector<std::string> expanded_arguments;
        expanded_arguments.emplace_back(argc > 0 ? argv[0] : "acmxvk");
        bool preset_loaded = false;
        for (int index = 1; index < argc; ++index) {
            const std::string_view argument(argv[index]);
            if (argument != "--use-project" && argument != "--use-preset") {
                expanded_arguments.emplace_back(argument);
                continue;
            }
            if (preset_loaded) {
                throw std::runtime_error("--use-project may only be supplied once");
            }
            if (++index >= argc) {
                throw std::runtime_error("missing value for --use-project");
            }
            const fs::path preset_path(argv[index]);
            input::validate_string(preset_path.string(), input::StringKind::Path, "--use-project");
            std::ifstream preset_stream(preset_path);
            if (!preset_stream) {
                throw std::runtime_error("could not open preset: " + preset_path.string());
            }
            Json::CharReaderBuilder builder;
            std::unique_ptr<Json::CharReader> reader(builder.newCharReader());
            Json::Value preset;
            std::string errors;
            const std::string content((std::istreambuf_iterator<char>(preset_stream)), std::istreambuf_iterator<char>());
            if (!reader->parse(content.data(), content.data() + content.size(), &preset, &errors) || !preset.isObject()) {
                throw std::runtime_error("could not parse preset " + preset_path.string() + ": " + errors);
            }
            const int project_version = preset["version"].asInt();
            const bool legacy_preset = preset["format"].asString() == "acmx-preset" && project_version == 1;
            const bool portable_project = preset["format"].asString() == "acmx-project" && project_version == 2;
            if (!legacy_preset && !portable_project) {
                throw std::runtime_error("unsupported ACMX project: " + preset_path.string());
            }
            const Json::Value &preset_arguments = preset["acmxvk_arguments"];
            if (!preset_arguments.isArray()) {
                throw std::runtime_error("preset does not contain ACMXVK launch arguments: " + preset_path.string());
            }
            for (const Json::Value &preset_argument : preset_arguments) {
                if (!preset_argument.isString()) {
                    throw std::runtime_error("preset contains a non-string ACMXVK argument: " + preset_path.string());
                }
                const std::string value = preset_argument.asString();
                if (value == "--use-project" || value == "--use-preset") {
                    throw std::runtime_error("nested --use-project is not allowed: " + preset_path.string());
                }
                expanded_arguments.push_back(value);
            }
            if (portable_project) {
                std::vector<std::string> project_arguments;
                project_arguments.reserve(expanded_arguments.size());
                const std::size_t argument_start = expanded_arguments.size() - preset_arguments.size();
                for (std::size_t argument_index = argument_start; argument_index < expanded_arguments.size(); ++argument_index) {
                    project_arguments.push_back(expanded_arguments[argument_index]);
                }
                resolve_project_arguments(project_arguments, preset_path.parent_path());
                std::copy(project_arguments.begin(), project_arguments.end(), expanded_arguments.begin() + static_cast<std::ptrdiff_t>(argument_start));
            }
            preset_loaded = true;
        }
        std::vector<char *> expanded_argv;
        expanded_argv.reserve(expanded_arguments.size());
        for (std::string &argument : expanded_arguments) {
            expanded_argv.push_back(argument.data());
        }
        argc = static_cast<int>(expanded_argv.size());
        argv = expanded_argv.data();

        Options options;
        if (argc == 1) {
            options.show_help = true;
            return options;
        }

        const bool library_build_requested = [&] {
            for (int index = 1; index < argc; ++index) {
                const std::string_view argument(argv[index]);
                if (argument == "--build" || argument == "--build-effect-pack" || argument == "--builddir" || argument == "--fix" || argument == "--prune" || argument == "--force" || argument == "--glslc" || argument == "--parallel") {
                    return true;
                }
            }
            return false;
        }();
        if (library_build_requested) {
            for (int index = 1; index < argc; ++index) {
                const std::string_view option(argv[index]);
                input::validate_string(option, input::StringKind::Token, "command-line option");
                if (option == "-h" || option == "-v" || option == "--help" || option == "--version") {
                    options.show_help = true;
                } else if (option == "--unbuffered") {
                    options.unbuffered_output = true;
                } else if (option == "--build") {
                    if (!options.build_manifest.empty()) {
                        throw std::runtime_error("--build may only be supplied once");
                    }
                    options.build_manifest = optionValue(index, argc, argv, option);
                } else if (option == "--build-effect-pack") {
                    if (!options.effect_pack_build_manifest.empty()) {
                        throw std::runtime_error("--build-effect-pack may only be supplied once");
                    }
                    options.effect_pack_build_manifest = optionValue(index, argc, argv, option);
                } else if (option == "--builddir") {
                    if (!options.build_directory.empty()) {
                        throw std::runtime_error("--builddir and --fix are mutually exclusive");
                    }
                    options.build_directory = optionValue(index, argc, argv, option);
                } else if (option == "--fix") {
                    if (!options.build_directory.empty()) {
                        throw std::runtime_error("--builddir and --fix are mutually exclusive");
                    }
                    options.build_directory = optionValue(index, argc, argv, option);
                    options.build_fix = true;
                } else if (option == "--prune") {
                    if (options.build_prune) {
                        throw std::runtime_error("--prune may only be supplied once");
                    }
                    options.build_prune = true;
                } else if (option == "--force") {
                    if (options.build_force) {
                        throw std::runtime_error("--force may only be supplied once");
                    }
                    options.build_force = true;
                } else if (option == "--glslc") {
                    options.glslc_executable = optionValue(index, argc, argv, option);
                } else if (option == "--parallel") {
                    if (options.build_parallel_specified) {
                        throw std::runtime_error("--parallel may only be supplied once");
                    }
                    options.build_parallel = parseInteger(optionValue(index, argc, argv, option), option);
                    options.build_parallel_specified = true;
                } else {
                    throw std::runtime_error("library build mode cannot be combined with option: " + std::string(option));
                }
            }
            input::validate_string(options.build_manifest, input::StringKind::Path, "--build", true);
            input::validate_string(options.effect_pack_build_manifest, input::StringKind::Path, "--build-effect-pack", true);
            input::validate_string(options.build_directory, input::StringKind::Path, options.build_fix ? "--fix" : "--builddir", true);
            input::validate_string(options.glslc_executable, input::StringKind::Path, "--glslc");
            if (options.build_parallel < 1 || options.build_parallel > 256) {
                throw std::runtime_error("--parallel job count must be between 1 and 256");
            }
            if (!options.build_manifest.empty() && !options.effect_pack_build_manifest.empty()) {
                throw std::runtime_error("--build and --build-effect-pack are mutually exclusive");
            }
            if (!options.show_help && options.build_manifest.empty() && options.effect_pack_build_manifest.empty()) {
                throw std::runtime_error("--builddir/--fix/--prune/--force/--glslc/--parallel requires "
                                         "--build <library.json> or --build-effect-pack <effect.json>");
            }
            if (!options.show_help && !options.build_manifest.empty() && options.build_directory.empty()) {
                throw std::runtime_error("--build requires --builddir or --fix <output-directory>");
            }
            if (!options.effect_pack_build_manifest.empty() && (!options.build_directory.empty() || options.build_fix || options.build_prune || options.build_force)) {
                throw std::runtime_error("--build-effect-pack cannot be combined with --builddir/--fix/--prune/--force");
            }
            if (!options.show_help && options.build_prune && !options.build_fix) {
                throw std::runtime_error("--prune requires --fix <output-directory>");
            }
            if (!options.show_help && options.build_force && !options.build_prune) {
                throw std::runtime_error("--force is only valid with --prune");
            }
            if (!options.show_help && options.build_prune && !options.build_force) {
                throw std::runtime_error("WARNING: --prune permanently deletes .frag and .comp "
                                         "source files that fail compilation; use --force to "
                                         "confirm");
            }
            return options;
        }

        for (int index = 1; index < argc; ++index) {
            const std::string_view option(argv[index]);
            input::validate_string(option, input::StringKind::Token, "command-line option");
            bool option_handled = false;
            if (option == "-h" || option == "-v" || option == "--help" || option == "--version") {
                option_handled = true;
                options.show_help = true;
            }
            if (option == "--unbuffered") {
                option_handled = true;
                options.unbuffered_output = true;
            }
            if (option == "--silent" || option == "--headless") {
                option_handled = true;
                options.headless = true;
            }
            if (option == "--interface-shm") {
                option_handled = true;
                options.interface_shm = true;
            }
            if (option == "-p" || option == "--path") {
                option_handled = true;
                options.resource_directory = optionValue(index, argc, argv, option);
                if (options.resource_directory.empty()) {
                    throw std::runtime_error("resource path must not be empty");
                }
            }
            if (option == "-i" || option == "--input") {
                option_handled = true;
                options.input_file = optionValue(index, argc, argv, option);
            }
            if (option == "-g" || option == "--graphic") {
                option_handled = true;
                options.graphic_file = optionValue(index, argc, argv, option);
            }
            if (option == "-o" || option == "--output") {
                option_handled = true;
                options.output_file = optionValue(index, argc, argv, option);
            }
            if (option == "-e" || option == "--prefix") {
                option_handled = true;
                options.snapshot_directory = optionValue(index, argc, argv, option);
                if (options.snapshot_directory.empty()) {
                    throw std::runtime_error("snapshot directory must not be empty");
                }
            }
            if (option == "-d" || option == "--device") {
                option_handled = true;
                options.camera_device = parseInteger(optionValue(index, argc, argv, option), option);
                if (options.camera_device < 0 || options.camera_device > 65535) {
                    throw std::runtime_error("camera device index must be between 0 and 65535");
                }
            }
            if (option == "-c" || option == "--camera-res") {
                option_handled = true;
                parseDimensions(optionValue(index, argc, argv, option), options.camera_width, options.camera_height, option);
            }
            if (option == "--enumerate-device" || option == "--probe-camera") {
                option_handled = true;
                options.enumerate_camera_device = parseInteger(optionValue(index, argc, argv, option), option);
                if (options.enumerate_camera_device < 0 || options.enumerate_camera_device > 65535) {
                    throw std::runtime_error("camera probe device index must be between 0 and 65535");
                }
            }
            if (option == "--list-camera-devices") {
                option_handled = true;
                options.list_camera_devices = true;
            }
            if (option == "--use-yuv") {
                option_handled = true;
                options.use_yuv = true;
            }
            if (option == "--maximize-fps") {
                option_handled = true;
                options.maximize_fps = true;
            }
            if (option == "--use-source-fps") {
                option_handled = true;
                options.use_source_fps = true;
            }
            if (option == "--use-source-audio") {
                option_handled = true;
                options.use_source_audio = true;
                options.enable_audio = true;
            }
            if (option == "--edge") {
                option_handled = true;
                options.edge_model = optionValue(index, argc, argv, option);
            }
            if (option == "--human") {
                option_handled = true;
                options.human_model = optionValue(index, argc, argv, option);
            }
            if (option == "--onnx") {
                option_handled = true;
                options.onnx_configuration = optionValue(index, argc, argv, option);
            }
            if (option == "--background") {
                option_handled = true;
                options.human_background = true;
            }
            if (option == "--black") {
                option_handled = true;
                options.human_black_point = parseNumber(optionValue(index, argc, argv, option), option);
                options.human_black_specified = true;
                if (options.human_black_point < 0.0 || options.human_black_point > 1.0) {
                    throw std::runtime_error("--black must be between 0.0 and 1.0");
                }
            }
            if (option == "--white") {
                option_handled = true;
                options.human_white_point = parseNumber(optionValue(index, argc, argv, option), option);
                options.human_white_specified = true;
                if (options.human_white_point < 0.0 || options.human_white_point > 1.0) {
                    throw std::runtime_error("--white must be between 0.0 and 1.0");
                }
            }
            if (option == "--check-dnn") {
                option_handled = true;
                options.check_dnn = true;
            }
            if (option == "--check-deep-dream") {
                option_handled = true;
                options.check_deep_dream = true;
            }
            if (option == "--check-stable-diffusion") {
                option_handled = true;
                options.check_stable_diffusion = true;
            }
            if (option == "--dream-model") {
                option_handled = true;
                options.dream_model = optionValue(index, argc, argv, option);
            }
            if (option == "--dream-layer") {
                option_handled = true;
                options.dream_layer = optionValue(index, argc, argv, option);
            }
            if (option == "--dream-iterations") {
                option_handled = true;
                options.dream_iterations = parseInteger(optionValue(index, argc, argv, option), option);
                options.dream_iterations_specified = true;
                if (options.dream_iterations < 1 || options.dream_iterations > 100) {
                    throw std::runtime_error("--dream-iterations must be between 1 and 100");
                }
            }
            if (option == "--dream-strength") {
                option_handled = true;
                options.dream_strength = parseNumber(optionValue(index, argc, argv, option), option);
                options.dream_strength_specified = true;
                if (options.dream_strength <= 0.0 || options.dream_strength > 10.0) {
                    throw std::runtime_error("--dream-strength must be greater than 0 and no more than 10");
                }
            }
            if (option == "--dream-feedback") {
                option_handled = true;
                options.dream_feedback = parseNumber(optionValue(index, argc, argv, option), option);
                options.dream_feedback_specified = true;
                if (options.dream_feedback < 0.0 || options.dream_feedback > 0.99) {
                    throw std::runtime_error("--dream-feedback must be between 0 and 0.99");
                }
            }
            if (option == "--dream-zoom") {
                option_handled = true;
                options.dream_zoom = parseNumber(optionValue(index, argc, argv, option), option);
                options.dream_zoom_specified = true;
                if (options.dream_zoom < 0.9 || options.dream_zoom > 1.1) {
                    throw std::runtime_error("--dream-zoom must be between 0.9 and 1.1");
                }
            }
            if (option == "--dream-rotation") {
                option_handled = true;
                options.dream_rotation = parseNumber(optionValue(index, argc, argv, option), option);
                options.dream_rotation_specified = true;
                if (options.dream_rotation < -5.0 || options.dream_rotation > 5.0) {
                    throw std::runtime_error("--dream-rotation must be between -5 and 5 degrees");
                }
            }
            if (option == "--dream-size") {
                option_handled = true;
                options.dream_size = parseInteger(optionValue(index, argc, argv, option), option);
                options.dream_size_specified = true;
                if (options.dream_size != 0 && (options.dream_size < 64 || options.dream_size > 4096)) {
                    throw std::runtime_error("--dream-size must be 0 or between 64 and 4096");
                }
            }
            if (option == "--dream-fp16") {
                option_handled = true;
                options.dream_fp16 = true;
            }
            if (option == "--dream-channel") {
                option_handled = true;
                const std::string value = optionValue(index, argc, argv, option);
                options.dream_channel_specified = true;
                if (value == "all") {
                    options.dream_channel = -1;
                } else {
                    options.dream_channel = parseInteger(value, option);
                    if (options.dream_channel < 0 || options.dream_channel > 65535) {
                        throw std::runtime_error("--dream-channel must be 'all' or between 0 and 65535");
                    }
                }
            }
            if (option == "--dream-octaves") {
                option_handled = true;
                options.dream_octaves = parseInteger(optionValue(index, argc, argv, option), option);
                options.dream_octaves_specified = true;
                if (options.dream_octaves < 1 || options.dream_octaves > 8) {
                    throw std::runtime_error("--dream-octaves must be between 1 and 8");
                }
            }
            if (option == "--dream-octave-scale") {
                option_handled = true;
                options.dream_octave_scale = parseNumber(optionValue(index, argc, argv, option), option);
                options.dream_octave_scale_specified = true;
                if (options.dream_octave_scale < 1.1 || options.dream_octave_scale > 3.0) {
                    throw std::runtime_error("--dream-octave-scale must be between 1.1 and 3.0");
                }
            }
            if (option == "--dream-jitter") {
                option_handled = true;
                options.dream_jitter = parseInteger(optionValue(index, argc, argv, option), option);
                options.dream_jitter_specified = true;
                if (options.dream_jitter < 0 || options.dream_jitter > 64) {
                    throw std::runtime_error("--dream-jitter must be between 0 and 64");
                }
            }
            if (option == "--dream-smoothing") {
                option_handled = true;
                options.dream_smoothing = parseInteger(optionValue(index, argc, argv, option), option);
                options.dream_smoothing_specified = true;
                if (options.dream_smoothing < 0 || options.dream_smoothing > 16) {
                    throw std::runtime_error("--dream-smoothing must be between 0 and 16");
                }
            }
            if (option == "--random-dream" || option == "--random_dream") {
                option_handled = true;
                options.random_dream_interval = parseNumber(optionValue(index, argc, argv, option), option);
                options.random_dream_specified = true;
                if (options.random_dream_interval <= 0.0) {
                    throw std::runtime_error(std::string(option) + " must be greater than 0");
                }
            }
            if (option == "--dream-headless") {
                option_handled = true;
                options.dream_headless = true;
            }
            if (option == "--deep-orig") {
                option_handled = true;
                options.deep_original = true;
            }
            if (option == "--gpu-filter-before-dream") {
                option_handled = true;
                options.gpu_filter_before_dream = true;
            }
            if (option == "--sd-model") {
                option_handled = true;
                options.stable_diffusion_option_specified = true;
                options.stable_diffusion_model = optionValue(index, argc, argv, option);
            }
            if (option == "--sd-prompt") {
                option_handled = true;
                options.stable_diffusion_option_specified = true;
                options.stable_diffusion_prompt = optionValue(index, argc, argv, option);
            }
            if (option == "--sd-negative-prompt") {
                option_handled = true;
                options.stable_diffusion_option_specified = true;
                options.stable_diffusion_negative_prompt = optionValue(index, argc, argv, option);
            }
            if (option == "--sd-lora") {
                option_handled = true;
                options.stable_diffusion_option_specified = true;
                options.stable_diffusion_loras.push_back({optionValue(index, argc, argv, option), 1.0});
            }
            if (option == "--sd-lora-strength") {
                option_handled = true;
                options.stable_diffusion_option_specified = true;
                if (options.stable_diffusion_loras.empty()) {
                    throw std::runtime_error("--sd-lora-strength must follow --sd-lora");
                }
                const double multiplier = parseNumber(optionValue(index, argc, argv, option), option);
                if (multiplier < -10.0 || multiplier > 10.0) {
                    throw std::runtime_error("--sd-lora-strength must be between -10 and 10");
                }
                options.stable_diffusion_loras.back().multiplier = multiplier;
            }
            if (option == "--sd-server") {
                option_handled = true;
                options.stable_diffusion_option_specified = true;
                options.stable_diffusion_server = optionValue(index, argc, argv, option);
            }
            if (option == "--sd-server-arg") {
                option_handled = true;
                options.stable_diffusion_option_specified = true;
                constexpr std::size_t MAX_SERVER_ARGUMENTS = 256U;
                if (options.stable_diffusion_server_arguments.size() >= MAX_SERVER_ARGUMENTS) {
                    throw std::runtime_error("--sd-server-arg may be repeated at most 256 times");
                }
                options.stable_diffusion_server_arguments.push_back(optionValue(index, argc, argv, option));
            }
            if (option == "--sd-server-port") {
                option_handled = true;
                options.stable_diffusion_option_specified = true;
                options.stable_diffusion_server_port = parseInteger(optionValue(index, argc, argv, option), option);
                if (options.stable_diffusion_server_port < 1024 || options.stable_diffusion_server_port > 65535) {
                    throw std::runtime_error("--sd-server-port must be between 1024 and 65535");
                }
            }
            if (option == "--sd-size") {
                option_handled = true;
                options.stable_diffusion_option_specified = true;
                parseDimensions(optionValue(index, argc, argv, option), options.stable_diffusion_width, options.stable_diffusion_height, option);
                if ((options.stable_diffusion_width % 64) != 0 || (options.stable_diffusion_height % 64) != 0 || options.stable_diffusion_width > 2048 || options.stable_diffusion_height > 2048) {
                    throw std::runtime_error("--sd-size dimensions must be multiples of 64 and no "
                                             "larger than 2048");
                }
            }
            if (option == "--sd-upscale-size") {
                option_handled = true;
                options.stable_diffusion_option_specified = true;
                parseDimensions(optionValue(index, argc, argv, option), options.stable_diffusion_upscale_working_width, options.stable_diffusion_upscale_working_height, option);
                if (options.stable_diffusion_upscale_working_width < 64 || options.stable_diffusion_upscale_working_height < 64 || options.stable_diffusion_upscale_working_width > 4096 || options.stable_diffusion_upscale_working_height > 4096) {
                    throw std::runtime_error("--sd-upscale-size dimensions must be between 64 and 4096");
                }
            }
            if (option == "--sd-steps") {
                option_handled = true;
                options.stable_diffusion_option_specified = true;
                options.stable_diffusion_steps = parseInteger(optionValue(index, argc, argv, option), option);
                if (options.stable_diffusion_steps < 1 || options.stable_diffusion_steps > 150) {
                    throw std::runtime_error("--sd-steps must be between 1 and 150");
                }
            }
            if (option == "--sd-strength") {
                option_handled = true;
                options.stable_diffusion_option_specified = true;
                options.stable_diffusion_strength = parseNumber(optionValue(index, argc, argv, option), option);
                if (options.stable_diffusion_strength <= 0.0 || options.stable_diffusion_strength > 1.0) {
                    throw std::runtime_error("--sd-strength must be greater than 0 and no more than 1");
                }
            }
            if (option == "--sd-cfg-scale") {
                option_handled = true;
                options.stable_diffusion_option_specified = true;
                options.stable_diffusion_cfg_scale = parseNumber(optionValue(index, argc, argv, option), option);
                if (options.stable_diffusion_cfg_scale < 0.0 || options.stable_diffusion_cfg_scale > 50.0) {
                    throw std::runtime_error("--sd-cfg-scale must be between 0 and 50");
                }
            }
            if (option == "--sd-seed") {
                option_handled = true;
                options.stable_diffusion_option_specified = true;
                options.stable_diffusion_seed = parseInteger(optionValue(index, argc, argv, option), option);
            }
            if (option == "--sd-sampler") {
                option_handled = true;
                options.stable_diffusion_option_specified = true;
                options.stable_diffusion_sampler = optionValue(index, argc, argv, option);
            }
            if (option == "--sd-scheduler") {
                option_handled = true;
                options.stable_diffusion_option_specified = true;
                options.stable_diffusion_scheduler = optionValue(index, argc, argv, option);
            }
            if (option == "--sd-after-shaders") {
                option_handled = true;
                options.stable_diffusion_option_specified = true;
                options.stable_diffusion_after_shaders = true;
            }
            if (option == "--sd-upscale") {
                option_handled = true;
                options.stable_diffusion_option_specified = true;
                options.stable_diffusion_upscale = true;
            }
            if (option == "--sd-upscale-only") {
                option_handled = true;
                options.stable_diffusion_option_specified = true;
                options.stable_diffusion_upscale_only = true;
            }
            if (option == "--upscale-model") {
                option_handled = true;
                options.stable_diffusion_option_specified = true;
                options.stable_diffusion_upscale_model = optionValue(index, argc, argv, option);
            }
            if (option == "--sd-quiet") {
                option_handled = true;
                options.stable_diffusion_option_specified = true;
                options.stable_diffusion_quiet = true;
            }
            if (option == "--probe-hdr") {
                option_handled = true;
                options.probe_hdr_file = optionValue(index, argc, argv, option);
            }
            if (option == "-r" || option == "--resolution") {
                option_handled = true;
                parseDimensions(optionValue(index, argc, argv, option), options.width, options.height, option);
                options.resolution_specified = true;
            }
            if (option == "-s" || option == "--shaders") {
                option_handled = true;
                options.shader_directory = optionValue(index, argc, argv, option);
            }
            if (option == "-f" || option == "--fragment") {
                option_handled = true;
                options.fragment_shader = optionValue(index, argc, argv, option);
            }
            if (option == "--compute") {
                option_handled = true;
                options.compute_shader = optionValue(index, argc, argv, option);
            }
            if (option == "--enable-3d") {
                option_handled = true;
                options.enable_3d = true;
            }
            if (option == "--model") {
                option_handled = true;
                options.model_file = optionValue(index, argc, argv, option);
                options.enable_3d = true;
            }
            if (option == "--model-scale") {
                option_handled = true;
                const double scale = parseNumber(optionValue(index, argc, argv, option), option);
                if (scale < MIN_MODEL_SCALE || scale > MAX_MODEL_SCALE) {
                    throw std::runtime_error("--model-scale must be between 0.05 and 24");
                }
                options.initial_model_scale = static_cast<float>(scale);
                options.enable_3d = true;
            }
            if (option == "-H" || option == "--shader-index") {
                option_handled = true;
                options.shader_index = parseInteger(optionValue(index, argc, argv, option), option);
                if (options.shader_index < 0 || options.shader_index >= static_cast<int>(input::MAX_SHADER_ENTRIES)) {
                    throw std::runtime_error("shader index is outside the supported range");
                }
            }
            if (option == "--shader-file") {
                option_handled = true;
                options.shader_file = optionValue(index, argc, argv, option);
            }
            if (option == "--record-performance") {
                option_handled = true;
                options.record_performance = optionValue(index, argc, argv, option);
            }
            if (option == "--timeline-keyframes") {
                option_handled = true;
                options.timeline_keyframes = optionValue(index, argc, argv, option);
            }
            if (option == "--uniform") {
                option_handled = true;
                options.custom_uniform_overrides.push_back(optionValue(index, argc, argv, option));
                if (options.custom_uniform_overrides.size() > mxvk::VK_Sprite::MAX_CUSTOM_UNIFORMS) {
                    throw std::runtime_error("too many --uniform overrides were supplied");
                }
            }
            if (option == "--shader-pass") {
                option_handled = true;
                const std::string values = optionValue(index, argc, argv, option);
                std::size_t start = 0;
                while (start <= values.size()) {
                    const std::size_t separator = values.find(',', start);
                    const std::string_view value(values.data() + start, (separator == std::string::npos ? values.size() : separator) - start);
                    if (value.empty()) {
                        throw std::runtime_error("shader pass list contains an empty entry");
                    }
                    options.shader_pass_indices.push_back(parseInteger(value, option));
                    if (options.shader_pass_indices.back() < 0 || options.shader_pass_indices.size() > input::MAX_SHADER_ENTRIES) {
                        throw std::runtime_error("shader pass list is outside the supported range");
                    }
                    if (separator == std::string::npos) {
                        break;
                    }
                    start = separator + 1;
                }
            }
            if (option == "--shader-pass-files") {
                option_handled = true;
                const std::string payload = optionValue(index, argc, argv, option);
                std::size_t start = 0;
                while (start < payload.size()) {
                    const std::size_t separator = payload.find(':', start);
                    if (separator == std::string::npos) {
                        throw std::runtime_error("invalid --shader-pass-files payload");
                    }
                    const int length = parseInteger(std::string_view(payload).substr(start, separator - start), option);
                    const std::size_t name_start = separator + 1;
                    if (length < 0 || static_cast<std::size_t>(length) > payload.size() - name_start) {
                        throw std::runtime_error("invalid --shader-pass-files payload");
                    }
                    options.shader_pass_files.push_back(payload.substr(name_start, static_cast<std::size_t>(length)));
                    if (options.shader_pass_files.size() > input::MAX_SHADER_ENTRIES) {
                        throw std::runtime_error("shader pass file list contains too many entries");
                    }
                    start = name_start + static_cast<std::size_t>(length);
                }
            }
            if (option == "--playlist") {
                option_handled = true;
                options.playlist_file = optionValue(index, argc, argv, option);
            }
            if (option == "--enable-playlist") {
                option_handled = true;
                options.enable_playlist = true;
            }
            if (option == "--cross-fade") {
                option_handled = true;
                options.cross_fade_duration = parseNumber(optionValue(index, argc, argv, option), option);
                if (options.cross_fade_duration < 0.0 || options.cross_fade_duration > 60.0) {
                    throw std::runtime_error("crossfade duration must be between 0 and 60 seconds");
                }
            }
            if (option == "--time-speed") {
                option_handled = true;
                options.time_speed = parseNumber(optionValue(index, argc, argv, option), option);
                if (options.time_speed < -1000.0 || options.time_speed > 1000.0) {
                    throw std::runtime_error("time speed must be between -1000 and 1000");
                }
            }
            if (option == "--normalized") {
                option_handled = true;
                options.normalized_time = true;
            }
            if (option == "--enable-random-autopilot") {
                option_handled = true;
                options.enable_random_autopilot = true;
            }
            if (option == "--autopilot-frames" || option == "--autopilot-timeout") {
                option_handled = true;
                options.autopilot_frames = parseInteger(optionValue(index, argc, argv, option), option);
                if (options.autopilot_frames < 4 || options.autopilot_frames > 1000000000) {
                    throw std::runtime_error("autopilot frame interval must be between 4 and 1000000000");
                }
            }
            if (option == "--autopilot-random" || option == "--autiopilot-random") {
                option_handled = true;
                options.autopilot_random_timeout = parseInteger(optionValue(index, argc, argv, option), option);
                if (options.autopilot_random_timeout < 4 || options.autopilot_random_timeout > 1000000000) {
                    throw std::runtime_error("autopilot random interval must be between 4 and 1000000000");
                }
            }
            if (option == "-u" || option == "--fps") {
                option_handled = true;
                options.requested_fps = parseNumber(optionValue(index, argc, argv, option), option);
                if (options.requested_fps <= 0.0 || options.requested_fps > 1000.0) {
                    throw std::runtime_error("FPS must be between 0 and 1000");
                }
            }
            if (option == "-w" || option == "--enable-audio") {
                option_handled = true;
                options.enable_audio = true;
            }
            if (option == "--audio-time" || option == "--enable-audio-time") {
                option_handled = true;
                options.enable_audio_time = true;
            }
            if (option == "-l" || option == "--channels") {
                option_handled = true;
                options.audio_channels = parseInteger(optionValue(index, argc, argv, option), option);
                if (options.audio_channels < 1 || options.audio_channels > 32) {
                    throw std::runtime_error("audio channels must be between 1 and 32");
                }
            }
            if (option == "-q" || option == "--sense") {
                option_handled = true;
                options.audio_sensitivity = parseNumber(optionValue(index, argc, argv, option), option);
                if (options.audio_sensitivity < 0.1 || options.audio_sensitivity > 5.0) {
                    throw std::runtime_error("audio sensitivity must be between 0.1 and 5.0");
                }
            }
            if (option == "--audio-warm-rate") {
                option_handled = true;
                options.audio_warm_rate = parseNumber(optionValue(index, argc, argv, option), option);
                options.audio_warm_rate_specified = true;
                if (options.audio_warm_rate < 0.0 || options.audio_warm_rate > 1000.0) {
                    throw std::runtime_error("audio warmup rate must be between 0 and 1000");
                }
            }
            if (option == "--audio-input") {
                option_handled = true;
                const std::string value = optionValue(index, argc, argv, option);
                options.audio_input_specified = true;
                options.audio_input_device = value == "default" ? -1 : parseInteger(value, option);
                if (options.audio_input_device < -1 || options.audio_input_device > 65535) {
                    throw std::runtime_error("audio input must be default or a non-negative device index");
                }
            }
            if (option == "--audio-file") {
                option_handled = true;
                options.audio_file = optionValue(index, argc, argv, option);
                options.enable_audio = true;
            }
            if (option == "-y" || option == "--pass-through") {
                option_handled = true;
                options.audio_pass_through = true;
                options.enable_audio = true;
            }
            if (option == "--audio-output") {
                option_handled = true;
                const std::string value = optionValue(index, argc, argv, option);
                options.audio_output_specified = true;
                options.audio_output_device = value == "default" ? -1 : parseInteger(value, option);
                if (options.audio_output_device < -1 || options.audio_output_device > 65535) {
                    throw std::runtime_error("audio output must be default or a non-negative device index");
                }
            }
            if (option == "--pass-through-gain") {
                option_handled = true;
                options.audio_pass_through_gain = parseNumber(optionValue(index, argc, argv, option), option);
                options.audio_pass_through_gain_specified = true;
                if (options.audio_pass_through_gain < 0.0 || options.audio_pass_through_gain > 4.0) {
                    throw std::runtime_error("pass-through gain must be between 0.0 and 4.0");
                }
            }
            if (option == "--record-gain") {
                option_handled = true;
                options.audio_recording_gain = parseNumber(optionValue(index, argc, argv, option), option);
                options.audio_recording_gain_specified = true;
                if (options.audio_recording_gain < 0.0 || options.audio_recording_gain > 2.0) {
                    throw std::runtime_error("recording gain must be between 0.0 and 2.0");
                }
            }
            if (option == "--record-audio") {
                option_handled = true;
                options.record_audio_file = optionValue(index, argc, argv, option);
                options.enable_audio = true;
            }
            if (option == "--audio-repeat") {
                option_handled = true;
                options.audio_repeat = true;
            }
            if (option == "--audio-trunc") {
                option_handled = true;
                options.audio_trunc = true;
            }
            if (option == "--enable-audio-buffers" || option == "--audio-buffers") {
                option_handled = true;
                options.audio_buffers = parseInteger(optionValue(index, argc, argv, option), option);
                if (options.audio_buffers < 0 || options.audio_buffers > 64) {
                    throw std::runtime_error("audio history buffers must be between 0 and 64");
                }
            }
            if (option == "--list-devices") {
                option_handled = true;
                options.list_audio_devices = true;
            }
            if (option == "--check-audio") {
                option_handled = true;
                options.check_audio = true;
            }
            if (option == "--midi-device") {
                option_handled = true;
                options.midi_device = parseInteger(optionValue(index, argc, argv, option), option);
                options.midi_device_specified = true;
                if (options.midi_device < 0 || options.midi_device > 65535) {
                    throw std::runtime_error("MIDI device index must be between 0 and 65535");
                }
            }
            if (option == "--midi-monitor") {
                option_handled = true;
                options.midi_monitor = true;
            }
            if (option == "--midi-map") {
                option_handled = true;
                options.midi_map_file = optionValue(index, argc, argv, option);
            }
            if (option == "--midi-cc") {
                option_handled = true;
                options.midi_cc_mappings.push_back(optionValue(index, argc, argv, option));
                if (options.midi_cc_mappings.size() > mxvk::VK_Sprite::MAX_CUSTOM_UNIFORMS) {
                    throw std::runtime_error("too many --midi-cc mappings were supplied");
                }
            }
            if (option == "--list-midi") {
                option_handled = true;
                options.list_midi_devices = true;
            }
            if (option == "--check-midi") {
                option_handled = true;
                options.check_midi = true;
            }
            if (option == "--gpu-filter") {
                option_handled = true;
                options.gpu_filter_indices = parseIntegerList(optionValue(index, argc, argv, option), option);
                if (options.gpu_filter_indices.size() > 256U || std::any_of(options.gpu_filter_indices.begin(), options.gpu_filter_indices.end(), [](int value) { return value < 0 || value > 65535; })) {
                    throw std::runtime_error("GPU filter list is outside the supported range");
                }
            }
            if (option == "--gpu-buffer") {
                option_handled = true;
                options.gpu_frame_buffer_size = parseInteger(optionValue(index, argc, argv, option), option);
                options.gpu_buffer_specified = true;
                if (options.gpu_frame_buffer_size < 4 || options.gpu_frame_buffer_size > 32) {
                    throw std::runtime_error("GPU frame buffer must be between 4 and 32");
                }
            }
            if (option == "-m" || option == "--cuda-device") {
                option_handled = true;
                options.cuda_device = parseInteger(optionValue(index, argc, argv, option), option);
                options.cuda_device_specified = true;
                if (options.cuda_device < 0 || options.cuda_device > 1024) {
                    throw std::runtime_error("CUDA device index must be between 0 and 1024");
                }
            }
            if (option == "--list-filters") {
                option_handled = true;
                options.list_gpu_filters = true;
            }
            if (option == "--list-cuda-devices") {
                option_handled = true;
                options.list_cuda_devices = true;
            }
            if (option == "--check-cuda") {
                option_handled = true;
                options.check_cuda = true;
            }
            if (option == "--duration") {
                option_handled = true;
                options.duration = parseNumber(optionValue(index, argc, argv, option), option);
                if (options.duration <= 0.0 || options.duration > 604800.0) {
                    throw std::runtime_error("duration must be between 0 and 604800 seconds");
                }
            }
            if (option == "--max-size") {
                option_handled = true;
                options.max_size_mb = parseNumber(optionValue(index, argc, argv, option), option);
                if (options.max_size_mb <= 0.0 || options.max_size_mb > 1048576.0) {
                    throw std::runtime_error("maximum output size must be between 0 and 1048576 MB");
                }
            }
            if (option == "--png") {
                option_handled = true;
                options.png_output = true;
                options.png_output_directory = optionValue(index, argc, argv, option);
            }
            if (option == "--png-level") {
                option_handled = true;
                options.png_level = parseInteger(optionValue(index, argc, argv, option), option);
                if (options.png_level < 1 || options.png_level > 9) {
                    throw std::runtime_error("--png-level must be between 1 and 9");
                }
            }
            if (option == "--png-prefix") {
                option_handled = true;
                options.png_frame_prefix = optionValue(index, argc, argv, option);
                for (const unsigned char character : options.png_frame_prefix) {
                    if (character < 32 || std::string_view("<>:\"/\\|?*").find(character) != std::string_view::npos) {
                        throw std::runtime_error("--png-prefix requires a filename prefix without path separators, control characters, or < > : \" | ? *");
                    }
                }
            }
            if (option == "--max-generated-frames") {
                option_handled = true;
                options.max_generated_frames = parseInteger(optionValue(index, argc, argv, option), option);
                if (options.max_generated_frames < 0) {
                    throw std::runtime_error("--max-generated-frames requires a nonnegative PNG count (0 = unlimited)");
                }
            }
            if (option == "--generate") {
                option_handled = true;
                options.generate_interval = parseInteger(optionValue(index, argc, argv, option), option);
                if (options.generate_interval <= 0) {
                    throw std::runtime_error("--generate requires a positive frame interval");
                }
            }
            if (option == "-b" || option == "--encode-crf") {
                option_handled = true;
                options.encode_crf = parseInteger(optionValue(index, argc, argv, option), option);
                if (options.encode_crf < 0 || options.encode_crf > 51) {
                    throw std::runtime_error("encoder CRF must be between 0 and 51");
                }
            }
            if (option == "--bitrate" || option == "--video-bitrate" || option == "--encode-bitrate") {
                option_handled = true;
                options.encode_bitrate = parse_video_bitrate(optionValue(index, argc, argv, option), option);
            }
            if (option == "--encode-preset") {
                option_handled = true;
                options.encode_preset = optionValue(index, argc, argv, option);
            }
            if (option == "--encode-tune") {
                option_handled = true;
                options.encode_tune = optionValue(index, argc, argv, option);
            }
            if (option == "--encode-codec") {
                option_handled = true;
                options.encode_codec = optionValue(index, argc, argv, option);
            }
            if (option == "--encode-params") {
                option_handled = true;
                options.encode_params = optionValue(index, argc, argv, option);
            }
            if (option == "--list-encoders") {
                option_handled = true;
                options.list_encoders = true;
            }
            if (option == "--list-encoder-options") {
                option_handled = true;
                options.list_encoder_options = optionValue(index, argc, argv, option);
            }
            if (option == "--encode-realtime") {
                option_handled = true;
                options.encode_realtime = true;
            }
            if (option == "--no-drop") {
                option_handled = true;
                options.no_drop = true;
            }
            if (option == "--constant-frame-rate" || option == "--sequential-encode") {
                option_handled = true;
                options.constant_frame_rate = true;
            }
            if (option == "--fill-pts-gaps") {
                option_handled = true;
                options.fill_pts_gaps = true;
            }
            if (option == "--display-filter") {
                option_handled = true;
                options.display_filter = true;
            }
            if (option == "--disable-counter") {
                option_handled = true;
                options.disable_counter = true;
            }
            if (option == "--use-watermark") {
                option_handled = true;
                options.watermark_text = optionValue(index, argc, argv, option);
                if (options.watermark_text.empty()) {
                    throw std::runtime_error("--use-watermark requires non-empty text");
                }
            }
            if (option == "--use-watermark-color") {
                option_handled = true;
                options.watermark_color = parseColor(optionValue(index, argc, argv, option), option);
            }
            if (option == "--copy-audio") {
                option_handled = true;
                options.copy_audio = true;
            }
            if (option == "--photosensitivity-warning") {
                option_handled = true;
                options.photosensitivity_warning = true;
            }
            if (option == "--photosensitivity-mitigation") {
                option_handled = true;
                options.photosensitivity_mitigation = true;
            }
            if (option == "--photosensitivity-mitigation-strength") {
                option_handled = true;
                options.photosensitivity_mitigation_strength = parseNumber(optionValue(index, argc, argv, option), option);
                if (!std::isfinite(options.photosensitivity_mitigation_strength) || options.photosensitivity_mitigation_strength < 0.0 || options.photosensitivity_mitigation_strength > 1.0) {
                    throw std::runtime_error("--photosensitivity-mitigation-strength must be between 0 and 1");
                }
            }
            if (option == "--mute-output") {
                option_handled = true;
                options.mute_output = true;
            }
            if (option == "-n" || option == "--fullscreen") {
                option_handled = true;
                options.fullscreen = true;
            }
            if (option == "--monitor") {
                option_handled = true;
                options.monitor = parseInteger(optionValue(index, argc, argv, option), option);
                if (options.monitor < 1 || options.monitor > 65535) {
                    throw std::runtime_error("--monitor must be between 1 and 65535");
                }
            }
            if (option == "--list-monitors") {
                option_handled = true;
                options.list_monitors = true;
            }
            if (option == "-a" || option == "--repeat") {
                option_handled = true;
                options.repeat = true;
            }
            if (option == "--enable-vsync") {
                option_handled = true;
                options.enable_vsync = true;
            }
            if (option == "--enable-screenshot") {
                option_handled = true;
                options.enable_screenshot = true;
            }
            if (option == "--history-test") {
                option_handled = true;
                options.history_test = true;
                options.enable_texture_cache = true;
            }
            if (option == "--texture-cache" || option == "--texture-cache-array") {
                option_handled = true;
                options.enable_texture_cache = true;
            }
            if (option == "--cache-delay") {
                option_handled = true;
                options.cache_delay = parseInteger(optionValue(index, argc, argv, option), option);
                if (options.cache_delay < 0 || options.cache_delay > 1000000) {
                    throw std::runtime_error("--cache-delay must be between 0 and 1000000");
                }
            }
            if (option == "--texture-cache-size") {
                option_handled = true;
                options.texture_cache_size = parseInteger(optionValue(index, argc, argv, option), option);
                if (options.texture_cache_size < 1 || options.texture_cache_size > 64) {
                    throw std::runtime_error("--texture-cache-size must be between 1 and 64");
                }
            }
            if (option == "--flip") {
                option_handled = true;
                options.flip_output = true;
            }
            if (option == "--rotate") {
                option_handled = true;
                options.frame_rotation = parseFrameRotation(optionValue(index, argc, argv, option));
            }
            if (!option_handled) {
                throw std::runtime_error("unknown option: " + std::string(option));
            }
        }

        if ((!options.stable_diffusion_model.empty() || options.stable_diffusion_upscale_only) && !options.output_file.empty()) {
            options.constant_frame_rate = true;
            options.no_drop = true;
        }

        if (options.headless) {
            options.interface_shm = false;
        }

        if (options.headless && options.audio_pass_through) {
            throw std::runtime_error("--pass-through cannot be used with --headless or --silent");
        }

        if (options.use_source_audio) {
            if (options.input_file.empty()) {
                throw std::runtime_error("--use-source-audio requires --input <video>");
            }
            const bool offline_constant_rate = options.headless && options.constant_frame_rate;
            if (!options.use_source_fps && !offline_constant_rate) {
                throw std::runtime_error("--use-source-audio requires --use-source-fps or "
                                         "--headless --constant-frame-rate");
            }
            if (!options.audio_file.empty()) {
                throw std::runtime_error("--use-source-audio cannot be combined with --audio-file");
            }
            options.audio_file = options.input_file;
            options.audio_repeat = options.audio_repeat || options.repeat;
        }

        validateOptionStrings(options);
        applyResourceDefaults(options);
        if (!options.record_performance.empty() && (options.input_file.empty() || options.shader_directory.empty() || options.repeat ||
                                                    fs::path(options.record_performance).extension() != ".acmxperformance"))
            throw std::runtime_error("--record-performance requires a new .acmxperformance file, --input and --shaders without --repeat");
        if (!options.timeline_keyframes.empty() && (!options.headless || options.input_file.empty() || !options.constant_frame_rate || options.use_source_fps))
            throw std::runtime_error("--timeline-keyframes requires headless constant-frame-rate video input without --use-source-fps");

        if (!options.input_file.empty() && !options.graphic_file.empty()) {
            throw std::runtime_error("--input and --graphic cannot be used together");
        }
        if (!options.dream_layer.empty() && options.dream_model.empty()) {
            throw std::runtime_error("--dream-layer requires --dream-model");
        }
        if ((options.dream_iterations_specified || options.dream_strength_specified || options.dream_feedback_specified || options.dream_zoom_specified || options.dream_rotation_specified || options.dream_size_specified || options.dream_fp16 || options.dream_channel_specified || options.dream_octaves_specified || options.dream_octave_scale_specified || options.dream_jitter_specified || options.dream_smoothing_specified || options.random_dream_specified || options.dream_headless || options.deep_original || options.gpu_filter_before_dream) && options.dream_model.empty()) {
            throw std::runtime_error("Deep Dream processing options require --dream-model");
        }
        if (options.stable_diffusion_upscale_only) {
            if (options.input_file.empty() || !options.graphic_file.empty()) {
                throw std::runtime_error("Stable Diffusion upscale-only processing requires --input <video>");
            }
            if (options.stable_diffusion_upscale_model.empty()) {
                throw std::runtime_error("--sd-upscale-only requires --upscale-model <file>");
            }
            if (!options.stable_diffusion_model.empty() || !options.stable_diffusion_prompt.empty() || !options.stable_diffusion_negative_prompt.empty() || !options.stable_diffusion_loras.empty()) {
                throw std::runtime_error("--sd-upscale-only cannot be combined with image-to-image model, prompt, or LoRA options");
            }
            if (options.stable_diffusion_after_shaders || options.stable_diffusion_upscale) {
                throw std::runtime_error("--sd-upscale-only cannot be combined with --sd-after-shaders or --sd-upscale");
            }
            if (options.fill_pts_gaps) {
                throw std::runtime_error("Stable Diffusion processing cannot be combined with --fill-pts-gaps");
            }
        } else if (!options.stable_diffusion_model.empty()) {
            if (options.input_file.empty() || !options.graphic_file.empty()) {
                throw std::runtime_error("Stable Diffusion processing requires --input <video>");
            }
            if (options.stable_diffusion_prompt.empty()) {
                throw std::runtime_error("--sd-model requires --sd-prompt <text>");
            }
            if (options.fill_pts_gaps) {
                throw std::runtime_error("Stable Diffusion processing cannot be combined with --fill-pts-gaps");
            }
            if (options.stable_diffusion_after_shaders && (!options.headless || options.output_file.empty())) {
                throw std::runtime_error("--sd-after-shaders requires --headless and encoded --output <video>");
            }
            if (options.stable_diffusion_after_shaders && options.stable_diffusion_upscale) {
                throw std::runtime_error("--sd-upscale cannot be combined with --sd-after-shaders");
            }
            if (options.stable_diffusion_upscale && !options.stable_diffusion_upscale_model.empty()) {
                throw std::runtime_error("--sd-upscale and --upscale-model are mutually exclusive");
            }
        } else if (options.stable_diffusion_option_specified) {
            throw std::runtime_error("Stable Diffusion options require --sd-model");
        }
        if (options.dream_headless || options.deep_original) {
            if (options.dream_headless && !options.headless) {
                throw std::runtime_error("--dream-headless requires --headless or --silent");
            }
            if (options.dream_headless && options.deep_original) {
                throw std::runtime_error("--dream-headless and --deep-orig are mutually exclusive");
            }
            if (options.input_file.empty()) {
                throw std::runtime_error("independent-frame Deep Dream mode requires --input <video>");
            }
            if (options.output_file.empty()) {
                throw std::runtime_error("independent-frame Deep Dream mode requires --output <file>");
            }
            if (options.random_dream_specified) {
                throw std::runtime_error("independent-frame Deep Dream mode cannot be combined with --random-dream");
            }
            options.dream_feedback = 0.0;
            options.dream_zoom = 1.0;
            options.dream_rotation = 0.0;
            options.no_drop = true;
        }
        const int shader_source_count = static_cast<int>(!options.shader_directory.empty()) + static_cast<int>(!options.fragment_shader.empty()) + static_cast<int>(!options.compute_shader.empty());
        if (shader_source_count > 1) {
            throw std::runtime_error("--shaders, --fragment, and --compute are mutually exclusive");
        }
        if (!options.custom_uniform_overrides.empty() && options.shader_directory.empty()) {
            throw std::runtime_error("--uniform requires --shaders <directory>");
        }
        if (!options.midi_cc_mappings.empty() && options.shader_directory.empty()) {
            throw std::runtime_error("--midi-cc requires --shaders <directory>");
        }
        if (options.gpu_buffer_specified && options.gpu_filter_indices.empty()) {
            throw std::runtime_error("--gpu-buffer requires --gpu-filter <list>");
        }
        if (options.gpu_filter_before_dream && options.gpu_filter_indices.empty()) {
            throw std::runtime_error("--gpu-filter-before-dream requires --gpu-filter <list>");
        }
        if (options.gpu_filter_before_dream && options.maximize_fps) {
            throw std::runtime_error("--gpu-filter-before-dream cannot be combined with --maximize-fps");
        }
        if (options.gpu_filter_before_dream && !options.graphic_file.empty()) {
            throw std::runtime_error("--gpu-filter-before-dream currently supports camera and video input");
        }
        if (options.gpu_filter_before_dream && (!options.edge_model.empty() || !options.human_model.empty() || !options.onnx_configuration.empty())) {
            throw std::runtime_error("--gpu-filter-before-dream cannot be combined with DNN input effects");
        }
        if ((!options.shader_pass_indices.empty() || !options.shader_pass_files.empty() || !options.playlist_file.empty() || options.enable_playlist) && options.shader_directory.empty()) {
            throw std::runtime_error("shader passes and playlists require --shaders <directory>");
        }
        if (options.enable_playlist && options.playlist_file.empty()) {
            throw std::runtime_error("--enable-playlist requires --playlist <file>");
        }
        if (options.enable_random_autopilot && !options.enable_playlist) {
            throw std::runtime_error("--enable-random-autopilot requires --enable-playlist");
        }
        if ((options.autopilot_frames > 0 || options.autopilot_random_timeout > 0) && options.playlist_file.empty()) {
            throw std::runtime_error("autopilot requires --playlist <file>");
        }
        if (!options.output_file.empty() && !options.input_file.empty() && fs::absolute(options.output_file).lexically_normal() == fs::absolute(options.input_file).lexically_normal()) {
            throw std::runtime_error("output file must differ from the input file");
        }
        if (options.duration > 0.0 && options.output_file.empty() && !options.png_output) {
            throw std::runtime_error("--duration requires --output <file> or --png <directory>");
        }
        if (options.max_generated_frames > 0 && !options.png_output) {
            throw std::runtime_error("--max-generated-frames requires --png <directory>");
        }
        if (options.png_output && options.input_file.empty()) {
            throw std::runtime_error("--png requires video --input");
        }
        if (options.png_output && !options.output_file.empty()) {
            throw std::runtime_error("--png <directory> cannot be combined with --output <file>");
        }
        if (options.photosensitivity_warning && (options.output_file.empty() || options.png_output)) {
            throw std::runtime_error("--photosensitivity-warning requires encoded video output");
        }
        if (options.max_size_mb > 0.0 && (options.output_file.empty() || options.png_output)) {
            throw std::runtime_error("--max-size requires encoded video output");
        }
        if (options.constant_frame_rate && (options.input_file.empty() || options.output_file.empty() || options.png_output)) {
            throw std::runtime_error("--constant-frame-rate requires video input and encoded output");
        }
        if (options.fill_pts_gaps && (options.output_file.empty() || options.png_output)) {
            throw std::runtime_error("--fill-pts-gaps requires encoded video output");
        }
        if (options.fill_pts_gaps && options.constant_frame_rate) {
            throw std::runtime_error("--fill-pts-gaps and --constant-frame-rate are mutually exclusive");
        }
        if (options.copy_audio && (options.input_file.empty() || options.output_file.empty() || options.png_output || options.repeat)) {
            throw std::runtime_error("--copy-audio requires non-repeating video input and encoded output");
        }
        if (options.copy_audio && !options.audio_file.empty()) {
            throw std::runtime_error("--copy-audio and --audio-file select different audio sources");
        }
        if (!options.record_audio_file.empty() && !options.audio_file.empty()) {
            throw std::runtime_error("--record-audio records live input and cannot be used with --audio-file");
        }
        if (!options.record_audio_file.empty()) {
            const fs::path recording_path = fs::absolute(options.record_audio_file).lexically_normal();
            const auto conflicts_with = [&](const std::string &filename) { return !filename.empty() && recording_path == fs::absolute(filename).lexically_normal(); };
            if (conflicts_with(options.input_file) || conflicts_with(options.graphic_file) || conflicts_with(options.output_file)) {
                throw std::runtime_error("--record-audio output must differ from media input and video output");
            }
        }
        if (!options.graphic_file.empty() && !options.output_file.empty() && options.duration <= 0.0 && !(options.audio_trunc && !options.audio_file.empty())) {
            throw std::runtime_error("graphic recording requires --duration <seconds> or "
                                     "--audio-file <media> --audio-trunc");
        }
        if (options.headless && !isUtilityRequest(options)) {
            if (options.input_file.empty() && options.graphic_file.empty()) {
                throw std::runtime_error("--headless/--silent requires --input <video> or "
                                         "--graphic <image>; camera input is not supported");
            }
            if (options.output_file.empty() && !options.png_output) {
                throw std::runtime_error("--headless/--silent requires --output <file> or --png <directory>");
            }
            if (!options.graphic_file.empty() && options.duration <= 0.0) {
                throw std::runtime_error("headless graphic processing requires --duration "
                                         "<seconds>");
            }
            if (options.repeat && options.duration <= 0.0 && options.max_generated_frames <= 0) {
                throw std::runtime_error("--headless/--silent with --repeat requires --duration "
                                         "<seconds> or --max-generated-frames <N>");
            }
            if (options.fullscreen || options.monitor != 0 || options.enable_vsync || options.enable_screenshot) {
                throw std::runtime_error("--headless/--silent cannot be combined with "
                                         "--fullscreen, --monitor, --enable-vsync, or --enable-screenshot");
            }
        }
        if (options.audio_buffers > 0 && !options.enable_audio) {
            throw std::runtime_error("--enable-audio-buffers requires --enable-audio");
        }
        if (options.enable_audio_time && !options.enable_audio) {
            throw std::runtime_error("--audio-time requires an enabled audio source");
        }
        if (options.audio_warm_rate_specified && !options.enable_audio) {
            throw std::runtime_error("--audio-warm-rate requires an enabled audio source");
        }
        if (!options.audio_file.empty() && options.audio_input_specified) {
            throw std::runtime_error("--audio-file and --audio-input cannot be used together");
        }
        if (options.audio_repeat && options.audio_file.empty()) {
            throw std::runtime_error("--audio-repeat requires --audio-file <media>");
        }
        if (options.audio_trunc && options.audio_file.empty()) {
            throw std::runtime_error("--audio-trunc requires --audio-file <media>");
        }
        if (options.audio_output_specified && !options.audio_pass_through) {
            throw std::runtime_error("--audio-output requires --pass-through");
        }
        if (options.audio_pass_through_gain_specified && !options.audio_pass_through) {
            throw std::runtime_error("--pass-through-gain requires --pass-through");
        }
        if (options.audio_recording_gain_specified && (!options.enable_audio || !options.audio_file.empty() || (options.record_audio_file.empty() && (options.output_file.empty() || options.png_output || options.copy_audio || options.mute_output)))) {
            throw std::runtime_error("--record-gain requires live audio recording or encoded output");
        }
        if (options.maximize_fps) {
            if (!options.input_file.empty() || !options.graphic_file.empty()) {
                throw std::runtime_error("--maximize-fps is available only for camera input");
            }
            if (options.requested_fps <= 0.0) {
                throw std::runtime_error("--maximize-fps requires a target set with --fps");
            }
        }
        if (options.use_source_fps) {
            if (options.input_file.empty()) {
                throw std::runtime_error("--use-source-fps requires --input <video>");
            }
            if (options.requested_fps > 0.0) {
                throw std::runtime_error("--use-source-fps cannot be combined with --fps");
            }
        }
        if ((options.human_background || options.human_black_specified || options.human_white_specified) && options.human_model.empty()) {
            throw std::runtime_error("--background, --black, and --white require --human <model.onnx>");
        }
        if (!options.human_model.empty() && options.human_black_point >= options.human_white_point) {
            throw std::runtime_error("--black must be less than --white for human segmentation");
        }
        if (options.human_background && options.enable_3d) {
            throw std::runtime_error("--background is currently available only in 2D mode");
        }
        return options;
    }

    void printHelp(std::ostream &output) {
        output << "ACMXVK v" << ACMXVK_VERSION_INFO << " - Vulkan video shader engine\n\n"
               << "Usage:\n"
               << "  acmxvk -i video.mp4 -s shader-directory [options]\n"
               << "  acmxvk -g image.png -f shader.spv [options]\n"
               << "  acmxvk -d 0 -s shader-directory [options]\n"
               << "  acmxvk --use-project project.acmxproj [overrides]\n\n"
               << "Projects:\n"
               << "      --use-project <file.acmxproj> Load a portable ACMX interface project\n"
               << "                              Explicit options after this flag override project values\n"
               << "      --use-preset <file.acmxproj> Compatibility alias for --use-project\n\n"
               << "Resources:\n"
               << "  -p, --path <directory>      Assets root containing data/, shaders/,\n"
               << "                              playlists/, and midi-examples/\n"
               << "      ACMXVK_PATH             Default resource root when --path is absent\n"
               << "      ACMXVK_SHADER_PATH      Default SPIR-V library when shader input is absent\n"
               << "                              ACMX2_PATH is accepted as a data fallback\n\n"
               << "Input:\n"
               << "  -i, --input <file>          Read a video file\n"
               << "  -g, --graphic <file>        Read a still image\n"
               << "  -d, --device <index>        Camera device (default 0)\n"
               << "  -c, --camera-res <WxH>      Requested camera dimensions\n"
               << "      --enumerate-device N   List native camera modes and exit\n"
               << "      --probe-camera N       Alias for --enumerate-device\n"
               << "      --list-camera-devices  List native camera indices and names\n"
               << "      --use-yuv               Prefer YUYV camera capture over MJPG\n"
               << "      --maximize-fps          Render at --fps using the latest camera frame\n"
               << "      --use-source-fps        Play video on its reported source clock\n"
               << "      --use-source-audio      Use video audio for shader reactivity and output\n"
               << "                              Requires source FPS or headless constant-frame-rate mode\n"
               << "      --probe-hdr <video>     Print HDR/color metadata and exit\n"
               << "  -u, --fps <rate>            Camera/output FPS\n"
               << "                              Video files prefer FFmpeg/NVDEC capture\n\n"
               << "DNN effects (requires WITH_OPENCV_DNN=ON build):\n"
               << "      --edge <model.onnx>     Replace input with a DexiNed edge map\n"
               << "      --human <model.onnx>    Isolate a person with PP-HumanSeg\n"
               << "      --onnx <config.yaml>    Run a YAML-configured image ONNX model\n"
               << "      --background           Apply shaders only behind the person (2D)\n"
               << "      --black <0.0-1.0>      Alpha black point (default 0.35)\n"
               << "      --white <0.0-1.0>      Alpha white point (default 0.75)\n"
               << "      --check-dnn             Report compiled OpenCV DNN support\n"
               << "                              Backend is benchmarked on the first frame\n\n"
               << "Deep Dream (requires WITH_DEEP_DREAM=ON build):\n"
               << "      --check-deep-dream      Probe LibTorch CPU/CUDA autograd support\n"
               << "      --dream-model <file.pt> Apply a TorchScript feature model\n"
               << "      --dream-layer <name|N>  Select a named or numbered feature layer\n"
               << "      --dream-iterations <N> Number of ascent steps per input frame (1-100; default 1)\n"
               << "      --dream-strength <N>   Gradient step size (0-10; default 0.05)\n"
               << "      --dream-feedback <N>   Previous dreamed-frame blend (0-0.99; default 0.9)\n"
               << "      --dream-zoom <N>       Feedback zoom per source frame (0.9-1.1; default 1.01)\n"
               << "      --dream-rotation <N>   Feedback rotation degrees per frame (-5 to 5; default 0.1)\n"
               << "      --dream-size <N>       Maximum neural working dimension (default 512; 0=native)\n"
               << "      --dream-fp16           Use FP16 model and tensors on CUDA\n"
               << "      --dream-channel <N|all> Target one feature channel (default: all)\n"
               << "      --dream-octaves <N>    Progressive dream scales (1-8; default 1)\n"
               << "      --dream-octave-scale <N> Scale ratio between octaves (1.1-3; default 1.4)\n"
               << "      --dream-jitter <N>     Spatial gradient jitter in pixels (0-64; default 0)\n"
               << "      --dream-smoothing <N>  Gradient smoothing radius (0-16; default 0)\n"
               << "      --random-dream <seconds>\n"
               << "                              Randomize unspecified safe dream controls at a media-time interval\n"
               << "      --dream-headless       Offline per-frame video dreaming without temporal zoom\n"
               << "      --deep-orig            Same independent-frame mode with a preview window\n"
               << "      --gpu-filter-before-dream\n"
               << "                              Run acidcam-gpu before Deep Dream\n"
               << "                              Deep Dream runs before the Vulkan shader chain\n\n"
               << "Stable Diffusion video (requires WITH_STABLE_DIFFUSION=ON):\n"
               << "      --check-stable-diffusion\n"
               << "                              Report compiled Stable Diffusion support\n"
               << "      --sd-model <file>       Process video through a full model\n"
               << "      --sd-prompt <text>      Required image-to-image prompt\n"
               << "      --sd-negative-prompt <text>\n"
               << "                              Optional negative prompt\n"
               << "      --sd-lora <file>        Add LoRA model (repeatable; same folder)\n"
               << "      --sd-lora-strength <N>  Preceding LoRA multiplier, -10 to 10\n"
               << "      --sd-size <WxH>         Neural size, multiples of 64 (default 576x320)\n"
               << "      --sd-upscale-size <WxH> ESRGAN working size before final output resize\n"
               << "      --sd-steps <N>          Sampling steps, 1-150 (default 12)\n"
               << "      --sd-strength <N>       Image denoising strength, 0-1 (default 0.35)\n"
               << "      --sd-cfg-scale <N>      Text guidance, 0-50 (default 5.0)\n"
               << "      --sd-seed <N>           Fixed per-frame seed (default 1234)\n"
               << "      --sd-sampler <name>     Sampler (default euler_a)\n"
               << "      --sd-scheduler <name>   Scheduler (default discrete)\n"
               << "      --sd-server <file>      sd-server executable (default sd-server)\n"
               << "      --sd-server-arg <arg>   Extra sd-server argument (repeatable)\n"
               << "      --sd-server-port <N>    Local server port (default 1234)\n"
               << "      --sd-after-shaders      Preserve shader-chain-then-SD ordering\n"
               << "      --sd-upscale            High-quality compute upscale before shaders\n"
               << "      --upscale-model <file>  ESRGAN model loaded by sd-server\n"
               << "      --sd-upscale-only       Run ESRGAN upscale-only before shaders\n"
               << "      --sd-quiet              Suppress verbose sd-server output\n"
               << "                              Encoded output implies CFR and no-drop\n"
               << "                              Output feeds the Vulkan shader chain\n\n"
               << "Shaders:\n"
               << "      --build <library.json> Compile a source shader library and exit\n"
               << "      --build-effect-pack <effect.json> Compile a portable effect pack and exit\n"
               << "      --builddir <directory> Output directory required by --build\n"
               << "      --fix <directory>      Continue and omit/remove failed shaders\n"
               << "      --prune                Delete GLSL sources that fail compilation\n"
               << "      --force                Confirm permanent deletion by --prune\n"
               << "      --glslc <executable>   GLSL compiler for library or effect-pack builds (default: glslc)\n"
               << "      --parallel <jobs>      Concurrent library or effect-pack shader jobs (default: 1)\n"
               << "  -s, --shaders <directory>   SPIR-V library with library.json or index.txt\n"
               << "  -f, --fragment <file.spv>   Use one SPIR-V fragment shader\n"
               << "      --compute <file.spv>    Use one SPIR-V compute shader\n"
               << "  -H, --shader-index <index>  Initial library shader index\n"
               << "      --shader-file <name>    Initial library shader filename\n"
               << "      --uniform <name=value>  Override a library.json custom float\n"
               << "      --record-performance <file.acmxperformance>  Capture video shader and uniform changes for Timeline Editor\n"
               << "      --timeline-keyframes <file>  Apply per-frame parameters from a timeline render job\n\n"
               << "      --photosensitivity-mitigation  Append built-in final mitigation compute pass\n"
               << "      --photosensitivity-mitigation-strength <0..1>  Strength (default 0.45)\n\n"
               << "3D model:\n"
               << "      --enable-3d             Map input frames onto a 3D model\n"
               << "      --model <file>          OBJ, MXMOD, or compressed MXMOD model\n"
               << "                              Defaults to the bundled cube.obj\n"
               << "      --model-scale <0.05..24>  Initial 3D model scale (default 1)\n\n"
               << "  --shader-pass <indices>     Mixed fragment/compute pre-pass chain\n"
               << "  --shader-pass-files <data>  ACMX2 length-prefixed shader filenames\n"
               << "  --playlist <file>           Shader or named multipass playlist\n\n"
               << "      --cross-fade <seconds>  Shader transition duration (default 0.5)\n\n"
               << "  --enable-playlist           Enable the playlist immediately\n"
               << "  --time-speed <mult>         Scale shader time (default 1.0)\n"
               << "  --normalized                Use fixed frame time outside video mode\n"
               << "  --autopilot-frames <N>      Playlist switch interval (minimum 4)\n"
               << "                              Uses decoded frames for video input\n"
               << "  --autopilot-timeout <N>     Alias for --autopilot-frames\n"
               << "  --autopilot-random <N>      Random playlist interval from 4..N\n\n"
               << "  --enable-random-autopilot  Start random playlist-node selection\n\n"
               << "History cache:\n"
               << "      --texture-cache         Enable Vulkan texture history\n"
               << "      --texture-cache-array   Alias using sampler2DArray history\n"
               << "      --texture-cache-size N  History layers, 1-64 (default 8)\n"
               << "      --cache-delay N         Skip N frames between cache writes\n"
               << "      --history-test          Enable history and the built-in echo demo\n\n"
               << "Recording:\n"
               << "  -o, --output <file>         Encode processed output with MXWrite\n"
               << "      --photosensitivity-warning  Prepend a four-second flashing-content warning\n"
               << "      --duration <seconds>    Stop after this much encoded video or PNG output\n"
               << "      --max-size <MB>         Stop when encoded output exceeds this size\n"
               << "      --png <directory>       Write video frames as a PNG sequence in directory\n"
               << "      --png-level <1-9>       PNG compression: 1 fastest/largest, 9 slowest/smallest (default 6)\n"
               << "      --generate <N>          Save a PNG every N processed frames\n"
               << "      --png-prefix <text>     Prepend text to generated PNG frame filenames\n"
               << "      --max-generated-frames <N>  Exit after saving N PNGs (0 = unlimited)\n"
               << "  -e, --prefix <directory>   Directory for Z snapshots (default .)\n"
               << "  -b, --encode-crf <0-51>     Encoder quality (default 18)\n"
               << "      --bitrate <rate>        Target VBR, e.g. 10M (disables CRF/CQ)\n"
               << "      --video-bitrate <rate>  Alias for --bitrate\n"
               << "      --encode-preset <name>  Encoder speed/quality preset\n"
               << "      --encode-tune <name>    Encoder content/latency tuning\n"
               << "      --encode-codec <name>   auto, software, nvenc, or exact encoder\n"
               << "      --encode-params <text>  Additional FFmpeg encoder options\n"
               << "      --list-encoders         List available video encoders and exit\n"
               << "      --list-encoder-options <name>\n"
               << "                              List one encoder's options and exit\n"
               << "      --encode-realtime       Enable low-latency encoder settings\n"
               << "      --no-drop               Block when the encoder queue is full\n"
               << "      --constant-frame-rate   Encode rendered video frames sequentially\n"
               << "      --sequential-encode     Alias for --constant-frame-rate\n"
               << "      --fill-pts-gaps         Duplicate held frames for editing-compatible CFR\n"
               << "      --display-filter        Show active shader/filter details\n"
               << "      --disable-counter       Hide the shader/timer/FPS HUD at startup\n"
               << "      --use-watermark <text>  Show a text watermark in the upper-left\n"
               << "                              and hide the preview HUD by default\n"
               << "      --use-watermark-color <r,g,b>\n"
               << "                              Watermark RGB color (default 255,0,150)\n"
               << "      --copy-audio            Copy input audio into encoded output\n"
               << "      --mute-output           Keep recorded video audio-free\n\n"
               << "Audio (requires AUDIO=ON build):\n"
               << "  -w, --enable-audio          Enable live audio-reactive metrics\n"
               << "  -l, --channels <N>          Capture channels (default 2)\n"
               << "  -q, --sense <0.1-5.0>       Audio sensitivity (default 1.0)\n"
               << "      --audio-time            Enable audio-reactive shader time at startup\n"
               << "      --enable-audio-time     Alias for --audio-time\n"
               << "      --audio-warm-rate N     Shader ramp per second (default 0.5; 0 off)\n"
               << "      --audio-input <device>  Input index or default\n"
               << "      --audio-file <media>    Media file or M3U/M3U8 reactivity source\n"
               << "  -y, --pass-through          Play live/file audio through an output device\n"
               << "      --audio-output <device> Output index or default\n"
               << "      --pass-through-gain N   Monitor gain, 0.0-4.0 (default 1.0)\n"
               << "      --record-gain N         Saved/muxed mic gain, 0.0-2.0 (default 1.0)\n"
               << "      --record-audio <wav>    Record live microphone input as PCM16 WAV\n"
               << "      --audio-repeat          Restart file audio at end-of-stream\n"
               << "      --audio-trunc           Stop ACMXVK when file audio finishes\n"
               << "                              Live/file audio is muxed unless --mute-output\n"
               << "      --enable-audio-buffers N\n"
               << "                              FFT history layers at binding 4\n"
               << "      --list-devices          List RtAudio devices and exit\n"
               << "      --check-audio           Report compiled audio support\n"
               << "                              Provides a 256-bin FFT at binding 3\n\n"
               << "MIDI (requires MIDI=ON build):\n"
               << "      --midi-device <index>   Open a MIDI input port (default 0)\n"
               << "      --midi-monitor          Print received MIDI messages\n"
               << "      --midi-map <file>       Load an ACMX2 .midi_cfg mapping\n"
               << "      --midi-cc <map>         Map [channel:]CC to a custom uniform\n"
               << "      --list-midi             List MIDI input ports and exit\n"
               << "      --check-midi            Report compiled MIDI support\n"
               << "                              Paired knobs repeat by distance from 64\n\n"
               << "CUDA and filters:\n"
               << "      --gpu-filter <list>     Comma-separated acidcam-gpu indices\n"
               << "      --gpu-buffer <4-32>     Temporal frame count (default 10)\n"
               << "  -m, --cuda-device <index>   Select NVDEC/filter device (default 0)\n"
               << "      --list-filters          List acidcam-gpu filters and exit\n"
               << "      --list-cuda-devices     List MXVK CUDA devices and exit\n"
               << "      --check-cuda            Report interop and filter support\n"
               << "                              Left/Right selects the active filter\n"
               << "                              NVDEC interop follows the MXVK build\n"
               << "                              Filters require WITH_CUDA=ON\n"
               << "                              Video/camera RGBA and rotation stay on GPU\n\n"
               << "Window:\n"
               << "  -r, --resolution <WxH>      Render/output resolution override\n"
               << "                              Preview fits display without changing output size\n"
               << "  -n, --fullscreen            Start fullscreen\n"
               << "      --monitor <index>        Place the window on a 1-based monitor index\n"
               << "      --list-monitors          List available monitors and exit\n"
               << "  -a, --repeat                Repeat video input\n"
               << "      --rotate <mode>         clockwise, 180, or counterclockwise\n"
               << "      --flip                  Flip final display/encoded output vertically\n"
               << "      --enable-vsync          Use FIFO presentation\n"
               << "      --enable-screenshot     Enable MXVK F10 screenshots\n\n"
               << "Headless processing:\n"
               << "      --headless              Surface-free terminal/batch rendering\n"
               << "      --silent                Alias for --headless\n"
               << "                              Requires video/image input and --output or --png\n"
               << "                              Cannot be combined with --pass-through\n"
               << "                              Image input requires --duration; --repeat requires\n"
               << "                              --duration or --max-generated-frames for PNG output\n"
               << "                              Interface shared memory is disabled\n\n"
               << "Output:\n"
               << "      --unbuffered           Flush stdout/stderr after each write for GUI capture\n"
               << "      --interface-shm        Accept live shader selection from the ACMX interface\n\n"
               << "Keys: Up/Down shader or playlist node, Shift+Up/Down post-shader,\n"
               << "      P playlist/pause, L freeze, T time, U/I step time,\n"
               << "      Page Up/Down time speed, Q audio time, Home audio delta,\n"
               << "      Insert/Delete audio sensitivity, End FFT sensitivity,\n"
               << "      3 toggle 2D/3D, V 3D view rotation, O 3D oscillation,\n"
               << "      C 3D wave,\n"
               << "      X reset skybox view,\n"
               << "      E watermark, F fullscreen, F9 runtime HUD, K shader lock,\n"
               << "      M multipass,\n"
               << "      J random autopilot, Y sequential autopilot, N random crossfade,\n"
               << "      [/] crossfade effect, Space bypass,\n"
               << "      W/A/S/D 3D look, +/- 3D zoom, Shift+/- 3D scale,\n"
               << "      1/2 zoom sensitivity,\n"
               << "      Z PNG, 4 TIFF (TIFF=ON), 5 WebP (WEBP=ON),\n"
               << "      6 raw RGBA snapshot,\n"
               << "      mouse drag/wheel 3D look/move,\n"
               << "      Escape quit\n";
    }

    [[nodiscard]] std::string cleanEncoderField(std::string value) {
        std::replace_if(value.begin(), value.end(), [](char character) { return character == '\t' || character == '\r' || character == '\n'; }, ' ');
        return value;
    }

    void printEncoders(std::ostream &output) {
        output << "MXWRITE_ENCODERS\t1\n";
        for (const EncoderInfo &encoder : available_video_encoders()) {
            output << "ENCODER\t" << cleanEncoderField(encoder.name) << '\t' << cleanEncoderField(encoder.long_name) << '\t' << cleanEncoderField(encoder.codec_name) << '\t' << (encoder.hardware ? "hardware" : "software") << '\t' << (encoder.experimental ? "experimental" : "stable") << '\t' << cleanEncoderField(encoder.pixel_formats) << '\n';
        }
    }

    [[nodiscard]] bool printEncoderOptions(std::string_view encoder_name, std::ostream &output, std::ostream &error_output) {
        const std::string name(encoder_name);
        const std::vector<EncoderOptionInfo> options = video_encoder_options(name);
        if (options.empty() && !avcodec_find_encoder_by_name(name.c_str())) {
            error_output << "acmxvk: encoder not found: " << name << '\n';
            return false;
        }

        output << "MXWRITE_ENCODER_OPTIONS\t1\t" << cleanEncoderField(name) << '\n';
        for (const EncoderOptionInfo &option : options) {
            output << "OPTION\t" << cleanEncoderField(option.name) << '\t' << cleanEncoderField(option.type) << '\t' << cleanEncoderField(option.default_value) << '\t' << cleanEncoderField(option.minimum) << '\t' << cleanEncoderField(option.maximum) << '\t' << cleanEncoderField(option.choices) << '\t' << cleanEncoderField(option.help) << '\n';
        }
        return true;
    }

    [[nodiscard]] std::string trim(std::string text) {
        const auto first = std::find_if_not(text.begin(), text.end(), [](unsigned char value) { return std::isspace(value) != 0; });
        const auto last = std::find_if_not(text.rbegin(), text.rend(), [](unsigned char value) { return std::isspace(value) != 0; }).base();
        if (first >= last) {
            return {};
        }
        return std::string(first, last);
    }
} // namespace acmxvk
