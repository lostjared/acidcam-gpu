#pragma once

#include "shader_library.hpp"
#include <json/json.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <memory>
#include <stdexcept>

namespace acmxvk {
    // Store the controls actually used by each decoded video frame. A short
    // frame-only line advances the end of a take without repeating its state.
    class PerformanceRecorder {
        std::unique_ptr<std::FILE, decltype(&std::fclose)> file{nullptr, &std::fclose};
        Json::StreamWriterBuilder writer;
        std::vector<fs::path> previous;
        std::vector<float> previous_values;
        double previous_speed = 0;
        double previous_sensitivity = 0;
        std::uint64_t last_frame = 0;
        bool started = false;
        bool previous_pack = false;

        void line(const std::string &text) {
            if (std::fwrite(text.data(), 1, text.size(), file.get()) != text.size() || std::fputc('\n', file.get()) == EOF || std::fflush(file.get()) != 0)
                throw std::runtime_error("Cannot write timeline performance. Check the available disk space.");
        }

      public:
        void open(const std::string &path) {
            // Exclusive creation also protects an existing take on a second launch.
#ifdef _MSC_VER
            std::FILE *output = nullptr;
            _wfopen_s(&output, fs::path(path).c_str(), L"wbx");
            file.reset(output);
#elif defined(_WIN32)
            file.reset(_wfopen(fs::path(path).c_str(), L"wbx"));
#else
            file.reset(std::fopen(path.c_str(), "wbx"));
#endif
            if (!file)
                throw std::runtime_error("Cannot create performance file. Choose a new writable path: " + path);
            writer["indentation"] = "";
            std::cout << "acmxvk: recording timeline performance to " << path << '\n';
        }

        void sample(const Options &options, const fs::path &library, double fps, std::uint64_t frame,
                    std::vector<fs::path> passes, const std::vector<ShaderManifest::CustomUniform> &uniforms,
                    const std::vector<float> &values, double speed, bool pack) {
            if (!started) {
                Json::Value info;
                info["format"] = "acmxvk-performance";
                info["version"] = 1;
                info["video"] = fs::absolute(options.input_file).lexically_normal().generic_string();
                info["library"] = library.generic_string();
                info["fps"] = fps;
                info["flip"] = options.flip_output;
                info["rotation"] = static_cast<int>(options.frame_rotation) * 90;
                info["history"] = options.enable_texture_cache;
                info["layers"] = options.texture_cache_size;
                info["delay"] = options.cache_delay;
                info["source_audio"] = options.use_source_audio;
                if (!options.use_source_audio && !options.audio_file.empty())
                    info["audio"] = fs::absolute(options.audio_file).lexically_normal().generic_string();
                info["audio_time"] = options.enable_audio_time;
                info["audio_repeat"] = options.audio_repeat;
                info["sensitivity"] = options.audio_sensitivity;
                info["buffers"] = options.audio_buffers;
                info["warm_rate"] = options.audio_warm_rate;
                line(Json::writeString(writer, info));
            }
            const double sensitivity = std::clamp(double(options.audio_sensitivity), 0.1, 5.0);
            if (started && passes == previous && values == previous_values && speed == previous_speed &&
                sensitivity == previous_sensitivity && pack == previous_pack) {
                if (frame != last_frame)
                    line("{\"frame\":" + std::to_string(frame) + "}");
            } else {
                Json::Value event;
                event["frame"] = Json::UInt64(frame);
                event["shaders"] = Json::arrayValue;
                for (const auto &pass : passes)
                    event["shaders"].append(pass.lexically_relative(library).generic_string());
                event["speed"] = std::clamp(speed, -100.0, 100.0);
                event["sensitivity"] = sensitivity;
                event["uniforms"] = Json::objectValue;
                if (pack) {
                    event["effect_pack"] = true;
                } else {
                    for (std::size_t i = 0; i < std::min(uniforms.size(), values.size()); ++i) {
                        const auto &u = uniforms[i];
                        event["uniforms"][u.name] = std::clamp(double(values[i]), u.minimum, u.maximum);
                    }
                }
                line(Json::writeString(writer, event));
                previous = std::move(passes);
                previous_values = values;
                previous_speed = speed;
                previous_sensitivity = sensitivity;
                previous_pack = pack;
            }
            started = true;
            last_frame = frame;
        }
    };
} // namespace acmxvk
