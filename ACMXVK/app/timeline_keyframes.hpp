#pragma once

#include "shader_library.hpp"
#include <json/json.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <utility>

namespace acmxvk {
    // A single headless job owns one clip. Frame zero is its first decoded frame.
    struct TimelineKeyframes {
        struct Curve {
            std::vector<std::pair<int, double>> keys;
            double value(std::uint64_t frame) const {
                const auto next = std::lower_bound(keys.begin(), keys.end(), frame, [](const auto &key, auto f) { return static_cast<std::uint64_t>(key.first) < f; });
                if (next == keys.end())
                    return keys.back().second;
                if (next == keys.begin())
                    return next->second;
                const auto &prev = *(next - 1);
                const double t = (static_cast<double>(frame) - prev.first) / (next->first - prev.first);
                return prev.second + t * (next->second - prev.second);
            }
        };

        Curve speed, sensitivity, dream_strength;
        std::vector<std::pair<std::size_t, Curve>> uniforms;
        double initial_time = 0;

        void load(const std::string &path, const std::vector<ShaderManifest::CustomUniform> &definitions, bool dream_enabled) {
            std::ifstream file(path, std::ios::binary | std::ios::ate);
            if (!file || file.tellg() > 8 * 1024 * 1024)
                throw std::runtime_error("Missing or oversized timeline keyframe file: " + path);
            file.seekg(0);
            Json::CharReaderBuilder reader;
            reader["rejectDupKeys"] = true;
            reader["failIfExtra"] = true;
            reader["stackLimit"] = 16;
            Json::Value root;
            std::string error;
            if (!Json::parseFromStream(reader, file, &root, &error) || !root.isObject() || !root["curves"].isObject() || !root["initial_time"].isNumeric())
                throw std::runtime_error("Invalid timeline keyframe file: " + error);
            initial_time = root["initial_time"].asDouble();
            if (!std::isfinite(initial_time) || std::abs(initial_time) > 8640000)
                throw std::runtime_error("Invalid timeline shader start time");
            const auto &curves = root["curves"];
            for (const auto &name : curves.getMemberNames()) {
                auto read = [&](double minimum, double maximum) {
                    Curve curve;
                    const auto &points = curves[name];
                    if (!points.isArray() || points.empty())
                        throw std::runtime_error("Missing keyframes for " + name);
                    int previous = -1;
                    for (const auto &point : points) {
                        if (!point.isArray() || point.size() != 2 || !point[0].isInt() || !point[1].isNumeric())
                            throw std::runtime_error("Invalid keyframe for " + name);
                        const int frame = point[0].asInt();
                        const double v = point[1].asDouble();
                        if (frame <= previous || !std::isfinite(v) || v < minimum || v > maximum)
                            throw std::runtime_error("Invalid keyframe order or value for " + name);
                        curve.keys.emplace_back(frame, v);
                        previous = frame;
                    }
                    return curve;
                };
                if (name == "speed")
                    speed = read(-100, 100);
                else if (name == "sensitivity")
                    sensitivity = read(0.1, 5);
                else if (name == "dream_strength" && dream_enabled)
                    dream_strength = read(0.0001, 10);
                else if (name.starts_with("uniform.")) {
                    const auto uniform = std::find_if(definitions.begin(), definitions.end(), [&](const auto &def) { return def.name == name.substr(8); });
                    if (uniform == definitions.end())
                        throw std::runtime_error("Unknown timeline uniform: " + name);
                    uniforms.emplace_back(uniform - definitions.begin(), read(uniform->minimum, uniform->maximum));
                } else {
                    throw std::runtime_error("Unsupported timeline parameter: " + name);
                }
            }
        }
    };
} // namespace acmxvk
