#include "timeline.hpp"
#include "shader-manifest.hpp"
#include <QJsonArray>
#include <QRegularExpression>
#include <algorithm>
#include <cmath>
#include <limits>

namespace acmxvk::timeline {
    QVector<KeyframeParameter> keyframe_parameters(const Project &project, const Clip &clip, QString &error) {
        QVector<KeyframeParameter> params{
            {"strength", "Effect strength", 0, 1, 0.05, 1, "0 shows the original frame. 1 shows the complete effect chain."},
            {"speed", "Shader speed", -100, 100, 0.1, project.processing.speed, "1 runs at normal speed. 0 pauses shader time. Negative values reverse it."},
            {"sensitivity", "Audio sensitivity", 0.1, 5, 0.1, project.reactivity.sensitivity, project.reactivity.source == "off" ? "Enable audio reactivity in Timeline Properties to use this curve." : "Scales the audio response of reactive shaders."},
            {"dream_strength", "Deep Dream strength", 0.0001, 10, 0.01, clip.dream.strength, clip.dream.enabled ? "Controls the gradient ascent step for each frame." : "Enable Deep Dream on this clip to use this curve."},
            {"morph", "Shader morph", 0, 1, 0.05, 0, "0 shows chain A and 1 shows chain B. Choose B in Shader morph. Clearing this curve leaves only A active."}};
        QList<acmx2::CustomUniformDefinition> uniforms;
        if (acmx2::load_custom_uniforms(project.library, uniforms, error)) {
            for (const auto &u : uniforms)
                params.append(KeyframeParameter{"uniform." + u.name, u.name, u.minimum, u.maximum, u.step, u.value, "Custom float from library.json. Only shaders using this uniform will respond."});
        }
        for (const auto &name : clip.animation.curves.keys()) {
            if (std::none_of(params.cbegin(), params.cend(), [&](const auto &p) { return p.name == name; }))
                params.append(KeyframeParameter{name, name.mid(8), 0, 0, 0, 0, "Missing from this library. Restore the original library or clear this parameter."});
        }
        return params;
    }

    double KeyframeParameter::default_value(const Project &project, const Clip &clip) const {
        if (name == "speed")
            return project.processing.speed;
        if (name == "sensitivity")
            return project.reactivity.sensitivity;
        if (name == "dream_strength")
            return clip.dream.strength;
        return initial;
    }

    double LaneRange::fraction(double v) const { return std::clamp((v - low) / (high - low), 0.0, 1.0); }
    double LaneRange::value(double f) const { return std::clamp(low + (high - low) * std::clamp(f, 0.0, 1.0), low, high); }

    LaneRange lane_range(const KeyframeParameter &parameter, const Project &project, bool full) {
        LaneRange range{parameter.minimum, parameter.maximum};
        if (full || (parameter.name != "speed" && parameter.name != "dream_strength"))
            return range;
        // Keep small changes visible without clipping large values on other clips.
        const bool speed = parameter.name == "speed";
        range = speed ? LaneRange{-2, 2} : LaneRange{parameter.minimum, 0.2};
        const auto include = [&](double v) {
            range.low = std::min(range.low, v);
            range.high = std::max(range.high, v);
        };
        for (const auto &clip : project.clips) {
            include(parameter.default_value(project, clip));
            const auto curve = clip.animation.curves.constFind(parameter.name);
            if (curve != clip.animation.curves.cend())
                for (double v : curve.value())
                    include(v);
        }
        return range;
    }

    int constrain_key(const Curve &curve, int original, int requested, int frames) {
        // Dragging a point never replaces or crosses its neighbours.
        int first = 0, last = frames - 1;
        auto next = curve.upperBound(original);
        if (next != curve.cend())
            last = next.key() - 1;
        auto current = curve.lowerBound(original);
        if (current != curve.cbegin())
            first = std::prev(current).key() + 1;
        return std::clamp(requested, first, last);
    }
    double sample(const Curve &curve, int frame) {
        Q_ASSERT(!curve.isEmpty());
        auto right = curve.lowerBound(frame);
        if (right == curve.cend())
            return curve.last();
        if (right == curve.cbegin() || right.key() == frame)
            return right.value();
        const auto left = std::prev(right);
        const double t = double(frame - left.key()) / (right.key() - left.key());
        return left.value() + (right.value() - left.value()) * t;
    }

    int Keyframes::count() const {
        int n = 0;
        for (const auto &curve : curves)
            n += curve.size();
        return n;
    }

    QJsonObject Keyframes::json() const {
        QJsonObject result;
        for (auto it = curves.cbegin(); it != curves.cend(); ++it) {
            QJsonArray points;
            for (auto p = it->cbegin(); p != it->cend(); ++p)
                points.append(QJsonArray{p.key(), p.value()});
            result.insert(it.key(), points);
        }
        return result;
    }

    bool Keyframes::read(const QJsonObject &data, int frames) {
        static const QRegularExpression uniform("^uniform\\.[a-zA-Z_][a-zA-Z_0-9]*$");
        Keyframes result;
        for (auto it = data.begin(); it != data.end(); ++it) {
            const QString name = it.key();
            double low = 0, high = 1;
            if (name == "speed") {
                low = -100;
                high = 100;
            } else if (name == "sensitivity") {
                low = 0.1;
                high = 5;
            } else if (name == "dream_strength") {
                low = 0.0001;
                high = 10;
            } else if (uniform.match(name).hasMatch()) {
                // The selected library supplies exact bounds at render time.
                low = -std::numeric_limits<float>::max();
                high = std::numeric_limits<float>::max();
            } else if (name != "strength" && name != "morph") {
                return false;
            }
            auto &curve = result.curves[name];
            for (const auto &entry : it.value().toArray()) {
                const auto point = entry.toArray();
                if (point.size() != 2 || !point[1].isDouble())
                    return false;
                const int frame = point[0].toInt(-1);
                const double value = point[1].toDouble();
                if (frame < 0 || frame >= frames || (!curve.isEmpty() && frame <= curve.lastKey()) || !std::isfinite(value) || value < low || value > high)
                    return false;
                curve.insert(frame, value);
            }
            if (curve.isEmpty())
                return false;
        }
        *this = result;
        return true;
    }

    Keyframes Keyframes::slice(int first, int frames) const {
        Keyframes result;
        const int last = first + frames - 1;
        for (auto it = curves.cbegin(); it != curves.cend(); ++it) {
            const auto &curve = it.value();
            auto &out = result.curves[it.key()];
            for (auto p = curve.lowerBound(first); p != curve.cend() && p.key() <= last; ++p)
                out.insert(p.key() - first, p.value());
            // Pin the sampled value at a cut through a ramp. Entirely excluded
            // curves still contribute the closest held value.
            if (curve.firstKey() < first)
                out.insert(0, sample(curve, first));
            if (curve.lastKey() > last)
                out.insert(frames - 1, sample(curve, last));
        }
        return result;
    }

    Keyframes Keyframes::retime(double factor, int frames) const {
        Keyframes result;
        for (auto it = curves.cbegin(); it != curves.cend(); ++it) {
            auto &out = result.curves[it.key()];
            for (auto p = it->cbegin(); p != it->cend(); ++p)
                out.insert(std::min(frames - 1, qRound(p.key() * factor)), p.value());
        }
        return result;
    }

    double Keyframes::elapsed(int frame, double speed, int fps) const {
        const auto it = curves.constFind("speed");
        if (it == curves.cend())
            return double(frame) * speed / fps;
        // The video clock advances by speed(i) / fps on frames 1..frame.
        // Sum each linear run in constant time, including the held ends.
        double sum = 0;
        int first = 1;
        while (first <= frame) {
            const auto next = it->lowerBound(first);
            const int last = next == it->cend() ? frame : std::min(frame, next.key());
            sum += (last - first + 1) * 0.5 * (sample(*it, first) + sample(*it, last));
            first = last + 1;
        }
        return sum / fps;
    }
} // namespace acmxvk::timeline
