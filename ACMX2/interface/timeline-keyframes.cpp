#include "timeline.hpp"
#include <QJsonArray>
#include <QRegularExpression>
#include <algorithm>
#include <cmath>
#include <limits>

namespace acmxvk::timeline {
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
            } else if (name != "strength") {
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
