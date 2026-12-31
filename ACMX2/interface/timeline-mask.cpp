#include "timeline.hpp"
#include <algorithm>
#include <cmath>

namespace acmxvk::timeline {
    bool RegionMask::valid() const {
        return !active() || ((shape == "rectangle" || shape == "ellipse") && x >= 0 && y >= 0 && width > 0 && height > 0 &&
                             width <= 1000 - x && height <= 1000 - y && feather >= 0 && feather <= 100);
    }

    QJsonObject RegionMask::json() const {
        if (!active())
            return {};
        return {{"shape", shape}, {"x", x}, {"y", y}, {"width", width}, {"height", height}, {"feather", feather}, {"invert", inverted}};
    }

    bool RegionMask::read(const QJsonValue &value) {
        if (value.isUndefined()) {
            *this = {};
            return true;
        }
        const auto obj = value.toObject();
        RegionMask parsed{obj["shape"].toString(), obj["x"].toInt(-1), obj["y"].toInt(-1), obj["width"].toInt(-1),
                          obj["height"].toInt(-1), obj["feather"].toInt(-1), obj["invert"].toBool()};
        if (!parsed.active() || !parsed.valid() || !obj["invert"].isBool())
            return false;
        *this = parsed;
        return true;
    }

    // maskedmerge weights each Y, U and V plane independently. Average the
    // four luma weights for each chroma sample to keep soft edges neutral.
    QByteArray RegionMask::matte(QSize size) const {
        const int w = size.width(), h = size.height();
        if (!valid() || !active() || w <= 0 || h <= 0 || w > 8192 || h > 8192 || w % 2 || h % 2)
            return {};
        const int pixels = w * h;
        QByteArray bytes(pixels + pixels / 2, char(0));
        auto *luma = reinterpret_cast<unsigned char *>(bytes.data());
        const double rx = width * w / 2000.0, ry = height * h / 2000.0;
        const double cx = x * w / 1000.0 + rx, cy = y * h / 1000.0 + ry;
        const double radius = std::min(rx, ry);
        const double edge = radius * feather / 100.0;
        const bool ellipse = shape == "ellipse";
        for (int j = 0; j < h; ++j) {
            const double dy = std::abs(j + 0.5 - cy);
            const double ny = dy / ry;
            for (int i = 0; i < w; ++i) {
                const double dx = std::abs(i + 0.5 - cx);
                const double nx = dx / rx;
                const double distance = ellipse ? radius * (1.0 - std::sqrt(nx * nx + ny * ny)) : std::min(rx - dx, ry - dy);
                const double t = edge > 0 ? std::clamp(distance / edge, 0.0, 1.0) : double(distance >= 0);
                const int value = qRound(255 * t * t * (3 - 2 * t));
                luma[j * w + i] = inverted ? 255 - value : value;
            }
        }
        auto *u = luma + pixels;
        auto *v = u + pixels / 4;
        for (int j = 0; j < h; j += 2)
            for (int i = 0; i < w; i += 2) {
                const auto *p = luma + j * w + i;
                *u++ = *v++ = (p[0] + p[1] + p[w] + p[w + 1] + 2) / 4;
            }
        return bytes;
    }

    QStringList RegionMask::input(const QString &file, QSize size, int fps) {
        return {"-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", QString("%1x%2").arg(size.width()).arg(size.height()),
                "-framerate", QString::number(fps), "-i", file};
    }
} // namespace acmxvk::timeline
