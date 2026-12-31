#include "timeline.hpp"
#include "timeline-relink.hpp"
#include "shader-manifest.hpp"
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QSet>
#include <algorithm>
#include <cmath>

namespace acmxvk::timeline {
    namespace {
        // A controller holds its value between changes. Pin the last held
        // frame so the editor's linear interpolation doesn't invent a ramp.
        void record_key(Clip &clip, int frame, const QString &name, double value, double initial) {
            auto &curves = clip.animation.curves;
            if (!curves.contains(name) && value == initial)
                return;
            auto &curve = curves[name];
            if (curve.isEmpty() && frame > 0)
                curve.insert(0, initial);
            if (!curve.isEmpty()) {
                if (curve.last() == value)
                    return;
                if (curve.lastKey() < frame - 1)
                    curve.insert(frame - 1, curve.last());
            }
            curve.insert(frame, value);
        }

        int project_rate(double rate) {
            int best = 30;
            for (int candidate = 1; candidate <= 60; ++candidate)
                if (48000 % candidate == 0 && std::abs(rate - candidate) < std::abs(rate - best))
                    best = candidate;
            return best;
        }
    }

    QString import_performance(const QString &path, Project &result, QString &notice, const ResolveMedia &resolve) {
        QFile file(path);
        if (!file.open(QIODevice::ReadOnly))
            return file.errorString();
        constexpr int max_line = 1024 * 1024;
        const auto header = QJsonDocument::fromJson(file.readLine(max_line)).object();
        const double rate = header["fps"].toDouble();
        if (header["format"] != "acmxvk-performance" || header["version"].toInt() != 1 || !(rate > 0 && rate <= 1000))
            return "Expected an ACMXVK performance recording with a video frame rate.";
        const QDir base = QFileInfo(path).absoluteDir();
        Project p;
        p.fps = project_rate(rate);
        if (header["video"].toString().isEmpty() || header["library"].toString().isEmpty())
            return "The performance is missing its video or shader library path.";
        const auto video = QDir::cleanPath(base.absoluteFilePath(header["video"].toString()));
        p.media.append(Media{video});
        p.library = QDir::cleanPath(base.absoluteFilePath(header["library"].toString()));
        auto &fx = p.processing;
        fx.flip = header["flip"].toBool();
        fx.rotation = header["rotation"].toInt();
        fx.layers = header["layers"].toInt(8);
        fx.delay = header["delay"].toInt(1);
        if (const auto error = fx.validate(); !error.isEmpty())
            return error;
        auto &audio = p.reactivity;
        if (header["source_audio"].toBool())
            audio.source = "video";
        else if (!header["audio"].toString().isEmpty()) {
            audio.source = "file";
            audio.file = base.absoluteFilePath(header["audio"].toString());
            audio.loop = header["audio_repeat"].toBool();
        }
        audio.audio_time = header["audio_time"].toBool();
        audio.sensitivity = std::clamp(header["sensitivity"].toDouble(1), 0.1, 5.0);
        audio.buffers = std::clamp(header["buffers"].toInt(), 0, 64);
        audio.warm_rate = std::clamp(header["warm_rate"].toDouble(), 0.0, 1000.0);

        if (const auto issue = resolve_media(p, resolve, true); !issue.isEmpty())
            return issue;
        auto size = p.media.first().size;
        if (fx.rotation == 90 || fx.rotation == 270)
            size.transpose();
        if (size.width() > 8192 || size.height() > 8192)
            size.scale(QSize(8192, 8192), Qt::KeepAspectRatio);
        p.size = QSize(std::max(16, size.width() & ~1), std::max(16, size.height() & ~1));

        QString error;
        QStringList names;
        if (!acmx2::load_shader_manifest(p.library, names, error))
            return error;
        const QSet<QString> available(names.cbegin(), names.cend());
        QList<acmx2::CustomUniformDefinition> uniforms;
        if (QFileInfo(QDir(p.library).filePath("library.json")).isFile() && !acmx2::load_custom_uniforms(p.library, uniforms, error))
            return error;
        QMap<QString, acmx2::CustomUniformDefinition> definitions;
        for (const auto &u : uniforms)
            definitions.insert(u.name, u);

        const int length = p.source_frames(0);
        bool pack = false;
        const auto apply = [&](const QJsonObject &event, int position) -> QString {
            if (!event["shaders"].isArray() || !event["uniforms"].isObject() || !event["speed"].isDouble())
                return "Incomplete performance state.";
            QStringList passes;
            for (const auto &entry : event["shaders"].toArray()) {
                const auto name = entry.toString();
                if (!available.contains(name) || !name.endsWith(".spv", Qt::CaseInsensitive) || !QDir::isRelativePath(name) ||
                    QDir::fromNativeSeparators(name).split('/').contains(".."))
                    return "Unavailable shader in performance: " + name;
                passes.append(name);
            }
            if (p.clips.isEmpty() || p.clips.last().shaders != passes) {
                if (!p.clips.isEmpty())
                    p.clips.last().out = position;
                Clip clip;
                clip.in = p.clips.isEmpty() ? 0 : position;
                clip.shaders = passes;
                clip.history = header["history"].toBool();
                p.clips.append(clip);
            }
            pack |= event["effect_pack"].toBool();
            if (passes.isEmpty())
                return {};
            auto &clip = p.clips.last();
            const int local = position - clip.in;
            const double speed = event["speed"].toDouble();
            if (std::abs(speed) > 100)
                return "Invalid performance shader speed.";
            record_key(clip, local, "speed", speed, fx.speed);
            const double sensitivity = event.contains("sensitivity") ? event["sensitivity"].toDouble(-1) : audio.sensitivity;
            if (sensitivity < 0.1 || sensitivity > 5)
                return "Invalid performance audio sensitivity.";
            record_key(clip, local, "sensitivity", sensitivity, audio.sensitivity);
            const auto values = event["uniforms"].toObject();
            for (auto it = values.begin(); it != values.end(); ++it) {
                const auto def = definitions.constFind(it.key());
                if (def == definitions.cend() || !it.value().isDouble() || it.value().toDouble() < def->minimum || it.value().toDouble() > def->maximum)
                    return "Unknown or out-of-range performance uniform: " + it.key();
                const double initial = std::clamp(double(float(def->value)), def->minimum, def->maximum);
                record_key(clip, local, "uniform." + it.key(), it.value().toDouble(), initial);
            }
            return {};
        };

        // Several updates can land on one decoded frame or round to the same
        // project frame. Commit only the last state at that position.
        int previous = -1, pending_frame = -1;
        QJsonObject pending;
        bool partial = false;
        while (!file.atEnd()) {
            const auto line = file.readLine(max_line);
            if (!line.endsWith('\n') && file.atEnd()) {
                partial = true;
                break;
            }
            const auto event = QJsonDocument::fromJson(line).object();
            const int index = event["frame"].toInt(-1);
            if (index < 0 || index < previous || index / rate > 86400 || !line.endsWith('\n'))
                return "Invalid or out-of-order performance frame.";
            previous = index;
            if (!event.contains("shaders") && event.size() == 1)
                continue;
            const int frame = std::min(length - 1, qRound(index * double(p.fps) / rate));
            if (pending_frame >= 0 && pending_frame != frame) {
                if (const auto problem = apply(pending, pending_frame); !problem.isEmpty())
                    return problem;
            }
            pending_frame = frame;
            pending = event;
        }
        if (file.error() != QFileDevice::NoError)
            return file.errorString();
        if (pending_frame < 0)
            return "No video frames were recorded.";
        if (p.media.first().path != video && qRound((previous + 1) * double(p.fps) / rate) > length)
            return "The replacement video is shorter than the recorded performance.";
        if (const auto problem = apply(pending, pending_frame); !problem.isEmpty())
            return problem;
        p.clips.last().out = qBound(pending_frame + 1, qRound((previous + 1) * double(p.fps) / rate), length);
        int keys = 0;
        for (const auto &clip : p.clips)
            keys += clip.animation.count();
        notice = QString("Imported %1 clips and %2 keys at %3 fps. Edit cuts on V1 and values in Automation.").arg(p.clips.size()).arg(keys).arg(p.fps);
        if (pack)
            notice += " Effect pack sections use the original video.";
        if (partial)
            notice += " Skipped an incomplete final event.";
        result = p;
        return {};
    }
} // namespace acmxvk::timeline
