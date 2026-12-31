#include "timeline.hpp"
#include <algorithm>

namespace acmxvk::timeline {
    const QList<QPair<QString, QString>> &transition_types() {
        // Both FFmpeg's CPU filter and its Vulkan compute shaders support these.
        static const QList<QPair<QString, QString>> types{
            {"fade", "Crossfade"}, {"dissolve", "Dissolve"}, {"wipeleft", "Wipe left"}, {"wiperight", "Wipe right"},
            {"wipeup", "Wipe up"}, {"wipedown", "Wipe down"}, {"wipetl", "Wipe top left"}, {"wipetr", "Wipe top right"},
            {"wipebl", "Wipe bottom left"}, {"wipebr", "Wipe bottom right"}, {"slideleft", "Slide left"}, {"slideright", "Slide right"},
            {"slideup", "Slide up"}, {"slidedown", "Slide down"}, {"circleopen", "Circle open"}, {"circleclose", "Circle close"}, {"pixelize", "Pixelize"}};
        return types;
    }

    QString Transition::label() const {
        for (const auto &item : transition_types())
            if (item.first == type)
                return item.second + (vulkan ? " (GPU)" : "");
        return {};
    }

    int Project::transition_limit(int index) const {
        if (index < 0 || index + 1 >= clips.size())
            return 0;
        const int incoming = index ? clips[index - 1].transition.frames : 0;
        // Reserve a non-overlapped frame on each side for selecting and trimming.
        return std::min({10 * fps, clips[index].frames() - incoming - 1, clips[index + 1].span() - 1});
    }

    QString Project::validate_transitions(bool preview) const {
        for (int i = 0; i < clips.size(); ++i) {
            const auto &t = clips[i].transition;
            if (t.frames == 0 && t.type.isEmpty())
                continue;
            if (t.frames <= 0 || i + 1 == clips.size() || t.label().isEmpty() || t.duration() < 2 || t.duration() > 10 * fps ||
                t.offset < 0 || t.offset > t.duration() - t.frames || (!preview && (t.original || t.offset)) ||
                t.frames > transition_limit(i) + int(preview))
                return QString("Invalid transition after clip %1. Adjust the type or duration.").arg(i + 1);
        }
        return {};
    }

    QStringList transition_arguments(const Transition &t, int fps, const QString &previous, int start, const QString &current, int length) {
        // Process only the two overlapping regions with xfade. In particular,
        // frames passed through from a second Vulkan pool cannot be downloaded
        // using the transition shader's output context.
        QStringList args;
        if (t.vulkan)
            args << "-init_hw_device" << "vulkan=gpu" << "-filter_hw_device" << "gpu";
        const int seek = std::max(0, start / fps - 1);
        args << "-ss" << QString::number(seek) << "-i" << previous << "-i" << current;
        const bool body = length > t.frames;
        QStringList graph;
        if (body)
            graph << QString("[1:v]trim=end_frame=%1,split[head][rest]").arg(length);
        const auto input = [&](const QString &source, int first, const QString &out) {
            QString chain = source + QString("trim=start_frame=%1:end_frame=%2,format=yuv420p,setsar=1").arg(first).arg(first + t.frames);
            if (t.offset)
                chain += QString(",tpad=start_mode=clone:start=%1").arg(t.offset);
            chain += QString(",settb=1/%1,setpts=N").arg(fps);
            graph << chain + (t.vulkan ? ",hwupload" : ",format=yuv444p") + out;
        };
        input("[0:v]", start - seek * fps, "[a]");
        input(body ? "[head]" : "[1:v]", 0, "[b]");
        const auto clock = QString(",settb=1/%1,setpts=N").arg(fps);
        QString fade = t.vulkan ? "[a][b]xfade_vulkan" : "[a][b]xfade";
        fade += "=transition=" + t.type + ":duration=" + QString::number(double(t.duration()) / fps, 'f', 9);
        if (t.vulkan)
            fade += ",hwdownload";
        fade += QString(",format=yuv420p,trim=start_frame=%1").arg(t.offset) + clock;
        if (body) {
            graph << fade + "[mix]";
            graph << QString("[rest]trim=start_frame=%1,format=yuv420p,setsar=1").arg(t.frames) + clock + "[body]";
            graph << "[mix][body]concat=n=2:v=1:a=0" + clock + "[out]";
        } else {
            graph << fade + "[out]";
        }
        return args << "-filter_complex" << graph.join(';') << "-map" << "[out]" << "-r" << QString::number(fps) << "-c:v" << "ffv1";
    }
} // namespace acmxvk::timeline
