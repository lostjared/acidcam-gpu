#include "timeline.hpp"
#include <QJsonArray>
#include <algorithm>

namespace acmxvk::timeline {
    const QStringList &blend_modes() {
        static const QStringList modes{"normal", "multiply", "screen", "addition", "difference", "darken", "lighten"};
        return modes;
    }

    bool Project::has_video_tracks() const {
        return !video_clips.isEmpty() || std::any_of(video_tracks.begin(), video_tracks.end(), [](const VideoTrack &t) {
            return !t.visible || t.opacity != 100 || t.blend != "normal";
        });
    }

    QString Project::validate_video() const {
        for (const auto &track : video_tracks)
            if (track.opacity < 0 || track.opacity > 100 || !blend_modes().contains(track.blend))
                return "Invalid video track opacity or blend mode.";
        auto sorted = video_clips;
        std::sort(sorted.begin(), sorted.end(), [](const VideoClip &a, const VideoClip &b) { return a.start < b.start; });
        int ends[2] = {};
        const int limit = 86400 * fps;
        for (const auto &c : sorted) {
            if (c.lane < 2 || c.lane > 3 || c.source < 0 || c.source >= media.size() || c.start < 0 || c.start >= limit ||
                c.in < 0 || c.out <= c.in || c.out > source_frames(c.source) || c.end() > limit)
                return "Invalid video track, media source, position or trim.";
            if (c.start < ends[c.lane - 2])
                return QString("Clips overlap on V%1. Change the start frame, trim the clip or use the other track.").arg(c.lane);
            ends[c.lane - 2] = c.end();
        }
        return {};
    }

    void Project::write_video(QJsonObject &object) const {
        QJsonArray tracks, layers;
        for (const auto &t : video_tracks)
            tracks.append(QJsonObject{{"blend", t.blend}, {"opacity", t.opacity}, {"visible", t.visible}});
        for (const auto &c : video_clips)
            layers.append(QJsonObject{{"source", c.source}, {"lane", c.lane}, {"start", c.start}, {"in", c.in}, {"out", c.out}});
        object["video_tracks"] = tracks;
        object["video_clips"] = layers;
    }

    QString Project::read_video(const QJsonObject &object) {
        const auto tracks = object["video_tracks"].toArray();
        if (tracks.size() != 2 || !object["video_clips"].isArray())
            return "Expected video tracks V2 and V3 and a list of clips.";
        for (int i = 0; i < 2; ++i) {
            const auto t = tracks.at(i).toObject();
            if (!t["visible"].isBool())
                return "Invalid video track visibility.";
            video_tracks[i] = {t["opacity"].toInt(-1), t["blend"].toString(), t["visible"].toBool()};
        }
        video_clips.clear();
        for (const auto &value : object["video_clips"].toArray()) {
            const auto c = value.toObject();
            video_clips.append(VideoClip{c["source"].toInt(-1), c["lane"].toInt(), c["start"].toInt(-1), c["in"].toInt(-1), c["out"].toInt(-1)});
        }
        return validate_video();
    }

    QVector<VideoClip> Project::visible_video() const {
        QVector<VideoClip> visible;
        const int end = timeline_offset + frames();
        for (const auto &c : video_clips)
            if (video_tracks[c.lane - 2].active() && c.overlaps(timeline_offset, end))
                visible.append(c);
        std::stable_sort(visible.begin(), visible.end(), [](const VideoClip &a, const VideoClip &b) { return a.lane < b.lane; });
        return visible;
    }

    // Input 0 is the processed V1 edit, including any warning frames. Align
    // every input on an integer frame clock, even for previews inside a trim.
    QStringList Project::composite_arguments(const QVector<VideoClip> &batch, int intro) const {
        QStringList args, graph;
        const int stop = timeline_offset + frames();
        graph << QString("[0:v]format=yuv420p,setsar=1,settb=1/%1,setpts=N[v0]").arg(fps);
        for (int i = 0; i < batch.size(); ++i) {
            const auto &c = batch[i];
            const auto &track = video_tracks[c.lane - 2];
            const int first = std::max(c.start, timeline_offset);
            const int length = std::min(c.end(), stop) - first;
            const int source = c.in + first - c.start;
            const int seek = std::max(0, source / fps - 1);
            const int skip = source - seek * fps;
            const int offset = intro + first - timeline_offset;
            args << "-ss" << QString::number(seek) << "-i" << media[c.source].path;
            const QString base = QString("[v%1]").arg(i);
            const QString out = QString("[v%1]").arg(i + 1);
            const QString id = QString::number(i + 1);
            const QString layer = "[layer" + id + "]";
            const bool normal = track.blend == "normal";
            const auto input = QString("[%1:V:0]fps=%2:start_time=0,tpad=stop_mode=clone:stop=2,trim=start_frame=%3:end_frame=%4,%5,setsar=1,format=%6,settb=1/%2,setpts=N+%7")
                                   .arg(id).arg(fps).arg(skip).arg(skip + length).arg(processing.scale_filter(size), normal ? "yuv420p" : "gbrp").arg(offset);
            graph << input + layer;
            // Normal weights the first input. The other modes interpolate
            // between that input and the result of the RGB blend operation.
            const double opacity = (normal ? 100 - track.opacity : track.opacity) / 100.0;
            const auto blend = "blend=all_mode=" + track.blend + ":all_opacity=" + QString::number(opacity) + ":eof_action=pass:repeatlast=0";
            if (normal) {
                graph << base + layer + blend + out;
            } else {
                const QString keep = "[keep" + id + "]";
                const QString rgb = "[rgb" + id + "]";
                const QString mix = "[mix" + id + "]";
                graph << base + "split" + keep + "[in" + id + "]";
                graph << "[in" + id + "]format=gbrp" + rgb;
                graph << rgb + layer + blend + ",format=yuv420p" + mix;
                // Preserve untouched YUV samples outside this layer's range.
                graph << keep + mix + QString("blend=all_mode=normal:all_opacity=0:enable='between(t,(%1-0.5)/%3,(%2-0.5)/%3)'")
                                             .arg(offset).arg(offset + length).arg(fps) + out;
            }
        }
        args << "-filter_complex" << graph.join(';') << "-map" << QString("[v%1]").arg(batch.size()) << "-an" << "-r" << QString::number(fps) << "-c:v" << "ffv1";
        return args;
    }
} // namespace acmxvk::timeline
