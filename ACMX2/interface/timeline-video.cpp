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

    static QString validate_tracks(const Project &project, bool check_duration) {
        const auto &video_tracks = project.video_tracks;
        const auto &media = project.media;
        for (const auto &track : video_tracks)
            if (track.opacity < 0 || track.opacity > 100 || !blend_modes().contains(track.blend))
                return "Invalid video track opacity or blend mode.";
        auto sorted = project.video_clips;
        std::sort(sorted.begin(), sorted.end(), [](const VideoClip &a, const VideoClip &b) { return a.start < b.start; });
        int ends[2] = {};
        const int limit = 86400 * project.fps;
        for (const auto &c : sorted) {
            if (!c.mask.valid())
                return "Invalid video mask.";
            if (c.lane < 2 || c.lane > 3 || c.source < 0 || c.source >= media.size() || c.start < 0 || c.start >= limit ||
                c.in < 0 || c.out <= c.in || c.out > limit || !c.frames() || c.end() > limit || (check_duration && c.out > project.source_frames(c.source)))
                return "Invalid video track, media source, position or trim.";
            if (media[c.source].image != bool(c.timing.hold) || (c.timing.hold && (c.in != 0 || c.out != 1)))
                return "A still image layer must hold the first source frame.";
            if (c.start < ends[c.lane - 2])
                return QString("Clips overlap on V%1. Change the start frame, trim the clip or use the other track.").arg(c.lane);
            ends[c.lane - 2] = c.end();
        }
        return {};
    }

    QString Project::validate_video() const { return validate_tracks(*this, true); }

    void Project::write_video(QJsonObject &object) const {
        QJsonArray tracks, layers;
        for (const auto &t : video_tracks)
            tracks.append(QJsonObject{{"blend", t.blend}, {"opacity", t.opacity}, {"visible", t.visible}});
        for (const auto &c : video_clips) {
            QJsonObject item{{"source", c.source}, {"lane", c.lane}, {"start", c.start}, {"in", c.in}, {"out", c.out}};
            if (c.mask.active())
                item["mask"] = c.mask.json();
            if (c.source_alpha)
                item["source_alpha"] = true;
            c.timing.write(item);
            layers.append(item);
        }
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
            VideoClip clip{c["source"].toInt(-1), c["lane"].toInt(), c["start"].toInt(-1), c["in"].toInt(-1), c["out"].toInt(-1)};
            if (!clip.mask.read(c["mask"]) || (c.contains("source_alpha") && !c["source_alpha"].isBool()))
                return "Invalid video mask or source alpha setting.";
            clip.source_alpha = c["source_alpha"].toBool();
            if (!clip.timing.read(c, object["version"].toInt()))
                return "Invalid video layer playback settings.";
            video_clips.append(clip);
        }
        // Validate the structure now. The loader checks source durations
        // again once all missing files have been located.
        return validate_tracks(*this, false);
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
        QStringList args, graph, masks;
        int mask_input = batch.size();
        const int stop = timeline_offset + frames();
        graph << QString("[0:v]format=yuv420p,setsar=1,settb=1/%1,setpts=N[v0]").arg(fps);
        for (int i = 0; i < batch.size(); ++i) {
            const auto &c = batch[i];
            const auto &track = video_tracks[c.lane - 2];
            const int first = std::max(c.start, timeline_offset);
            const int length = std::min(c.end(), stop) - first;
            auto slice = c;
            slice.timing.window(slice.in, slice.out, first - c.start, first - c.start + length, c.out);
            const int source = slice.in;
            const int seek = std::max(0, source / fps - 1);
            const int skip = source - seek * fps;
            const int offset = intro + first - timeline_offset;
            args << media[c.source].video_input(seek, fps);
            const QString previous = QString("[v%1]").arg(i);
            const QString next = QString("[v%1]").arg(i + 1);
            const QString id = QString::number(i + 1);
            const bool masked = c.mask.active() || c.source_alpha;
            const QString base = masked ? "[base" + id + "]" : previous;
            const QString out = masked ? "[out" + id + "]" : next;
            const QString original = "[original" + id + "]";
            if (masked)
                graph << previous + "split" + original + base;
            const QString layer = "[layer" + id + "]";
            const bool normal = track.blend == "normal";
            const QString format = normal ? "yuv420p" : "gbrp";
            auto scale = processing.scale_filter(size);
            if (c.source_alpha) {
                if (processing.fit == "fit")
                    scale += ":color=black@0";
                scale = "format=yuva420p," + scale;
            }
            const auto input = QString("[%1:V:0]%2,%3,setsar=1,format=%4,settb=1/%5,setpts=N+%6")
                                   .arg(id, slice.timing.video_filter(skip, slice.out - slice.in, fps), scale, c.source_alpha ? QString("yuva420p") : format)
                                   .arg(fps).arg(offset);
            QString matte;
            if (c.source_alpha) {
                graph << input + ",split[picture" + id + "][alpha" + id + "]";
                graph << "[picture" + id + "]format=" + format + layer;
                // maskedmerge expects the third input at frame zero. The blend
                // below already passes the base through before this clip starts.
                matte = "[coverage" + id + "]";
                graph << "[alpha" + id + "]alphaextract,setpts=N,tpad=start=" + QString::number(offset) +
                             ":start_mode=clone,mergeplanes=format=yuv444p,scale=in_range=limited:out_range=limited:flags=area,format=yuv420p" + matte;
            } else {
                graph << input + layer;
            }
            if (c.mask.active()) {
                masks << RegionMask::input("overlay" + id + ".yuv", size, fps);
                const auto shape = QString("[%1:v]").arg(++mask_input);
                if (matte.isEmpty()) {
                    matte = shape;
                } else {
                    const QString combined = "[combined" + id + "]";
                    graph << matte + shape + "blend=all_mode=multiply" + combined;
                    matte = combined;
                }
            }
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
            if (masked)
                graph << original + out + matte + "maskedmerge" + next;
        }
        args << masks << "-filter_complex" << graph.join(';') << "-map" << QString("[v%1]").arg(batch.size()) << "-an" << "-r" << QString::number(fps) << "-c:v" << "ffv1";
        return args;
    }
} // namespace acmxvk::timeline
