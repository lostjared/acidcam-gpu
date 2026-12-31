#include "timeline.hpp"
#include <algorithm>

namespace acmxvk::timeline {
    bool Project::has_mix() const {
        return !audio_clips.isEmpty() || source_gain != 100 ||
               std::any_of(clips.cbegin(), clips.cend(), [](const Clip &c) { return c.transition.frames > 0 || c.timing.active(); });
    }

    QString Project::validate_audio() const {
        const int limit = 86400 * fps;
        if (source_gain < 0 || source_gain > 200)
            return "A1 volume must be between 0 and 200%.";
        QVector<AudioClip> ordered = audio_clips;
        std::sort(ordered.begin(), ordered.end(), [](const AudioClip &a, const AudioClip &b) { return a.start < b.start; });
        int ends[2] = {};
        for (const auto &c : ordered) {
            if (c.path.isEmpty() || c.lane < 2 || c.lane > 3 || c.start < 0 || c.start >= limit || c.in < 0 || c.out <= c.in || c.out > limit || c.end() > limit || c.gain < 0 || c.gain > 200)
                return "Invalid audio clip, track, volume or time range.";
            if (c.fade_in < 0 || c.fade_out < 0 || c.fade_in > c.frames() || c.fade_out > c.frames() - c.fade_in)
                return "Fades must fit inside the trimmed audio clip.";
            if (c.start < ends[c.lane - 2])
                return QString("Audio clips overlap on A%1. Move one to the other track or change its start.").arg(c.lane);
            ends[c.lane - 2] = c.end();
        }
        return {};
    }

    // Monitor and export request one video cut at a time. A2 and A3 stay
    // anchored to project time, including inside a preview or after a seek.
    bool Project::audible(int first, int count) const {
        if (output.audio == "none")
            return false;
        const int i = at(first);
        const auto heard = [&](int index) { return !clips[index].mute && (reactivity.replace_audio() || clips[index].linked_audio(media[clips[index].source])); };
        if (i >= 0 && source_gain && (heard(i) || (i && first - start(i) < clips[i - 1].transition.frames && heard(i - 1))))
            return true;
        const int pos = timeline_offset + first;
        for (const auto &c : audio_clips)
            if (!c.mute && c.gain && c.overlaps(pos, pos + count))
                return true;
        return false;
    }

    QStringList mix_audio(const Project &project, int first, int count, int analysis_lane) {
        const int fps = project.fps;
        const int begin = project.timeline_offset + first;
        const auto samples = [fps](int frames) { return QString::number(qint64(frames) * 48000 / fps); };
        QStringList inputs, filters;
        QString streams;
        int n = 0;
        const auto add = [&](const QString &path, int skip, int length, int delay, int gain, bool loop, const AudioClip *clip, ClipTiming timing = {}) {
            const QString id = QString::number(n++);
            const int seek = loop ? 0 : std::max(0, skip / fps - 1);
            if (loop)
                inputs << "-stream_loop" << "-1";
            inputs << "-ss" << QString::number(seek) << "-i" << path;
            QString chain = "[" + id + ":a:0]" + timing.sound_filter(skip - seek * fps, length, fps) + ",aformat=sample_fmts=fltp:channel_layouts=stereo";
            if (clip && (clip->fade_in || clip->fade_out)) {
                // Preserve the fade's sample position when a cut bisects it.
                chain += ",asettb=1/48000,asetpts=N+" + samples(skip - clip->in);
                if (clip->fade_in)
                    chain += ",afade=t=in:ss=0:ns=" + samples(clip->fade_in);
                if (clip->fade_out)
                    chain += ",afade=t=out:ss=" + samples(clip->frames() - clip->fade_out) + ":ns=" + samples(clip->fade_out);
                chain += ",asetpts=N";
            }
            chain += ",volume=" + QString::number(gain / 100.0);
            if (delay) {
                // Generate gaps on demand without allocating a long delay buffer.
                filters << chain + "[body" + id + "]";
                filters << "anullsrc=r=48000:cl=stereo,atrim=end_sample=" + samples(delay) + ",aformat=sample_fmts=fltp[gap" + id + "]";
                chain = "[gap" + id + "][body" + id + "]concat=n=2:v=0:a=1";
            }
            const QString label = "[s" + id + "]";
            filters << chain + label;
            streams += label;
        };
        if (!analysis_lane || analysis_lane == 1) {
            const int i = project.at(first);
            const int local = first - project.start(i);
            const Transition t = i ? project.clips[i - 1].transition : Transition{};
            const auto &r = project.reactivity;
            // Only A1 follows the picture overlap. A2/A3 are mixed once below.
            const auto source = [&](const Clip &c, bool outgoing) {
                const auto &media = project.media[c.source];
                if ((c.mute && analysis_lane != 1) || !project.source_gain || (!r.replace_audio() && !c.linked_audio(media)))
                    return;
                const int length = outgoing ? std::min(count, t.frames - local) : count;
                const int from = local + (outgoing ? c.span() : 0);
                int skip = begin, end = begin + length;
                ClipTiming timing;
                if (!r.replace_audio()) {
                    timing = c.timing;
                    skip = c.in;
                    end = c.out;
                    timing.window(skip, end, from, from + length, c.out);
                }
                AudioClip fade;
                if (local < t.frames) {
                    fade.in = skip - (local + t.offset);
                    fade.out = fade.in + t.duration();
                    (outgoing ? fade.fade_out : fade.fade_in) = t.duration();
                }
                add(r.replace_audio() ? r.file : media.path, skip, end - skip, 0, project.source_gain, r.replace_audio() && r.loop, &fade, timing);
            };
            source(project.clips[i], false);
            if (local < t.frames)
                source(project.clips[i - 1], true);
        }
        for (const auto &c : project.audio_clips) {
            if ((analysis_lane ? c.lane != analysis_lane : c.mute) || !c.gain || !c.overlaps(begin, begin + count))
                continue;
            const int start = std::max(begin, c.start);
            const int length = std::min(begin + count, c.end()) - start;
            add(c.path, c.in + start - c.start, length, start - begin, c.gain, false, &c);
        }
        // A finite silent reference keeps gaps, tails and completely muted
        // sections sample-exact. Never normalize as other clips enter or leave.
        filters << "anullsrc=r=48000:cl=stereo,atrim=end_sample=" + samples(count) + ",aformat=sample_fmts=fltp[clock]";
        if (n)
            filters << "[clock]" + streams + "amix=inputs=" + QString::number(n + 1) + ":duration=first:normalize=0[mix]";
        inputs << "-filter_complex" << filters.join(';') << "-map" << (n ? "[mix]" : "[clock]") << "-ac" << "2";
        return inputs;
    }
} // namespace acmxvk::timeline
