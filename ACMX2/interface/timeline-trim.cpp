#include "timeline.hpp"
#include <algorithm>
#include <cmath>

namespace acmxvk::timeline {
    void Clip::trim(int first, int end) {
        animation = animation.slice(first - in, end - first);
        in = first;
        out = end;
    }

    Trim::Trim(const Project &p, TrimTrack kind, int i, bool leading) : track(kind), index(i), left(leading) {
        const int total = p.frames();
        const int limit = p.fps * 86400;
        // A V1 cut is drawn at the beginning of its outgoing overlap. Keep
        // both transitions and at least one independent frame in the clip.
        if (track == TrimTrack::Sequence) {
            const auto &c = p.clips[i];
            const int start = p.start(i);
            const int incoming = i ? p.clips[i - 1].transition.frames : 0;
            length = c.frames();
            origin = left ? start : start + c.span();
            low = left ? start - std::min(c.in, limit - total) : start + incoming + 1;
            high = left ? start + c.span() - incoming - 1 : origin + std::min(p.source_frames(c.source) - c.out, limit - total);
        } else if (track == TrimTrack::Adjustment) {
            const auto &c = p.adjustments[i].effects;
            length = c.frames();
            origin = left ? c.in : c.out;
            low = left ? 0 : c.in + 1;
            high = left ? std::min(c.out, total) - 1 : std::max(total, c.out);
        } else {
            // Independent tracks stay at absolute project times. A trim
            // cannot run through another clip on the same lane.
            const auto bounds = [&](const auto &clips, int source_end, int minimum) {
                const auto &c = clips[i];
                length = c.frames();
                origin = left ? c.start : c.end();
                low = left ? std::max(0, c.start - c.in) : c.start + minimum;
                high = left ? std::min(c.end() - minimum, total - 1) : std::min(c.end() + source_end - c.out, std::max(total, c.end()));
                for (const auto &other : clips) {
                    if (other.lane != c.lane)
                        continue;
                    if (left && other.end() <= c.start)
                        low = std::max(low, other.end());
                    if (!left && other.start >= c.end())
                        high = std::min(high, other.start);
                }
            };
            if (track == TrimTrack::Video)
                bounds(p.video_clips, p.source_frames(p.video_clips[i].source), 1);
            else {
                const auto &c = p.audio_clips[i];
                const int source_end = c.seconds > 0 ? std::max(c.out, qRound(c.seconds * p.fps)) : c.out;
                bounds(p.audio_clips, source_end, std::max(1, c.fade_in + c.fade_out));
            }
        }
        position = origin;
        // Cache clip edges once per gesture. Beat/peak markers are already
        // sorted and can be searched directly without copying them.
        const auto add = [&](int frame) {
            if (frame >= low && frame <= high && frame <= total && frame != origin)
                boundaries.append(frame);
        };
        int cut = 0;
        add(cut);
        for (const auto &clip : p.clips) {
            cut += clip.span();
            add(cut);
        }
        for (const auto &c : p.video_clips) {
            add(c.start);
            add(c.end());
        }
        for (const auto &c : p.audio_clips) {
            add(c.start);
            add(c.end());
        }
        for (const auto &a : p.adjustments) {
            add(a.effects.in);
            add(a.effects.out);
        }
        for (const auto &mark : p.marks) {
            add(mark.first);
            if (mark.region())
                add(mark.end);
        }
        std::sort(boundaries.begin(), boundaries.end());
    }

    void Trim::move(const Project &p, double frame, double tolerance) {
        position = qBound(low, qRound(frame), high);
        snapped = false;
        if (tolerance <= 0 || frame < low - tolerance || frame > high + tolerance)
            return;
        double best = tolerance;
        const auto consider = [&](int point) {
            const double distance = std::abs(point - frame);
            if (point >= low && point <= high && distance <= best) {
                best = distance;
                position = point;
                snapped = true;
            }
        };
        const auto nearest = [&](const QVector<int> &points) {
            auto it = std::lower_bound(points.cbegin(), points.cend(), frame);
            if (it != points.cend())
                consider(*it);
            if (it != points.cbegin())
                consider(*(it - 1));
        };
        nearest(boundaries);
        nearest(p.beat_markers);
    }

    int Trim::apply(Project &p) const {
        const int delta = position - origin;
        if (track == TrimTrack::Sequence || track == TrimTrack::Adjustment) {
            auto &c = track == TrimTrack::Sequence ? p.clips[index] : p.adjustments[index].effects;
            c.trim(c.in + (left ? delta : 0), c.out + (left ? 0 : delta));
            if (track == TrimTrack::Sequence)
                return p.start(index) + (left ? 0 : c.span() - 1);
        } else {
            const auto update = [&](auto &c) {
                if (left) {
                    c.start = position;
                    c.in += delta;
                } else
                    c.out += delta;
            };
            if (track == TrimTrack::Video)
                update(p.video_clips[index]);
            else
                update(p.audio_clips[index]);
        }
        return left ? position : position - 1;
    }
} // namespace acmxvk::timeline
