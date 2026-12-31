#include "timeline-random.hpp"
#include <QDir>
#include <QFileInfo>
#include <QRandomGenerator>
#include <algorithm>

namespace acmxvk::timeline {
    QStringList available_random_shaders(const QString &library, const QStringList &manifest) {
        const QDir dir(library);
        QStringList result;
        for (const auto &name : manifest) {
            if (!name.endsWith(".spv", Qt::CaseInsensitive) || QDir::isAbsolutePath(name) || QDir::fromNativeSeparators(name).split('/').contains(".."))
                continue;
            if (QFileInfo(dir.filePath(name)).isFile())
                result.append(name);
        }
        result.removeDuplicates();
        return result;
    }

    RandomPlan random_plan(const Project &project, const RandomOptions &o, QStringList pool) {
        const auto fail = [](const QString &message) { return RandomPlan{{}, 0, message}; };
        if (o.clip < -1 || o.clip >= project.clips.size())
            return fail("Select a video clip.");
        const int first = o.clip < 0 ? o.first : project.start(o.clip);
        const int end = o.clip < 0 ? o.end : first + project.clips[o.clip].span();
        if (first < 0 || first >= end || end > project.frames())
            return fail("Choose a frame range inside the timeline.");
        if (o.change == RandomOptions::Interval && o.interval < 1)
            return fail("Choose a positive frame interval.");
        if (o.change == RandomOptions::Markers && project.beat_markers.isEmpty())
            return fail("Detect beats or peaks first, or choose another interval.");
        pool.removeDuplicates();
        pool.sort();
        if (pool.isEmpty())
            return fail("No compiled shaders match this filter.");
        if (o.minimum < 1 || o.maximum < o.minimum || o.minimum > pool.size())
            return fail("Choose a minimum that fits the available shaders and maximum.");
        const int maximum = std::min(o.maximum, int(pool.size()));
        QRandomGenerator random(o.seed);
        QStringList passes;
        const auto draw = [&] {
            // Partial Fisher-Yates shuffle. Keep the previous first pass at
            // index zero so consecutive draws start differently when possible.
            const int count = random.bounded(o.minimum, maximum + 1);
            const int avoid = !passes.isEmpty() && pool.size() > 1 ? 1 : 0;
            passes.clear();
            for (int i = 0; i < count; ++i) {
                const int j = random.bounded(i == 0 ? avoid : i, int(pool.size()));
                pool.swapItemsAt(i, j);
                passes.append(pool.at(i));
            }
        };

        RandomPlan plan;
        int next = first;
        auto marker = std::upper_bound(project.beat_markers.cbegin(), project.beat_markers.cend(), first);
        const auto advance = [&] {
            if (pool.size() == 1)
                next = end; // A single possible draw needs no extra cuts.
            else if (o.change == RandomOptions::Interval)
                next += std::min(o.interval, end - next);
            else if (o.change == RandomOptions::Markers && marker != project.beat_markers.cend())
                next = std::min(end, *marker++);
            else
                next = end;
        };
        int start = 0;
        for (int i = 0; i < project.clips.size() && start < end; ++i) {
            const auto &clip = project.clips[i];
            const int limit = start + clip.span();
            const int incoming = i ? project.clips[i - 1].transition.frames : 0;
            int pos = std::max(start, first);
            const int stop = std::min(limit, end);
            if (pos < stop) {
                // A transition needs one unshared frame on either side. Never
                // move a user-supplied edge or extend a custom range silently.
                if ((pos > start && pos <= start + incoming) || (stop < limit && stop <= start + incoming) ||
                    (o.clip < 0 && end == limit && clip.transition.frames))
                    return fail("A range edge would split a transition. Move the edge outside the overlap or choose the whole clip.");
                while (pos < stop) {
                    if (pos == next || o.change == RandomOptions::PerClip) {
                        draw();
                        advance();
                    }
                    // An automatic change at a cut can reuse that cut. Skip
                    // internal beats or interval ticks too close to a join.
                    while (next < stop && next <= start + incoming) {
                        ++plan.skipped;
                        advance();
                    }
                    const int until = std::min(next, stop);
                    const auto chain = o.append ? clip.shaders + passes : passes;
                    if (plan.regions.size() >= 10000)
                        return fail("More than 10,000 sections. Increase the interval or select a shorter range.");
                    // The last assignment also processes the outgoing tail.
                    // Include those frames in the displayed range.
                    const int tail = until == limit ? clip.transition.frames : 0;
                    plan.regions.append({i, pos, until + tail, chain});
                    pos = until;
                }
            }
            start = limit;
        }
        return plan;
    }

    bool RandomPlan::apply(Project &project) const {
        if (!error.isEmpty() || regions.isEmpty())
            return false;
        QVector<Clip> edited;
        auto region = regions.cbegin();
        int start = 0;
        bool changed = false;
        for (int i = 0; i < project.clips.size(); ++i) {
            const auto &clip = project.clips.at(i);
            int from = 0;
            // Slice the original curves directly, including held values and
            // ramps that cross several cuts. Only the last piece owns the tail.
            const auto append = [&](int until, const QStringList &chain) {
                if (until == from)
                    return;
                Clip part = clip;
                if (from || until != clip.frames()) {
                    part.in += from;
                    part.out = clip.in + until;
                    part.animation = clip.animation.slice(from, until - from);
                    if (until != clip.frames())
                        part.transition = {};
                }
                part.shaders = chain;
                edited.append(part);
                from = until;
            };
            while (region != regions.cend() && region->clip == i) {
                const int lo = region->first - start, hi = region->end - start;
                if (lo < from || hi <= lo || (hi >= clip.span() && hi != clip.frames()))
                    return false;
                if (region->shaders != clip.shaders) {
                    append(lo, clip.shaders);
                    append(hi, region->shaders);
                    changed = true;
                }
                ++region;
            }
            append(clip.frames(), clip.shaders);
            start += clip.span();
        }
        if (!changed || region != regions.cend())
            return false;
        Project candidate = project;
        candidate.clips = edited;
        if (candidate.frames() != start || !candidate.validate_transitions().isEmpty())
            return false;
        project.clips = edited;
        return true;
    }
} // namespace acmxvk::timeline
