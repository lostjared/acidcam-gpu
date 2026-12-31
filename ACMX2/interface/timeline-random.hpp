#pragma once

#include "timeline.hpp"

namespace acmxvk::timeline {
    struct RandomOptions {
        enum Change { Once, PerClip, Interval, Markers };
        Change change = PerClip;
        int clip = -1; // A single whole clip, or a project range [first, end).
        int first = 0;
        int end = 0;
        int interval = 30;
        int minimum = 1;
        int maximum = 3;
        quint32 seed = 1;
        bool append = false;
    };

    struct RandomRegion {
        int clip;
        int first;
        int end;
        QStringList shaders;
    };

    struct RandomPlan {
        QVector<RandomRegion> regions;
        int skipped = 0;
        QString error;
        // Apply the exact assignments displayed by the generator.
        bool apply(Project &project) const;
    };

    QStringList available_random_shaders(const QString &library, const QStringList &manifest);
    RandomPlan random_plan(const Project &project, const RandomOptions &options, QStringList pool);
} // namespace acmxvk::timeline
