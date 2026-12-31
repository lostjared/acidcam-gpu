#pragma once
#include "timeline.hpp"
#include <QTemporaryDir>

namespace acmxvk::timeline {
    inline constexpr int preview_seconds = 5;
    Project preview_job(const Project &project, int first);

    struct Preview {
        int first = 0;
        int end = 0;
        QString file;
        QJsonObject signature;

        bool contains(int frame) const { return first <= frame && frame < end; }
        bool matches(const Project &project, const Tools &tools) const;
    };

    // Each editor owns its own temporary files. Only completed renders are playable.
    class PreviewCache {
      public:
        static constexpr int limit = 8;
        QTemporaryDir storage;
        Preview active;
        QVector<Preview> ready;

        bool busy() const { return !active.file.isEmpty(); }
        void begin(const Project &job, const Tools &tools);
        bool finish(const Project &project, const Tools &tools, bool success);
        void prune(const Project &project, const Tools &tools);
        const Preview *find(int frame, bool exact = false) const;
        Preview use(int frame);

      private:
        quint64 serial = 0;
    };
} // namespace acmxvk::timeline
