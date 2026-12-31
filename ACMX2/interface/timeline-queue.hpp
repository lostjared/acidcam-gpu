#pragma once

#include "timeline.hpp"

namespace acmxvk::timeline {
    struct RenderRequest {
        Project job;
        Tools tools;
        QString destination;
        QString region;
        QString title;
    };

    enum class RenderState { Waiting, Running, Complete, Failed, Cancelled };

    struct QueueEntry {
        RenderRequest request;
        RenderState state = RenderState::Waiting;
        QString error;
        qint64 elapsed = 0;
        int frames = 0;
        bool retryable() const { return state == RenderState::Cancelled || state == RenderState::Failed; }
        double pixels() const { return double(frames) * request.job.size.width() * request.job.size.height(); }
    };

    // Session-local snapshots. Finished rows stay above the active job and
    // the waiting list, so retrying a job puts it at the end of the queue.
    class RenderQueue {
      public:
        const QVector<QueueEntry> &entries() const { return jobs; }
        int current() const { return active; }
        bool running() const { return active >= 0; }
        int waiting() const;
        QString check_destination(const QString &path, int except = -1) const;
        QString add(RenderRequest request);
        bool move(int index, int to);
        bool remove(int index);
        QString retry(int index);
        void clear_finished();
        bool start();
        bool finish(const QString &error, bool cancelled, qint64 elapsed);
        // Cumulative milliseconds until each job finishes, -1 when unknown.
        QVector<qint64> estimates(double fraction, qint64 elapsed) const;

        bool stop_after_current = false;
        int completed = 0, failed = 0, cancelled = 0;

      private:
        bool advance();
        QVector<QueueEntry> jobs;
        int active = -1;
        qint64 measured_ms = 0;
        double measured_pixels = 0;
    };
} // namespace acmxvk::timeline
