#include "timeline-queue.hpp"
#include <QDir>
#include <QFileInfo>
#include <algorithm>
#include <utility>

namespace acmxvk::timeline {
    namespace {
        QString output_key(const QString &path) {
            const QFileInfo file(path);
            const auto parent = file.absoluteDir().canonicalPath();
            auto key = parent.isEmpty() ? file.absoluteFilePath() : QDir(parent).filePath(file.fileName());
#ifdef Q_OS_WIN
            key = key.toCaseFolded();
#endif
            return key;
        }
    }

    int RenderQueue::waiting() const {
        return int(std::count_if(jobs.cbegin(), jobs.cend(), [](const QueueEntry &item) { return item.state == RenderState::Waiting; }));
    }

    QString RenderQueue::check_destination(const QString &path, int except) const {
        if (path.isEmpty() || QFileInfo::exists(path))
            return "Choose a new output filename. The destination already exists.";
        const auto key = output_key(path);
        for (int i = 0; i < jobs.size(); ++i) {
            const auto &entry = jobs.at(i);
            if (i != except && (entry.state == RenderState::Waiting || entry.state == RenderState::Running) &&
                output_key(entry.request.destination) == key)
                return "Another queued render already uses this destination.";
        }
        return {};
    }

    QString RenderQueue::add(RenderRequest request) {
        if (const auto error = check_destination(request.destination); !error.isEmpty())
            return error;
        const auto &job = request.job;
        const int frames = job.frames() + (job.output.warning ? 4 * job.fps : 0);
        jobs.append(QueueEntry{std::move(request), RenderState::Waiting, {}, 0, frames});
        return {};
    }

    bool RenderQueue::move(int index, int to) {
        if (index < 0 || index >= jobs.size() || to < 0 || to >= jobs.size() ||
            jobs.at(index).state != RenderState::Waiting || jobs.at(to).state != RenderState::Waiting)
            return false;
        jobs.move(index, to);
        return true;
    }

    bool RenderQueue::remove(int index) {
        if (index < 0 || index >= jobs.size() || index == active)
            return false;
        jobs.removeAt(index);
        if (index < active)
            --active;
        return true;
    }

    QString RenderQueue::retry(int index) {
        if (index < 0 || index >= jobs.size() || !jobs.at(index).retryable())
            return "Select a failed or cancelled job.";
        if (const auto error = check_destination(jobs.at(index).request.destination, index); !error.isEmpty())
            return error;
        auto item = jobs.at(index);
        remove(index);
        item.state = RenderState::Waiting;
        item.error.clear();
        item.elapsed = 0;
        jobs.append(std::move(item));
        return {};
    }

    void RenderQueue::clear_finished() {
        for (int i = jobs.size() - 1; i >= 0; --i)
            if (jobs.at(i).state == RenderState::Complete)
                remove(i);
    }

    bool RenderQueue::start() {
        if (running() || !waiting())
            return false;
        completed = failed = cancelled = 0;
        measured_ms = 0;
        measured_pixels = 0;
        stop_after_current = false;
        return advance();
    }

    bool RenderQueue::advance() {
        for (int i = 0; i < jobs.size(); ++i) {
            if (jobs.at(i).state == RenderState::Waiting) {
                jobs[i].state = RenderState::Running;
                active = i;
                return true;
            }
        }
        return false;
    }

    bool RenderQueue::finish(const QString &error, bool was_cancelled, qint64 elapsed) {
        if (!running())
            return false;
        auto &item = jobs[active];
        active = -1;
        item.elapsed = elapsed;
        item.error = error;
        // An output already published by the worker wins a late cancel.
        if (error.isEmpty()) {
            item.state = RenderState::Complete;
            ++completed;
            measured_pixels += item.pixels();
            measured_ms += elapsed;
        } else if (was_cancelled) {
            item.state = RenderState::Cancelled;
            ++cancelled;
        } else {
            item.state = RenderState::Failed;
            ++failed;
        }
        return !was_cancelled && !stop_after_current && advance();
    }

    QVector<qint64> RenderQueue::estimates(double fraction, qint64 elapsed) const {
        QVector<qint64> result(jobs.size(), -1);
        if (!running())
            return result;
        const auto &entry = jobs.at(active);
        // Use actual elapsed time on this job, falling back to previous jobs
        // during startup. Scale later jobs by their output frames and size.
        const double pixels = entry.pixels();
        const double done = measured_pixels + pixels * fraction;
        if (done <= 0 || pixels <= 0 || (!measured_ms && elapsed < 500))
            return result;
        const double ms_per_pixel = (measured_ms + elapsed) / done;
        double remaining = fraction > 0 ? elapsed * (1 - fraction) / fraction : pixels * ms_per_pixel;
        result[active] = qRound64(remaining);
        if (!stop_after_current) {
            for (int i = active + 1; i < jobs.size(); ++i) {
                remaining += jobs.at(i).pixels() * ms_per_pixel;
                result[i] = qRound64(remaining);
            }
        }
        return result;
    }
} // namespace acmxvk::timeline
