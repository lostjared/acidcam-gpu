#pragma once

#include "timeline.hpp"
#include <QImage>
#include <QThread>

namespace acmxvk::timeline {
    // Own both decoders on a worker thread. Reading only as far as the
    // playback clock requires keeps the pipes bounded even for long clips.
    class Playback : public QThread {
        Q_OBJECT
      public:
        Playback(const Project &project, int first, const QString &preview, const QString &ffmpeg, QObject *parent, int preview_start = -1);
        QString error;

      signals:
        void frameReady(int frame, const QImage &image);
        void message(const QString &text);
        void audioUnavailable(const QString &reason);

      private:
        Project project;
        int first;
        int preview_start;
        QString preview;
        QString ffmpeg;
        void run() override;
    };

    QStringList monitor_video_args(const QString &path, int start, int count, int fps);
} // namespace acmxvk::timeline
