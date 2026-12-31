#pragma once

#include "timeline.hpp"
#include <QHash>
#include <QProcess>
#include <QTimer>

namespace acmxvk::timeline {
    struct Soundtrack {
        QString path;
        int first = 0; // Project frames into the audio file.
        bool loop = false;
    };

    Soundtrack soundtrack(const Project &project, const Clip &clip, int timeline_start);

    class Waveform {
      public:
        static constexpr int rate = 48000;
        void append(const QByteArray &pcm);
        void finish();
        // Maximum display level (0..255) over a half-open range of stereo samples.
        int peak(qint64 first, qint64 end, bool loop) const;

      private:
        static constexpr int bucket = 240; // 5 ms at the monitor sample rate
        static constexpr int block = 128;
        QVector<quint8> peaks, maxima;
        QByteArray tail;
        qint64 samples = 0;
        void add(const char *data, int count);
        int range(qint64 first, qint64 end) const;
    };

    // One asynchronous decoder at a time. Reused and split clips share peaks.
    class WaveformCache : public QObject {
        Q_OBJECT
      public:
        struct Entry {
            Waveform waveform;
            qint64 size = 0;
            qint64 modified = 0;
            bool ready = false;
            bool failed = false;
        };

        WaveformCache();
        ~WaveformCache() override;
        void refresh(const Project &project, const QString &ffmpeg);
        const Entry *find(const QString &path) const;

      signals:
        void changed();
        void message(const QString &text);

      private:
        QHash<QString, Entry> files;
        QStringList pending;
        QString program, active;
        QProcess *reader = nullptr;
        QTimer redraw;
        void next();
        void stop();
        void complete(bool success);
    };
} // namespace acmxvk::timeline
