#pragma once

#include "timeline.hpp"
#include <array>

namespace acmxvk::timeline {
    struct BeatOptions {
        int lane = 0; // 0 = mix, 1..3 = isolated lane, -1 = external reactivity file
        bool peaks = false;
        int sensitivity = 50;
        int threshold_db = -12;
        int spacing_ms = 250;
    };

    struct BeatResult {
        QVector<int> markers;
        double bpm = 0;
        QString error;
    };

    // Stream 48 kHz stereo PCM16. Keep the analysis continuous across video
    // cuts and arbitrary decoder buffer boundaries.
    class BeatDetector {
      public:
        explicit BeatDetector(const BeatOptions &options);
        void append(const QByteArray &pcm);
        BeatResult finish(int fps, int frames);

      private:
        struct Event {
            qint64 sample;
            double strength;
        };
        BeatOptions options;
        QByteArray tail;
        QVector<Event> events;
        qint64 position = 0;
        double bass[2] = {};
        std::array<double, 2> envelope{};
        double average = 0;
        int threshold;
        int quiet = 0;
        Event peak{};
        void block(const char *data, int count);
        void record(Event event);
        double tempo() const;
    };

    BeatResult detect_beats(const Project &project, const QString &ffmpeg, const BeatOptions &options, const std::atomic_bool &cancel, const Progress &progress, const ToolLog &log);
} // namespace acmxvk::timeline
