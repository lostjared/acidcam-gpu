#include "timeline-beats.hpp"
#include <QProcess>
#include <QtEndian>
#include <algorithm>
#include <cmath>

namespace acmxvk::timeline {
    namespace {
        constexpr int rate = 48000;
        constexpr int window = rate / 100;
        constexpr int sample_bytes = 4;
    } // namespace

    BeatDetector::BeatDetector(const BeatOptions &settings) : options(settings), threshold(qRound(32768 * std::pow(10.0, settings.threshold_db / 20.0))) {}

    void BeatDetector::record(Event event) {
        if (events.isEmpty() || event.sample - events.last().sample >= options.spacing_ms * (rate / 1000))
            events.append(event);
        else if (event.strength > events.last().strength)
            events.last() = event;
    }

    void BeatDetector::block(const char *data, int count) {
        int loudest = 0, index = 0;
        double low = 0, high = 0;
        for (int i = 0; i < count; ++i) {
            for (int channel = 0; channel < 2; ++channel) {
                const int value = qFromLittleEndian<qint16>(data + i * sample_bytes + channel * 2);
                if (options.peaks) {
                    if (std::abs(value) > loudest) {
                        loudest = std::abs(value);
                        index = i;
                    }
                } else {
                    // Split around 160 Hz so a kick can stand out over a sustained
                    // higher-frequency sound. Measure channels independently.
                    bass[channel] += 0.021 * (value - bass[channel]);
                    const double rest = value - bass[channel];
                    low += bass[channel] * bass[channel];
                    high += rest * rest;
                }
            }
        }
        if (options.peaks) {
            // Keep one maximum per loud passage. Brief valleys in a waveform
            // should not start another passage.
            if (loudest >= threshold) {
                quiet = 0;
                if (loudest > peak.strength)
                    peak = {position + index, double(loudest)};
            } else if (peak.strength && ++quiet >= 3) {
                record(peak);
                peak = {};
            }
        } else {
            const double bands[] = {std::sqrt(low / (2 * count)), std::sqrt(high / (2 * count))};
            double rise = 0;
            for (int b = 0; b < 2; ++b) {
                const double change = std::max(0.0, bands[b] - 1.18 * envelope[b]);
                rise += change * (b == 0 ? 1.5 : 1.0);
                envelope[b] = std::max(bands[b], envelope[b] * 0.82);
            }
            // Compare each attack with the past half second of the same audio.
            const double factor = std::exp2((50 - options.sensitivity) / 25.0);
            if (rise > factor * (65.0 + average * 4.0))
                record({position, rise});
            average += 0.02 * (rise - average);
        }
        position += count;
    }

    void BeatDetector::append(const QByteArray &pcm) {
        tail.append(pcm);
        constexpr int bytes = window * sample_bytes;
        int pos = 0;
        while (tail.size() - pos >= bytes) {
            block(tail.constData() + pos, window);
            pos += bytes;
        }
        tail.remove(0, pos);
    }

    double BeatDetector::tempo() const {
        if (events.size() < 4)
            return 0;
        // A tempo is only useful when a majority of the intervals agree.
        // Keep the actual attacks as markers, without filling silent gaps.
        std::array<int, 121> periods{};
        for (int i = 1; i < events.size(); ++i) {
            const auto ticks = (events[i].sample - events[i - 1].sample) / window;
            if (ticks >= 30 && ticks <= 120)
                ++periods[size_t(ticks)];
        }
        const int mode = int(std::max_element(periods.begin(), periods.end()) - periods.begin());
        if (mode == 0)
            return 0;
        int hits = 0;
        qint64 sum = 0;
        for (int i = std::max(30, mode - 2); i <= std::min(120, mode + 2); ++i) {
            hits += periods[i];
            sum += qint64(i) * periods[i];
        }
        return 2 * hits > events.size() - 1 ? 6000.0 * hits / sum : 0;
    }

    BeatResult BeatDetector::finish(int fps, int frames) {
        if (tail.size() >= sample_bytes)
            block(tail.constData(), int(tail.size() / sample_bytes));
        tail.clear();
        if (peak.strength)
            record(peak);
        BeatResult result;
        if (!options.peaks)
            result.bpm = tempo();
        for (const auto &event : events) {
            const int frame = std::min(frames - 1, int((event.sample * fps + rate / 2) / rate));
            if (frame >= 0 && (result.markers.isEmpty() || result.markers.last() != frame))
                result.markers.append(frame);
        }
        return result;
    }

    BeatResult detect_beats(const Project &project, const QString &ffmpeg, const BeatOptions &options, const std::atomic_bool &cancel, const Progress &progress, const ToolLog &log) {
        BeatDetector detector(options);
        const int total = project.frames();
        int first = 0;
        while (first < total) {
            if (cancel)
                return {};
            // A1 follows video edits. Independent tracks and external audio
            // can be read straight through without resetting at each cut.
            int count = total;
            if (options.lane == 0 || options.lane == 1) {
                const int index = project.at(first);
                const auto &clip = project.clips[index];
                count = project.start(index) + clip.span() - first;
                if (clip.timing.reverse)
                    count = std::min(count, 30 * project.fps);
            }
            QStringList args{"-nostdin", "-v", "error", "-xerror"};
            if (options.lane == -1) {
                if (project.reactivity.loop)
                    args << "-stream_loop" << "-1";
                args << "-i" << project.reactivity.file << "-map" << "0:a:0" << "-af" << audio_filter(project.timeline_offset, total, project.fps) << "-ac" << "2";
            } else {
                args << mix_audio(project, first, count, options.lane);
            }
            args << "-f" << "s16le" << "pipe:1";
            if (log)
                log(tool_command(ffmpeg, args));
            QProcess decoder;
            decoder.start(ffmpeg, args);
            if (!decoder.waitForStarted())
                return {{}, 0, decoder.errorString()};
            qint64 read = 0;
            const qint64 expected = qint64(count) * rate / project.fps * sample_bytes;
            int last = -1;
            do {
                if (cancel) {
                    decoder.kill();
                    decoder.waitForFinished();
                    return {};
                }
                decoder.waitForReadyRead(50);
                const auto pcm = decoder.readAllStandardOutput();
                detector.append(pcm);
                read += pcm.size();
                const int percent = int(100 * (qint64(first) * rate * sample_bytes + read * project.fps) / (qint64(total) * rate * sample_bytes));
                if (progress && percent != last) {
                    last = percent;
                    progress(percent, 100, "Analyzing audio");
                }
            } while (decoder.state() != QProcess::NotRunning);
            if (decoder.exitCode() || decoder.exitStatus() != QProcess::NormalExit || read != expected) {
                const auto details = QString::fromLocal8Bit(decoder.readAllStandardError()).trimmed();
                return {{}, 0, details.isEmpty() ? "FFmpeg did not return the expected audio duration." : details};
            }
            first += count;
        }
        return detector.finish(project.fps, total);
    }
} // namespace acmxvk::timeline
