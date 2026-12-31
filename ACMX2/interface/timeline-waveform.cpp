#include "timeline-waveform.hpp"
#include <QDateTime>
#include <QFileInfo>
#include <QSet>
#include <QtEndian>
#include <algorithm>
#include <cmath>

namespace acmxvk::timeline {
    Soundtrack soundtrack(const Project &project, const Clip &clip, int timeline_start) {
        if (clip.mute || !project.source_gain || project.output.audio == "none")
            return {};
        const auto &r = project.reactivity;
        if (r.replace_audio())
            return {r.file, project.timeline_offset + timeline_start, r.loop};
        const auto &media = project.media[clip.source];
        return clip.linked_audio(media) ? Soundtrack{media.path, clip.in, false} : Soundtrack{};
    }

    void Waveform::add(const char *data, int count) {
        int level = 0;
        // Take the louder channel so opposite-phase stereo cannot cancel out.
        for (int i = 0; i < count * 2; ++i)
            level = std::max(level, std::abs(int(qFromLittleEndian<qint16>(data + 2 * i))));
        const auto height = quint8(std::lround(255 * std::sqrt(level / 32768.0)));
        if (peaks.size() % block == 0)
            maxima.append(0);
        maxima.last() = std::max(maxima.last(), height);
        peaks.append(height);
        samples += count;
    }

    void Waveform::append(const QByteArray &pcm) {
        constexpr int bytes = bucket * 4;
        tail.append(pcm);
        int pos = 0;
        while (tail.size() - pos >= bytes) {
            add(tail.constData() + pos, bucket);
            pos += bytes;
        }
        tail.remove(0, pos);
    }

    void Waveform::finish() {
        if (tail.size() >= 4)
            add(tail.constData(), int(tail.size() / 4));
        tail.clear();
    }

    int Waveform::range(qint64 first, qint64 end) const {
        if (end <= first)
            return 0;
        int i = int(first / bucket);
        const int stop = int((end + bucket - 1) / bucket);
        quint8 result = 0;
        // At low zoom, skip whole blocks instead of scanning every 5 ms.
        while (i < stop && i % block)
            result = std::max(result, peaks[i++]);
        while (i + block <= stop) {
            result = std::max(result, maxima[i / block]);
            i += block;
        }
        while (i < stop)
            result = std::max(result, peaks[i++]);
        return result;
    }

    int Waveform::peak(qint64 first, qint64 end, bool loop) const {
        if (!samples || first < 0 || end <= first)
            return 0;
        if (!loop)
            return range(first, std::min(end, samples));
        const auto length = end - first;
        if (length >= samples)
            return range(0, samples);
        first %= samples;
        end = first + length;
        if (end > samples)
            return std::max(range(first, samples), range(0, end - samples));
        return range(first, end);
    }

    WaveformCache::WaveformCache() {
        redraw.setSingleShot(true);
        redraw.setInterval(120);
        connect(&redraw, &QTimer::timeout, this, &WaveformCache::changed);
    }

    WaveformCache::~WaveformCache() { stop(); }

    void WaveformCache::stop() {
        if (!reader)
            return;
        reader->disconnect(this);
        reader->kill();
        // Relinking and undo can retire several readers in a single event
        // loop turn. Let the killed FFmpeg process exit before Qt deletes it.
        if (reader->state() != QProcess::NotRunning)
            reader->waitForFinished(1000);
        reader->deleteLater();
        reader = nullptr;
        active.clear();
    }

    const WaveformCache::Entry *WaveformCache::find(const QString &path) const {
        auto it = files.constFind(path);
        return it == files.cend() ? nullptr : &it.value();
    }

    void WaveformCache::refresh(const Project &project, const QString &ffmpeg) {
        if (program != ffmpeg) {
            stop();
            files.clear();
            program = ffmpeg;
        }
        pending.clear();
        if (program.isEmpty())
            return;
        QSet<QString> used;
        const auto request = [&](const QString &path) {
            if (path.isEmpty() || used.contains(path))
                return;
            used.insert(path);
            const QFileInfo info(path);
            const auto modified = info.lastModified().toMSecsSinceEpoch();
            auto &entry = files[path];
            if (entry.size != info.size() || entry.modified != modified) {
                if (path == active)
                    stop();
                entry = Entry{};
                entry.size = info.size();
                entry.modified = modified;
            }
            if (!entry.ready && path != active)
                pending.append(path);
        };
        for (const auto &clip : project.clips)
            request(soundtrack(project, clip, 0).path);
        for (const auto &clip : project.audio_clips)
            request(clip.path);
        if (!used.contains(active))
            stop();
        for (auto it = files.begin(); it != files.end();) {
            if (used.contains(it.key()))
                ++it;
            else
                it = files.erase(it);
        }
        next();
    }

    void WaveformCache::next() {
        if (reader || pending.isEmpty())
            return;
        active = pending.takeFirst();
        reader = new QProcess(this);
        connect(reader, &QProcess::readyReadStandardOutput, this, [this] {
            files[active].waveform.append(reader->readAllStandardOutput());
            if (!redraw.isActive())
                redraw.start();
        });
        connect(reader, &QProcess::errorOccurred, this, [this](QProcess::ProcessError error) {
            if (error == QProcess::FailedToStart)
                complete(false);
        });
        connect(reader, qOverload<int, QProcess::ExitStatus>(&QProcess::finished), this, [this](int code, QProcess::ExitStatus status) { complete(code == 0 && status == QProcess::NormalExit); });
        const QStringList args{"-nostdin", "-v", "error", "-i", active, "-map", "0:a:0", "-t", "86400", "-af", "aresample=48000:async=1:first_pts=0", "-ac", "2", "-f", "s16le", "pipe:1"};
        emit message(tool_command(program, args));
        reader->start(program, args);
    }

    void WaveformCache::complete(bool success) {
        auto &entry = files[active];
        entry.ready = true;
        entry.failed = !success;
        if (success) {
            entry.waveform.append(reader->readAllStandardOutput());
            entry.waveform.finish();
        } else {
            const auto error = QString::fromLocal8Bit(reader->readAllStandardError()).trimmed();
            emit message("Waveform: " + active + "\n" + (error.isEmpty() ? reader->errorString() : error));
        }
        reader->deleteLater();
        reader = nullptr;
        active.clear();
        emit changed();
        QTimer::singleShot(0, this, &WaveformCache::next);
    }
} // namespace acmxvk::timeline
