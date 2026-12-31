#include "timeline-playback.hpp"
#include "timeline-preview.hpp"
#include <QElapsedTimer>
#include <QProcess>
#include <algorithm>
#include <memory>
#ifdef ACMX_TIMELINE_AUDIO
#include <SDL.h>
#endif

namespace acmxvk::timeline {
    namespace {
        constexpr int frame_bytes = 640 * 360 * 3;
        constexpr int pcm_rate = 48000 * 2 * 2; // stereo PCM16 bytes per second

        // A stopped decoder may still have several frames in its pipe.
        struct Decoder : QProcess {
            ~Decoder() override {
                if (state() != NotRunning) {
                    kill();
                    waitForFinished();
                }
            }

            QString failure() {
                const auto detail = QString::fromLocal8Bit(readAllStandardError()).trimmed();
                return detail.isEmpty() ? errorString() : detail;
            }
        };

        struct Segment {
            int frames;
            Decoder video;
            std::shared_ptr<Decoder> audio;
        };

        class Speaker {
#ifdef ACMX_TIMELINE_AUDIO
            SDL_AudioDeviceID id = 0;
            bool initialized = false;
#endif
          public:
            QString open() {
#ifdef ACMX_TIMELINE_AUDIO
                if (id)
                    return {};
                if (!initialized) {
                    SDL_SetMainReady();
                    initialized = SDL_InitSubSystem(SDL_INIT_AUDIO) == 0;
                    if (!initialized)
                        return QString::fromUtf8(SDL_GetError());
                }
                SDL_AudioSpec spec{};
                spec.freq = 48000;
                spec.format = AUDIO_S16LSB;
                spec.channels = 2;
                spec.samples = 512;
                id = SDL_OpenAudioDevice(nullptr, 0, &spec, nullptr, 0);
                return id ? QString() : QString::fromUtf8(SDL_GetError());
#else
                return "This launcher was built without SDL2.";
#endif
            }

            ~Speaker() {
#ifdef ACMX_TIMELINE_AUDIO
                if (id)
                    SDL_CloseAudioDevice(id);
                if (initialized)
                    SDL_QuitSubSystem(SDL_INIT_AUDIO);
#endif
            }

            int queued() const {
#ifdef ACMX_TIMELINE_AUDIO
                return int(SDL_GetQueuedAudioSize(id));
#else
                return 0;
#endif
            }

            bool queue(const QByteArray &bytes) {
#ifdef ACMX_TIMELINE_AUDIO
                return SDL_QueueAudio(id, bytes.constData(), Uint32(bytes.size())) == 0;
#else
                Q_UNUSED(bytes)
                return false;
#endif
            }

            void pause(bool paused) {
#ifdef ACMX_TIMELINE_AUDIO
                if (id)
                    SDL_PauseAudioDevice(id, paused ? 1 : 0);
#else
                Q_UNUSED(paused)
#endif
            }
        };

        QStringList monitor_audio_args(const QString &path, int start, int count, int fps, bool loop) {
            QStringList args{"-nostdin", "-v", "error"};
            // A loop starts at sample zero of the external file, even after a seek.
            const int seek = loop ? 0 : std::max(0, start / fps - 1);
            if (loop)
                args << "-stream_loop" << "-1";
            args << "-ss" << QString::number(seek) << "-i" << path << "-map" << "0:a:0" << "-af" << audio_filter(start - seek * fps, count, fps) << "-ac" << "2" << "-f" << "s16le" << "pipe:1";
            return args;
        }
    } // namespace

    static QStringList monitor_cut(const Media &media, int start, int length, int fps, const ClipTiming &timing, bool rewind = false) {
        const int seek = std::max(0, start / fps - 1);
        const int count = timing.frames(0, length);
        const QString fit = "scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2";
        const auto cut = timing.video_filter(start - seek * fps, length, fps);
        // Buffer monitor-sized frames for reverse, even on a 4K source.
        auto vf = timing.reverse ? fit + "," + cut : cut + "," + fit;
        // Reverse the displayed samples after retiming, including fractional cuts.
        if (rewind)
            vf += ",reverse,setpts=PTS-STARTPTS";
        return QStringList{"-nostdin", "-loglevel", "error"} + media.video_input(seek, fps) +
               QStringList{"-map", "0:V:0", "-an", "-vf", vf, "-frames:v", QString::number(count), "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"};
    }

    QStringList monitor_video_args(const Media &media, int start, int count, int fps) {
        return monitor_cut(media, start, count, fps, {});
    }

    Playback::Playback(const Project &edit, int start, const QString &file, const QString &tool, QObject *parent, int origin, Transport mode)
        : QThread(parent), project(edit), first(start), preview_start(origin < 0 ? start : origin), preview(file), ffmpeg(tool), transport(mode) {}

    void Playback::run() {
        const int fps = project.fps;
        const bool proxy = !preview.isEmpty();
        const bool mix = !proxy && project.has_mix();
        const bool external = !proxy && !mix && project.reactivity.replace_audio();
        const int end = transport.end < 0 ? project.frames() : std::min(transport.end, project.frames());
        if (first < 0 || first >= end || !transport.rate)
            return;
        const int origin = first;
        const bool rewind = transport.rate < 0;
        const int direction = rewind ? -1 : 1;
        bool sound = transport.rate == 1 && project.output.audio != "none";
        Speaker speaker;
        Media rendered;
        if (proxy) {
            error = read_media(preview, rendered);
            if (!error.isEmpty())
                return;
        }
        // Start the next pair of pipes during the last quarter second of a
        // clip. Adjacent clips on the same external soundtrack share a decoder.
        auto prepare = [&](int i, int position, const Segment *previous) {
            auto segment = std::make_unique<Segment>();
            const auto &clip = project.clips[i];
            const auto &media = proxy ? rendered : project.media[clip.source];
            int offset = position - project.start(i);
            int count = proxy ? std::min(preview_start + preview_seconds * fps, end) - position : std::min(clip.span() - offset, end - position);
            if (rewind)
                count = std::min(offset + 1, fps);
            // FFmpeg buffers the input to reverse. Limit each monitor request
            // to a short run of source frames and prefetch the next run.
            if (!proxy && clip.timing.reverse)
                count = std::min(count, std::max(1, 100 * fps / clip.timing.percent));
            if (rewind)
                offset -= count - 1;
            segment->frames = count;
            const int start = proxy ? position - preview_start : clip.in + offset;
            QStringList video_args;
            if (!proxy && (clip.timing.active() || rewind)) {
                auto part = clip;
                part.timing.window(part.in, part.out, offset, offset + count, clip.out);
                video_args = monitor_cut(media, part.in, part.out - part.in, fps, part.timing, rewind);
            } else
                video_args = monitor_video_args(media, start, count, fps);
            emit message(tool_command(ffmpeg, video_args));
            segment->video.start(ffmpeg, video_args);
            if (sound && (proxy ? media.audio : project.audible(position, count))) {
                if (external && previous && previous->audio) {
                    segment->audio = previous->audio;
                } else {
                    QStringList args;
                    if (mix)
                        args << "-nostdin" << "-v" << "error" << mix_audio(project, position, count) << "-f" << "s16le" << "pipe:1";
                    else
                        args = monitor_audio_args(external ? project.reactivity.file : media.path, external ? position : start, external ? end - position : count, fps, external && project.reactivity.loop);
                    emit message(tool_command(ffmpeg, args));
                    segment->audio = std::make_shared<Decoder>();
                    segment->audio->start(ffmpeg, args);
                }
            }
            return segment;
        };
        const int i = project.at(first);
        if (i < 0)
            return;
        auto current = prepare(i, first, nullptr);
        while (current && !isInterruptionRequested()) {
            std::unique_ptr<Segment> next;
            const int count = current->frames;
            const int after = first + direction * count;
            const bool wrap = transport.loop && after == end;
            const int next_frame = wrap ? origin : after;
            Decoder &video = current->video;
            Decoder *audio = current->audio.get();
            bool audible = sound && audio;
            if (!video.waitForStarted()) {
                error = video.failure();
                return;
            }
            QElapsedTimer clock;
            const auto silent = [&](const QString &reason) {
                speaker.pause(true);
                clock.invalidate();
                audible = sound = false;
                emit audioUnavailable(reason);
            };
            if (audible) {
                const auto issue = speaker.open();
                if (!issue.isEmpty())
                    silent(issue);
            }
            if (audible && audio->state() == QProcess::Starting && !audio->waitForStarted())
                silent(audio->failure());

            QElapsedTimer last_progress;
            last_progress.start();
            qint64 consumed = 0;
            qint64 sent = 0;
            const qint64 expected = qint64(count) * pcm_rate / fps;
            int displayed = -1;
            while (!isInterruptionRequested()) {
                if (audible && sent < expected && speaker.queued() < pcm_rate / 4) {
                    if (!audio->bytesAvailable() && audio->state() != QProcess::NotRunning)
                        audio->waitForReadyRead(3);
                    const auto data = audio->read(std::min<qint64>(expected - sent, 32768));
                    if (!data.isEmpty()) {
                        if (!speaker.queue(data))
                            silent("Could not queue audio.");
                        sent += data.size();
                    } else if (audio->state() == QProcess::NotRunning) {
                        silent(audio->failure());
                    }
                }
                if (video.bytesAvailable() < frame_bytes && displayed + 1 < count) {
                    if (video.state() != QProcess::NotRunning)
                        video.waitForReadyRead(4);
                    if (video.bytesAvailable() < frame_bytes) {
                        if (video.state() == QProcess::NotRunning) {
                            error = video.failure();
                            return;
                        }
                        continue;
                    }
                }
                if (audible) {
                    const auto position = sent - speaker.queued();
                    if (position > consumed) {
                        consumed = position;
                        last_progress.restart();
                    } else if (last_progress.elapsed() > 5000) {
                        silent("Audio playback stalled.");
                    }
                }
                if (!clock.isValid()) {
                    if (audible && sent < std::min<qint64>(expected, pcm_rate / 8))
                        continue;
                    clock.start();
                    if (audible)
                        speaker.pause(false);
                }
                // Track samples consumed by the device, not bytes decoded or
                // timer ticks. Silent playback follows the monotonic clock.
                const qint64 elapsed = consumed + (audible ? 0 : clock.elapsed() * pcm_rate * std::abs(transport.rate) / 1000);
                if (!proxy && !next && next_frame >= 0 && next_frame < end && expected - elapsed <= pcm_rate / 4)
                    next = prepare(project.at(next_frame), next_frame, wrap ? nullptr : current.get());
                const int due = int(elapsed * fps / pcm_rate);
                if (displayed + 1 < count && displayed < due) {
                    const auto rgb = video.read(frame_bytes);
                    ++displayed;
                    if (displayed >= due || displayed + 1 == count)
                        emit frameReady(first + direction * displayed, QImage(reinterpret_cast<const uchar *>(rgb.constData()), 640, 360, 640 * 3, QImage::Format_RGB888).copy());
                } else if (due >= count) {
                    break;
                } else {
                    msleep(3);
                }
            }
            if (audible)
                speaker.pause(true);
            current = std::move(next);
            first = next_frame;
        }
    }
} // namespace acmxvk::timeline
