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

    QStringList monitor_video_args(const QString &path, int start, int count, int fps) {
        const int seek = std::max(0, start / fps - 1);
        const auto vf = QString("fps=%1:start_time=0,tpad=stop_mode=clone:stop=2,trim=start_frame=%2,scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2").arg(fps).arg(start - seek * fps);
        return {"-nostdin", "-loglevel", "error", "-ss", QString::number(seek), "-i", path, "-map", "0:V:0", "-an", "-vf", vf, "-frames:v", QString::number(count), "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"};
    }

    Playback::Playback(const Project &edit, int start, const QString &file, const QString &tool, QObject *parent, int origin) : QThread(parent), project(edit), first(start), preview_start(origin < 0 ? start : origin), preview(file), ffmpeg(tool) {}

    void Playback::run() {
        const int fps = project.fps;
        const bool proxy = !preview.isEmpty();
        const bool mix = !proxy && project.has_mix();
        const bool external = !proxy && !mix && project.reactivity.replace_audio();
        const int end = project.frames();
        bool sound = project.output.audio != "none";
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
            const int offset = previous ? 0 : position - project.start(i);
            const int count = proxy ? std::min(preview_start + preview_seconds * fps, end) - position : clip.frames() - offset;
            segment->frames = count;
            const int start = proxy ? position - preview_start : clip.in + offset;
            const auto video_args = monitor_video_args(media.path, start, count, fps);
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
        int i = project.at(first);
        if (i < 0)
            return;
        auto current = prepare(i, first, nullptr);
        while (current && !isInterruptionRequested()) {
            std::unique_ptr<Segment> next;
            const int count = current->frames;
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
                const qint64 elapsed = consumed + (audible ? 0 : clock.elapsed() * pcm_rate / 1000);
                if (!proxy && !next && i + 1 < project.clips.size() && expected - elapsed <= pcm_rate / 4)
                    next = prepare(i + 1, first + count, current.get());
                const int due = int(elapsed * fps / pcm_rate);
                if (displayed + 1 < count && displayed < due) {
                    const auto rgb = video.read(frame_bytes);
                    ++displayed;
                    if (displayed >= due || displayed + 1 == count)
                        emit frameReady(first + displayed, QImage(reinterpret_cast<const uchar *>(rgb.constData()), 640, 360, 640 * 3, QImage::Format_RGB888).copy());
                } else if (due >= count) {
                    break;
                } else {
                    msleep(3);
                }
            }
            if (audible)
                speaker.pause(true);
            current = std::move(next);
            ++i;
            first += count;
        }
    }
} // namespace acmxvk::timeline
