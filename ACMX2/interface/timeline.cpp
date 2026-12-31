#include "timeline.hpp"
#include "media-probe.hpp"
#include "shader-manifest.hpp"
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QProcess>
#include <QRegularExpression>
#include <QTemporaryDir>
#include <algorithm>
#include <cmath>

namespace acmxvk::timeline {
    namespace {
        QString seconds(int frames, int fps) { return QString::number(double(frames) / fps, 'f', 9); }

        QString file_path(const QDir &base, const QString &path) { return path.isEmpty() ? QString() : QDir::cleanPath(base.absoluteFilePath(path)); }

        QString validate_effects(const Clip &clip) {
            const QStringList modes{"edge", "human", "background", "onnx"};
            if (!clip.dnn.isEmpty() && !modes.contains(clip.dnn))
                return "Unknown DNN mode.";
            static const QRegularExpression filters(QStringLiteral("^[0-9]+(,[0-9]+)*$"));
            if (!clip.gpu.isEmpty() && !filters.match(clip.gpu).hasMatch())
                return "GPU filters must be comma-separated indices.";
            for (const auto &name : clip.shaders) {
                if (!name.endsWith(".spv", Qt::CaseInsensitive) || !QDir::isRelativePath(name) || QDir::fromNativeSeparators(name).split('/').contains(".."))
                    return "Invalid shader name: " + name;
            }
            return {};
        }
    } // namespace

    QString timecode(int frame, int fps) { return QStringLiteral("%1:%2:%3:%4").arg(frame / fps / 3600, 2, 10, QChar('0')).arg(frame / fps / 60 % 60, 2, 10, QChar('0')).arg(frame / fps % 60, 2, 10, QChar('0')).arg(frame % fps, 2, 10, QChar('0')); }

    int Project::source_frames(int index) const { return std::max(1, qRound(media[index].seconds * fps)); }

    int Project::start(int index) const {
        int offset = 0;
        for (int i = 0; i < index; ++i)
            offset += clips[i].frames();
        return offset;
    }

    int Project::at(int frame) const {
        if (frame < 0)
            return -1;
        for (int i = 0; i < clips.size(); ++i) {
            if (frame < clips[i].frames())
                return i;
            frame -= clips[i].frames();
        }
        return -1;
    }

    bool Project::split(int frame) {
        const int i = at(frame);
        if (i < 0 || frame == start(i))
            return false;
        Clip right = clips[i];
        right.in += frame - start(i);
        clips[i].out = right.in;
        clips.insert(i + 1, right);
        return true;
    }

    bool Project::change_fps(int rate) {
        if (rate < 1 || rate > 60 || 48000 % rate)
            return false;
        Project converted = *this;
        converted.fps = rate;
        for (Clip &c : converted.clips) {
            const int end = converted.source_frames(c.source);
            c.in = qRound(double(c.in) * rate / fps);
            c.out = c.out == source_frames(c.source) ? end : std::min(end, qRound(double(c.out) * rate / fps));
            if (c.in >= c.out)
                return false;
        }
        if (converted.frames() > 86400 * rate)
            return false;
        *this = converted;
        return true;
    }

    Project Project::range(int first, int count) const {
        Project part = *this;
        part.clips.clear();
        int offset = 0;
        for (Clip c : clips) {
            const int end = offset + c.frames();
            c.in += std::max(0, first - offset);
            c.out -= std::max(0, end - first - count);
            if (c.in < c.out)
                part.clips.append(c);
            offset = end;
        }
        return part;
    }

    QString read_media(const QString &path, Media &result) {
        if (!QFileInfo(path).isFile())
            return "Missing video: " + path;
        const auto info = acmx2::media::probe(path, false);
        if (!info)
            return info.error + "\n" + path;
        Media media;
        media.path = QFileInfo(path).absoluteFilePath();
        for (const auto &item : info.json["streams"].toArray()) {
            const auto stream = item.toObject();
            if (stream["codec_type"] == "audio")
                media.audio = true;
            if (stream["codec_type"] == "video" && media.size.isEmpty() && !stream["disposition"].toObject()["attached_pic"].toBool()) {
                media.size = QSize(stream["width"].toInt(), stream["height"].toInt());
                media.seconds = stream["duration"].toString().toDouble();
            }
        }
        if (media.seconds <= 0)
            media.seconds = info.json["format"].toObject()["duration"].toString().toDouble();
        if (media.size.isEmpty() || !std::isfinite(media.seconds) || media.seconds <= 0 || media.seconds > 86400)
            return "Expected a video with a known duration of up to 24 hours: " + path;
        result = media;
        return {};
    }

    QJsonObject Project::json(const QString &directory) const {
        const QDir base(directory);
        const auto relative = [&](const QString &path) { return path.isEmpty() ? QString() : base.relativeFilePath(path); };
        QJsonArray files, edits;
        for (const Media &m : media)
            files.append(relative(m.path));
        for (const Clip &c : clips)
            edits.append(QJsonObject{{"source", c.source}, {"in", c.in}, {"out", c.out}, {"shaders", QJsonArray::fromStringList(c.shaders)}, {"dnn", c.dnn}, {"model", relative(c.model)}, {"gpu", c.gpu}, {"history", c.history}, {"mute", c.mute}});
        return {{"format", "acmxvk-timeline"}, {"version", 2}, {"fps", fps}, {"width", size.width()}, {"height", size.height()}, {"library", relative(library)}, {"media", files}, {"clips", edits}, {"output", output.json()}, {"processing", processing.json()}};
    }

    QString load(const QString &path, Project &result) {
        QFile file(path);
        if (!file.open(QIODevice::ReadOnly))
            return file.errorString();
        const auto obj = QJsonDocument::fromJson(file.readAll()).object();
        const int version = obj["version"].toInt();
        if (obj["format"] != "acmxvk-timeline" || (version != 1 && version != 2) || !obj["media"].isArray() || !obj["clips"].isArray())
            return "Expected an ACMXVK timeline project (version 1 or 2).";
        const QDir base = QFileInfo(path).absoluteDir();
        Project p;
        if (version == 2) {
            const auto error = p.read_properties(obj);
            if (!error.isEmpty())
                return error;
        }
        p.library = file_path(base, obj["library"].toString());
        p.fps = obj["fps"].toInt();
        p.size = QSize(obj["width"].toInt(), obj["height"].toInt());
        if (p.fps < 1 || p.fps > 60 || 48000 % p.fps || p.size.width() < 16 || p.size.height() < 16 || p.size.width() > 8192 || p.size.height() > 8192 || p.size.width() % 2 || p.size.height() % 2)
            return "Invalid project resolution or frame rate.";
        for (const auto &entry : obj["media"].toArray()) {
            Media m;
            const QString error = read_media(file_path(base, entry.toString()), m);
            if (!error.isEmpty())
                return error;
            p.media.append(m);
        }
        qint64 total = 0;
        for (const auto &entry : obj["clips"].toArray()) {
            const QJsonObject edit = entry.toObject();
            Clip c;
            c.source = edit["source"].toInt(-1);
            c.in = edit["in"].toInt(-1);
            c.out = edit["out"].toInt(-1);
            if (c.source < 0 || c.source >= p.media.size() || c.in < 0 || c.out <= c.in || c.out > p.source_frames(c.source))
                return QString("Invalid or unavailable source range for clip %1.").arg(p.clips.size() + 1);
            total += c.frames();
            if (total > 86400 * p.fps)
                return "The sequence exceeds 24 hours.";
            if (!edit["shaders"].isArray())
                return "Invalid shader chain.";
            for (const auto &name : edit["shaders"].toArray())
                c.shaders.append(name.toString());
            c.dnn = edit["dnn"].toString();
            c.model = file_path(base, edit["model"].toString());
            c.gpu = edit["gpu"].toString();
            c.history = edit["history"].toBool();
            c.mute = edit["mute"].toBool();
            const QString error = validate_effects(c);
            if (!error.isEmpty())
                return error;
            p.clips.append(c);
        }
        result = p;
        return {};
    }

    QStringList effect_arguments(const Clip &clip, const QString &library, const QString &assets, const Processing &processing) {
        QStringList args{"--path", assets};
        if (clip.shaders.isEmpty()) {
            args << "--fragment" << QDir(assets).filePath("shaders/passthrough.frag.spv");
        } else {
            args << "--shaders" << library << "--shader-file" << clip.shaders.last();
            QByteArray passes;
            for (int i = 0; i + 1 < clip.shaders.size(); ++i) {
                const QByteArray name = clip.shaders[i].toUtf8();
                passes += QByteArray::number(name.size()) + ':' + name;
            }
            if (!passes.isEmpty())
                args << "--shader-pass-files" << QString::fromUtf8(passes);
        }
        if (clip.dnn == "background")
            args << "--human" << clip.model << "--background";
        else if (!clip.dnn.isEmpty())
            args << "--" + clip.dnn << clip.model;
        if (!clip.gpu.isEmpty())
            args << "--gpu-filter" << clip.gpu << "--gpu-buffer" << QString::number(processing.gpu_buffer);
        if (processing.cuda_device >= 0)
            args << "--cuda-device" << QString::number(processing.cuda_device);
        if (processing.history == "all" || (processing.history == "clip" && clip.history))
            args << (processing.array ? "--texture-cache-array" : "--texture-cache");
        // Shaders can require history even when the user has not forced it on.
        args << "--texture-cache-size" << QString::number(processing.layers) << "--cache-delay" << QString::number(processing.delay);
        if (processing.mitigation)
            args << "--photosensitivity-mitigation" << "--photosensitivity-mitigation-strength" << QString::number(processing.strength);
        args << "--time-speed" << QString::number(processing.speed);
        return args;
    }
} // namespace acmxvk::timeline

namespace acmxvk::timeline {
    QString tool_command(const QString &program, const QStringList &arguments) {
        QStringList words = arguments;
        words.prepend(program);
        for (auto &word : words)
            if (word.isEmpty() || word.contains(' ') || word.contains('"'))
                word = '"' + word.replace("\"", "\\\"") + '"';
        return "> " + words.join(' ');
    }

    QString render(const Project &project, const Tools &tools, const QString &destination, const std::atomic_bool &cancel, const Progress &progress, const ToolLog &log) {
        if (project.clips.isEmpty())
            return "Add at least one clip to the timeline.";
        const Output &settings = project.output;
        const Processing &fx = project.processing;
        for (const auto &issue : {settings.validate(), fx.validate()})
            if (!issue.isEmpty())
                return issue;
        if (QFileInfo(destination).suffix().toLower() != settings.container)
            return "The file extension must match the selected output container.";
        if (QFileInfo::exists(destination))
            return "Choose a new output filename. The destination already exists.";
        QStringList available;
        for (int i = 0; i < project.clips.size(); ++i) {
            const auto &clip = project.clips[i];
            const QString label = QString("Clip %1: ").arg(i + 1);
            if (clip.source < 0 || clip.source >= project.media.size() || !QFileInfo(project.media[clip.source].path).isFile())
                return label + "source video unavailable.";
            const QString issue = validate_effects(clip);
            if (!issue.isEmpty())
                return label + issue;
            if (!clip.dnn.isEmpty() && !QFileInfo(clip.model).isFile())
                return label + "choose a DNN model or configuration file.";
            if (!clip.shaders.isEmpty() && available.isEmpty()) {
                QString error;
                if (!acmx2::load_shader_manifest(project.library, available, error))
                    return error;
            }
            for (const auto &name : clip.shaders) {
                if (!available.contains(name) || !QFileInfo(QDir(project.library).filePath(name)).isFile())
                    return label + "missing compiled shader " + name;
            }
        }

        // Keep every intermediate private and on the output volume for an atomic final rename.
        QTemporaryDir scratch(QFileInfo(destination).absolutePath() + "/.acmxvk-render-XXXXXX");
        if (!scratch.isValid())
            return scratch.errorString();
        const QDir work(scratch.path());
        const int warning_frames = settings.warning ? 4 * project.fps : 0;
        const auto needs_engine = [&](int i) { return project.clips[i].processed() || fx.mitigation || (i == 0 && settings.warning); };
        int step = 0, total = project.clips.size() + 2;
        for (int i = 0; i < project.clips.size(); ++i)
            total += needs_engine(i);
        const auto run = [&](const QString &program, const QStringList &args, const QString &label) -> QString {
            if (cancel)
                return "Cancelled";
            progress(step++, total, label);
            if (log)
                log(label + "\n" + tool_command(program, args));
            QProcess process;
            process.setWorkingDirectory(work.path());
            process.setProcessChannelMode(QProcess::MergedChannels);
            process.start(program, args);
            if (!process.waitForStarted())
                return label + " / " + program + ": " + process.errorString();
            QByteArray tail, pending;
            // Buffer partial lines across reads, including multibyte text. Both
            // FFmpeg and ACMXVK can use carriage returns for live progress.
            const auto drain = [&](bool finished) {
                const auto bytes = process.readAll();
                tail = (tail + bytes).right(16384);
                if (!log)
                    return;
                pending += bytes;
                const auto end = finished || pending.size() > 65536 ? pending.size() : std::max(pending.lastIndexOf('\r'), pending.lastIndexOf('\n')) + 1;
                if (!end)
                    return;
                QString text = QString::fromLocal8Bit(pending.left(end));
                pending.remove(0, end);
                text.replace("\r\n", "\n").replace('\r', '\n');
                while (text.endsWith('\n'))
                    text.chop(1);
                if (!text.isEmpty())
                    log(text);
            };
            while (process.state() != QProcess::NotRunning) {
                process.waitForFinished(100);
                if (cancel) {
                    process.kill();
                    process.waitForFinished();
                    break;
                }
                drain(false);
            }
            drain(true);
            if (cancel)
                return "Cancelled";
            if (process.exitStatus() != QProcess::NormalExit || process.exitCode() != 0)
                return label + QString(" failed (exit %1)\n").arg(process.exitCode()) + QString::fromLocal8Bit(tail);
            return {};
        };

        const QString fps = QString::number(project.fps);
        const QStringList ffmpeg_options{"-nostdin", "-hide_banner", "-v", log ? "info" : "error", "-xerror"};
        QByteArray videos, audio;
        bool any_audio = false;
        for (const Clip &clip : project.clips)
            any_audio |= project.media[clip.source].audio && !clip.mute;
        any_audio &= settings.audio != "none";
        // Check encoder availability, driver support and the muxer before processing a long edit.
        QStringList trial = ffmpeg_options;
        trial << "-f" << "lavfi" << "-i" << QString("color=s=%1x%2:r=%3").arg(project.size.width()).arg(project.size.height()).arg(fps);
        if (any_audio)
            trial << "-f" << "lavfi" << "-i" << "anullsrc=r=48000:cl=stereo";
        trial << "-t" << seconds(2, project.fps) << settings.arguments(any_audio) << "test." + settings.container;
        const QString test_error = run(tools.ffmpeg, trial, "Checking " + settings.encoder + " export settings");
        if (!test_error.isEmpty())
            return test_error;
        for (int i = 0; i < project.clips.size(); ++i) {
            const Clip &c = project.clips[i];
            const Media &m = project.media[c.source];
            const QString id = QString::number(i);
            const QString input = "cut" + id + ".mkv";
            const QString output = "fx" + id + ".mkv";
            const QString sound = "audio" + id + ".wav";
            const int video_frames = c.frames() + (i == 0 ? warning_frames : 0);
            const QString label = QString("Clip %1 of %2  /  %3").arg(i + 1).arg(project.clips.size()).arg(QFileInfo(m.path).fileName());
            QStringList prepare = ffmpeg_options;
            // Seek to a whole second before the cut and trim after resampling. This
            // preserves the frame on either side of a split between source timestamps.
            const int seek = std::max(0, c.in / project.fps - 1);
            const int skip = c.in - seek * project.fps;
            prepare << "-ss" << QString::number(seek) << "-i" << m.path;
            const bool silent = !m.audio || c.mute;
            if (any_audio && silent)
                prepare << "-f" << "lavfi" << "-i" << "anullsrc=r=48000:cl=stereo";
            // Normalize once at the project clock. Pad the fractional last frame at EOF.
            const QString vf = QString("fps=%1:start_time=0,tpad=stop_mode=clone:stop=2,trim=start_frame=%2,setpts=PTS-STARTPTS,%3,setsar=1,format=yuv420p").arg(fps).arg(skip).arg(fx.scale_filter(project.size));
            prepare << "-map" << "0:V:0" << "-vf" << vf << "-frames:v" << QString::number(c.frames()) << "-c:v" << "ffv1" << input;
            if (any_audio) {
                const qint64 samples = qint64(c.frames()) * 48000 / project.fps;
                prepare << "-map" << (silent ? "1:a:0" : "0:a:0") << "-af" << QString("aresample=48000:async=1:first_pts=0,atrim=start_sample=%2,asetpts=N/SR/TB,apad=whole_len=%1,atrim=end_sample=%1").arg(samples).arg(silent ? 0 : skip * 48000 / project.fps) << "-ac" << "2" << "-c:a" << "pcm_s16le" << "-rf64" << "auto" << sound;
            }
            QString error = run(tools.ffmpeg, prepare, "Preparing  /  " + label);
            if (!error.isEmpty())
                return error;
            const bool use_engine = needs_engine(i);
            if (use_engine) {
                // --use-source-fps is a real-time playback clock that can discard late DNN frames.
                QStringList args{"--headless", "--constant-frame-rate", "--no-drop", "--mute-output", "--fps", fps, "--disable-counter", "-i", input, "-o", output, "--encode-codec", "ffv1"};
                args += effect_arguments(c, project.library, tools.assets, fx);
                if (i == 0 && settings.warning)
                    args << "--photosensitivity-warning";
                error = run(tools.acmxvk, args, "Processing  /  " + label);
                if (!error.isEmpty())
                    return error;
                QFile::remove(work.filePath(input));
            }
            const QString video = use_engine ? output : input;
            const auto check = acmx2::media::probe(work.filePath(video), false);
            const double actual = check.json["format"].toObject()["duration"].toString().toDouble();
            if (!check || qRound64(actual * project.fps) != video_frames)
                return label + " / Unexpected frame duration in " + video + ". " + check.error;
            videos += "file " + video.toLatin1() + "\nduration " + seconds(video_frames, project.fps).toLatin1() + "\n";
            if (any_audio)
                audio += "file " + sound.toLatin1() + "\nduration " + seconds(c.frames(), project.fps).toLatin1() + "\n";
        }
        const auto write = [&](const QString &name, const QByteArray &bytes) {
            QFile file(work.filePath(name));
            return file.open(QIODevice::WriteOnly) && file.write(bytes) == bytes.size() && file.flush();
        };
        if (!write("video.txt", videos) || (any_audio && !write("audio.txt", audio)))
            return "Could not write the temporary edit lists. Check available disk space.";
        QStringList encode = ffmpeg_options;
        const QString result = "result." + settings.container;
        encode << "-progress" << "frames.txt" << "-f" << "concat" << "-i" << "video.txt";
        if (any_audio)
            encode << "-f" << "concat" << "-i" << "audio.txt";
        encode << "-map" << "0:v";
        if (any_audio)
            encode << "-map" << "1:a" << "-af" << (settings.warning ? "asetpts=N/SR/TB,adelay=4000:all=1" : "asetpts=N/SR/TB");
        QString video_filter = "setpts=N/(" + fps + "*TB)";
        if (fx.flip)
            video_filter += settings.warning ? ",vflip=enable='gte(t,4)'" : ",vflip";
        encode << "-vf" << video_filter << "-r" << fps << settings.arguments(any_audio) << result;
        const QString error = run(tools.ffmpeg, encode, "Encoding " + settings.encoder + " / " + settings.container.toUpper());
        if (!error.isEmpty() || cancel)
            return cancel ? QString("Cancelled") : error;
        // Matroska and WebM need not store nb_frames. Use FFmpeg's final encoded count.
        QFile counts(work.filePath("frames.txt"));
        if (!counts.open(QIODevice::ReadOnly))
            return counts.errorString();
        int frames = 0;
        while (!counts.atEnd()) {
            const auto line = counts.readLine();
            if (line.startsWith("frame="))
                frames = line.mid(6).trimmed().toInt();
        }
        if (frames != project.frames() + warning_frames)
            return "The encoder did not produce the expected number of video frames.";
        if (cancel)
            return "Cancelled";
        if (!QFile::rename(work.filePath(result), destination))
            return "Cannot publish the completed video. Check the destination path.";
        return {};
    }
} // namespace acmxvk::timeline
