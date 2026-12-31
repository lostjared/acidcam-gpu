#include "timeline.hpp"
#include "timeline-relink.hpp"
#include "media-probe.hpp"
#include "shader-manifest.hpp"
#include <QDir>
#include <QElapsedTimer>
#include <QFile>
#include <QFileInfo>
#include <QImageReader>
#include <QJsonArray>
#include <QJsonDocument>
#include <QProcess>
#include <QRegularExpression>
#include <QSaveFile>
#include <QTemporaryDir>
#include <algorithm>
#include <cmath>

namespace acmxvk::timeline {
    namespace {
        QString seconds(int frames, int fps) { return QString::number(double(frames) / fps, 'f', 9); }

        QString file_path(const QDir &base, const QString &path) { return path.isEmpty() ? QString() : QDir::cleanPath(base.absoluteFilePath(path)); }

        QJsonObject dream_json(const DeepDreamConfiguration &d, const QDir &base) {
            return {{"enabled", d.enabled}, {"model", base.relativeFilePath(d.model_file)}, {"layer", d.layer}, {"iterations", d.iterations}, {"strength", d.strength},
                    {"feedback", d.feedback}, {"zoom", d.zoom}, {"rotation", d.rotation}, {"maximum_dimension", d.maximum_dimension}, {"fp16", d.fp16},
                    {"channel", d.channel}, {"octaves", d.octaves}, {"octave_scale", d.octave_scale}, {"jitter", d.jitter}, {"smoothing", d.smoothing},
                    {"gpu_filter_first", d.gpu_filter_first}, {"independent", d.deep_original}};
        }

        bool read_dream(const QJsonObject &obj, const QDir &base, DeepDreamConfiguration &d) {
            if (!obj["enabled"].isBool() || !obj["fp16"].isBool() || !obj["gpu_filter_first"].isBool() || !obj["independent"].isBool() || obj["model"].toString().trimmed().isEmpty())
                return false;
            d.enabled = obj["enabled"].toBool();
            d.model_file = file_path(base, obj["model"].toString());
            d.layer = obj["layer"].toString();
            d.iterations = obj["iterations"].toInt(-1);
            d.strength = obj["strength"].toDouble(-1);
            d.feedback = obj["feedback"].toDouble(-1);
            d.zoom = obj["zoom"].toDouble(-1);
            d.rotation = obj["rotation"].toDouble(-6);
            d.maximum_dimension = obj["maximum_dimension"].toInt(-1);
            d.fp16 = obj["fp16"].toBool();
            d.channel = obj["channel"].toInt(-2);
            d.octaves = obj["octaves"].toInt(-1);
            d.octave_scale = obj["octave_scale"].toDouble(-1);
            d.jitter = obj["jitter"].toInt(-1);
            d.smoothing = obj["smoothing"].toInt(-1);
            d.gpu_filter_first = obj["gpu_filter_first"].toBool();
            d.deep_original = obj["independent"].toBool();
            return true;
        }

        QString validate_effects(const Clip &clip) {
            if (!clip.mask.valid())
                return "Invalid effect mask.";
            const QStringList modes{"edge", "human", "background", "onnx"};
            if (!clip.dnn.isEmpty() && !modes.contains(clip.dnn))
                return "Unknown DNN mode.";
            static const QRegularExpression filters(QStringLiteral("^[0-9]+(,[0-9]+)*$"));
            if (!clip.gpu.isEmpty() && !filters.match(clip.gpu).hasMatch())
                return "GPU filters must be comma-separated indices.";
            const auto &d = clip.dream;
            static const QRegularExpression layer(QStringLiteral("^[A-Za-z0-9_.-]+$"));
            if ((d.enabled && d.model_file.isEmpty()) || (!d.model_file.isEmpty() && !layer.match(d.layer).hasMatch()))
                return "Choose a Deep Dream model and a named or numeric layer.";
            if (d.iterations < 1 || d.iterations > 100 || !(d.strength >= 0.0001 && d.strength <= 10) || !(d.feedback >= 0 && d.feedback <= 0.99) || !(d.zoom >= 0.9 && d.zoom <= 1.1) || !(d.rotation >= -5 && d.rotation <= 5))
                return "Invalid Deep Dream iterations, strength or temporal settings.";
            if ((d.maximum_dimension != 0 && (d.maximum_dimension < 64 || d.maximum_dimension > 4096)) || d.channel < -1 || d.channel > 65535 || d.octaves < 1 || d.octaves > 8 || !(d.octave_scale >= 1.1 && d.octave_scale <= 3) || d.jitter < 0 || d.jitter > 64 || d.smoothing < 0 || d.smoothing > 16)
                return "Invalid Deep Dream size, channel, octaves, jitter or smoothing.";
            if (d.gpu_filter_first && (clip.gpu.isEmpty() || !clip.dnn.isEmpty()))
                return "Running filters before Deep Dream requires a GPU filter chain and no DNN.";
            for (const auto &name : clip.shaders + clip.morph_shaders) {
                if (!name.endsWith(".spv", Qt::CaseInsensitive) || !QDir::isRelativePath(name) || QDir::fromNativeSeparators(name).split('/').contains(".."))
                    return "Invalid shader name: " + name;
            }
            return {};
        }
    } // namespace

    QString timecode(int frame, int fps) { return QStringLiteral("%1:%2:%3:%4").arg(frame / fps / 3600, 2, 10, QChar('0')).arg(frame / fps / 60 % 60, 2, 10, QChar('0')).arg(frame / fps % 60, 2, 10, QChar('0')).arg(frame % fps, 2, 10, QChar('0')); }

    int Project::source_frames(int index) const { return media[index].image ? 1 : std::max(1, qRound(media[index].seconds * fps)); }

    int Project::start(int index) const {
        int offset = 0;
        for (int i = 0; i < index; ++i)
            offset += clips[i].span();
        return offset;
    }

    int Project::at(int frame) const {
        if (frame < 0)
            return -1;
        for (int i = 0; i < clips.size(); ++i) {
            if (frame < clips[i].span())
                return i;
            frame -= clips[i].span();
        }
        return -1;
    }

    bool Project::split(int frame) {
        const int i = at(frame);
        if (i < 0 || frame == start(i))
            return false;
        Clip right = clips[i];
        const int left_frames = frame - start(i);
        if (i && left_frames <= clips[i - 1].transition.frames)
            return false;
        clips[i].transition = {};
        right.timing.window(right.in, right.out, left_frames, right.frames(), right.out);
        right.animation = right.animation.slice(left_frames, right.frames());
        clips[i].animation = clips[i].animation.slice(0, left_frames);
        auto &left = clips[i];
        left.timing.window(left.in, left.out, 0, left_frames, left.out);
        clips.insert(i + 1, right);
        return true;
    }

    QString Project::insert_hold(int frame, int duration, int image) {
        const int total = frames();
        if (duration < 1 || duration > 86400 * fps - total)
            return "Choose a duration that fits within the 24-hour timeline.";
        if (frame < 0 || frame > total || (image < 0 && frame == total))
            return "Place the playhead on a video frame first.";
        const int index = frame == total ? int(clips.size()) : at(frame);
        const int local = frame - start(index);
        Clip hold;
        if (image >= 0) {
            if (image >= media.size() || !media.at(image).image)
                return "Choose a still image.";
            hold.source = image;
        } else {
            const auto &original = clips.at(index);
            hold = original;
            hold.in = original.source_frame(local);
            hold.animation = original.animation.slice(local, 1);
            hold.transition = {};
            hold.timing = {};
        }
        hold.out = hold.in + 1;
        hold.timing.hold = duration;
        // An insertion cannot separate the two clips sharing a transition.
        if (index > 0 && index < clips.size() && clips.at(index - 1).transition.frames > 0 &&
            local <= clips.at(index - 1).transition.frames)
            return "Move the playhead at least one frame beyond the transition.";
        if (local && !split(frame))
            return "Cannot split the clip here.";
        clips.insert(index + (local ? 1 : 0), hold);
        return {};
    }

    void Project::constrain_marks() {
        const int total = frames();
        marks.erase(std::remove_if(marks.begin(), marks.end(), [total](const TimelineMark &mark) {
            return mark.first >= total;
        }), marks.end());
        for (auto &mark : marks)
            if (mark.region())
                mark.end = std::min(total, mark.end);
    }

    QVector<int> Project::marker_positions() const {
        if (marks.isEmpty())
            return beat_markers;
        auto points = beat_markers;
        for (const auto &mark : marks)
            points.append(mark.first);
        std::sort(points.begin(), points.end());
        points.erase(std::unique(points.begin(), points.end()), points.end());
        return points;
    }

    bool Project::change_fps(int rate) {
        if (rate < 1 || rate > 60 || 48000 % rate)
            return false;
        Project converted = *this;
        converted.fps = rate;
        for (Clip &c : converted.clips) {
            if (!c.timing.change_fps(c.in, c.out, fps, rate, source_frames(c.source), converted.source_frames(c.source)))
                return false;
            c.animation = c.animation.retime(double(rate) / fps, c.frames());
            if (c.transition.frames)
                c.transition.frames = std::max(2, qRound(double(c.transition.frames) * rate / fps));
        }
        const auto convert = [&](int value) { return qRound(double(value) * rate / fps); };
        for (auto &layer : converted.adjustments) {
            auto &c = layer.effects;
            c.in = convert(c.in);
            c.out = convert(c.out);
            if (c.frames() <= 0)
                return false;
            c.animation = c.animation.retime(double(rate) / fps, c.frames());
        }
        for (auto &clip : converted.video_clips) {
            clip.start = convert(clip.start);
            if (!clip.timing.change_fps(clip.in, clip.out, fps, rate, source_frames(clip.source), converted.source_frames(clip.source)))
                return false;
        }
        if (!converted.validate_video().isEmpty())
            return false;
        for (auto &clip : converted.audio_clips) {
            clip.start = convert(clip.start);
            clip.in = convert(clip.in);
            const bool full = clip.seconds > 0 && clip.out == std::max(1, qRound(clip.seconds * fps));
            clip.out = full ? std::max(1, qRound(clip.seconds * rate)) : convert(clip.out);
            clip.fade_in = convert(clip.fade_in);
            clip.fade_out = convert(clip.fade_out);
        }
        if (converted.frames() > 86400 * rate || !converted.validate_audio().isEmpty() || !converted.validate_transitions().isEmpty())
            return false;
        converted.beat_markers.clear();
        const int last = converted.frames() - 1;
        for (int marker : beat_markers) {
            const int pos = std::min(last, convert(marker));
            if (pos >= 0 && (converted.beat_markers.isEmpty() || pos > converted.beat_markers.last()))
                converted.beat_markers.append(pos);
        }
        const int original_end = frames();
        for (auto &mark : converted.marks) {
            mark.first = std::min(last, convert(mark.first));
            if (mark.region())
                mark.end = mark.end == original_end ? last + 1 : qBound(mark.first + 1, convert(mark.end), last + 1);
        }
        *this = converted;
        return true;
    }

    QString Project::validate_adjustments() const {
        for (const auto &layer : adjustments) {
            const auto &c = layer.effects;
            if (c.in < 0 || c.out <= c.in || c.out > fps * 86400 || layer.opacity < 0 || layer.opacity > 100 || !c.processed())
                return "Each adjustment needs an effect, a valid frame range and an opacity between 0 and 100%.";
        }
        return {};
    }

    QVector<Adjustment> Project::active_adjustments() const {
        const int end = timeline_offset + frames();
        QVector<Adjustment> result;
        for (auto layer : adjustments) {
            if (!layer.active() || !layer.overlaps(timeline_offset, end))
                continue;
            auto &c = layer.effects;
            const int skip = std::max(0, timeline_offset - c.in);
            c.in += skip;
            c.out = std::min(c.out, end);
            c.initial_time = c.animation.elapsed(skip, processing.speed, fps);
            c.animation = c.animation.slice(skip, c.frames());
            result.append(layer);
        }
        return result;
    }

    Project Project::range(int first, int count) const {
        Project part = *this;
        // Ruler annotations must not change a preview's cache key.
        part.beat_markers.clear();
        part.peak_markers = false;
        part.marks.clear();
        part.timeline_offset += first;
        part.clips.clear();
        int offset = 0;
        for (Clip c : clips) {
            const int end = offset + c.frames();
            const int next = offset + c.span();
            const int skip = std::max(0, first - offset);
            const int until = std::min(c.frames(), first + count - offset);
            if (skip < until) {
                c.timing.window(c.in, c.out, skip, until, c.out);
                auto &t = c.transition;
                const int overlap = std::min(end, first + count) - std::max(next, first);
                if (overlap <= 0)
                    t = {};
                else if (overlap != t.frames) {
                    t.original = t.duration();
                    t.offset += std::max(0, first - next);
                    t.frames = overlap;
                }
                // Even without keyframes a shader's clock runs from the original clip start.
                if (c.has_shaders() || !c.animation.curves.isEmpty()) {
                    c.initial_time += c.animation.elapsed(skip, processing.speed, fps);
                    c.animation = c.animation.slice(skip, c.frames());
                }
                part.clips.append(c);
            }
            offset = next;
        }
        part.audio_clips.clear();
        const int end = part.timeline_offset + part.frames();
        part.adjustments.clear();
        for (const auto &layer : adjustments)
            if (layer.active() && layer.overlaps(part.timeline_offset, end))
                part.adjustments.append(layer);
        part.video_clips.clear();
        for (const auto &c : video_clips)
            if (c.overlaps(part.timeline_offset, end))
                part.video_clips.append(c);
        for (const auto &c : audio_clips)
            if (c.overlaps(part.timeline_offset, end))
                part.audio_clips.append(c);
        return part;
    }

    QString Reactivity::validate() const {
        if (source != "off" && source != "video" && source != "file" && !lane())
            return "Unknown audio reactivity source.";
        if (external() && file.isEmpty())
            return "Choose a file for audio reactivity.";
        if (!std::isfinite(sensitivity) || sensitivity < 0.1 || sensitivity > 5 || !std::isfinite(warm_rate) || warm_rate < 0 || warm_rate > 1000 || buffers < 0 || buffers > 64)
            return "Invalid audio reactivity settings.";
        return {};
    }

    QStringList Reactivity::arguments() const {
        if (source == "off")
            return {};
        QStringList args{"--use-source-audio", "--sense", QString::number(sensitivity), "--audio-warm-rate", QString::number(warm_rate)};
        if (audio_time)
            args << "--audio-time";
        if (buffers)
            args << "--enable-audio-buffers" << QString::number(buffers);
        return args;
    }

    QString audio_filter(int skip, int length, int fps) {
        const auto samples = [fps](int frames) { return qint64(frames) * 48000 / fps; };
        return QString("aresample=48000:async=1:first_pts=0,atrim=start_sample=%2,asetpts=N/SR/TB,apad=whole_len=%1,atrim=end_sample=%1").arg(samples(length)).arg(samples(skip));
    }

    QString check_audio_file(const QString &path, double *seconds) {
        if (!QFileInfo(path).isFile())
            return "Missing audio file.\n" + path;
        const auto info = acmx2::media::probe(path, false);
        if (!info)
            return info.error + "\n" + path;
        for (const auto &stream : info.json["streams"].toArray())
            if (stream.toObject()["codec_type"] == "audio") {
                if (seconds) {
                    double length = stream.toObject()["duration"].toString().toDouble();
                    if (length <= 0)
                        length = info.json["format"].toObject()["duration"].toString().toDouble();
                    if (!std::isfinite(length) || length <= 0 || length > 86400)
                        return "Audio clips need a known duration of up to 24 hours.\n" + path;
                    *seconds = length;
                }
                return {};
            }
        return "No audio track found in " + path;
    }

    QStringList Media::video_input(int seek, int fps) const {
        if (image)
            return {"-framerate", QString::number(fps), "-i", path};
        return {"-ss", QString::number(seek), "-i", path};
    }

    QString read_media(const QString &path, Media &result) {
        if (!QFileInfo(path).isFile())
            return "Missing media: " + path;
        // Some FFmpeg library builds identify PNG but lack a decoder to
        // report its dimensions. Qt can read the header without decoding pixels.
        if (QFileInfo(path).suffix().compare("png", Qt::CaseInsensitive) == 0) {
            QImageReader reader(path, "png");
            const auto size = reader.size();
            if (!size.isEmpty()) {
                result = Media{QFileInfo(path).absoluteFilePath(), 0, false, size, true};
                return {};
            }
        }
        const auto info = acmx2::media::probe(path, false);
        if (!info)
            return info.error + "\n" + path;
        Media media;
        media.path = QFileInfo(path).absoluteFilePath();
        const auto format = info.json["format"].toObject()["format_name"].toString();
        for (const auto &item : info.json["streams"].toArray()) {
            const auto stream = item.toObject();
            if (stream["codec_type"] == "audio")
                media.audio = true;
            if (stream["codec_type"] == "video" && media.size.isEmpty() && !stream["disposition"].toObject()["attached_pic"].toBool()) {
                media.size = QSize(stream["width"].toInt(), stream["height"].toInt());
                const auto codec = stream["codec_name"].toString();
                media.image = (format == "image2" || format.endsWith("_pipe")) &&
                              QStringList{"png", "mjpeg", "bmp", "webp", "tiff"}.contains(codec);
                media.seconds = stream["duration"].toString().toDouble();
            }
        }
        if (media.seconds <= 0)
            media.seconds = info.json["format"].toObject()["duration"].toString().toDouble();
        if (media.size.isEmpty() || (!media.image && (!std::isfinite(media.seconds) || media.seconds <= 0 || media.seconds > 86400)))
            return "Expected a still image or a video with a known duration of up to 24 hours: " + path;
        result = media;
        return {};
    }

    QJsonObject Clip::effects_json(const QDir &base) const {
        QJsonObject fx{{"shaders", QJsonArray::fromStringList(shaders)}, {"dnn", dnn}, {"model", model.isEmpty() ? QString() : base.relativeFilePath(model)}, {"gpu", gpu}, {"history", history}};
        if (!morph_shaders.isEmpty())
            fx["morph_shaders"] = QJsonArray::fromStringList(morph_shaders);
        if (dream.enabled || !dream.model_file.isEmpty())
            fx["dream"] = dream_json(dream, base);
        if (!animation.curves.isEmpty())
            fx["keyframes"] = animation.json();
        if (mask.active())
            fx["mask"] = mask.json();
        return fx;
    }

    QString Clip::read_effects(const QJsonObject &fx, const QDir &base) {
        if (!fx["shaders"].isArray())
            return "Invalid shader chain.";
        Clip parsed;
        if (!parsed.mask.read(fx["mask"]))
            return "Invalid effect mask.";
        for (const auto &name : fx["shaders"].toArray())
            parsed.shaders.append(name.toString());
        if (fx.contains("morph_shaders")) {
            const auto target = fx["morph_shaders"].toArray();
            if (target.isEmpty())
                return "Invalid morph shader chain.";
            for (const auto &name : target)
                parsed.morph_shaders.append(name.toString());
        }
        parsed.dnn = fx["dnn"].toString();
        parsed.model = file_path(base, fx["model"].toString());
        parsed.gpu = fx["gpu"].toString();
        parsed.history = fx["history"].toBool();
        if (fx.contains("dream") && !read_dream(fx["dream"].toObject(), base, parsed.dream))
            return "Invalid Deep Dream settings.";
        if (fx.contains("keyframes") && (!fx["keyframes"].isObject() || !parsed.animation.read(fx["keyframes"].toObject(), frames())))
            return "Invalid keyframe time, value or parameter.";
        const auto error = validate_effects(parsed);
        if (!error.isEmpty())
            return error;
        parsed.out = frames();
        copy_effects(parsed);
        return {};
    }

    void Clip::copy_effects(const Clip &other, bool replace_keys) {
        shaders = other.shaders;
        mask = other.mask;
        morph_shaders = other.morph_shaders;
        dnn = other.dnn;
        model = other.model;
        gpu = other.gpu;
        history = other.history;
        dream = other.dream;
        if (!replace_keys)
            return;
        if (frames() == other.frames())
            animation = other.animation;
        else if (frames() == 1)
            animation = other.animation.slice(0, 1);
        else
            animation = other.animation.retime(double(frames() - 1) / std::max(1, other.frames() - 1), frames());
    }

    namespace {
        constexpr int max_preset_bytes = 8 * 1024 * 1024;
        constexpr int max_preset_frames = 86400 * 60;
    }

    QString EffectPreset::save(const QString &path) const {
        if (clip.frames() < 1 || clip.frames() > max_preset_frames)
            return "Select a valid clip to save.";
        for (const auto &issue : {validate_effects(clip), processing.validate()})
            if (!issue.isEmpty())
                return issue;
        if (!clip.dnn.isEmpty() && clip.model.isEmpty())
            return "Choose a DNN model or configuration before saving.";
        const auto fx = clip.effects_json(QFileInfo(path).absoluteDir());
        Keyframes checked;
        if (!checked.read(fx["keyframes"].toObject(), clip.frames()))
            return "Invalid keyframe time, value or parameter.";
        const int version = clip.mask.active() ? 3 : (!clip.morph_shaders.isEmpty() || clip.animation.curves.contains("morph") ? 2 : 1);
        const QJsonObject data{{"format", "acmxvk-timeline-effects"}, {"version", version}, {"frames", clip.frames()},
                               {"effects", fx}, {"processing", processing.json()}};
        const auto bytes = QJsonDocument(data).toJson(QJsonDocument::Compact);
        if (bytes.size() > max_preset_bytes)
            return "This effect preset exceeds 8 MiB.";
        QSaveFile file(path);
        if (!file.open(QIODevice::WriteOnly) || file.write(bytes) != bytes.size() || !file.commit())
            return file.errorString();
        return {};
    }

    QString EffectPreset::load(const QString &path) {
        QFile file(path);
        if (!file.open(QIODevice::ReadOnly))
            return file.errorString();
        const auto bytes = file.read(max_preset_bytes + 1);
        if (bytes.size() > max_preset_bytes)
            return "This effect preset exceeds 8 MiB.";
        const auto data = QJsonDocument::fromJson(bytes).object();
        EffectPreset parsed;
        parsed.clip.out = data["frames"].toInt();
        const int version = data["version"].toInt();
        if (data["format"] != "acmxvk-timeline-effects" || version < 1 || version > 3 || parsed.clip.out < 1 || parsed.clip.out > max_preset_frames)
            return "Expected an ACMXVK timeline effect preset (versions 1 through 3).";
        const auto fx = data["effects"].toObject();
        if (!fx["dnn"].isString() || !fx["model"].isString() || !fx["gpu"].isString() || !fx["history"].isBool() || (!fx["dnn"].toString().isEmpty() && fx["model"].toString().trimmed().isEmpty()))
            return "Invalid or incomplete clip effects.";
        const auto error = parsed.clip.read_effects(fx, QFileInfo(path).absoluteDir());
        if (!error.isEmpty())
            return error;
        const auto issue = parsed.processing.read(data["processing"].toObject());
        if (!issue.isEmpty())
            return issue;
        *this = parsed;
        return {};
    }

    bool EffectPreset::apply(Project &project, int index, bool replace_keys, bool apply_processing) const {
        if (index < 0 || index >= project.clips.size() || clip.frames() <= 0)
            return false;
        const auto &target = project.clips.at(index);
        Clip edited = target;
        edited.copy_effects(clip, replace_keys);
        const bool global_change = apply_processing && project.processing.json() != processing.json();
        if (!global_change && edited.effects_json(QDir::current()) == target.effects_json(QDir::current()))
            return false;
        project.clips[index] = edited;
        if (global_change)
            project.processing = processing;
        return true;
    }

    QJsonObject Project::json(const QString &directory) const {
        const QDir base(directory);
        const auto relative = [&](const QString &path) { return path.isEmpty() ? QString() : base.relativeFilePath(path); };
        QJsonArray files, edits;
        for (const Media &m : media) {
            if (m.image)
                files.append(QJsonObject{{"image", relative(m.path)}});
            else
                files.append(relative(m.path));
        }
        int version = !beat_markers.isEmpty() ? 4 : (has_mix() || reactivity.lane() ? 3 : 2);
        for (const Clip &c : clips) {
            auto edit = c.effects_json(base);
            edit["source"] = c.source;
            edit["in"] = c.in;
            edit["out"] = c.out;
            edit["mute"] = c.mute;
            c.timing.write(edit);
            if (edit.contains("dream"))
                version = std::max(5, version);
            if (edit.contains("keyframes"))
                version = std::max(6, version);
            const auto &t = c.transition;
            if (t.frames) {
                version = std::max(7, version);
                edit["transition"] = QJsonObject{{"type", t.type}, {"frames", t.frames}, {"vulkan", t.vulkan}};
            }
            if (!c.morph_shaders.isEmpty() || c.animation.curves.contains("morph"))
                version = 8;
            edits.append(edit);
        }
        if (has_video_tracks())
            version = 9;
        if (!adjustments.isEmpty())
            version = 10;
        if (std::any_of(clips.cbegin(), clips.cend(), [](const Clip &c) { return c.mask.active(); }) ||
            std::any_of(adjustments.cbegin(), adjustments.cend(), [](const Adjustment &a) { return a.effects.mask.active(); }) ||
            std::any_of(video_clips.cbegin(), video_clips.cend(), [](const VideoClip &c) { return c.mask.active() || c.source_alpha; }))
            version = 11;
        if (!marks.isEmpty())
            version = 12;
        const auto retimed = [](const auto &clip) { return clip.timing.active(); };
        if (std::any_of(clips.cbegin(), clips.cend(), retimed) || std::any_of(video_clips.cbegin(), video_clips.cend(), retimed))
            version = 13;
        if (std::any_of(media.cbegin(), media.cend(), [](const Media &m) { return m.image; }) ||
            std::any_of(clips.cbegin(), clips.cend(), [](const Clip &c) { return c.timing.hold; }))
            version = 14;
        const auto &r = reactivity;
        const QJsonObject reaction{{"source", r.source}, {"file", relative(r.file)}, {"sensitivity", r.sensitivity}, {"warm_rate", r.warm_rate}, {"buffers", r.buffers}, {"audio_time", r.audio_time}, {"loop", r.loop}, {"soundtrack", r.soundtrack}};
        QJsonObject object{{"format", "acmxvk-timeline"}, {"version", version}, {"fps", fps}, {"width", size.width()}, {"height", size.height()}, {"library", relative(library)}, {"media", files}, {"clips", edits}, {"output", output.json()}, {"processing", processing.json()}, {"reactivity", reaction}};
        if (version >= 3) {
            QJsonArray tracks;
            for (const auto &c : audio_clips)
                tracks.append(QJsonObject{{"file", relative(c.path)}, {"lane", c.lane}, {"start", c.start}, {"in", c.in}, {"out", c.out}, {"gain", c.gain}, {"fade_in", c.fade_in}, {"fade_out", c.fade_out}, {"mute", c.mute}});
            object["audio_clips"] = tracks;
            object["source_gain"] = source_gain;
        }
        if (version >= 4) {
            QJsonArray frames;
            for (int marker : beat_markers)
                frames.append(marker);
            object["beat_markers"] = frames;
            object["peak_markers"] = peak_markers;
        }
        if (version >= 9)
            write_video(object);
        if (version >= 10) {
            QJsonArray layers;
            for (const auto &layer : adjustments) {
                const auto &c = layer.effects;
                layers.append(QJsonObject{{"in", c.in}, {"out", c.out}, {"opacity", layer.opacity}, {"enabled", layer.enabled}, {"effects", c.effects_json(base)}});
            }
            object["adjustments"] = layers;
        }
        if (version >= 12) {
            QJsonArray entries;
            for (const auto &mark : marks) {
                QJsonObject item{{"name", mark.name}, {"first", mark.first}};
                if (mark.region())
                    item["end"] = mark.end;
                entries.append(item);
            }
            object["marks"] = entries;
        }
        return object;
    }

    QString load(const QString &path, Project &result, const ResolveMedia &resolve) {
        QFile file(path);
        if (!file.open(QIODevice::ReadOnly))
            return file.errorString();
        const auto obj = QJsonDocument::fromJson(file.readAll()).object();
        const int version = obj["version"].toInt();
        if (obj["format"] != "acmxvk-timeline" || version < 1 || version > 14 || !obj["media"].isArray() || !obj["clips"].isArray())
            return "Expected an ACMXVK timeline project (versions 1 through 14).";
        const QDir base = QFileInfo(path).absoluteDir();
        Project p;
        if (version >= 2) {
            const auto error = p.read_properties(obj);
            if (!error.isEmpty())
                return error;
            if (obj.contains("reactivity")) {
                const auto audio = obj["reactivity"].toObject();
                auto &r = p.reactivity;
                r.source = audio["source"].toString();
                r.file = file_path(base, audio["file"].toString());
                r.sensitivity = audio["sensitivity"].toDouble();
                r.warm_rate = audio["warm_rate"].toDouble(-1);
                r.buffers = audio["buffers"].toInt(-1);
                r.audio_time = audio["audio_time"].toBool();
                r.loop = audio["loop"].toBool();
                r.soundtrack = audio["soundtrack"].toBool();
                const auto issue = r.validate();
                if (!issue.isEmpty())
                    return issue;
            }
        }
        p.library = file_path(base, obj["library"].toString());
        p.fps = obj["fps"].toInt();
        p.size = QSize(obj["width"].toInt(), obj["height"].toInt());
        if (p.fps < 1 || p.fps > 60 || 48000 % p.fps || p.size.width() < 16 || p.size.height() < 16 || p.size.width() > 8192 || p.size.height() > 8192 || p.size.width() % 2 || p.size.height() % 2)
            return "Invalid project resolution or frame rate.";
        if (version >= 3) {
            if (!obj["audio_clips"].isArray())
                return "Expected an audio clip list.";
            p.source_gain = obj["source_gain"].toInt(-1);
            for (const auto &value : obj["audio_clips"].toArray()) {
                const auto entry = value.toObject();
                AudioClip c;
                c.path = file_path(base, entry["file"].toString());
                c.lane = entry["lane"].toInt();
                c.start = entry["start"].toInt(-1);
                c.in = entry["in"].toInt(-1);
                c.out = entry["out"].toInt(-1);
                c.gain = entry["gain"].toInt(-1);
                c.fade_in = entry["fade_in"].toInt(-1);
                c.fade_out = entry["fade_out"].toInt(-1);
                c.mute = entry["mute"].toBool();
                p.audio_clips.append(c);
            }
            const auto issue = p.validate_audio();
            if (!issue.isEmpty())
                return issue;
        }
        for (const auto &entry : obj["media"].toArray()) {
            const bool image = version >= 14 && entry.isObject();
            const auto source = file_path(base, image ? entry.toObject()["image"].toString() : entry.toString());
            if (source.isEmpty())
                return "Invalid media path.";
            p.media.append(Media{source});
            p.media.last().image = image;
        }
        if (version >= 9) {
            const auto error = p.read_video(obj);
            if (!error.isEmpty())
                return error;
        }
        if (version >= 10) {
            if (!obj["adjustments"].isArray())
                return "Expected a list of adjustment layers.";
            for (const auto &item : obj["adjustments"].toArray()) {
                const auto data = item.toObject();
                Adjustment layer;
                auto &c = layer.effects;
                c.in = data["in"].toInt(-1);
                c.out = data["out"].toInt(-1);
                if (c.in < 0 || c.out <= c.in || c.out > 86400 * p.fps || !data["enabled"].isBool())
                    return "Invalid adjustment range or visibility.";
                layer.enabled = data["enabled"].toBool();
                layer.opacity = data["opacity"].toInt(-1);
                const auto error = c.read_effects(data["effects"].toObject(), base);
                if (!error.isEmpty())
                    return "Adjustment layer: " + error;
                p.adjustments.append(layer);
            }
            if (const auto error = p.validate_adjustments(); !error.isEmpty())
                return error;
        }
        qint64 total = 0;
        for (const auto &entry : obj["clips"].toArray()) {
            QJsonObject edit = entry.toObject();
            Clip c;
            c.source = edit["source"].toInt(-1);
            c.in = edit["in"].toInt(-1);
            c.out = edit["out"].toInt(-1);
            if (c.source < 0 || c.source >= p.media.size() || c.in < 0 || c.out <= c.in || c.out > 86400 * p.fps)
                return QString("Invalid or unavailable source range for clip %1.").arg(p.clips.size() + 1);
            if (!c.timing.read(edit, version) || !c.frames())
                return "Invalid clip playback speed or source position.";
            if ((c.timing.hold && c.out != c.in + 1) || (p.media.at(c.source).image && (!c.timing.hold || c.in)))
                return "A freeze or still must reference one source frame.";
            if (version >= 7 && edit.contains("transition")) {
                const auto t = edit["transition"].toObject();
                c.transition = {t["type"].toString(), t["frames"].toInt(), t["vulkan"].toBool()};
                if (!t["vulkan"].isBool() || c.transition.frames < 2 || c.transition.frames >= c.frames())
                    return "Invalid transition settings.";
            }
            total += c.span();
            if (total > 86400 * p.fps)
                return "The sequence exceeds 24 hours.";
            c.mute = edit["mute"].toBool();
            if (version < 6)
                edit.remove("keyframes");
            if (version < 5)
                edit.remove("dream");
            const auto error = c.read_effects(edit, base);
            if (!error.isEmpty())
                return QString("Clip %1: ").arg(p.clips.size() + 1) + error;
            p.clips.append(c);
        }
        if (const auto issue = p.validate_transitions(); !issue.isEmpty())
            return issue;
        if (version >= 4) {
            if (!obj["beat_markers"].isArray() || !obj["peak_markers"].isBool())
                return "Invalid timeline marker data.";
            p.peak_markers = obj["peak_markers"].toBool();
            for (const auto &value : obj["beat_markers"].toArray()) {
                const int frame = value.toInt(-1);
                if (frame < 0 || frame >= total || (!p.beat_markers.isEmpty() && frame <= p.beat_markers.last()))
                    return "Timeline markers must be unique, ordered and inside the edit.";
                p.beat_markers.append(frame);
            }
        }
        if (version >= 12) {
            if (!obj["marks"].isArray())
                return "Expected a list of named markers and regions.";
            for (const auto &entry : obj["marks"].toArray()) {
                const auto item = entry.toObject();
                TimelineMark mark{item["name"].toString().trimmed(), item["first"].toInt(-1)};
                if (mark.name.isEmpty() || mark.name.size() > 120 || mark.first < 0 || mark.first >= total)
                    return "Invalid timeline marker name or position.";
                if (item.contains("end")) {
                    mark.end = item["end"].toInt(-1);
                    if (mark.end <= mark.first || mark.end > total)
                        return "A named region must contain at least one frame inside the timeline.";
                }
                p.marks.append(mark);
            }
        }
        // Resolve paths only after collecting every source range, including
        // overlays. The caller's current edit stays intact on failure.
        if (const auto issue = resolve_media(p, resolve); !issue.isEmpty())
            return issue;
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
        args << clip.dream.arguments(true);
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

    namespace {
        // A render checks many clips against one library. Load its metadata once.
        struct EffectAssets {
            QStringList available;
            QList<acmx2::CustomUniformDefinition> uniforms;
            bool loaded_uniforms = false;

            QString check(const Clip &clip, const QString &library, const Tools &tools) {
                const QString issue = validate_effects(clip);
                if (!issue.isEmpty())
                    return issue;
                if (!clip.dnn.isEmpty() && !QFileInfo(clip.model).isFile())
                    return "choose a DNN model or configuration file.";
                if (clip.dream.enabled && !tools.dream_available)
                    return "use ACMXVK built with WITH_DEEP_DREAM=ON or disable Deep Dream.";
                if (clip.dream.enabled && !QFileInfo(clip.dream.model_file).isFile())
                    return "Deep Dream model unavailable: " + clip.dream.model_file;
                if (clip.has_shaders() && available.isEmpty()) {
                    QString error;
                    if (!acmx2::load_shader_manifest(library, available, error))
                        return error;
                }
                const auto passes = clip.morphing() ? clip.shaders + clip.morph_shaders : clip.shaders;
                for (const auto &name : passes) {
                    if (!available.contains(name) || !QFileInfo(QDir(library).filePath(name)).isFile())
                        return "missing compiled shader " + name;
                }
                if (clip.has_shaders()) {
                    const auto &curves = clip.animation.curves;
                    for (auto it = curves.cbegin(); it != curves.cend(); ++it) {
                        if (!it.key().startsWith("uniform."))
                            continue;
                        QString error;
                        if (!loaded_uniforms && !acmx2::load_custom_uniforms(library, uniforms, error))
                            return error;
                        loaded_uniforms = true;
                        const QString name = it.key().mid(8);
                        const auto def = std::find_if(uniforms.cbegin(), uniforms.cend(), [&](const auto &u) { return u.name == name; });
                        if (def == uniforms.cend())
                            return "missing animated shader uniform " + name;
                        for (double value : it.value())
                            if (value < def->minimum || value > def->maximum)
                                return "keyframe outside the library range for " + name;
                    }
                }
                return {};
            }
        };
    } // namespace

    QString check_effect_assets(const Clip &clip, const QString &library, const Tools &tools) { return EffectAssets{}.check(clip, library, tools); }

    QString render(const Project &edit, const Tools &tools, const QString &destination, const std::atomic_bool &cancel, const Progress &progress, const ToolLog &log) {
        Project project = edit;
        if (project.clips.isEmpty())
            return "Add at least one clip to the timeline.";
        const Output &settings = project.output;
        const Processing &fx = project.processing;
        const Reactivity &reaction = project.reactivity;
        for (const auto &issue : {settings.validate(), fx.validate(), reaction.validate(), project.validate_audio(), project.validate_video(), project.validate_adjustments(), project.validate_transitions(true)})
            if (!issue.isEmpty())
                return issue;
        auto overlays = project.visible_video();
        for (const auto &c : overlays)
            if (!QFileInfo(project.media[c.source].path).isFile())
                return "Video overlay unavailable: " + project.media[c.source].path;
        if (reaction.external()) {
            const auto issue = check_audio_file(reaction.file);
            if (!issue.isEmpty())
                return issue;
        }
        if (QFileInfo(destination).suffix().toLower() != settings.container)
            return "The file extension must match the selected output container.";
        if (QFileInfo::exists(destination))
            return "Choose a new output filename. The destination already exists.";
        EffectAssets assets;
        bool any_audio = false;
        const bool mix = project.has_mix();
        for (const auto &c : project.audio_clips) {
            if (!c.overlaps(project.timeline_offset, project.timeline_offset + project.frames()))
                continue;
            if (!QFileInfo(c.path).isFile())
                return "Audio clip unavailable: " + c.path;
            any_audio |= settings.audio != "none" && !c.mute && c.gain > 0;
        }
        bool adjustment_shaders = false;
        const auto adjustments = project.active_adjustments();
        for (const auto &layer : adjustments) {
            const auto error = assets.check(layer.effects, project.library, tools);
            if (!error.isEmpty())
                return "Adjustment at " + timecode(layer.effects.in, project.fps) + ": " + error;
            adjustment_shaders |= layer.effects.has_shaders();
        }
        const bool source_reaction = adjustment_shaders && reaction.source == "video";
        bool any_shaders = adjustment_shaders;
        for (int i = 0; i < project.clips.size(); ++i) {
            const auto &clip = project.clips[i];
            const QString label = QString("Clip %1: ").arg(i + 1);
            if (clip.source < 0 || clip.source >= project.media.size() || !QFileInfo(project.media[clip.source].path).isFile())
                return label + "source video unavailable.";
            any_audio |= settings.audio != "none" && project.source_gain && !clip.mute && (reaction.replace_audio() || clip.linked_audio(project.media[clip.source]));
            any_shaders |= clip.has_shaders();
            const auto error = assets.check(clip, project.library, tools);
            if (!error.isEmpty())
                return label + error;
        }

        // Keep every intermediate private and on the output volume for an atomic final rename.
        QTemporaryDir scratch(QFileInfo(destination).absolutePath() + "/.acmxvk-render-XXXXXX");
        if (!scratch.isValid())
            return scratch.errorString();
        const QDir work(scratch.path());
        const int warning_frames = settings.warning ? 4 * project.fps : 0;
        const auto needs_engine = [&](int i) { return project.clips[i].primary_processed() || fx.mitigation || (i == 0 && settings.warning); };
        const auto blend = [](const Clip &c) { return c.processed() && c.animation.curves.contains("strength"); };
        const auto masked = [](const Clip &c) { return c.processed() && c.mask.active(); };
        const auto write = [&](const QString &name, const QByteArray &bytes) {
            QFile file(work.filePath(name));
            return file.open(QIODevice::WriteOnly) && file.write(bytes) == bytes.size() && file.flush();
        };
        const bool need_track = (reaction.external() && (any_shaders || (reaction.soundtrack && any_audio && !mix))) || (reaction.lane() && any_shaders);
        // Limit the number of simultaneous decoders and the FFmpeg command length.
        constexpr int batch_size = 8;
        const int batches = (overlays.size() + batch_size - 1) / batch_size;
        // Weight video passes by their frame counts. A short encoder test
        // or audio setup step must not look like half a long render.
        const int output_frames = project.frames() + warning_frames;
        qint64 rendered = 0, total = qint64(output_frames) * (1 + batches);
        const auto reverse_batch = [&](int source) {
            const auto size = project.media.at(source).size;
            const qint64 pixels = qint64(size.width()) * size.height();
            return qBound(1, int((96 * 1024 * 1024) / std::max<qint64>(1, pixels)), 30 * project.fps);
        };
        // Include all chunked reverse passes before reporting any progress.
        for (auto &clip : overlays) {
            if (!clip.timing.reverse)
                continue;
            const int first = std::max(0, project.timeline_offset - clip.start);
            const int end = std::min(clip.frames(), project.timeline_offset + project.frames() - clip.start);
            clip.timing.window(clip.in, clip.out, first, end, clip.out);
            clip.start += first;
            if (clip.out - clip.in > reverse_batch(clip.source))
                total += clip.out - clip.in;
        }
        const auto effect_passes = [&](const Clip &c) {
            return int(blend(c)) + int(masked(c)) + (c.morphing() ? 2 : 0);
        };
        for (int i = 0; i < project.clips.size(); ++i) {
            const auto &c = project.clips[i];
            const int intro = i == 0 ? warning_frames : 0;
            if (c.timing.reverse && c.out - c.in > reverse_batch(c.source))
                total += c.out - c.in;
            total += c.frames() + (c.frames() + intro) * (int(needs_engine(i)) + effect_passes(c));
            if (c.transition.frames || (i && project.clips[i - 1].transition.frames))
                total += c.span() + intro;
        }
        const auto replaces_picture = [&](const Adjustment &layer) {
            return !warning_frames && layer.opacity == 100 && layer.effects.frames() == project.frames();
        };
        for (const auto &layer : adjustments) {
            const auto &c = layer.effects;
            total += c.frames() * (1 + int(c.primary_processed() || fx.mitigation) + effect_passes(c));
            if (!replaces_picture(layer))
                total += output_frames;
        }
        const auto run = [&](const QString &program, const QStringList &args, const QString &label, int frames = 0) -> QString {
            if (cancel)
                return "Cancelled";
            const auto report = [&](int frame) {
                if (progress && total > 0)
                    progress(int((rendered + frame) * 100000 / total), 100000, label);
            };
            report(0);
            QElapsedTimer interval;
            interval.start();
            if (log)
                log(label + "\n" + tool_command(program, args));
            QProcess process;
            process.setWorkingDirectory(work.path());
            process.setProcessChannelMode(QProcess::MergedChannels);
            process.start(program, args);
            if (!process.waitForStarted())
                return label + " / " + program + ": " + process.errorString();
            QByteArray tail, pending;
            const bool dreaming = program == tools.acmxvk && args.contains("--dream-model");
            bool dream_failed = false;
            // Buffer partial lines across reads, including multibyte text. Both
            // FFmpeg and ACMXVK can use carriage returns for live progress.
            const auto drain = [&](bool finished) {
                const auto bytes = process.readAll();
                tail += bytes;
                // The live engine can continue without the effect after a frame error.
                // Never publish such a render, even if the process exits successfully.
                if (dreaming && tail.contains("acmxvk: Deep Dream frame failed:"))
                    dream_failed = true;
                tail = tail.right(16384);
                if (!log)
                    return;
                pending += bytes;
                const auto end = finished || pending.size() > 65536 ? pending.size() : std::max(pending.lastIndexOf('\r'), pending.lastIndexOf('\n')) + 1;
                if (!end)
                    return;
                QString text = QString::fromLocal8Bit(pending.left(end));
                pending.remove(0, end);
                text.replace("\r\n", "\n").replace('\r', '\n');
                if (frames && !finished && interval.elapsed() >= 250) {
                    // Both tools stream frame counters, often several per read.
                    static const QRegularExpression counter(QStringLiteral(R"((?:^|\n)(?:frame=\s*|acmxvk: \[[^\]]+\] Frame )(\d+))"));
                    auto matches = counter.globalMatch(text);
                    int current = 0;
                    while (matches.hasNext())
                        current = matches.next().captured(1).toInt();
                    if (current > 0)
                        report(std::min(frames - 1, current));
                    interval.restart();
                }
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
                if (dream_failed && process.state() != QProcess::NotRunning) {
                    process.kill();
                    process.waitForFinished();
                    break;
                }
            }
            drain(true);
            if (cancel)
                return "Cancelled";
            if (dream_failed)
                return label + " / Deep Dream frame failed. Check the render log.";
            if (process.exitStatus() != QProcess::NormalExit || process.exitCode() != 0)
                return label + QString(" failed (exit %1)\n").arg(process.exitCode()) + QString::fromLocal8Bit(tail);
            rendered += frames;
            return {};
        };

        const QString fps = QString::number(project.fps);
        const QStringList ffmpeg_options{"-nostdin", "-hide_banner", "-v", log ? "info" : "error", "-xerror"};
        QByteArray videos, audio, analysis;
        // Check encoder availability, driver support and the muxer before processing a long edit.
        QStringList trial = ffmpeg_options;
        trial << "-f" << "lavfi" << "-i" << QString("color=s=%1x%2:r=%3").arg(project.size.width()).arg(project.size.height()).arg(fps);
        if (any_audio)
            trial << "-f" << "lavfi" << "-i" << "anullsrc=r=48000:cl=stereo";
        trial << "-t" << seconds(2, project.fps) << settings.arguments(any_audio) << "test." + settings.container;
        const QString test_error = run(tools.ffmpeg, trial, "Checking " + settings.encoder + " export settings");
        if (!test_error.isEmpty())
            return test_error;
        // FFmpeg's reverse buffers every decoded frame. For long cuts reverse
        // bounded source windows into lossless scratch media, then run the
        // speed filter, shader chain and transitions once across the joins.
        const auto reverse_source = [&](auto &clip, bool audio, bool alpha) -> QString {
            auto &timing = clip.timing;
            if (!timing.reverse)
                return {};
            auto media = project.media.at(clip.source);
            const int batch = reverse_batch(clip.source);
            const int length = clip.out - clip.in;
            if (length <= batch)
                return {};
            const int parts = (length + batch - 1) / batch;
            const QString prefix = "reverse" + QString::number(project.media.size());
            QByteArray list;
            QStringList files;
            for (int end = clip.out; end > clip.in;) {
                const int start = std::max(clip.in, end - batch);
                const int seek = std::max(0, start / project.fps - 1);
                const int skip = start - seek * project.fps;
                const QString file = prefix + "-" + QString::number(files.size()) + ".mkv";
                const ClipTiming backwards{100, true};
                auto args = ffmpeg_options;
                args << "-ss" << QString::number(seek) << "-i" << media.path << "-map" << "0:V:0"
                     << "-vf" << backwards.video_filter(skip, end - start, project.fps) << "-c:v" << "ffv1";
                if (alpha)
                    args << "-pix_fmt" << "yuva444p";
                if (audio && media.audio)
                    args << "-map" << "0:a:0" << "-af" << backwards.sound_filter(skip, end - start, project.fps) << "-ac" << "2" << "-c:a" << "pcm_s16le";
                args << file;
                const auto error = run(tools.ffmpeg, args, QString("Reversing source  /  %1 of %2").arg(files.size() + 1).arg(parts), end - start);
                if (!error.isEmpty())
                    return error;
                files << file;
                list += "file " + file.toLatin1() + "\nduration " + seconds(end - start, project.fps).toLatin1() + "\n";
                end = start;
            }
            if (!write(prefix + ".txt", list))
                return "Could not write the reverse clip list.";
            auto join = ffmpeg_options;
            join << "-f" << "concat" << "-i" << prefix + ".txt" << "-c" << "copy" << prefix + ".mkv";
            const auto error = run(tools.ffmpeg, join, "Joining reversed source");
            if (!error.isEmpty())
                return error;
            for (const auto &file : files)
                QFile::remove(work.filePath(file));
            media.path = work.filePath(prefix + ".mkv");
            media.seconds = double(length) / project.fps;
            media.audio = media.audio && audio;
            clip.source = project.media.size();
            project.media.append(media);
            clip.in = 0;
            clip.out = length;
            std::swap(timing.low, timing.high);
            timing.reverse = false;
            return {};
        };
        for (auto &clip : project.clips) {
            const auto error = reverse_source(clip, true, false);
            if (!error.isEmpty())
                return error;
        }
        for (auto &clip : overlays) {
            const auto error = reverse_source(clip, false, clip.source_alpha);
            if (!error.isEmpty())
                return error;
        }
        const auto audio_options = [&](const QString &stream, int skip, int length) { return QStringList{"-map", stream, "-af", audio_filter(skip, length, project.fps), "-ac", "2", "-c:a", "pcm_s16le"}; };
        // Decode once so looping and compressed-file seeking do not restart at
        // cuts. The WAV contains only the requested project or preview range.
        if (need_track) {
            QStringList track = ffmpeg_options;
            if (reaction.lane()) {
                track << mix_audio(project, 0, project.frames(), reaction.lane()) << "-c:a" << "pcm_s16le";
            } else {
                if (reaction.loop)
                    track << "-stream_loop" << "-1";
                track << "-i" << reaction.file << audio_options("0:a:0", project.timeline_offset, project.frames());
            }
            track << "-rf64" << "auto" << "reaction.wav";
            const auto issue = run(tools.ffmpeg, track, "Preparing audio reactivity  /  " + (reaction.lane() ? reaction.source.toUpper() : QFileInfo(reaction.file).fileName()));
            if (!issue.isEmpty())
                return issue;
        }
        // A layer runs as one continuous cut, preserving shader history across
        // the underlying edits. Both paths share keyframes, morphs and strength.
        const auto process_cut = [&](const Clip &c, const QString &input, const QString &id, const QString &label,
                                     bool react, bool warning, QString &video) -> QString {
            const QString output = "fx" + id + ".mkv";
            const int video_frames = c.frames() + (warning ? warning_frames : 0);
            const auto check_video = [&](const QString &path) -> QString {
                const auto check = acmx2::media::probe(work.filePath(path), false);
                const double duration = check.json["format"].toObject()["duration"].toString().toDouble();
                if (!check || qRound64(duration * project.fps) != video_frames)
                    return label + " / Unexpected frame duration in " + path + ". " + check.error;
                return {};
            };
            const auto process = [&](const Clip &branch, const QString &path, const QString &stage) -> QString {
                // --use-source-fps is a real-time playback clock that can discard late DNN frames.
                QStringList args{"--headless", "--constant-frame-rate", "--no-drop", "--mute-output", "--fps", fps, "--disable-counter", "-i", input, "-o", path, "--encode-codec", "ffv1"};
                args += effect_arguments(branch, project.library, tools.assets, fx);
                const bool reactive = react && !branch.shaders.isEmpty();
                if (reactive)
                    args += reaction.arguments();
                if (!c.animation.curves.isEmpty() || c.initial_time != 0) {
                    auto curves = c.animation.json();
                    // These two curves are applied after both shader chains.
                    curves.remove("strength");
                    curves.remove("morph");
                    if (!c.dream.enabled)
                        curves.remove("dream_strength");
                    if (!reactive)
                        curves.remove("sensitivity");
                    if (branch.shaders.isEmpty()) {
                        curves.remove("speed");
                        for (const auto &key : curves.keys())
                            if (key.startsWith("uniform."))
                                curves.remove(key);
                    }
                    if (!curves.isEmpty() || (!branch.shaders.isEmpty() && c.initial_time != 0)) {
                        const auto file = path + ".keys.json";
                        const QJsonObject data{{"curves", curves}, {"initial_time", c.initial_time}};
                        if (!write(file, QJsonDocument(data).toJson(QJsonDocument::Compact)))
                            return label + " / Cannot write keyframes.";
                        args << "--timeline-keyframes" << file;
                    }
                }
                if (warning)
                    args << "--photosensitivity-warning";
                const auto issue = run(tools.acmxvk, args, stage + "  /  " + label, video_frames);
                return issue.isEmpty() ? check_video(path) : issue;
            };
            const auto merge = [&](const QString &key, const QString &base, const QString &target, const QString &result) -> QString {
                // The strength mix has an unprocessed input without a warning
                // intro. Both morph inputs already include the same intro.
                const bool strength = key == "strength";
                // Six bytes describe a constant 2x2 YUV420 mask per frame. Scale
                // it in FFmpeg so even long curves need no command-line expressions.
                const auto &curve = c.animation.curves.constFind(key).value();
                const int intro = video_frames - c.frames();
                const int fade = strength && intro ? std::max(2, qRound(project.fps * 0.5)) : 0;
                QByteArray mask(video_frames * 6, char(255));
                for (int n = fade; n < c.frames(); ++n) {
                    if (cancel)
                        return "Cancelled";
                    std::fill_n(mask.data() + (n + intro) * 6, 6, char(qRound(255 * sample(curve, n))));
                }
                const QString matte = key + id + ".yuv";
                if (!write(matte, mask))
                    return label + " / Cannot write blend mask.";
                const QString pad = strength && intro ? QString("tpad=start=%1:start_mode=clone,").arg(intro) : QString();
                // Match integer frame timestamps on all inputs. Matroska's
                // millisecond time base otherwise selects the preceding mask.
                const QString filter = QString("[0:v]%1format=yuv420p,settb=1/%2,setpts=N[base];"
                                               "[1:v]format=yuv420p,settb=1/%2,setpts=N[fx];"
                                               "[2:v]scale=%3:%4:flags=neighbor,format=yuv420p,settb=1/%2,setpts=N[mask];"
                                               "[base][fx][mask]maskedmerge[out]").arg(pad, fps).arg(project.size.width()).arg(project.size.height());
                auto args = ffmpeg_options;
                args << "-i" << base << "-i" << target << "-f" << "rawvideo" << "-pix_fmt" << "yuv420p" << "-s" << "2x2" << "-framerate" << fps << "-i" << matte
                     << "-filter_complex" << filter << "-map" << "[out]" << "-frames:v" << QString::number(video_frames) << "-c:v" << "ffv1" << result;
                const auto stage = strength ? "Blending effect strength  /  " : "Morphing shader chains  /  ";
                const auto issue = run(tools.ffmpeg, args, stage + label, video_frames);
                return issue.isEmpty() ? check_video(result) : issue;
            };

            // Run independent histories from the same cut, with one soundtrack.
            // An empty A without other effects uses the original frames directly.
            video = c.primary_processed() || fx.mitigation || warning ? output : input;
            QString error = video == input ? check_video(input) : process(c, output, c.morphing() ? "Processing chain A" : "Processing");
            if (!error.isEmpty())
                return error;
            if (c.morphing()) {
                Clip branch = c;
                branch.shaders = c.morph_shaders;
                const auto second = "chainB" + id + ".mkv";
                error = process(branch, second, "Processing chain B");
                if (!error.isEmpty())
                    return error;
                const auto mixed = "morph" + id + ".mkv";
                error = merge("morph", video, second, mixed);
                if (!error.isEmpty())
                    return error;
                if (video != input)
                    QFile::remove(work.filePath(video));
                QFile::remove(work.filePath(second));
                video = mixed;
            }
            if (blend(c)) {
                const auto mixed = "blend" + id + ".mkv";
                error = merge("strength", input, video, mixed);
                if (!error.isEmpty())
                    return error;
                QFile::remove(work.filePath(video));
                video = mixed;
            }
            if (masked(c)) {
                // Restore the original outside the effect. Keep the warning card
                // and match its fade on both sides of the mask.
                auto restore = c.mask;
                restore.inverted = !restore.inverted;
                const auto matte = "mask" + id + ".yuv";
                const auto result = "masked" + id + ".mkv";
                if (!write(matte, restore.matte(project.size)))
                    return label + " / Cannot write effect mask.";
                const int intro = video_frames - c.frames();
                const auto clock = QString("format=yuv420p,settb=1/%1,setpts=N").arg(fps);
                QString filter;
                if (intro) {
                    const int fade = std::max(2, qRound(project.fps * 0.5));
                    filter = QString("[0:v]%1,split[fx][warning];[warning]trim=end_frame=1[card];"
                                     "[1:v]tpad=start=%2:start_mode=clone,%1[plain];"
                                     "[plain][card]blend=all_expr='B+(A-B)*clip((T*%3-%2+1)/%4,0,1)':enable='lt(t,(%2+%4)/%3)'[original];")
                                 .arg(clock).arg(intro).arg(fps).arg(fade);
                } else {
                    filter = QString("[0:v]%1[fx];[1:v]%1[original];").arg(clock);
                }
                filter += QString("[fx][original][2:v]maskedmerge=enable='gte(n,%1)'[out]").arg(intro);
                auto args = ffmpeg_options;
                args << "-i" << video << "-i" << input << RegionMask::input(matte, project.size, project.fps)
                     << "-filter_complex" << filter << "-map" << "[out]" << "-frames:v" << QString::number(video_frames) << "-c:v" << "ffv1" << result;
                error = run(tools.ffmpeg, args, "Masking effects  /  " + label, video_frames);
                if (error.isEmpty())
                    error = check_video(result);
                if (!error.isEmpty())
                    return error;
                QFile::remove(work.filePath(matte));
                QFile::remove(work.filePath(video));
                video = result;
            }
            if (video != input)
                QFile::remove(work.filePath(input));
            return {};
        };

        int timeline_frame = 0;
        QString previous;
        for (int i = 0; i < project.clips.size(); ++i) {
            const Clip &c = project.clips[i];
            const Media &m = project.media[c.source];
            const QString id = QString::number(i);
            const QString input = "cut" + id + ".mkv";
            const QString sound = "audio" + id + ".wav";
            const int video_frames = c.frames() + (i == 0 ? warning_frames : 0);
            const QString label = QString("Clip %1 of %2  /  %3").arg(i + 1).arg(project.clips.size()).arg(QFileInfo(m.path).fileName());
            QStringList prepare = ffmpeg_options;
            // Seek to a whole second before the cut and trim after resampling. This
            // preserves the frame on either side of a split between source timestamps.
            const int seek = std::max(0, c.in / project.fps - 1);
            const int skip = c.in - seek * project.fps;
            prepare << m.video_input(seek, project.fps);
            const bool react = c.has_shaders() && (need_track || (reaction.source == "video" && c.linked_audio(m)));
            const bool silent = c.mute || (!c.linked_audio(m) && !reaction.replace_audio());
            const bool use_track = (react && need_track) || (!mix && any_audio && !silent && reaction.replace_audio());
            if (use_track)
                prepare << "-ss" << seconds(timeline_frame, project.fps) << "-i" << "reaction.wav";
            if (!mix && any_audio && silent)
                prepare << "-f" << "lavfi" << "-i" << "anullsrc=r=48000:cl=stereo";
            // Normalize once at the project clock. Pad the fractional last frame at EOF.
            const QString vf = c.timing.video_filter(skip, c.out - c.in, project.fps) + "," + fx.scale_filter(project.size) + ",setsar=1,format=yuv420p";
            prepare << "-map" << "0:V:0" << "-vf" << vf << "-frames:v" << QString::number(c.frames()) << "-c:v" << "ffv1";
            // The engine's offline source-audio mode follows decoded video
            // timestamps. Its input is independent of the exported soundtrack.
            if (react && !need_track && c.timing.active())
                prepare << "-map" << "0:a:0" << "-af" << c.timing.sound_filter(skip, c.out - c.in, project.fps) << "-ac" << "2" << "-c:a" << "pcm_s16le";
            else if (react)
                prepare << audio_options(need_track ? "1:a:0" : "0:a:0", need_track ? 0 : skip, c.frames());
            prepare << input;
            if (any_audio && mix && c.span()) {
                auto args = ffmpeg_options;
                args << mix_audio(project, timeline_frame, c.span()) << "-c:a" << "pcm_s16le" << "-rf64" << "auto" << sound;
                const auto issue = run(tools.ffmpeg, args, "Mixing audio  /  " + label);
                if (!issue.isEmpty())
                    return issue;
            } else if (any_audio && !mix) {
                QString stream = reaction.replace_audio() ? "1:a:0" : "0:a:0";
                if (silent)
                    stream = use_track ? "2:a:0" : "1:a:0";
                prepare << audio_options(stream, silent || reaction.replace_audio() ? 0 : skip, c.frames()) << "-rf64" << "auto" << sound;
            }
            // A layer can cross several V1 clips. Build the source analysis
            // stream independently of export audio, including cuts and fades.
            if (source_reaction && c.span()) {
                const auto file = "analysis" + id + ".wav";
                auto args = ffmpeg_options;
                args << mix_audio(project, timeline_frame, c.span(), 1) << "-c:a" << "pcm_s16le" << "-rf64" << "auto" << file;
                const auto issue = run(tools.ffmpeg, args, "Preparing adjustment audio  /  " + label);
                if (!issue.isEmpty())
                    return issue;
                analysis += "file " + file.toLatin1() + "\n";
            }
            timeline_frame += c.span();
            QString error = run(tools.ffmpeg, prepare, "Preparing  /  " + label, c.frames());
            if (!error.isEmpty())
                return error;
            QString video;
            error = process_cut(c, input, id, label, react, i == 0 && settings.warning, video);
            if (!error.isEmpty())
                return error;
            // Keep the processed tail for the next boundary. A range that
            // starts inside a transition has no standalone first segment.
            const int length = video_frames - c.transition.frames;
            const auto outgoing = video;
            const bool incoming = i && project.clips[i - 1].transition.frames;
            if (length && (incoming || c.transition.frames)) {
                auto args = ffmpeg_options;
                QString stage = "Trimming overlap";
                if (incoming) {
                    const auto &left = project.clips[i - 1];
                    stage = left.transition.label();
                    args << transition_arguments(left.transition, project.fps, previous, left.span() + (i == 1 ? warning_frames : 0), video, length);
                } else {
                    args << "-i" << video << "-map" << "0:v" << "-c:v" << "copy";
                }
                video = "segment" + id + ".mkv";
                args << "-frames:v" << QString::number(length) << video;
                error = run(tools.ffmpeg, args, stage + "  /  " + label, length);
                if (!error.isEmpty()) {
                    if (incoming && project.clips[i - 1].transition.vulkan && !cancel)
                        return "Vulkan transition failed. Use FFmpeg with xfade_vulkan and a Vulkan device, or select CPU in Transitions.\n" + error;
                    return error;
                }
            }
            if (incoming)
                QFile::remove(work.filePath(previous));
            if (c.transition.frames)
                previous = outgoing;
            else if (outgoing != video)
                QFile::remove(work.filePath(outgoing));
            if (!length)
                continue;
            videos += "file " + video.toLatin1() + "\nduration " + seconds(length, project.fps).toLatin1() + "\n";
            // A range starting in a transition may have only the warning
            // card in segment zero. Its silence is added at the final mux.
            if (any_audio && c.span())
                audio += "file " + sound.toLatin1() + "\nduration " + seconds(c.span(), project.fps).toLatin1() + "\n";
        }
        if (!write("video.txt", videos) || (any_audio && !write("audio.txt", audio)) || (source_reaction && !write("analysis.txt", analysis)))
            return "Could not write the temporary edit lists. Check available disk space.";
        QStringList video_input{"-f", "concat", "-i", "video.txt"};
        QString composite;
        const auto use_composite = [&](const QString &path) {
            if (!composite.isEmpty())
                QFile::remove(work.filePath(composite));
            composite = path;
            video_input = QStringList{"-i", path};
        };
        for (int k = 0; k < overlays.size(); k += batch_size) {
            const auto path = QString("layers%1.mkv").arg(k);
            const auto batch = overlays.mid(k, batch_size);
            for (int j = 0; j < batch.size(); ++j) {
                const auto &mask = batch[j].mask;
                if (mask.active() && !write(QString("overlay%1.yuv").arg(j + 1), mask.matte(project.size)))
                    return "Cannot write video mask.";
            }
            const auto args = ffmpeg_options + video_input + project.composite_arguments(batch, warning_frames) + QStringList{path};
            const auto issue = run(tools.ffmpeg, args, QString("Compositing video tracks %1 / %2").arg(k / batch_size + 1).arg(batches), output_frames);
            if (!issue.isEmpty())
                return issue;
            use_composite(path);
        }
        for (int i = 0; i < adjustments.size(); ++i) {
            const auto &layer = adjustments[i];
            const auto &c = layer.effects;
            const int start = c.in - project.timeline_offset;
            const int offset = start + warning_frames;
            const QString id = "adjust" + QString::number(i);
            const auto input = id + ".mkv";
            const auto label = QString("Adjustment %1 / %2").arg(i + 1).arg(adjustments.size());
            const bool react = c.has_shaders() && (need_track || source_reaction);
            auto prepare = ffmpeg_options + video_input;
            if (react) {
                if (source_reaction)
                    prepare << "-f" << "concat" << "-i" << "analysis.txt";
                else
                    prepare << "-i" << "reaction.wav";
                prepare << audio_options("1:a:0", start, c.frames());
            }
            prepare << "-map" << "0:v" << "-vf" << QString("trim=start_frame=%1:end_frame=%2,settb=1/%3,setpts=N,format=yuv420p").arg(offset).arg(offset + c.frames()).arg(fps)
                    << "-r" << fps << "-c:v" << "ffv1" << input;
            auto issue = run(tools.ffmpeg, prepare, "Preparing  /  " + label, c.frames());
            if (!issue.isEmpty())
                return issue;
            QString processed;
            issue = process_cut(c, input, id, label, react, false, processed);
            if (!issue.isEmpty())
                return issue;
            if (replaces_picture(layer)) {
                use_composite(processed);
                continue;
            }

            // Use the original composite as the clock. Frames outside the
            // layer (including any warning intro) pass through unchanged.
            const auto path = id + "-composite.mkv";
            const auto filter = QString("[0:v]format=yuv420p,settb=1/%1,setpts=N[base];"
                                        "[1:v]format=yuv420p,settb=1/%1,setpts=N+%2[fx];"
                                        "[base][fx]blend=all_mode=normal:all_opacity=%3:eof_action=pass:repeatlast=0[out]")
                                    .arg(fps).arg(offset).arg((100 - layer.opacity) / 100.0);
            auto args = ffmpeg_options + video_input;
            args << "-i" << processed << "-filter_complex" << filter << "-map" << "[out]" << "-an" << "-r" << fps << "-c:v" << "ffv1" << path;
            issue = run(tools.ffmpeg, args, "Compositing  /  " + label, output_frames);
            if (!issue.isEmpty())
                return issue;
            QFile::remove(work.filePath(processed));
            use_composite(path);
        }
        QStringList encode = ffmpeg_options;
        const QString result = "result." + settings.container;
        encode << "-progress" << "frames.txt" << video_input;
        if (any_audio)
            encode << "-f" << "concat" << "-i" << "audio.txt";
        encode << "-map" << "0:v";
        if (any_audio)
            encode << "-map" << "1:a" << "-af" << (settings.warning ? "asetpts=N/SR/TB,adelay=4000:all=1" : "asetpts=N/SR/TB");
        QString video_filter = "setpts=N/(" + fps + "*TB)";
        if (fx.flip)
            video_filter += settings.warning ? ",vflip=enable='gte(t,4)'" : ",vflip";
        encode << "-vf" << video_filter << "-r" << fps << settings.arguments(any_audio) << result;
        const QString error = run(tools.ffmpeg, encode, "Encoding " + settings.encoder + " / " + settings.container.toUpper(), output_frames);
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
        if (progress)
            progress(100000, 100000, "Render complete");
        return {};
    }
} // namespace acmxvk::timeline
