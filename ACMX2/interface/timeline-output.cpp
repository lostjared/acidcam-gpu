#include "timeline.hpp"
#include <QRegularExpression>
#include <cmath>

namespace acmxvk::timeline {
    QStringList video_encoders(const QString &container) {
        const QStringList av1{"libsvtav1", "libaom-av1", "av1_nvenc", "av1_qsv", "av1_amf"};
        if (container == "webm")
            return QStringList{"libvpx-vp9"} + av1;
        QStringList encoders{"libx264", "libx265", "h264_nvenc", "hevc_nvenc", "h264_qsv", "hevc_qsv", "h264_amf", "hevc_amf", "h264_videotoolbox", "hevc_videotoolbox", "mpeg4"};
        if (container == "mkv")
            return encoders + av1 + QStringList{"libvpx-vp9", "ffv1", "prores_ks"};
        if (container == "mov")
            return encoders + QStringList{"prores_ks"};
        if (container == "mp4")
            return encoders + av1;
        return {};
    }

    QStringList audio_encoders(const QString &container) {
        if (container == "webm")
            return {"libopus", "libvorbis", "none"};
        QStringList names{"aac", "alac", "libmp3lame"};
        if (container == "mkv")
            names << "flac" << "libopus" << "libvorbis";
        if (container == "mkv" || container == "mov")
            names << "pcm_s16le" << "pcm_s24le";
        return names << "none";
    }

    QStringList rate_modes(const QString &encoder) {
        if (encoder == "ffv1" || encoder == "prores_ks")
            return {"default"};
        if (encoder == "libx264" || encoder == "libx265" || encoder == "libsvtav1" || encoder == "libaom-av1" || encoder == "libvpx-vp9" || encoder.endsWith("_nvenc"))
            return {"quality", "bitrate", "default"};
        return {"bitrate", "default"};
    }

    QStringList pixel_formats(const QString &encoder) {
        if (encoder == "prores_ks")
            return {"yuv422p10le", "yuv444p10le"};
        if (encoder == "mpeg4")
            return {"yuv420p"};
        if (encoder.startsWith("h264_"))
            return {"yuv420p", "nv12"};
        if (encoder.contains('_'))
            return {"yuv420p", "nv12", "p010le"};
        if (encoder == "libsvtav1")
            return {"yuv420p", "yuv420p10le"};
        return {"yuv420p", "yuv422p", "yuv444p", "yuv420p10le", "yuv422p10le", "yuv444p10le"};
    }

    // Only allow encoder controls. A project file must never supply another
    // input, output, filter graph or external resource to the FFmpeg command.
    QStringList encoder_parameters() { return {"-profile:v", "-level:v", "-bf", "-refs", "-threads:v", "-maxrate", "-bufsize", "-minrate", "-rc-lookahead", "-spatial-aq", "-temporal-aq", "-aq-strength", "-aq-mode", "-b_ref_mode", "-multipass", "-coder", "-slices", "-slicecrc", "-compression_level", "-cpu-used", "-row-mt", "-tiles", "-tile-columns", "-tile-rows", "-deadline", "-vendor"}; }

    QJsonObject Output::json() const { return {{"container", container}, {"encoder", encoder}, {"rate", rate}, {"quality", quality}, {"bitrate", bitrate}, {"preset", preset}, {"tune", tune}, {"pixel", pixel}, {"key_interval", key_interval}, {"parameters", parameters}, {"audio", audio}, {"audio_kbps", audio_kbps}, {"warning", warning}}; }

    QJsonObject Processing::json() const { return {{"history", history}, {"layers", layers}, {"delay", delay}, {"array", array}, {"cuda_device", cuda_device}, {"gpu_buffer", gpu_buffer}, {"speed", speed}, {"fit", fit}, {"rotation", rotation}, {"flip", flip}, {"mitigation", mitigation}, {"strength", strength}}; }

    QString Project::read_properties(const QJsonObject &object) {
        const auto out = object["output"].toObject();
        Output o;
        o.container = out["container"].toString();
        o.encoder = out["encoder"].toString();
        o.rate = out["rate"].toString();
        o.quality = out["quality"].toInt();
        o.bitrate = out["bitrate"].toString();
        o.preset = out["preset"].toString();
        o.tune = out["tune"].toString();
        o.pixel = out["pixel"].toString();
        o.key_interval = out["key_interval"].toInt();
        o.parameters = out["parameters"].toString();
        o.audio = out["audio"].toString();
        o.audio_kbps = out["audio_kbps"].toInt();
        o.warning = out["warning"].toBool();
        if (o.json() != out)
            return "Invalid or incomplete timeline properties.";
        if (const auto issue = o.validate(); !issue.isEmpty())
            return issue;
        if (const auto issue = processing.read(object["processing"].toObject()); !issue.isEmpty())
            return issue;
        output = o;
        return {};
    }

    QString Processing::read(const QJsonObject &settings) {
        Processing p;
        p.history = settings["history"].toString();
        p.layers = settings["layers"].toInt();
        p.delay = settings["delay"].toInt();
        p.array = settings["array"].toBool();
        p.cuda_device = settings["cuda_device"].toInt();
        p.gpu_buffer = settings["gpu_buffer"].toInt();
        p.speed = settings["speed"].toDouble();
        p.fit = settings["fit"].toString();
        p.rotation = settings["rotation"].toInt();
        p.flip = settings["flip"].toBool();
        p.mitigation = settings["mitigation"].toBool();
        p.strength = settings["strength"].toDouble();
        if (p.json() != settings)
            return "Invalid or incomplete timeline properties.";
        if (const auto error = p.validate(); !error.isEmpty())
            return error;
        *this = p;
        return {};
    }

    QString Output::validate() const {
        if (!video_encoders(container).contains(encoder) || !audio_encoders(container).contains(audio))
            return "Choose video and audio encoders supported by this container.";
        if (!rate_modes(encoder).contains(rate) || !pixel_formats(encoder).contains(pixel))
            return "Unsupported rate mode or pixel format.";
        if (quality < 0 || quality > 51 || key_interval < 0 || key_interval > 10000 || audio_kbps < 32 || audio_kbps > 320)
            return "Invalid quality, keyframe interval or audio bitrate.";
        static const QRegularExpression bits("^[1-9][0-9]{0,11}([.][0-9]{1,3})?[kKmMgG]?$");
        if (!bits.match(bitrate).hasMatch())
            return "Use a positive target bitrate such as 15M or 8000K.";
        static const QRegularExpression token("^[A-Za-z0-9_.,+][A-Za-z0-9_.,+-]{0,63}$");
        if ((!preset.isEmpty() && !token.match(preset).hasMatch()) || (!tune.isEmpty() && !token.match(tune).hasMatch()))
            return "Invalid preset or tune.";
        const auto args = parameters.simplified().split(' ', Qt::SkipEmptyParts);
        if (args.size() % 2 || args.size() > 64)
            return "Enter encoder parameters as option and value pairs, for example -bf 2.";
        for (int i = 0; i < args.size(); i += 2)
            if (!encoder_parameters().contains(args[i]) || !token.match(args[i + 1]).hasMatch())
                return "Unsupported parameter or value for " + args[i] + ". See Encoder options.";
        return {};
    }

    QString Processing::validate() const {
        if (!QStringList{"clip", "all", "off"}.contains(history) || layers < 1 || layers > 64 || delay < 0 || delay > 1000000)
            return "Invalid texture history settings.";
        if (cuda_device < -1 || cuda_device > 255 || gpu_buffer < 4 || gpu_buffer > 32 || !std::isfinite(speed) || std::abs(speed) > 100)
            return "Invalid CUDA or shader time settings.";
        if (!QStringList{"fit", "fill", "stretch"}.contains(fit) || rotation < 0 || rotation > 270 || rotation % 90 || !std::isfinite(strength) || strength < 0 || strength > 1)
            return "Invalid picture settings.";
        return {};
    }

    QString Processing::scale_filter(QSize size) const {
        QStringList filters;
        if (rotation == 90)
            filters << "transpose=clock";
        if (rotation == 180)
            filters << "hflip" << "vflip";
        if (rotation == 270)
            filters << "transpose=cclock";
        const QString wh = QString("%1:%2").arg(size.width()).arg(size.height());
        if (fit == "stretch")
            filters << "scale=" + wh;
        else if (fit == "fill")
            filters << "scale=" + wh + ":force_original_aspect_ratio=increase:force_divisible_by=2" << "crop=" + wh;
        else
            filters << "scale=" + wh + ":force_original_aspect_ratio=decrease:force_divisible_by=2" << "pad=" + wh + ":(ow-iw)/2:(oh-ih)/2";
        return filters.join(',');
    }

    QStringList Output::arguments(bool include_audio) const {
        QStringList args{"-c:v", encoder, "-pix_fmt", pixel};
        if (rate == "bitrate") {
            args << "-b:v" << bitrate.toUpper();
        } else if (rate == "quality") {
            if (encoder.endsWith("_nvenc"))
                args << "-rc" << "vbr" << "-b:v" << "0" << "-cq" << QString::number(quality);
            else {
                args << "-crf" << QString::number(quality);
                if (encoder == "libvpx-vp9" || encoder == "libaom-av1")
                    args << "-b:v" << "0";
            }
        }
        if (!preset.isEmpty())
            args << "-preset" << preset;
        if (!tune.isEmpty())
            args << "-tune" << tune;
        if (key_interval > 0)
            args << "-g" << QString::number(key_interval);
        args += parameters.simplified().split(' ', Qt::SkipEmptyParts);
        if (include_audio && audio != "none") {
            args << "-c:a" << audio;
            if (audio == "aac" || audio.startsWith("lib"))
                args << "-b:a" << QString::number(audio_kbps) + "k";
        }
        if (container == "mp4" || container == "mov")
            args << "-movflags" << "+faststart";
        return args;
    }
} // namespace acmxvk::timeline
