#pragma once

#include <QJsonObject>
#include <QSize>
#include <QStringList>
#include <QVector>
#include <atomic>
#include <functional>

namespace acmxvk::timeline {

    struct Media {
        QString path;
        double seconds = 0;
        bool audio = false;
        QSize size;
    };

    // In and out are project-frame boundaries. Out is excluded.
    struct Clip {
        int source = 0;
        int in = 0;
        int out = 0;
        QStringList shaders;
        QString dnn;
        QString model;
        QString gpu;
        bool history = false;
        bool mute = false;
        int frames() const { return out - in; }
        bool processed() const { return !shaders.isEmpty() || !dnn.isEmpty() || !gpu.isEmpty(); }
    };

    struct Output {
        QString container = "mp4";
        QString encoder = "libx264";
        QString rate = "quality";
        int quality = 18;
        QString bitrate = "15M";
        QString preset;
        QString tune;
        QString pixel = "yuv420p";
        int key_interval = 0;
        QString parameters;
        QString audio = "aac";
        int audio_kbps = 192;
        bool warning = false;

        QJsonObject json() const;
        QString validate() const;
        QStringList arguments(bool include_audio) const;
    };

    struct Processing {
        QString history = "clip";
        int layers = 8;
        int delay = 1;
        bool array = false;
        int cuda_device = -1;
        int gpu_buffer = 10;
        double speed = 1.0;
        QString fit = "fit";
        int rotation = 0;
        bool flip = false;
        bool mitigation = false;
        double strength = 0.45;

        QJsonObject json() const;
        QString validate() const;
        QString scale_filter(QSize size) const;
    };

    QStringList video_encoders(const QString &container);
    QStringList audio_encoders(const QString &container);
    QStringList rate_modes(const QString &encoder);
    QStringList pixel_formats(const QString &encoder);
    QStringList encoder_parameters();

    struct Reactivity {
        QString source = "off";
        QString file;
        double sensitivity = 1.0;
        double warm_rate = 0.0;
        int buffers = 0;
        bool audio_time = false;
        bool loop = false;
        bool soundtrack = false;

        bool external() const { return source == "file"; }
        bool replace_audio() const { return external() && soundtrack; }
        QString validate() const;
        QStringList arguments() const;
    };

    struct Project {
        QVector<Media> media;
        QVector<Clip> clips;
        QString library;
        int fps = 30;
        QSize size{1280, 720};
        Output output;
        Processing processing;
        Reactivity reactivity;
        int timeline_offset = 0; // Original start frame of a preview cut.
        QString read_properties(const QJsonObject &object);
        int source_frames(int index) const;
        int start(int index) const;
        int frames() const { return start(clips.size()); }
        int at(int frame) const;
        bool split(int frame);
        bool change_fps(int rate);
        Project range(int first, int count) const;
        QJsonObject json(const QString &directory) const;
    };

    struct Tools {
        QString acmxvk;
        QString assets;
        QString ffmpeg;
    };

    QString timecode(int frame, int fps);
    QString read_media(const QString &path, Media &result);
    QString check_audio_file(const QString &path);
    QString audio_filter(int skip, int length, int fps);
    QString load(const QString &path, Project &result);
    QStringList effect_arguments(const Clip &clip, const QString &library, const QString &assets, const Processing &processing = {});
    using Progress = std::function<void(int, int, const QString &)>;
    using ToolLog = std::function<void(const QString &)>;
    QString tool_command(const QString &program, const QStringList &arguments);
    // Blocking worker. The destination is published only after the final mux succeeds.
    QString render(const Project &project, const Tools &tools, const QString &destination, const std::atomic_bool &cancel, const Progress &progress, const ToolLog &log = {});
} // namespace acmxvk::timeline
