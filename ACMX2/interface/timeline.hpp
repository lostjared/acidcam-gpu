#pragma once

#include "deep-dream-configuration.hpp"
#include <QJsonObject>
#include <QMap>
#include <QSize>
#include <QStringList>
#include <QVector>
#include <array>
#include <atomic>
#include <functional>

class QDir;

namespace acmxvk::timeline {

    struct Media {
        QString path;
        double seconds = 0;
        bool audio = false;
        QSize size;
        bool image = false;
        QStringList video_input(int seek, int fps) const;
    };

    // Key times are zero-based frames relative to the clip's in point.
    using Curve = QMap<int, double>;
    double sample(const Curve &curve, int frame);
    struct Keyframes {
        QMap<QString, Curve> curves;
        int count() const;
        QJsonObject json() const;
        bool read(const QJsonObject &data, int frames);
        Keyframes slice(int first, int frames) const;
        Keyframes retime(double factor, int frames) const;
        double elapsed(int frame, double speed, int fps) const;
    };

    // The outgoing tail overlaps the next clip's head. A partial preview
    // retains the original duration and phase of the overlap.
    struct Transition {
        QString type;
        int frames = 0;
        bool vulkan = false;
        int offset = 0;
        int original = 0;
        int duration() const { return original ? original : frames; }
        QString label() const;
    };
    const QList<QPair<QString, QString>> &transition_types();
    QStringList transition_arguments(const Transition &transition, int fps, const QString &previous, int start, const QString &current, int length);

    // Bounds are in thousandths of the fitted picture. Feather is a percentage
    // of the smaller radius and softens the edge towards the inside.
    struct RegionMask {
        QString shape;
        int x = 200, y = 200, width = 600, height = 600;
        int feather = 0;
        bool inverted = false;
        bool active() const { return !shape.isEmpty(); }
        bool valid() const;
        QJsonObject json() const;
        bool read(const QJsonValue &value);
        QByteArray matte(QSize size) const;
        static QStringList input(const QString &file, QSize size, int fps);
    };

    // A split at a fractional speed can land between two source frames.
    // Store the inset from each source edge in hundredths of a frame.
    struct ClipTiming {
        int percent = 100;
        bool reverse = false;
        int low = 0, high = 0;
        int hold = 0; // Timeline frames to display a single source frame.
        bool active() const { return hold || percent != 100 || reverse || low || high; }
        int frames(int in, int out) const;
        int source_frame(int in, int out, int local) const;
        int extension(int in, int out, int limit, bool left) const;
        void window(int &in, int &out, int first, int end, int limit);
        bool change_fps(int &in, int &out, int from, int to, int old_limit, int new_limit);
        QString label() const;
        void write(QJsonObject &object) const;
        bool read(const QJsonObject &object, int version);
        QString video_filter(int skip, int source_frames, int fps) const;
        QString sound_filter(int skip, int source_frames, int fps) const;
    };

    // In and out are source-frame boundaries at project fps. Out is excluded.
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
        DeepDreamConfiguration dream;
        Keyframes animation;
        double initial_time = 0; // Shader clock at the start of a preview cut.
        Transition transition;
        QStringList morph_shaders;
        RegionMask mask;
        ClipTiming timing;
        int frames() const { return timing.frames(in, out); }
        int source_frame(int local) const { return timing.source_frame(in, out, local); }
        int span() const { return frames() - transition.frames; } // Until the next clip starts.
        bool linked_audio(const Media &media) const { return !timing.hold && media.audio; }
        void trim(int first, int end);
        void retime(int percent, bool reverse);
        bool morphing() const { return !morph_shaders.isEmpty() && animation.curves.contains("morph"); }
        bool has_shaders() const { return !shaders.isEmpty() || morphing(); }
        bool primary_processed() const { return dream.enabled || !shaders.isEmpty() || !dnn.isEmpty() || !gpu.isEmpty(); }
        bool processed() const { return primary_processed() || morphing(); }
        QJsonObject effects_json(const QDir &base) const;
        QString read_effects(const QJsonObject &object, const QDir &base);
        void copy_effects(const Clip &source_clip, bool replace_keys = true);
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
        QString read(const QJsonObject &settings);
        QString validate() const;
        QString scale_filter(QSize size) const;
    };

    QStringList video_encoders(const QString &container);
    QStringList audio_encoders(const QString &container);
    QStringList rate_modes(const QString &encoder);
    QStringList pixel_formats(const QString &encoder);
    QStringList encoder_parameters();

    // Adjustment effects use project-frame in/out points. Their input is the
    // composite below them, so the clip's source and transition are unused.
    struct Adjustment {
        Clip effects;
        int opacity = 100;
        bool enabled = true;
        bool active() const { return enabled && opacity > 0 && effects.processed(); }
        bool overlaps(int first, int end) const { return effects.in < end && effects.out > first; }
    };

    struct VideoClip {
        int source = 0;
        int lane = 2;
        int start = 0;
        int in = 0;
        int out = 0;
        RegionMask mask;
        bool source_alpha = false;
        ClipTiming timing;
        int frames() const { return timing.frames(in, out); }
        int source_frame(int local) const { return timing.source_frame(in, out, local); }
        int end() const { return start + frames(); }
        bool overlaps(int first, int last) const { return start < last && end() > first; }
    };

    struct VideoTrack {
        int opacity = 100;
        QString blend = "normal";
        bool visible = true;
        bool active() const { return visible && opacity > 0; }
    };
    const QStringList &blend_modes();

    struct AudioClip {
        QString path;
        int lane = 2;
        int start = 0;
        int in = 0;
        int out = 0;
        int gain = 100;
        int fade_in = 0;
        int fade_out = 0;
        bool mute = false;
        double seconds = 0; // Probed from the file when added or reopened.
        int frames() const { return out - in; }
        int end() const { return start + frames(); }
        bool overlaps(int first, int last) const { return start < last && end() > first; }
    };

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
        int lane() const { return source == "a2" ? 2 : source == "a3" ? 3 : 0; }
        bool replace_audio() const { return external() && soundtrack; }
        QString validate() const;
        QStringList arguments() const;
    };

    // Timeline positions are independent of source clips. Regions use an
    // exclusive end, so a one-frame range is distinct from a point marker.
    struct TimelineMark {
        QString name;
        int first = 0;
        int end = -1;
        bool region() const { return end >= 0; }
        bool operator==(const TimelineMark &other) const {
            return name == other.name && first == other.first && end == other.end;
        }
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
        // V2 and V3 stay anchored to project time, like A2 and A3.
        QVector<VideoClip> video_clips;
        std::array<VideoTrack, 2> video_tracks;
        QVector<Adjustment> adjustments; // Bottom to top.
        QString validate_adjustments() const;
        QVector<Adjustment> active_adjustments() const;
        bool has_video_tracks() const;
        QString validate_video() const;
        QString read_video(const QJsonObject &object);
        void write_video(QJsonObject &object) const;
        QVector<VideoClip> visible_video() const;
        QStringList composite_arguments(const QVector<VideoClip> &batch, int intro) const;
        QVector<AudioClip> audio_clips;
        QVector<int> beat_markers; // Sorted project frames, independent of cuts.
        bool peak_markers = false;
        QVector<TimelineMark> marks;
        void constrain_marks();
        QVector<int> marker_positions() const;
        int source_gain = 100;
        bool has_mix() const;
        int transition_limit(int index) const;
        QString validate_transitions(bool preview = false) const;
        QString validate_audio() const;
        bool audible(int first, int count) const;
        int timeline_offset = 0; // Original start frame of a preview cut.
        QString read_properties(const QJsonObject &object);
        int source_frames(int index) const;
        int start(int index) const;
        int frames() const { return start(clips.size()); }
        int at(int frame) const;
        bool split(int frame);
        // Without an image source, hold the V1 frame at the playhead.
        QString insert_hold(int frame, int duration, int image = -1);
        bool change_fps(int rate);
        Project range(int first, int count) const;
        QJsonObject json(const QString &directory) const;
    };

    enum class TrimTrack { Sequence, Video, Audio, Adjustment };

    // The drag is provisional until release. Positions are frame boundaries,
    // so dragging an out point to frame N keeps frame N-1.
    struct Trim {
        Trim(const Project &project, TrimTrack track, int index, bool left);
        void move(const Project &project, double frame, double tolerance);
        int apply(Project &project) const;
        int duration() const { return length + (left ? origin - position : position - origin); }

        TrimTrack track;
        int index;
        bool left;
        int origin = 0, position = 0;
        bool snapped = false;

      private:
        int length = 0, low = 0, high = 0;
        QVector<int> boundaries;
    };

    struct KeyframeParameter {
        QString name, title;
        double minimum, maximum, step, initial;
        QString hint;
        double default_value(const Project &project, const Clip &clip) const;
    };
    QVector<KeyframeParameter> keyframe_parameters(const Project &project, const Clip &clip, QString &error);

    struct LaneRange {
        double low, high;
        double fraction(double value) const;
        double value(double fraction) const;
    };
    LaneRange lane_range(const KeyframeParameter &parameter, const Project &project, bool full);
    int constrain_key(const Curve &curve, int original, int requested, int frames);

    struct Tools {
        QString acmxvk;
        QString assets;
        QString ffmpeg;
        bool dream_available = true;
    };

    struct EffectPreset {
        Clip clip;
        Processing processing;
        QString save(const QString &path) const;
        QString load(const QString &path);
        bool apply(Project &project, int index, bool replace_keys, bool apply_processing) const;
    };
    QString check_effect_assets(const Clip &clip, const QString &library, const Tools &tools);

    QString timecode(int frame, int fps);
    QString read_media(const QString &path, Media &result);
    QString check_audio_file(const QString &path, double *seconds = nullptr);
    QStringList mix_audio(const Project &project, int first, int count, int analysis_lane = 0);
    QString audio_filter(int skip, int length, int fps);
    class MediaLinks;
    using ResolveMedia = std::function<bool(MediaLinks &)>;
    QString load(const QString &path, Project &result, const ResolveMedia &resolve = {});
    QString import_performance(const QString &path, Project &result, QString &notice, const ResolveMedia &resolve = {});
    QStringList effect_arguments(const Clip &clip, const QString &library, const QString &assets, const Processing &processing = {});
    using Progress = std::function<void(int, int, const QString &)>;
    using ToolLog = std::function<void(const QString &)>;
    QString tool_command(const QString &program, const QStringList &arguments);
    // Blocking worker. The destination is published only after the final mux succeeds.
    QString render(const Project &project, const Tools &tools, const QString &destination, const std::atomic_bool &cancel, const Progress &progress, const ToolLog &log = {});
} // namespace acmxvk::timeline
