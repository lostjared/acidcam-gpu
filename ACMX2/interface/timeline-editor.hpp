#pragma once

#include "timeline.hpp"

class QWidget;
class QLineEdit;
class QListView;

namespace acmxvk::timeline {
    QLineEdit *shader_search_box(QListView *results);
    bool browse_shaders(QWidget *parent, const Project &project, int frame, const Tools &tools, const QStringList &shaders,
                        const ToolLog &log, QStringList &chain);
    bool edit_random_effects(QWidget *parent, Project &project, int index, const QStringList &shaders, int &first, int end, bool &preview);
    bool edit_shader_morph(QWidget *parent, Clip &clip, int index, const QStringList &shaders, bool &preview);
    bool edit_transition(QWidget *parent, const Project &project, int &index, Transition &result, bool &preview);
    bool edit_effect_presets(QWidget *parent, Project &project, int index, const Tools &tools);
    bool edit_keyframes(QWidget *parent, const Project &project, int index, int frame, Keyframes &result);
    bool edit_effect_keys(QWidget *parent, const Project &project, const Clip &clip, int start, int frame, const QString &title, Keyframes &result);
    bool edit_adjustments(QWidget *parent, Project &project, const QStringList &shaders, const Tools &tools, int selected,
                          int &frame, int first, int end, bool &preview);
    bool edit_beats(QWidget *parent, Project &project, const QString &ffmpeg, const ToolLog &log);
    enum class MarkAction { Manage, AddPoint, AddRegion, Edit };
    bool edit_marks(QWidget *parent, Project &project, int frame, int first, int end, MarkAction action, int &selected);
    bool choose_render_region(QWidget *parent, const Project &project, int frame, TimelineMark &range);
    bool edit_audio_tracks(QWidget *parent, Project &project, int frame, int selected);
    bool edit_mask(QWidget *parent, const Project &project, const Tools &tools, int frame, RegionMask &target, VideoClip *overlay = nullptr);
    bool edit_video_tracks(QWidget *parent, Project &project, const Tools &tools, int frame, int selected, int source, bool &preview);
    bool edit_speed(QWidget *parent, ClipTiming &timing, int in, int out, int fps, int minimum, int maximum, bool sequence);
    bool edit_duration(QWidget *parent, const QString &title, int &duration, int fps, int minimum, int maximum, bool *insert = nullptr);
    QString timeline_media_filter();
    bool edit_properties(QWidget *parent, Project &project, const QString &ffmpeg, const ToolLog &log = {});
    void open_editor(QWidget *parent, Tools tools, const QString &library, const QString &video, const QStringList &session_chain, const QString &performance = {});
} // namespace acmxvk::timeline
