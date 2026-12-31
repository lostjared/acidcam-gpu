#pragma once

#include "timeline.hpp"

class QWidget;

namespace acmxvk::timeline {
    bool edit_transition(QWidget *parent, const Project &project, int &index, Transition &result, bool &preview);
    bool edit_effect_presets(QWidget *parent, Project &project, int index, const Tools &tools);
    bool edit_keyframes(QWidget *parent, const Project &project, int index, int frame, Keyframes &result);
    bool edit_beats(QWidget *parent, Project &project, const QString &ffmpeg, const ToolLog &log);
    bool edit_audio_tracks(QWidget *parent, Project &project, int frame, int selected);
    bool edit_properties(QWidget *parent, Project &project, const QString &ffmpeg, const ToolLog &log = {});
    void open_editor(QWidget *parent, Tools tools, const QString &library, const QString &video, const QStringList &session_chain);
} // namespace acmxvk::timeline
