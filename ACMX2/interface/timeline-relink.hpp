#pragma once

#include "timeline.hpp"
#include <QSet>

class QWidget;

namespace acmxvk::timeline {
    // One entry per original path, even when the same file supplies several
    // cuts, overlays, audio tracks or adjustment layers.
    struct MediaLink {
        QString path;
        QString issue;
        QStringList roles;
        int video_end = -1;
        int audio_end = -1;
        bool library = false;
        bool image = false;
        bool required = false;
        Media video;
        double seconds = 0;
    };

    class MediaLinks {
      public:
        explicit MediaLinks(const Project &project, bool performance = false);
        const QMap<QString, MediaLink> &entries() const { return links; }
        bool changed() const;
        bool has_issues() const;
        QString blocking_issue() const;
        void choose(const QString &original, const QString &path);
        int search(const QString &folder, const std::atomic_bool &cancel);
        QString apply(Project &project) const;

      private:
        int fps;
        QMap<QString, MediaLink> links;
        QSet<QString> shaders;
        QString check(MediaLink &link) const;
    };

    QString resolve_media(Project &project, const ResolveMedia &resolve, bool performance = false);
    bool edit_media_links(QWidget *parent, MediaLinks &links, bool opening, const QString &selected = {});
} // namespace acmxvk::timeline
