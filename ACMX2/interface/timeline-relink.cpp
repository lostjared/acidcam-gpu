#include "timeline-relink.hpp"
#include "shader-manifest.hpp"
#include <QDirIterator>
#include <QFileInfo>
#include <algorithm>

namespace acmxvk::timeline {
    MediaLinks::MediaLinks(const Project &p, bool performance) : fps(p.fps) {
        const auto add = [&](const QString &path, const QString &role) -> MediaLink & {
            auto &link = links[path];
            link.path = path;
            if (!link.roles.contains(role))
                link.roles.append(role);
            return link;
        };
        for (const auto &m : p.media) {
            auto &link = add(m.path, m.image ? "Image" : "Video");
            link.image = m.image;
            link.video_end = 0;
            link.required = true;
        }
        const auto range = [&](int index, int end) {
            if (index >= 0 && index < p.media.size()) {
                auto &link = links[p.media[index].path];
                link.video_end = std::max(link.video_end, end);
            }
        };
        const auto effects = [&](const Clip &c) {
            if (!c.model.isEmpty())
                add(c.model, "DNN");
            if (!c.dream.model_file.isEmpty())
                add(c.dream.model_file, "Deep Dream");
            for (const auto &name : c.shaders + c.morph_shaders)
                shaders.insert(name);
        };
        for (const auto &c : p.clips) {
            range(c.source, c.out);
            effects(c);
        }
        for (const auto &c : p.video_clips)
            range(c.source, c.out);
        for (const auto &a : p.adjustments)
            effects(a.effects);
        for (const auto &c : p.audio_clips) {
            auto &link = add(c.path, "Audio");
            link.audio_end = std::max(link.audio_end, c.out);
            link.required = true;
        }
        if (p.reactivity.external()) {
            auto &link = add(p.reactivity.file, "Reactivity");
            link.audio_end = std::max(link.audio_end, 0);
        }
        if (performance || !shaders.isEmpty()) {
            auto &link = add(p.library, "Shader library");
            link.library = true;
            link.required |= performance;
        }
        for (auto &link : links)
            link.issue = check(link);
    }

    QString MediaLinks::check(MediaLink &link) const {
        const QFileInfo file(link.path);
        if (link.library) {
            if (link.video_end >= 0 || link.audio_end >= 0)
                return "A shader library cannot also be a media file.";
            if (!file.isDir())
                return "Missing folder";
            QStringList names;
            QString error;
            if (!acmx2::load_shader_manifest(link.path, names, error))
                return error;
            const QSet<QString> available(names.cbegin(), names.cend());
            for (const auto &name : shaders)
                if (!available.contains(name) || !QFileInfo(QDir(link.path).filePath(name)).isFile())
                    return "Missing shader " + name;
            return {};
        }
        if (!file.isFile() || !file.isReadable())
            return "Missing or unreadable file";
        const auto duration_error = [&](double seconds, int needed, const QString &kind) -> QString {
            const int frames = std::max(1, qRound(seconds * fps));
            return frames >= needed ? QString() : QString("%1 is too short (%2 of %3 frames)").arg(kind).arg(frames).arg(needed);
        };
        if (link.video_end >= 0) {
            if (const auto error = read_media(link.path, link.video); !error.isEmpty())
                return error;
            if (link.image != link.video.image)
                return link.image ? "Choose a still image." : "Choose a video.";
            if (!link.image) {
                if (const auto error = duration_error(link.video.seconds, link.video_end, "Video"); !error.isEmpty())
                    return error;
            }
        }
        if (link.audio_end >= 0) {
            if (const auto error = check_audio_file(link.path, link.audio_end ? &link.seconds : nullptr); !error.isEmpty())
                return error;
            return duration_error(link.seconds, link.audio_end, "Audio");
        }
        return {};
    }

    bool MediaLinks::changed() const {
        for (auto it = links.cbegin(); it != links.cend(); ++it)
            if (it->path != it.key())
                return true;
        return false;
    }

    bool MediaLinks::has_issues() const {
        return std::any_of(links.cbegin(), links.cend(), [](const MediaLink &link) { return !link.issue.isEmpty(); });
    }

    QString MediaLinks::blocking_issue() const {
        for (auto it = links.cbegin(); it != links.cend(); ++it)
            if (!it->issue.isEmpty() && (it->required || it->path != it.key()))
                return it->issue + "\n" + it->path;
        return {};
    }

    void MediaLinks::choose(const QString &original, const QString &path) {
        auto it = links.find(original);
        if (it == links.end())
            return;
        it->path = path.isEmpty() ? original : QDir::cleanPath(QFileInfo(path).absoluteFilePath());
        it->issue = check(*it);
    }

    int MediaLinks::search(const QString &folder, const std::atomic_bool &cancel) {
        // Only propose one-to-one matches. Two source folders with the same
        // basename, or two candidates in the search tree, need a manual choice.
        const auto key = [](const QString &path) {
            const auto name = QFileInfo(path).fileName();
#ifdef Q_OS_WIN
            return name.toCaseFolded();
#else
            return name;
#endif
        };
        QMap<QString, QStringList> originals, matches;
        for (auto it = links.cbegin(); it != links.cend(); ++it)
            if (!it->issue.isEmpty() && !it->library)
                originals[key(it.key())].append(it.key());
        if (originals.isEmpty())
            return 0;
        QDirIterator files(folder, QDir::Files | QDir::Readable | QDir::NoSymLinks, QDirIterator::Subdirectories);
        while (!cancel && files.hasNext()) {
            const auto path = files.next();
            const auto name = key(path);
            if (originals.contains(name) && matches[name].size() < 2)
                matches[name].append(path);
        }
        int count = 0;
        for (auto it = originals.cbegin(); it != originals.cend(); ++it) {
            if (cancel)
                return 0;
            if (it->size() != 1 || matches.value(it.key()).size() != 1)
                continue;
            const auto &source = it->first();
            choose(source, matches.value(it.key()).first());
            if (links[source].issue.isEmpty())
                ++count;
        }
        return count;
    }

    QString MediaLinks::apply(Project &project) const {
        if (const auto error = blocking_issue(); !error.isEmpty())
            return error;
        Project edit = project;
        for (auto &m : edit.media)
            m = links.value(m.path).video;
        for (auto &c : edit.audio_clips) {
            const auto link = links.value(c.path);
            c.path = link.path;
            c.seconds = link.seconds;
        }
        if (edit.reactivity.external())
            edit.reactivity.file = links.value(edit.reactivity.file).path;
        if (links.value(edit.library).library)
            edit.library = links.value(edit.library).path;
        const auto effects = [&](Clip &c) {
            if (!c.model.isEmpty())
                c.model = links.value(c.model).path;
            if (!c.dream.model_file.isEmpty())
                c.dream.model_file = links.value(c.dream.model_file).path;
        };
        for (auto &c : edit.clips)
            effects(c);
        for (auto &a : edit.adjustments)
            effects(a.effects);
        if (const auto error = edit.validate_video(); !error.isEmpty())
            return error;
        project = edit;
        return {};
    }

    QString resolve_media(Project &project, const ResolveMedia &resolve, bool performance) {
        MediaLinks links(project, performance);
        if (resolve && links.has_issues() && !resolve(links))
            return "Media relinking cancelled.";
        return links.apply(project);
    }
} // namespace acmxvk::timeline
