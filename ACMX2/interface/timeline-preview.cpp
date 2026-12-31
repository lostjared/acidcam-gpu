#include "timeline-preview.hpp"
#include "shader-manifest.hpp"
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QHash>
#include <QJsonArray>
#include <algorithm>

namespace acmxvk::timeline {
    Project preview_job(const Project &project, int first) {
        auto job = project.range(first, preview_seconds * project.fps);
        job.output = Output{};
        job.output.container = "mkv";
        job.output.audio = project.output.audio == "none" ? "none" : "pcm_s16le";
        const auto size = job.size.scaled(job.size.boundedTo(QSize(960, 540)), Qt::KeepAspectRatio);
        job.size = QSize(std::max(16, size.width() & ~1), std::max(16, size.height() & ~1));

        // Appending unrelated media must not invalidate a finished section.
        job.media.clear();
        QHash<int, int> sources;
        const auto remap = [&](auto &clip) {
            if (!sources.contains(clip.source)) {
                sources.insert(clip.source, int(job.media.size()));
                job.media.append(project.media[clip.source]);
            }
            clip.source = sources.value(clip.source);
        };
        for (auto &clip : job.clips)
            remap(clip);
        for (auto &clip : job.video_clips)
            remap(clip);
        return job;
    }

    static QJsonObject preview_signature(const Project &job, const Tools &tools) {
        QJsonObject dependencies;
        const auto include = [&](const QString &path) {
            if (path.isEmpty() || dependencies.contains(path))
                return;
            QFileInfo info(path);
            dependencies.insert(path, QString::number(info.size()) + "/" + QString::number(info.lastModified().toMSecsSinceEpoch()));
        };
        include(tools.ffmpeg);
        include(tools.acmxvk);
        for (const auto &media : job.media)
            include(media.path);
        for (const auto &clip : job.audio_clips)
            include(clip.path);
        if (job.reactivity.external())
            include(job.reactivity.file);
        const QDir library(job.library);
        const auto include_effects = [&](const Clip &clip) {
            if (clip.has_shaders()) {
                include(acmx2::shader_manifest_path(job.library));
                for (const auto &shader : clip.shaders)
                    include(library.filePath(shader));
                if (clip.morphing())
                    for (const auto &shader : clip.morph_shaders)
                        include(library.filePath(shader));
            }
            if (clip.shaders.isEmpty() && (clip.primary_processed() || job.processing.mitigation)) {
                include(QDir(tools.assets).filePath("shaders/passthrough.frag.spv"));
            }
            if (clip.dream.enabled) {
                include(clip.dream.model_file);
                include(clip.dream.model_file + ".json");
            }
            if (!clip.dnn.isEmpty() && !dependencies.contains(clip.model)) {
                include(clip.model);
                // Generic ONNX configurations reference a separate model file.
                if (clip.dnn == "onnx") {
                    QFile config(clip.model);
                    if (config.open(QIODevice::ReadOnly)) {
                        for (const auto &line : config.read(65536).split('\n')) {
                            if (line.trimmed().startsWith("path:")) {
                                auto path = QString::fromUtf8(line).section(':', 1).section('#', 0, 0).trimmed();
                                if (path.startsWith('"') || path.startsWith('\''))
                                    path = path.mid(1, path.size() - 2);
                                include(QFileInfo(clip.model).dir().absoluteFilePath(path));
                            }
                        }
                    }
                }
            }
        };
        for (const auto &clip : job.clips)
            include_effects(clip);
        for (const auto &layer : job.adjustments)
            include_effects(layer.effects);
        auto key = job.json(QDir::currentPath());
        // A preview starting in an overlap can have two running shader clocks.
        QJsonArray clocks;
        for (const auto &clip : job.clips)
            clocks.append(QJsonArray{clip.initial_time, clip.transition.offset, clip.transition.duration()});
        key.insert("clocks", clocks);
        key.insert("offset", job.timeline_offset);
        key.insert("assets", tools.assets);
        key.insert("files", dependencies);
        return key;
    }

    bool Preview::matches(const Project &project, const Tools &tools) const { return first < project.frames() && signature == preview_signature(preview_job(project, first), tools); }

    void PreviewCache::begin(const Project &job, const Tools &tools) {
        const auto path = storage.filePath(QString("preview-%1.mkv").arg(++serial));
        active = {job.timeline_offset, job.timeline_offset + job.frames(), path, preview_signature(job, tools)};
    }

    bool PreviewCache::finish(const Project &project, const Tools &tools, bool success) {
        auto result = active;
        active = {};
        if (!success || !QFileInfo(result.file).isFile() || !result.matches(project, tools)) {
            QFile::remove(result.file);
            return false;
        }
        if (ready.size() >= limit)
            QFile::remove(ready.takeLast().file);
        ready.prepend(result);
        return true;
    }

    void PreviewCache::prune(const Project &project, const Tools &tools) {
        for (int i = int(ready.size()) - 1; i >= 0; --i) {
            if (!QFileInfo(ready[i].file).isFile() || !ready[i].matches(project, tools))
                QFile::remove(ready.takeAt(i).file);
        }
    }

    const Preview *PreviewCache::find(int frame, bool exact) const {
        for (const auto &item : ready)
            if (item.first == frame)
                return &item;
        if (!exact)
            for (const auto &item : ready)
                if (item.contains(frame))
                    return &item;
        return nullptr;
    }

    Preview PreviewCache::use(int frame) {
        const auto *item = find(frame);
        if (!item)
            return {};
        const auto index = int(item - ready.constData());
        ready.move(index, 0);
        return ready.first();
    }
} // namespace acmxvk::timeline
