#include "timeline-recovery.hpp"
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonDocument>
#include <QSaveFile>
#include <QStandardPaths>

namespace acmxvk::timeline {
    QString Recovery::directory() {
        const auto root = QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation);
        return root.isEmpty() ? QString() : QDir(root).filePath("timeline-recovery");
    }

    Recovery::Recovery(const QUuid &id, const QString &folder)
        : path(QDir(folder).filePath(id.toString(QUuid::WithoutBraces) + ".autosave")), lock(path + ".lock") {
        // Long-running sessions remain live. Qt can still reclaim the lock
        // of a process that exited without cleaning up.
        lock.setStaleLockTime(0);
        if (!folder.isEmpty() && QDir().mkpath(folder))
            lock.tryLock(0);
    }

    QJsonObject Recovery::metadata() const {
        QFile file(path);
        if (!locked() || !file.open(QIODevice::ReadOnly))
            return {};
        return QJsonDocument::fromJson(file.readAll()).object().value("autosave").toObject();
    }

    QList<RecoveryInfo> Recovery::pending(const QString &folder) {
        QList<RecoveryInfo> result;
        if (folder.isEmpty())
            return result;
        const auto files = QDir(folder).entryInfoList({"*.autosave"}, QDir::Files | QDir::NoSymLinks, QDir::Time);
        for (const auto &file : files) {
            const QUuid id(file.completeBaseName());
            if (id.isNull())
                continue;
            Recovery draft(id, folder);
            if (!draft.locked() || !QFileInfo::exists(draft.path))
                continue;
            const auto info = draft.metadata();
            const auto label = info.value("title").toString("Unreadable recovery copy");
            result.append({id, file.lastModified().toString("yyyy-MM-dd  HH:mm:ss") + "    " + label, info.value("source").toString()});
        }
        return result;
    }

    QString Recovery::write(const Project &project, int frame, const QString &source) const {
        if (!locked())
            return "Cannot create or lock the timeline recovery file.";
        auto data = project.json(QFileInfo(path).absolutePath());
        QString title = QFileInfo(source).fileName();
        if (title.isEmpty()) {
            title = "Untitled";
            if (!project.media.isEmpty())
                title += "  /  " + QFileInfo(project.media.first().path).fileName();
        }
        data["autosave"] = QJsonObject{{"title", title}, {"source", source}, {"frame", frame}};
        const auto bytes = QJsonDocument(data).toJson(QJsonDocument::Compact);
        QSaveFile file(path);
        if (!file.open(QIODevice::WriteOnly) || file.write(bytes) != bytes.size() || !file.commit())
            return file.errorString();
        return {};
    }

    QString Recovery::restore(Project &project, int &frame, QString &source, const ResolveMedia &resolve) const {
        if (!locked())
            return "This recovery copy is already in use or unavailable.";
        const auto info = metadata();
        if (!info.value("frame").isDouble() || !info.value("source").isString())
            return "The timeline recovery file is incomplete or unreadable.";
        if (const auto error = load(path, project, resolve); !error.isEmpty())
            return error;
        frame = qBound(0, info.value("frame").toInt(), qMax(0, project.frames() - 1));
        source = info.value("source").toString();
        return {};
    }

    QString Recovery::discard() {
        if (!locked())
            return "This recovery copy is already in use or unavailable.";
        QFile file(path);
        if (file.exists() && !file.remove())
            return file.errorString();
        return {};
    }
} // namespace acmxvk::timeline
