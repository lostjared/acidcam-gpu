#pragma once

#include "timeline.hpp"
#include <QLockFile>
#include <QUuid>

namespace acmxvk::timeline {
    struct RecoveryInfo {
        QUuid id;
        QString label;
        QString source;
    };

    // A session owns one draft until Save or Discard. Releasing the lock
    // alone leaves the last committed copy available after an interruption.
    class Recovery {
      public:
        static QString directory();
        explicit Recovery(const QUuid &id = QUuid::createUuid(), const QString &folder = directory());
        static QList<RecoveryInfo> pending(const QString &folder = directory());
        bool locked() const { return lock.isLocked(); }
        QString write(const Project &project, int frame, const QString &source) const;
        QString restore(Project &project, int &frame, QString &source, const ResolveMedia &resolve = {}) const;
        QString discard();
        const QString path;

      private:
        QLockFile lock;
        QJsonObject metadata() const;
    };
} // namespace acmxvk::timeline
