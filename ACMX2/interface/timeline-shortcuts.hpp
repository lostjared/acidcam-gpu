#pragma once

#include <QKeySequence>
#include <QObject>
#include <QVector>
#include <functional>

class QDialog;
class QWidget;

namespace acmxvk::timeline {
    class TimelineShortcuts : public QObject {
      public:
        enum Scope { Edit, Repeat, Command, Always };
        explicit TimelineShortcuts(QDialog *editor);
        void bind(const QString &category, const QString &label, const QStringList &keys,
                  std::function<void()> action, Scope scope = Edit);
        void show_reference();
        bool exporting = false;

      private:
        struct Binding {
            QString category, label;
            QList<QKeySequence> keys;
            std::function<void()> action;
            Scope scope;
        };
        QDialog *editor;
        QVector<Binding> bindings;
        bool eventFilter(QObject *target, QEvent *event) override;
    };
} // namespace acmxvk::timeline
