#pragma once

#include <QMainWindow>
#include <QSettings>

class QLabel;

namespace acmxvk::timeline {
    class TimelineWorkspace : public QMainWindow {
      public:
        TimelineWorkspace(QWidget *media, QWidget *monitor, QWidget *inspector, QWidget *timeline);
        QMenu *create_menu(QLabel *status);
        void restore_editor_geometry();
        void save_session();
        void set_locked(bool locked);

      private:
        QSettings settings{QSettings::defaultFormat(), QSettings::UserScope, "LostSideDead", "acmx2"};
        QList<QDockWidget *> panels;
        bool first_show = true;
        void showEvent(QShowEvent *event) override;
        void defaults();
        void size_panels();
        bool restore_layout(const QString &key);
    };
} // namespace acmxvk::timeline
