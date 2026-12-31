#include "timeline-workspace.hpp"
#include <QDockWidget>
#include <QLabel>
#include <QMenu>
#include <QScreen>

namespace acmxvk::timeline {
    namespace {
        constexpr int layout_version = 1;
    }

    TimelineWorkspace::TimelineWorkspace(QWidget *media, QWidget *monitor, QWidget *inspector, QWidget *timeline) {
        // Embed the dock layout inside the editor. Project and render controls
        // stay accessible even when all four panels are closed or floating.
        setWindowFlags(Qt::Widget);
        setDockOptions(AllowNestedDocks | AllowTabbedDocks);
        setCorner(Qt::TopLeftCorner, Qt::LeftDockWidgetArea);
        setCorner(Qt::TopRightCorner, Qt::RightDockWidgetArea);
        setStyleSheet("QMainWindow {background:#141820;} QMainWindow::separator {background:#141820; width:6px; height:6px;}"
                      "QMainWindow::separator:hover {background:#4883ae;}"
                      "QDockWidget {color:#dbe4ee; background:#1b212b;}"
                      "QDockWidget::title {background:#293649; padding:5px; text-align:left;}"
                      "QDockWidget::close-button, QDockWidget::float-button {background:#b3c5dc; border-radius:2px;}"
                      "QDockWidget::close-button:hover, QDockWidget::float-button:hover {background:#eef5ff;}");
        const auto add = [this](QWidget *content, const QString &id, const QString &title) {
            auto *dock = new QDockWidget(title, this);
            dock->setObjectName(id);
            dock->setWidget(content);
            // Keep the menu label stable as the clip number and preview change.
            connect(content, &QWidget::windowTitleChanged, dock, [dock, title](const QString &caption) {
                dock->setWindowTitle(caption);
                dock->toggleViewAction()->setText(title);
            });
            panels.append(dock);
        };
        add(media, "timelineMedia", "Media bin");
        add(monitor, "timelineMonitor", "Source monitor");
        add(inspector, "timelineInspector", "Clip inspector");
        add(timeline, "timelineTracks", "Timeline");
        settings.beginGroup("timeline/workspace");
        defaults();
    }

    void TimelineWorkspace::showEvent(QShowEvent *event) {
        QMainWindow::showEvent(event);
        // Restoring before the editor has sized and parented the dock area
        // can squeeze the panels to the initial widget's dimensions.
        if (first_show) {
            first_show = false;
            if (!restore_layout("last"))
                size_panels();
        }
    }

    void TimelineWorkspace::defaults() {
        for (auto *dock : panels) {
            dock->setFloating(false);
            removeDockWidget(dock);
        }
        for (auto *dock : panels) {
            addDockWidget(dock == panels.last() ? Qt::BottomDockWidgetArea : Qt::TopDockWidgetArea, dock, Qt::Horizontal);
            dock->show();
        }
        if (!first_show)
            size_panels();
    }

    void TimelineWorkspace::size_panels() {
        resizeDocks({panels[0], panels[1], panels[2]}, {230, 600, 410}, Qt::Horizontal);
        resizeDocks({panels[1], panels[3]}, {450, 300}, Qt::Vertical);
    }

    bool TimelineWorkspace::restore_layout(const QString &key) {
        const auto data = settings.value(key).toByteArray();
        if (data.isEmpty() || !restoreState(data, layout_version))
            return false;
        // A monitor used for a floating panel may have been disconnected.
        for (auto *dock : panels) {
            if (!dock->isFloating())
                continue;
            const QRect screen = dock->screen()->availableGeometry();
            if (!screen.contains(dock->frameGeometry().center())) {
                dock->resize(dock->size().boundedTo(screen.size()));
                dock->move(screen.topLeft() + QPoint(16, 16));
            }
        }
        return true;
    }

    QMenu *TimelineWorkspace::create_menu(QLabel *status) {
        auto *menu = new QMenu(this);
        for (auto *dock : panels)
            menu->addAction(dock->toggleViewAction());
        menu->addSeparator();
        auto *save = menu->addAction("Save layout");
        auto *restore = menu->addAction("Restore saved layout");
        restore->setEnabled(settings.contains("saved"));
        connect(save, &QAction::triggered, this, [this, status, restore] {
            settings.setValue("saved", saveState(layout_version));
            settings.sync();
            const bool saved = settings.status() == QSettings::NoError;
            restore->setEnabled(settings.contains("saved"));
            status->setText(saved ? "Workspace layout saved." : "Could not save the workspace layout.");
        });
        connect(restore, &QAction::triggered, this, [this, status] {
            status->setText(restore_layout("saved") ? "Saved workspace restored." : "Could not restore the saved layout.");
        });
        menu->addAction("Reset to default", this, [this, status] {
            defaults();
            status->setText("Default workspace restored.");
        });
        return menu;
    }

    void TimelineWorkspace::restore_editor_geometry() {
        window()->restoreGeometry(settings.value("geometry").toByteArray());
    }

    void TimelineWorkspace::save_session() {
        settings.setValue("geometry", window()->saveGeometry());
        settings.setValue("last", saveState(layout_version));
    }

    void TimelineWorkspace::set_locked(bool locked) {
        // Floating docks are separate windows and don't inherit the editor's
        // disabled state during an export.
        for (auto *dock : panels)
            dock->setEnabled(!locked);
    }
} // namespace acmxvk::timeline
