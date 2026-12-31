#include "timeline-workspace.hpp"
#include <QApplication>
#include <QDockWidget>
#include <QLabel>
#include <QMenu>
#include <QTemporaryDir>

using acmxvk::timeline::TimelineWorkspace;

int main(int argc, char **argv) {
    qputenv("QT_QPA_PLATFORM", "offscreen");
    QApplication app(argc, argv);
    QTemporaryDir temporary;
    if (!temporary.isValid())
        return 1;
    QSettings::setDefaultFormat(QSettings::IniFormat);
    QSettings::setPath(QSettings::IniFormat, QSettings::UserScope, temporary.path());
    const auto action = [](QMenu *menu, const QString &name) -> QAction * {
        for (auto *item : menu->actions())
            if (item->text() == name)
                return item;
        return nullptr;
    };
    QLabel status;
    {
        TimelineWorkspace host(new QWidget, new QWidget, new QWidget, new QWidget);
        auto *menu = host.create_menu(&status);
        auto *save = action(menu, "Save layout");
        auto *restore = action(menu, "Restore saved layout");
        auto *reset = action(menu, "Reset to default");
        auto *media = host.findChild<QDockWidget *>("timelineMedia");
        auto *monitor = host.findChild<QDockWidget *>("timelineMonitor");
        auto *inspector = host.findChild<QDockWidget *>("timelineInspector");
        auto *tracks = host.findChild<QDockWidget *>("timelineTracks");
        if (!save || !restore || !reset || restore->isEnabled() || !media || !monitor || !inspector || !tracks)
            return 2;
        host.resize(1240, 740);
        host.show();
        app.processEvents();
        if (host.dockWidgetArea(tracks) != Qt::BottomDockWidgetArea || media->x() >= monitor->x() || monitor->x() >= inspector->x())
            return 3;
        inspector->widget()->setWindowTitle("Clip 2");
        if (!action(menu, "Clip inspector") || inspector->windowTitle() != "Clip 2")
            return 4;
        host.tabifyDockWidget(media, inspector);
        monitor->setFloating(true);
        tracks->close();
        app.processEvents();
        host.set_locked(true);
        if (monitor->widget()->isEnabled() || media->widget()->isEnabled())
            return 5;
        host.set_locked(false);
        save->trigger();
        reset->trigger();
        app.processEvents();
        if (!restore->isEnabled() || !monitor->isEnabled() || monitor->isFloating() || !tracks->isVisible() ||
            !host.tabifiedDockWidgets(media).isEmpty() || media->x() >= monitor->x() || monitor->x() >= inspector->x())
            return 6;
        restore->trigger();
        app.processEvents();
        if (!monitor->isFloating() || !tracks->isHidden() || !host.tabifiedDockWidgets(media).contains(inspector))
            return 7;
        tracks->toggleViewAction()->trigger();
        host.save_session();
    }
    {
        TimelineWorkspace host(new QWidget, new QWidget, new QWidget, new QWidget);
        host.show();
        app.processEvents();
        auto *media = host.findChild<QDockWidget *>("timelineMedia");
        auto *monitor = host.findChild<QDockWidget *>("timelineMonitor");
        auto *tracks = host.findChild<QDockWidget *>("timelineTracks");
        if (!tracks->isVisible() || !monitor->isFloating() || !monitor->isVisible() || host.tabifiedDockWidgets(media).size() != 1)
            return 8;
        auto *menu = host.create_menu(&status);
        action(menu, "Restore saved layout")->trigger();
        if (!tracks->isHidden())
            return 9;
    }
    QSettings(QSettings::IniFormat, QSettings::UserScope, "LostSideDead", "acmx2").setValue("timeline/workspace/last", QByteArray("broken"));
    TimelineWorkspace host(new QWidget, new QWidget, new QWidget, new QWidget);
    host.show();
    app.processEvents();
    for (auto *dock : host.findChildren<QDockWidget *>())
        if (!dock->isVisible() || dock->isFloating())
            return 10;
    return 0;
}
