#include "timeline-shortcuts.hpp"
#include <QtWidgets>

using acmxvk::timeline::TimelineShortcuts;

int main(int argc, char **argv) {
    qputenv("QT_QPA_PLATFORM", "offscreen");
    QApplication app(argc, argv);
    QDialog editor;
    QVBoxLayout layout(&editor);
    QLineEdit search;
    QSpinBox number;
    QListWidget shaders;
    QPushButton play("Play");
    QDockWidget dock(&editor);
    QPushButton timeline("Timeline");
    layout.addWidget(&search);
    layout.addWidget(&number);
    layout.addWidget(&shaders);
    layout.addWidget(&play);
    dock.setWidget(&timeline);
    TimelineShortcuts keys(&editor);
    int edits = 0, moves = 0, commands = 0, logs = 0;
    keys.bind("Edit", "Delete", {"Delete"}, [&] { ++edits; });
    keys.bind("Edit", "Split", {"Ctrl+K", "Shift+R"}, [&] { ++edits; });
    keys.bind("Navigate", "Move right", {"Right"}, [&] { ++moves; }, TimelineShortcuts::Repeat);
    keys.bind("Workspace", "Focus", {"F6"}, [&] { ++commands; }, TimelineShortcuts::Command);
    keys.bind("Export", "Log", {"Ctrl+L"}, [&] { ++logs; }, TimelineShortcuts::Always);
    const auto press = [](QWidget *target, int code, Qt::KeyboardModifiers modifiers = {}, bool repeat = false) {
        QKeyEvent key(QEvent::KeyPress, code, modifiers, {}, repeat);
        QApplication::sendEvent(target, &key);
    };
    editor.setModal(true);
    editor.show();
    editor.activateWindow();
    app.processEvents();
    for (auto *field : QList<QWidget *>{&search, &number, &shaders}) {
        field->setFocus();
        press(field, Qt::Key_Delete);
        press(field, Qt::Key_Right);
        press(field, Qt::Key_R, Qt::ShiftModifier);
        press(field, Qt::Key_F6);
    }
    if (edits || moves || commands != 3)
        return 1;
    play.setFocus();
    press(&play, Qt::Key_Delete);
    press(&play, Qt::Key_Delete, {}, true);
    press(&play, Qt::Key_R, Qt::ShiftModifier);
    press(&play, Qt::Key_K, Qt::ControlModifier);
    press(&play, Qt::Key_Right, {}, true);
    if (edits != 3 || moves != 1)
        return 2;
    dock.setFloating(true);
    dock.show();
    dock.activateWindow();
    timeline.setFocus();
    app.processEvents();
    press(&timeline, Qt::Key_Right);
    if (moves != 2)
        return 3;
    keys.exporting = true;
    press(&timeline, Qt::Key_Delete);
    press(&timeline, Qt::Key_F6);
    press(&timeline, Qt::Key_L, Qt::ControlModifier);
    if (edits != 3 || commands != 3 || logs != 1)
        return 4;
    keys.exporting = false;
    QDialog child(&editor);
    child.setModal(true);
    child.show();
    app.processEvents();
    press(&child, Qt::Key_Delete);
    press(&timeline, Qt::Key_Right);
    if (edits != 3 || moves != 2)
        return 5;
    child.close();
    bool filtered = false;
    QTimer::singleShot(0, [&] {
        auto *dialog = QApplication::activeModalWidget();
        auto *filter = dialog->findChild<QLineEdit *>();
        auto *list = dialog->findChild<QTreeWidget *>();
        if (filter && list && list->topLevelItemCount() == 5) {
            filter->setText("ctrl+k");
            int matches = 0;
            for (int i = 0; i < list->topLevelItemCount(); ++i)
                if (!list->topLevelItem(i)->isHidden())
                    ++matches;
            filtered = matches == 1;
        }
        dialog->close();
    });
    keys.show_reference();
    return filtered ? 0 : 6;
}
