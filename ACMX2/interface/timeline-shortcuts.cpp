#include "timeline-shortcuts.hpp"
#include <QtWidgets>
#include <utility>

namespace acmxvk::timeline {
    TimelineShortcuts::TimelineShortcuts(QDialog *window) : QObject(window), editor(window) {
        // A window shortcut on the editor alone cannot cover detached docks.
        qApp->installEventFilter(this);
    }

    void TimelineShortcuts::bind(const QString &category, const QString &label, const QStringList &keys,
                                 std::function<void()> action, Scope scope) {
        Binding binding{category, label, {}, std::move(action), scope};
        for (const auto &name : keys)
            binding.keys.append(QKeySequence(name));
        bindings.append(std::move(binding));
    }

    bool TimelineShortcuts::eventFilter(QObject *target, QEvent *event) {
        if (event->type() != QEvent::KeyPress && event->type() != QEvent::ShortcutOverride)
            return false;
        auto *widget = qobject_cast<QWidget *>(target);
        if (!widget || QApplication::activePopupWidget() || QApplication::activeModalWidget() != editor)
            return false;
        auto *window = widget->window();
        if (window != editor && !(qobject_cast<QDockWidget *>(window) && window->parentWidget() && window->parentWidget()->window() == editor))
            return false;
        auto *key = static_cast<QKeyEvent *>(event);
        const int modifiers = int(key->modifiers() & ~Qt::KeypadModifier);
        const QKeySequence sequence(key->key() | modifiers);
        for (const auto &binding : bindings) {
            if (!binding.keys.contains(sequence))
                continue;
            if (binding.scope != Always && (exporting || QApplication::mouseButtons() != Qt::NoButton))
                return false;
            // Check focus even on propagation to an ancestor. A list or text
            // field can ignore Delete without handing it to the timeline.
            auto *focus = QApplication::focusWidget();
            if (binding.scope == Edit || binding.scope == Repeat) {
                if (qobject_cast<QLineEdit *>(focus) || qobject_cast<QAbstractSpinBox *>(focus) ||
                    qobject_cast<QTextEdit *>(focus) || qobject_cast<QPlainTextEdit *>(focus) ||
                    qobject_cast<QComboBox *>(focus) || qobject_cast<QAbstractItemView *>(focus) ||
                    qobject_cast<QAbstractSlider *>(focus) || qobject_cast<QTabBar *>(focus) ||
                    (key->key() == Qt::Key_Space && qobject_cast<QCheckBox *>(focus)))
                    return false;
            }
            key->accept();
            if (event->type() == QEvent::KeyPress && (!key->isAutoRepeat() || binding.scope == Repeat))
                binding.action();
            return true;
        }
        return false;
    }

    void TimelineShortcuts::show_reference() {
        QDialog dialog(editor);
        dialog.setWindowTitle("Timeline keyboard shortcuts");
        dialog.resize(640, 520);
        auto *layout = new QVBoxLayout(&dialog);
        auto *search = new QLineEdit;
        search->setPlaceholderText("Find an action or key...");
        search->setClearButtonEnabled(true);
        layout->addWidget(search);
        auto *list = new QTreeWidget;
        list->setHeaderLabels({"Group", "Action", "Shortcut"});
        list->setRootIsDecorated(false);
        list->setStyleSheet("QTreeWidget {background:#11161d; color:#deebf6; border:1px solid #354254;}"
                            "QHeaderView::section {background:#293649; color:white; padding:6px; border:0;}"
                            "QTreeWidget::item {padding:5px;} QTreeWidget::item:selected {background:#245681;}");
        list->header()->setStretchLastSection(false);
        list->header()->setSectionResizeMode(0, QHeaderView::ResizeToContents);
        list->header()->setSectionResizeMode(1, QHeaderView::Stretch);
        list->header()->setSectionResizeMode(2, QHeaderView::ResizeToContents);
        for (const auto &binding : bindings) {
            QStringList keys;
            for (const auto &key : binding.keys)
                keys.append(key.toString(QKeySequence::NativeText));
            new QTreeWidgetItem(list, {binding.category, binding.label, keys.join("   /   ")});
        }
        list->sortItems(0, Qt::AscendingOrder);
        layout->addWidget(list, 1);
        auto *hint = new QLabel("F6 focuses the timeline. Ctrl+wheel zooms at the pointer.\nReverse and fast playback are silent.");
        hint->setWordWrap(true);
        layout->addWidget(hint);
        connect(search, &QLineEdit::textChanged, list, [list](const QString &text) {
            int count = 0;
            for (int i = 0; i < list->topLevelItemCount(); ++i) {
                auto *item = list->topLevelItem(i);
                const auto row = item->text(0) + " " + item->text(1) + " " + item->text(2);
                item->setHidden(!row.contains(text.trimmed(), Qt::CaseInsensitive));
                count += !item->isHidden();
            }
            list->headerItem()->setText(1, count ? "Action" : "No matching shortcuts");
            list->scrollToTop();
        });
        auto *buttons = new QDialogButtonBox(QDialogButtonBox::Close);
        connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
        layout->addWidget(buttons);
        search->setFocus();
        dialog.exec();
    }
} // namespace acmxvk::timeline
