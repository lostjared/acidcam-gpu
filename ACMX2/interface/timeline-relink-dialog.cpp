#include "timeline-relink.hpp"
#include <QtConcurrent>
#include <QtWidgets>
#include <algorithm>

namespace acmxvk::timeline {
    bool edit_media_links(QWidget *parent, MediaLinks &links, bool opening, const QString &selected) {
        QDialog dialog(parent);
        dialog.setWindowTitle("Relink media");
        dialog.resize(QSize(900, 450).boundedTo(parent->screen()->availableGeometry().size() - QSize(48, 80)));
        auto *layout = new QVBoxLayout(&dialog);
        auto *help = new QLabel("Locate a renamed file or shader library, or search a folder and its subfolders for unique filename matches. "
                                "Review the proposed paths before applying them. All uses of a file change together.");
        help->setWordWrap(true);
        layout->addWidget(help);
        auto paths = links.entries().keys();
        std::stable_partition(paths.begin(), paths.end(), [&](const QString &key) { return !links.entries()[key].issue.isEmpty(); });
        auto *table = new QTableWidget(paths.size(), 4);
        table->setHorizontalHeaderLabels({"Used for", "Original", "Proposed", "Status"});
        table->setStyleSheet("QTableWidget {background:#11161d; alternate-background-color:#18212d; color:#e3ebf5; "
                             "selection-background-color:#245681; selection-color:white; border:1px solid #354254;}"
                             "QHeaderView::section {background:#253344; color:#deebf6; padding:6px; border:0; text-align:left;}");
        table->setAlternatingRowColors(true);
        table->setShowGrid(false);
        table->setWordWrap(false);
        table->setEditTriggers(QAbstractItemView::NoEditTriggers);
        table->setSelectionBehavior(QAbstractItemView::SelectRows);
        table->setSelectionMode(QAbstractItemView::SingleSelection);
        table->setTextElideMode(Qt::ElideMiddle);
        table->verticalHeader()->hide();
        table->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
        table->horizontalHeader()->setSectionResizeMode(0, QHeaderView::ResizeToContents);
        layout->addWidget(table, 1);
        auto *detail = new QLabel;
        detail->setWordWrap(true);
        detail->setTextFormat(Qt::PlainText);
        detail->setTextInteractionFlags(Qt::TextSelectableByMouse);
        layout->addWidget(detail);
        auto *buttons = new QDialogButtonBox(QDialogButtonBox::Cancel);
        auto *locate = buttons->addButton("Locate...", QDialogButtonBox::ActionRole);
        auto *search = buttons->addButton("Search folder...", QDialogButtonBox::ActionRole);
        auto *reset = buttons->addButton("Reset path", QDialogButtonBox::ActionRole);
        auto *apply = buttons->addButton("Apply", QDialogButtonBox::AcceptRole);
        layout->addWidget(buttons);
        const auto refresh = [&] {
            const int row = table->currentRow();
            const auto original = paths.value(row);
            const auto link = links.entries().value(original);
            locate->setEnabled(row >= 0);
            reset->setEnabled(row >= 0 && link.path != original);
            locate->setText(link.library ? "Locate library..." : "Locate...");
            QStringList lines;
            if (!link.issue.isEmpty())
                lines << link.issue.section('\n', 0, 0);
            lines << "Original   " + QDir::toNativeSeparators(original);
            if (original != link.path)
                lines << "Proposed   " + QDir::toNativeSeparators(link.path);
            detail->setText(lines.join('\n'));
            const bool blocked = !links.blocking_issue().isEmpty();
            apply->setEnabled(!blocked && (opening || links.changed()));
            apply->setText(opening && !links.changed() ? "Continue" : "Apply");
            if (blocked)
                apply->setToolTip("Reconnect all missing video and audio clips and fix invalid replacements first.");
            else
                apply->setToolTip("Keep edits, trims and track positions. Save the project to keep these paths.");
        };
        const auto redraw = [&] {
            for (int row = 0; row < paths.size(); ++row) {
                const auto &path = paths[row];
                const auto link = links.entries().value(path);
                const bool proposed = path != link.path;
                const auto status = link.issue.isEmpty() ? (proposed ? "Ready" : "Available") : link.issue.section('\n', 0, 0);
                const QStringList labels{link.roles.join(" / "), path.isEmpty() ? "(unset)" : QFileInfo(path).fileName(),
                                         proposed ? QFileInfo(link.path).fileName() : QString(), status};
                for (int col = 0; col < labels.size(); ++col) {
                    auto *cell = new QTableWidgetItem(labels[col]);
                    if (col == 1 || (col == 2 && proposed))
                        cell->setToolTip(QDir::toNativeSeparators(col == 1 ? path : link.path));
                    else
                        cell->setToolTip(col == 3 && !link.issue.isEmpty() ? link.issue : labels[col]);
                    if (col == 3)
                        cell->setForeground(QColor(link.issue.isEmpty() ? (proposed ? "#61e5b0" : "#a9bfce") : "#ffb476"));
                    table->setItem(row, col, cell);
                }
            }
            refresh();
        };
        const auto browse = [&] {
            if (table->currentRow() < 0)
                return;
            const auto original = paths[table->currentRow()];
            const auto link = links.entries().value(original);
            const QString path = link.library ? QFileDialog::getExistingDirectory(&dialog, "Locate compiled shader library", link.path)
                : QFileDialog::getOpenFileName(&dialog, "Locate " + QFileInfo(original).fileName(), QFileInfo(link.path).absolutePath());
            if (!path.isEmpty()) {
                links.choose(original, path);
                redraw();
            }
        };
        QObject::connect(table, &QTableWidget::currentCellChanged, &dialog, refresh);
        QObject::connect(table, &QTableWidget::cellDoubleClicked, &dialog, browse);
        QObject::connect(locate, &QPushButton::clicked, &dialog, browse);
        QObject::connect(reset, &QPushButton::clicked, &dialog, [&] {
            links.choose(paths[table->currentRow()], {});
            redraw();
        });
        QObject::connect(search, &QPushButton::clicked, &dialog, [&] {
            const auto folder = QFileDialog::getExistingDirectory(&dialog, "Search for missing files");
            if (folder.isEmpty())
                return;
            QProgressDialog progress("Searching for matching filenames...", "Cancel", 0, 0, &dialog);
            progress.setWindowTitle("Relink media");
            progress.setMinimumDuration(0);
            std::atomic_bool cancel{false};
            MediaLinks proposed = links;
            QFutureWatcher<int> watcher;
            QObject::connect(&watcher, &QFutureWatcher<int>::finished, &progress, &QDialog::accept);
            watcher.setFuture(QtConcurrent::run([&] { return proposed.search(folder, cancel); }));
            progress.exec();
            cancel = true;
            watcher.waitForFinished();
            if (progress.wasCanceled())
                return;
            links = proposed;
            redraw();
            detail->setText(QString("%1 matching files ready. Select a row to review both paths. Use Locate for renamed or ambiguous files and shader libraries.").arg(watcher.result()));
        });
        QObject::connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
        QObject::connect(apply, &QPushButton::clicked, &dialog, [&] {
            if (links.has_issues() && QMessageBox::question(&dialog, "Unresolved effects or soundtrack",
                "Some effect or reactivity files are still unavailable. You can edit now and relink them before rendering. Continue?",
                QMessageBox::Yes | QMessageBox::No, QMessageBox::No) != QMessageBox::Yes)
                return;
            dialog.accept();
        });
        redraw();
        table->setCurrentCell(std::max(0, int(paths.indexOf(selected))), 0);
        return dialog.exec() == QDialog::Accepted;
    }
} // namespace acmxvk::timeline
