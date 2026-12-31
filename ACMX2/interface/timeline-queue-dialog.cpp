#include "timeline-queue-dialog.hpp"
#include <QtWidgets>
#include <algorithm>

namespace acmxvk::timeline {
    namespace {
        QString duration(qint64 ms) {
            const auto seconds = (ms + 999) / 1000;
            return QString("%1:%2:%3").arg(seconds / 3600, 2, 10, QChar('0'))
                .arg(seconds / 60 % 60, 2, 10, QChar('0')).arg(seconds % 60, 2, 10, QChar('0'));
        }

        QString finish_time(const QDateTime &now, qint64 ms) {
            if (ms < 0)
                return "Estimating...";
            const auto finish = now.addMSecs(ms);
            return finish.toString(finish.date() == now.date() ? "HH:mm:ss" : "MMM d HH:mm:ss");
        }
    }

    QueueDialog::QueueDialog(QWidget *parent) : QDialog(parent, Qt::Tool | Qt::WindowCloseButtonHint | Qt::WindowMaximizeButtonHint) {
        setWindowTitle("ACMXVK Render queue");
        resize(910, 460);
        auto *layout = new QVBoxLayout(this);
        const auto row = [&] {
            auto *line = new QHBoxLayout;
            layout->addLayout(line);
            return line;
        };
        const auto button = [this](QHBoxLayout *line, const QString &text, auto click) {
            auto *b = new QPushButton(text);
            b->setAutoDefault(false);
            line->addWidget(b);
            connect(b, &QPushButton::clicked, this, click);
            return b;
        };
        auto *top = row();
        add_full = button(top, "Add timeline...", [this] { add_job(false); });
        add_region = button(top, "Add region...", [this] { add_job(true); });
        top->addStretch();
        top->addWidget(new QLabel("Jobs keep the edit and output settings from when you add them."));
        list = new QTreeWidget;
        list->setHeaderLabels({"Output file", "Timeline / range", "Video", "Status", "Est. finish"});
        list->setRootIsDecorated(false);
        list->setSelectionMode(QAbstractItemView::SingleSelection);
        list->setStyleSheet("QTreeWidget {background:#11161d; color:#e3ebf5; border:1px solid #354254;}"
                            "QHeaderView::section {background:#253344; color:#deebf6; padding:6px; border:0;}"
                            "QTreeWidget::item {padding:6px;} QTreeWidget::item:selected {background:#245681;}");
        list->header()->setStretchLastSection(false);
        for (int i = 0; i < 5; ++i)
            list->header()->setSectionResizeMode(i, i < 2 ? QHeaderView::Stretch : QHeaderView::ResizeToContents);
        list->setToolTip("Finish times are approximate, based on measured progress, frame counts and resolution. Effects and encoders can change the rate.");
        layout->addWidget(list, 1);
        auto *edit = row();
        const auto move = [this](int by) {
            const int index = selected();
            if (queue.move(index, index + by))
                refresh(index + by);
        };
        up = button(edit, "Move up", [move] { move(-1); });
        down = button(edit, "Move down", [move] { move(1); });
        remove = button(edit, "Remove", [this] {
            const int i = selected();
            if (queue.remove(i))
                refresh(i);
        });
        retry = button(edit, "Retry", [this] {
            const auto error = queue.retry(selected());
            if (!error.isEmpty())
                QMessageBox::warning(this, "Retry render", error);
            else
                refresh(queue.entries().size() - 1);
        });
        retry->setToolTip("Return the selected failed or cancelled job to the end of the waiting list.");
        clear = button(edit, "Clear completed", [this] { queue.clear_finished(); refresh(); });
        edit->addStretch();
        folder = button(edit, "Open folder", [this] {
            const auto &path = queue.entries().at(selected()).request.destination;
            QDesktopServices::openUrl(QUrl::fromLocalFile(QFileInfo(path).absolutePath()));
        });
        detail = new QLabel;
        detail->setTextFormat(Qt::PlainText);
        detail->setTextInteractionFlags(Qt::TextSelectableByMouse);
        detail->setWordWrap(true);
        detail->setMinimumHeight(48);
        layout->addWidget(detail);
        stage = new QLabel;
        stage->setTextFormat(Qt::PlainText);
        stage->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
        layout->addWidget(stage);
        progress = new QProgressBar;
        layout->addWidget(progress);
        timing = new QLabel;
        layout->addWidget(timing);
        auto *bottom = row();
        start = button(bottom, "Start queue", [this] { start_queue(); });
        start->setStyleSheet("QPushButton:enabled {background:#9b352f; border:1px solid #f27866; font-weight:bold;}");
        stop = new QCheckBox("Stop after current");
        bottom->addWidget(stop);
        connect(stop, &QCheckBox::toggled, this, [this](bool on) {
            queue.stop_after_current = on;
            update_times();
        });
        cancel = button(bottom, "Cancel current", [this] { cancel_job(); });
        cancel->setEnabled(false);
        cancel->setToolTip("Cancel this job and stop the queue. The remaining jobs will stay queued.");
        bottom->addStretch();
        button(bottom, "Hide", [this] { hide(); });
        connect(list, &QTreeWidget::currentItemChanged, this, [this] { actions(); });
        connect(&timer, &QTimer::timeout, this, &QueueDialog::update_times);
        refresh();
    }

    int QueueDialog::selected() const {
        return list->indexOfTopLevelItem(list->currentItem());
    }

    void QueueDialog::actions() {
        const auto &entries = queue.entries();
        const int i = selected();
        const bool valid = i >= 0 && i < entries.size();
        const auto waiting = [&](int n) { return n >= 0 && n < entries.size() && entries.at(n).state == RenderState::Waiting; };
        up->setEnabled(waiting(i) && waiting(i - 1));
        down->setEnabled(waiting(i) && waiting(i + 1));
        remove->setEnabled(valid && i != queue.current());
        retry->setEnabled(!locked && valid && entries.at(i).retryable());
        clear->setEnabled(std::any_of(entries.cbegin(), entries.cend(), [](const QueueEntry &item) { return item.state == RenderState::Complete; }));
        folder->setEnabled(valid);
        add_full->setEnabled(!locked && has_clips);
        add_region->setEnabled(!locked && has_clips);
        start->setEnabled(!locked && queue.waiting());
        stop->setEnabled(queue.running() && queue.waiting());
        if (!valid) {
            detail->setText("Add a timeline or region, then choose an unused output filename. Jobs last until you close the timeline editor.");
            return;
        }
        const auto &item = entries.at(i);
        const auto &r = item.request;
        QString text = QDir::toNativeSeparators(r.destination) + "\n" + (r.region.isEmpty() ? "Full timeline" : r.region);
        text += QString("   /   %1 frames at %2 fps   /   %3").arg(item.frames).arg(r.job.fps).arg(r.job.output.audio);
        if (item.elapsed)
            text += "   /   Elapsed " + duration(item.elapsed);
        if (!item.error.isEmpty())
            text += "\n" + item.error.section('\n', 0, 0);
        detail->setText(text);
    }

    void QueueDialog::refresh(int row) {
        const QSignalBlocker blocker(list);
        list->clear();
        for (const auto &item : queue.entries()) {
            const auto &r = item.request;
            const auto video = QString("%1x%2  %3").arg(r.job.size.width()).arg(r.job.size.height()).arg(r.job.output.encoder);
            const QString name = r.title + "  /  " + (r.region.isEmpty() ? "Full timeline" : r.region.section("  /  ", 0, 0));
            auto *line = new QTreeWidgetItem(list, {QFileInfo(r.destination).fileName(), name, video});
            line->setToolTip(0, QDir::toNativeSeparators(r.destination));
            line->setToolTip(1, r.title + "\n" + r.region);
            switch (item.state) {
            case RenderState::Waiting: line->setText(3, "Waiting"); break;
            case RenderState::Running: line->setText(3, "Rendering"); line->setForeground(3, QColor("#8ecaff")); break;
            case RenderState::Complete: line->setText(3, "Complete"); line->setForeground(3, QColor("#87eada")); break;
            case RenderState::Failed: line->setText(3, "Failed"); line->setForeground(3, QColor("#ff9786")); break;
            case RenderState::Cancelled: line->setText(3, "Cancelled"); break;
            }
        }
        if (list->topLevelItemCount())
            list->setCurrentItem(list->topLevelItem(qBound(0, row < 0 ? queue.current() : row, list->topLevelItemCount() - 1)));
        progress->setVisible(queue.running());
        stage->setVisible(queue.running());
        stop->setChecked(queue.running() && queue.stop_after_current);
        actions();
        update_times();
        if (changed)
            changed();
    }

    void QueueDialog::set_has_clips(bool available) {
        if (has_clips != available) {
            has_clips = available;
            actions();
        }
    }

    void QueueDialog::set_exporting(bool exporting) {
        locked = exporting;
        actions();
    }

    void QueueDialog::job_started() {
        clock.start();
        fraction = 0;
        stage->setText("Checking media...");
        progress->setRange(0, 0);
        cancel->setEnabled(true);
        timer.start(1000);
        refresh();
    }

    void QueueDialog::report(int step, int total, const QString &label) {
        fraction = double(step) / total;
        stage->setText(label);
        progress->setRange(0, total);
        progress->setValue(step);
        update_times();
    }

    void QueueDialog::cancelling() {
        cancel->setEnabled(false);
        stage->setText("Cancelling...");
    }

    bool QueueDialog::job_finished(const QString &error, bool cancelled) {
        timer.stop();
        cancel->setEnabled(false);
        const int row = queue.current();
        const bool next = queue.finish(error, cancelled, clock.elapsed());
        if (!next)
            refresh(row);
        return next;
    }

    QString QueueDialog::summary() const {
        return QString("%1 completed   /   %2 failed   /   %3 cancelled   /   %4 waiting")
            .arg(queue.completed).arg(queue.failed).arg(queue.cancelled).arg(queue.waiting());
    }

    void QueueDialog::update_times() {
        const auto now = QDateTime::currentDateTime();
        const qint64 elapsed = timer.isActive() ? clock.elapsed() : 0;
        const auto estimates = queue.estimates(fraction, elapsed);
        for (int i = 0; i < estimates.size(); ++i) {
            const bool in_batch = queue.running() && (i == queue.current() || (i > queue.current() && !queue.stop_after_current));
            list->topLevelItem(i)->setText(4, in_batch ? finish_time(now, estimates.at(i)) : QString());
        }
        if (!queue.running()) {
            timing->setText(QString("%1 waiting   /   Jobs run one at a time.").arg(queue.waiting()));
            return;
        }
        const auto ms = estimates.at(queue.stop_after_current ? queue.current() : estimates.size() - 1);
        timing->setText("Elapsed " + duration(elapsed) + "   /   " + (ms < 0 ? QString("Estimating...") :
            "Remaining ~" + duration(ms) + "   /   Estimated finish " + finish_time(now, ms)));
    }
} // namespace acmxvk::timeline
