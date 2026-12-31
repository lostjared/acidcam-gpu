#pragma once

#include "timeline-queue.hpp"
#include <QDialog>
#include <QElapsedTimer>
#include <QTimer>

class QCheckBox;
class QLabel;
class QProgressBar;
class QTreeWidget;

namespace acmxvk::timeline {
    class QueueDialog : public QDialog {
      public:
        explicit QueueDialog(QWidget *parent);
        RenderQueue queue;
        std::function<void(bool)> add_job;
        std::function<void()> start_queue, cancel_job, changed;

        void refresh(int row = -1);
        void set_has_clips(bool has_clips);
        void set_exporting(bool exporting);
        void job_started();
        void report(int step, int total, const QString &label);
        bool job_finished(const QString &error, bool cancelled);
        void cancelling();
        QString summary() const;

      private:
        QTreeWidget *list;
        QLabel *detail, *timing, *stage;
        QProgressBar *progress;
        QPushButton *add_full, *add_region, *up, *down, *remove, *retry, *clear, *folder, *start, *cancel;
        QCheckBox *stop;
        QElapsedTimer clock;
        QTimer timer;
        double fraction = 0;
        bool has_clips = false;
        bool locked = false;
        int selected() const;
        void actions();
        void update_times();
    };
} // namespace acmxvk::timeline
