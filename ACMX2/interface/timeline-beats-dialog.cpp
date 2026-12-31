#include "timeline-beats.hpp"
#include "timeline-editor.hpp"
#include <QtConcurrent>
#include <QtWidgets>

namespace acmxvk::timeline {
    bool edit_beats(QWidget *parent, Project &project, const QString &ffmpeg, const ToolLog &log) {
        QDialog dialog(parent);
        dialog.setWindowTitle("Beat detection");
        dialog.setMinimumWidth(480);
        auto *layout = new QVBoxLayout(&dialog);
        auto *settings = new QWidget;
        layout->addWidget(settings);
        auto *form = new QFormLayout(settings);
        auto *source = new QComboBox;
        source->addItem("Timeline mix", 0);
        source->addItem("A1   Linked soundtrack", 1);
        for (int lane : {2, 3}) {
            for (const auto &clip : project.audio_clips) {
                if (clip.lane == lane) {
                    source->addItem(QString("A%1   Independent audio").arg(lane), lane);
                    break;
                }
            }
        }
        if (project.reactivity.external())
            source->addItem("External reactivity file", -1);
        form->addRow("Analyze", source);
        auto *mode = new QComboBox;
        mode->addItems({"Beats", "Audio peaks"});
        form->addRow("Detection", mode);
        auto *sensitivity = new QSpinBox;
        sensitivity->setRange(1, 100);
        sensitivity->setValue(50);
        form->addRow("Beat sensitivity", sensitivity);
        auto *threshold = new QSpinBox;
        threshold->setRange(-60, -1);
        threshold->setValue(-12);
        threshold->setSuffix(" dBFS");
        form->addRow("Peak threshold", threshold);
        auto *spacing = new QSpinBox;
        spacing->setRange(50, 2000);
        spacing->setSingleStep(25);
        spacing->setValue(250);
        spacing->setSuffix(" ms");
        form->addRow("Minimum spacing", spacing);
        auto *note = new QLabel;
        note->setWordWrap(true);
        layout->addWidget(note);
        auto *analyze = new QPushButton("Analyze audio");
        layout->addWidget(analyze);
        auto *progress = new QProgressBar;
        progress->hide();
        layout->addWidget(progress);
        auto *result = new QLabel;
        result->setWordWrap(true);
        result->setTextFormat(Qt::PlainText);
        layout->addWidget(result);
        auto *buttons = new QDialogButtonBox(QDialogButtonBox::Cancel);
        auto *apply = buttons->addButton("Apply markers", QDialogButtonBox::AcceptRole);
        auto *clear = buttons->addButton("Clear markers", QDialogButtonBox::ResetRole);
        clear->setEnabled(!project.beat_markers.isEmpty());
        layout->addWidget(buttons);

        BeatResult detected;
        std::atomic_bool cancel{false};
        QFutureWatcher<BeatResult> watcher;
        const auto reset = [&] {
            const bool peaks = mode->currentIndex() == 1;
            sensitivity->setEnabled(!peaks);
            threshold->setEnabled(peaks);
            note->setText((peaks ? QString("Mark the loudest point in each passage above the threshold. ") : QString("Mark rhythmic attacks. Increase sensitivity for softer beats. ")) + (source->currentData().toInt() == 0 ? "The mix respects mutes and volume before export encoding." : "An isolated track includes muted clips and follows volume and fades."));
            result->setText(QString("%1 detected markers. Named markers and regions are kept.").arg(project.beat_markers.size()));
            apply->setEnabled(false);
        };
        for (auto *choice : {source, mode})
            QObject::connect(choice, qOverload<int>(&QComboBox::currentIndexChanged), &dialog, reset);
        for (auto *spin : {sensitivity, threshold, spacing})
            QObject::connect(spin, qOverload<int>(&QSpinBox::valueChanged), &dialog, reset);
        mode->setCurrentIndex(project.peak_markers ? 1 : 0);
        reset();
        QObject::connect(clear, &QPushButton::clicked, &dialog, [&] {
            project.beat_markers.clear();
            project.peak_markers = false;
            dialog.accept();
        });
        QObject::connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
        QObject::connect(apply, &QPushButton::clicked, &dialog, [&] {
            project.beat_markers = detected.markers;
            project.peak_markers = mode->currentIndex() == 1;
            dialog.accept();
        });
        QObject::connect(&watcher, &QFutureWatcher<BeatResult>::finished, &dialog, [&] {
            detected = watcher.result();
            settings->setEnabled(true);
            analyze->setEnabled(true);
            clear->setEnabled(!project.beat_markers.isEmpty());
            progress->hide();
            if (!detected.error.isEmpty()) {
                result->setText("Analysis failed. " + detected.error.left(240));
                log("Beat detection failed. " + detected.error);
            } else if (detected.markers.isEmpty()) {
                result->setText("No markers found. Check the audio source or adjust the detection settings.");
            } else {
                QString text = QString("%1 markers found. First at %2.").arg(detected.markers.size()).arg(timecode(detected.markers.first(), project.fps));
                if (detected.bpm > 0)
                    text += QString(" Estimated tempo %1 BPM.").arg(detected.bpm, 0, 'f', 1);
                result->setText(text);
                log(text);
                apply->setEnabled(true);
            }
        });
        QObject::connect(analyze, &QPushButton::clicked, &dialog, [&] {
            const BeatOptions options{source->currentData().toInt(), mode->currentIndex() == 1, sensitivity->value(), threshold->value(), spacing->value()};
            settings->setEnabled(false);
            analyze->setEnabled(false);
            apply->setEnabled(false);
            clear->setEnabled(false);
            progress->setValue(0);
            progress->show();
            result->setText("Analyzing the timeline...");
            const auto report = [progress](int value, int, const QString &) { QMetaObject::invokeMethod(progress, [progress, value] { progress->setValue(value); }, Qt::QueuedConnection); };
            const auto output = [&dialog, log](const QString &text) { QMetaObject::invokeMethod(&dialog, [log, text] { log(text); }, Qt::QueuedConnection); };
            watcher.setFuture(QtConcurrent::run([&, options, report, output] { return detect_beats(project, ffmpeg, options, cancel, report, output); }));
        });
        const bool accepted = dialog.exec() == QDialog::Accepted;
        cancel = true;
        watcher.waitForFinished();
        return accepted;
    }
} // namespace acmxvk::timeline
