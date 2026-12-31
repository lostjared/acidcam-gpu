#include "timeline-editor.hpp"
#include "timeline-random.hpp"
#include <QtWidgets>
#include <algorithm>

namespace acmxvk::timeline {
    bool edit_random_effects(QWidget *parent, Project &project, int index, const QStringList &shaders, int &first, int end, bool &preview) {
        if (index < 0 || index >= project.clips.size())
            return false;
        const auto available = available_random_shaders(project.library, shaders);
        if (available.isEmpty()) {
            QMessageBox::information(parent, "Random FX", "Choose a library with compiled shaders in the Shader chain tab first.");
            return false;
        }
        const int total = project.frames();
        const bool selection = first < end;
        QDialog dialog(parent);
        dialog.setWindowTitle("Random FX");
        dialog.resize(820, 490);
        dialog.setStyleSheet("QLabel#summary {color:#78d7e6; font-weight:bold; font-size:14px;}"
                             "QPlainTextEdit {background:#11161d; color:#e1efff; font-size:13px; border:1px solid #364152; padding:6px;}");
        auto *root = new QVBoxLayout(&dialog);
        auto *columns = new QHBoxLayout;
        root->addLayout(columns, 1);
        auto *controls = new QVBoxLayout;
        auto *right = new QVBoxLayout;
        columns->addLayout(controls, 2);
        columns->addLayout(right, 3);
        auto *form = new QFormLayout;
        controls->addLayout(form);
        const auto number = [&](const QString &label, int lo, int hi, int initial) {
            auto *box = new QSpinBox;
            box->setRange(lo, hi);
            box->setValue(initial);
            box->setKeyboardTracking(false);
            box->setAccessibleName(label);
            form->addRow(label, box);
            return box;
        };
        enum Scope { ClipOnly, Timeline, Range };
        auto *scope = new QComboBox;
        scope->addItem(QString("Selected clip %1").arg(index + 1), ClipOnly);
        scope->addItem("Entire timeline", Timeline);
        scope->addItem("Frame range", Range);
        scope->setCurrentIndex(selection ? Range : ClipOnly);
        form->addRow("Target", scope);
        auto *from = number("First frame", 0, total - 1, selection ? first : project.start(index));
        auto *last = number("Last frame", 0, total - 1, selection ? end - 1 : project.start(index) + project.clips[index].frames() - 1);
        auto *change = new QComboBox;
        change->addItem("One chain", RandomOptions::Once);
        change->addItem("Each clip", RandomOptions::PerClip);
        change->addItem("Every N frames", RandomOptions::Interval);
        change->addItem(project.peak_markers ? "At peaks" : "At beats", RandomOptions::Markers);
        change->setCurrentIndex(RandomOptions::PerClip);
        form->addRow("Change at", change);
        auto *interval = number("Interval", 1, total, project.fps);
        interval->setSuffix(" frames");
        auto *type = new QComboBox;
        type->addItems({"All shaders", "Fragment only", "Compute only"});
        form->addRow("Shader type", type);
        auto *filter = new QLineEdit;
        filter->setPlaceholderText("Match shader names...");
        filter->setClearButtonEnabled(true);
        form->addRow("Name filter", filter);
        const int limit = std::min(64, int(available.size()));
        auto *minimum = number("Min passes", 1, limit, 1);
        auto *maximum = number("Max passes", 1, limit, 3);
        auto *action = new QComboBox;
        action->addItems({"Replace chain A", "Append to chain A"});
        form->addRow("Apply mode", action);
        const auto new_seed = [] { return QRandomGenerator::global()->bounded(1000000000); };
        auto *seed = number("Seed", 0, 999999999, new_seed());
        seed->setToolTip("Use the same seed, shader pool and timing to repeat a result.");
        auto *roll = new QPushButton("Reroll");
        roll->setAutoDefault(false);
        controls->addWidget(roll);
        controls->addStretch();
        auto *summary = new QLabel;
        summary->setObjectName("summary");
        right->addWidget(summary);
        auto *time = new QLabel;
        right->addWidget(time);
        auto *list = new QPlainTextEdit;
        list->setReadOnly(true);
        list->setAccessibleName("Generated shader chains");
        right->addWidget(list, 1);
        auto *notice = new QLabel;
        notice->setWordWrap(true);
        right->addWidget(notice);
        auto *hint = new QLabel("Shift-drag the ruler to select a range. New cuts restart shader timing, history and Deep Dream feedback. Chain B, keyframes and audio settings are retained.");
        hint->setWordWrap(true);
        hint->setStyleSheet("color:#adbed2;");
        root->addWidget(hint);
        auto *buttons = new QDialogButtonBox(QDialogButtonBox::Cancel);
        auto *apply = buttons->addButton("Apply", QDialogButtonBox::AcceptRole);
        apply->setStyleSheet("QPushButton:enabled {background:#245681; border-color:#5d92c9;}");
        auto *play = buttons->addButton("Apply && preview", QDialogButtonBox::ActionRole);
        root->addWidget(buttons);

        RandomPlan plan;
        const auto generate = [&] {
            RandomOptions o;
            o.first = from->value();
            o.end = last->value() + 1;
            o.clip = scope->currentIndex() == ClipOnly ? index : -1;
            o.change = static_cast<RandomOptions::Change>(change->currentData().toInt());
            o.interval = interval->value();
            interval->setEnabled(o.change == RandomOptions::Interval);
            o.minimum = minimum->value();
            o.maximum = maximum->value();
            o.seed = seed->value();
            o.append = action->currentIndex() == 1;
            QStringList pool;
            const auto query = filter->text().trimmed();
            for (const auto &shader : available) {
                if (type->currentIndex() == 1 && !shader.endsWith(".frag.spv", Qt::CaseInsensitive))
                    continue;
                if (type->currentIndex() == 2 && !shader.endsWith(".comp.spv", Qt::CaseInsensitive))
                    continue;
                if (shader.contains(query, Qt::CaseInsensitive))
                    pool.append(shader);
            }
            plan = random_plan(project, o, pool);
            summary->setText(QString("%1 available    /    %2").arg(pool.size()).arg(plan.regions.size() == 1 ? "1 section" : QString("%1 sections").arg(plan.regions.size())));
            time->setText(timecode(o.first, project.fps) + "   to   " + timecode(o.end - 1, project.fps) + "   (inclusive)");
            QStringList lines;
            bool changed = false;
            for (const auto &region : plan.regions) {
                const auto &c = project.clips[region.clip];
                changed |= c.shaders != region.shaders;
                lines << QString("Clip %1    /    Frames %2 - %3").arg(region.clip + 1).arg(region.first).arg(region.end - 1)
                      << region.shaders.join("  >  ") << "";
            }
            list->setPlainText(lines.join('\n'));
            apply->setEnabled(changed);
            play->setEnabled(changed);
            notice->setStyleSheet(changed ? "color:#afc2d9;" : "color:#ffbf74;");
            if (!plan.error.isEmpty())
                notice->setText(plan.error);
            else if (!changed)
                notice->setText("These chains are already applied. Change the filter or reroll.");
            else if (plan.skipped)
                notice->setText(QString("Skipped %1 changes to preserve transition overlaps.").arg(plan.skipped));
            else
                notice->setText("Each draw uses distinct shaders. The list shows chain A, including any overlap between clips.");
        };
        const auto target = [&] {
            if (scope->currentIndex() != Range) {
                const QSignalBlocker a(from), b(last);
                const bool whole = scope->currentIndex() == Timeline;
                from->setValue(whole ? 0 : project.start(index));
                last->setValue(whole ? total - 1 : from->value() + project.clips[index].frames() - 1);
            }
            generate();
        };
        QObject::connect(scope, qOverload<int>(&QComboBox::currentIndexChanged), &dialog, target);
        for (auto *spin : {from, last})
            QObject::connect(spin, qOverload<int>(&QSpinBox::valueChanged), &dialog, [&] {
                const QSignalBlocker block(scope);
                scope->setCurrentIndex(Range);
                generate();
            });
        for (auto *spin : {minimum, maximum, interval, seed})
            QObject::connect(spin, qOverload<int>(&QSpinBox::valueChanged), &dialog, generate);
        for (auto *box : {change, type, action})
            QObject::connect(box, qOverload<int>(&QComboBox::currentIndexChanged), &dialog, generate);
        QObject::connect(filter, &QLineEdit::textChanged, &dialog, generate);
        QObject::connect(roll, &QPushButton::clicked, &dialog, [&] { seed->setValue(new_seed()); });
        QObject::connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
        QObject::connect(apply, &QPushButton::clicked, &dialog, &QDialog::accept);
        QObject::connect(play, &QPushButton::clicked, &dialog, [&] {
            preview = true;
            dialog.accept();
        });
        generate();
        if (dialog.exec() != QDialog::Accepted || !plan.apply(project))
            return false;
        first = plan.regions.first().first;
        return true;
    }
} // namespace acmxvk::timeline
