#include "timeline-editor.hpp"
#include <QtWidgets>
#include <algorithm>

namespace acmxvk::timeline {
    namespace {
        QSpinBox *position(QFormLayout *layout, const QString &label, int fps, int value, int minimum, int maximum) {
            auto *row = new QHBoxLayout;
            auto *spin = new QSpinBox;
            spin->setRange(minimum, maximum);
            spin->setValue(value);
            row->addWidget(spin, 1);
            auto *clock = new QLabel(timecode(value, fps));
            clock->setFont(QFontDatabase::systemFont(QFontDatabase::FixedFont));
            row->addWidget(clock);
            layout->addRow(label, row);
            QObject::connect(spin, qOverload<int>(&QSpinBox::valueChanged), clock, [fps, clock](int frame) {
                clock->setText(timecode(frame, fps));
            });
            return spin;
        }

        bool edit_label(QWidget *parent, const Project &project, TimelineMark &mark) {
            QDialog dialog(parent);
            dialog.setWindowTitle(mark.region() ? "Named region" : "Timeline marker");
            dialog.setMinimumWidth(400);
            auto *layout = new QFormLayout(&dialog);
            auto *name = new QLineEdit(mark.name);
            name->setMaxLength(120);
            name->setPlaceholderText(mark.region() ? "Region name" : "Marker name");
            layout->addRow("Name", name);
            const int total = project.frames();
            auto *first = position(layout, mark.region() ? "In frame" : "Frame", project.fps, mark.first, 0, total - 1);
            auto *end = mark.region() ? position(layout, "Out (excluded)", project.fps, mark.end, 1, total) : nullptr;
            auto *hint = new QLabel;
            layout->addRow(hint);
            auto *buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
            layout->addRow(buttons);
            const auto validate = [&] {
                const bool valid = !end || end->value() > first->value();
                buttons->button(QDialogButtonBox::Ok)->setEnabled(valid && !name->text().trimmed().isEmpty());
                if (end)
                    hint->setText(valid ? QString("Duration   %1 frames").arg(end->value() - first->value()) : "Out must be after In.");
            };
            QObject::connect(name, &QLineEdit::textChanged, &dialog, validate);
            QObject::connect(first, qOverload<int>(&QSpinBox::valueChanged), &dialog, validate);
            if (end)
                QObject::connect(end, qOverload<int>(&QSpinBox::valueChanged), &dialog, validate);
            QObject::connect(buttons, &QDialogButtonBox::accepted, &dialog, &QDialog::accept);
            QObject::connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
            validate();
            name->selectAll();
            name->setFocus();
            if (dialog.exec() != QDialog::Accepted)
                return false;
            mark = {name->text().trimmed(), first->value(), end ? end->value() : -1};
            return true;
        }
    }

    bool choose_render_region(QWidget *parent, const Project &project, int frame, TimelineMark &range) {
        const int total = project.frames();
        if (!total)
            return false;
        const int clip = project.at(qBound(0, frame, total - 1));
        QVector<TimelineMark> choices;
        if (range.first >= 0 && range.first < range.end && range.end <= total)
            choices.append(TimelineMark{"Current selection", range.first, range.end});
        choices.append(TimelineMark{"Current clip", project.start(clip), project.start(clip + 1)});
        const int named = choices.size();
        for (const auto &mark : project.marks)
            if (mark.region())
                choices.append(mark);
        std::stable_sort(choices.begin() + named, choices.end(), [](const auto &a, const auto &b) { return a.first < b.first; });

        QDialog dialog(parent);
        dialog.setWindowTitle("Render region");
        dialog.setMinimumWidth(440);
        auto *layout = new QFormLayout(&dialog);
        auto *source = new QComboBox;
        source->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
        source->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
        int selected = 0;
        for (int i = 0; i < choices.size(); ++i) {
            const auto &entry = choices.at(i);
            source->addItem(i < named ? entry.name : timecode(entry.first, project.fps) + "   /   " + entry.name);
            if (i >= named && entry.first == range.first && entry.end == range.end)
                selected = i;
        }
        const int custom = source->count();
        source->addItem("Custom range");
        source->setCurrentIndex(selected);
        layout->addRow("Range", source);
        auto *first = position(layout, "In frame", project.fps, choices.at(selected).first, 0, total - 1);
        auto *end = position(layout, "Out (excluded)", project.fps, choices.at(selected).end, 1, total);
        auto *duration = new QLabel;
        layout->addRow("Duration", duration);
        const auto &out = project.output;
        layout->addRow("Output", new QLabel(QString("%1 x %2 at %3 fps   /   %4\n%5   /   %6")
            .arg(project.size.width()).arg(project.size.height()).arg(project.fps).arg(out.container.toUpper(), out.encoder, out.audio)));
        if (out.warning)
            layout->addRow(new QLabel("The photosensitivity warning adds 4 seconds before the region."));
        auto *buttons = new QDialogButtonBox(QDialogButtonBox::Cancel);
        auto *save = buttons->addButton("Choose file...", QDialogButtonBox::AcceptRole);
        save->setDefault(true);
        layout->addRow(buttons);
        const auto update = [&] {
            const int count = end->value() - first->value();
            save->setEnabled(count > 0);
            duration->setText(count > 0 ? timecode(count, project.fps) + QString("   /   %1 frame%2").arg(count).arg(count == 1 ? "" : "s")
                                        : "Out must be after In.");
        };
        bool applying = false;
        QObject::connect(source, qOverload<int>(&QComboBox::currentIndexChanged), &dialog, [&](int index) {
            if (index == custom)
                return;
            const QScopedValueRollback<bool> guard(applying, true);
            first->setValue(choices.at(index).first);
            end->setValue(choices.at(index).end);
        });
        for (auto *spin : {first, end})
            QObject::connect(spin, qOverload<int>(&QSpinBox::valueChanged), &dialog, [&] {
                if (!applying)
                    source->setCurrentIndex(custom);
                update();
            });
        QObject::connect(buttons, &QDialogButtonBox::accepted, &dialog, &QDialog::accept);
        QObject::connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
        update();
        if (dialog.exec() != QDialog::Accepted || end->value() <= first->value())
            return false;
        range = {source->currentIndex() == custom ? "Custom range" : choices.at(source->currentIndex()).name, first->value(), end->value()};
        return true;
    }

    bool edit_marks(QWidget *parent, Project &project, int frame, int first, int end, MarkAction action, int &selected) {
        if (project.clips.isEmpty())
            return false;
        auto &marks = project.marks;
        const auto change = [&](QWidget *owner, MarkAction mode) {
            TimelineMark mark;
            if (mode == MarkAction::Edit) {
                mark = marks.at(selected);
            } else if (mode == MarkAction::AddRegion) {
                const int clip = project.at(frame);
                mark.first = end > first ? first : project.start(clip);
                mark.end = end > first ? end : project.start(clip + 1);
            } else {
                mark.first = frame;
            }
            if (!edit_label(owner, project, mark))
                return false;
            if (mode == MarkAction::Edit)
                marks[selected] = mark;
            else {
                selected = marks.size();
                marks.append(mark);
            }
            return true;
        };
        if (action != MarkAction::Manage)
            return change(parent, action);

        QDialog dialog(parent);
        dialog.setWindowTitle("Markers and named regions");
        dialog.resize(680, 380);
        auto *layout = new QVBoxLayout(&dialog);
        auto *help = new QLabel(end > first ? "Add a marker at the playhead or name the selected range." :
                                              "Add a marker at the playhead or name the current clip. Shift-drag the ruler to choose a different range.");
        help->setWordWrap(true);
        layout->addWidget(help);
        auto *list = new QTreeWidget;
        list->setRootIsDecorated(false);
        list->setHeaderLabels({"Name", "Type", "Start", "Out (excluded)"});
        list->setStyleSheet("QTreeWidget {background:#11161d; color:#e3ebf5; border:1px solid #354254;}"
                            "QHeaderView::section {background:#253344; color:#deebf6; padding:6px; border:0;} QTreeWidget::item {padding:5px;}"
                            "QTreeWidget::item:selected {background:#245681; color:white;}");
        list->header()->setStretchLastSection(false);
        list->header()->setSectionResizeMode(0, QHeaderView::Stretch);
        for (int column = 1; column <= 3; ++column)
            list->header()->setSectionResizeMode(column, QHeaderView::ResizeToContents);
        QVector<int> order;
        for (int i = 0; i < marks.size(); ++i)
            order.append(i);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return marks.at(a).first < marks.at(b).first; });
        for (int i : order) {
            const auto &m = marks.at(i);
            auto *item = new QTreeWidgetItem(list, {m.name, m.region() ? "Region" : "Marker", timecode(m.first, project.fps),
                                                    m.region() ? timecode(m.end, project.fps) : QString()});
            item->setData(0, Qt::UserRole, i);
            item->setForeground(1, QColor(m.region() ? "#87eada" : "#c4acff"));
            item->setToolTip(0, m.name);
            if (!list->currentItem() || m.first == frame)
                list->setCurrentItem(item);
        }
        layout->addWidget(list, 1);
        auto *buttons = new QDialogButtonBox(QDialogButtonBox::Close);
        layout->addWidget(buttons);
        auto *point = buttons->addButton("+ Marker", QDialogButtonBox::ActionRole);
        auto *region = buttons->addButton("+ Region", QDialogButtonBox::ActionRole);
        auto *edit = buttons->addButton("Edit...", QDialogButtonBox::ActionRole);
        auto *remove = buttons->addButton("Delete", QDialogButtonBox::ActionRole);
        auto *go = buttons->addButton("Go to", QDialogButtonBox::AcceptRole);
        for (auto *button : {edit, remove, go})
            button->setEnabled(!marks.isEmpty());
        (marks.isEmpty() ? point : go)->setDefault(true);
        const auto index = [&] { return list->currentItem()->data(0, Qt::UserRole).toInt(); };
        const auto apply = [&](MarkAction mode) {
            if (mode == MarkAction::Edit)
                selected = index();
            if (change(&dialog, mode))
                dialog.accept();
        };
        const auto jump = [&] {
            selected = index();
            dialog.accept();
        };
        QObject::connect(point, &QPushButton::clicked, &dialog, [&] { apply(MarkAction::AddPoint); });
        QObject::connect(region, &QPushButton::clicked, &dialog, [&] { apply(MarkAction::AddRegion); });
        QObject::connect(edit, &QPushButton::clicked, &dialog, [&] { apply(MarkAction::Edit); });
        QObject::connect(remove, &QPushButton::clicked, &dialog, [&] {
            marks.removeAt(index());
            selected = -1;
            dialog.accept();
        });
        QObject::connect(list, &QTreeWidget::itemDoubleClicked, &dialog, jump);
        QObject::connect(go, &QPushButton::clicked, &dialog, jump);
        QObject::connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
        return dialog.exec() == QDialog::Accepted;
    }
} // namespace acmxvk::timeline
