#pragma once

#include "timeline.hpp"
#include <QColor>
#include <QWidget>

class QCheckBox;
class QComboBox;
class QLabel;
class QVBoxLayout;

namespace acmxvk::timeline {
    // The plot scrolls with the clips. Its labels share the fixed track gutter.
    class AutomationLanes : public QWidget {
      public:
        AutomationLanes(const Project &project, QWidget *parent);
        QWidget *controls = new QWidget;
        QWidget *labels = new QWidget;
        std::function<void(bool)> layout_changed;
        std::function<void()> begin_edit;
        std::function<void(int, int, const QString &, const Curve &)> commit;
        void set_expanded(bool visible);
        void load_library();
        void refresh();
        void set_view(int frame, double pixels_per_frame);

      private:
        static constexpr int row_height = 90;
        static constexpr int margin = 9;
        struct Lane {
            KeyframeParameter parameter;
            LaneRange range;
            QColor color;
            QWidget *header;
            QLabel *limits;
            QLabel *readout;
        };
        struct Point {
            int lane = -1, clip = -1, start = 0, frame = 0;
            double value = 0;
            bool existing = false;
        };
        const Project &project;
        QVector<KeyframeParameter> parameters;
        QVector<Lane> lanes;
        QVBoxLayout *rows;
        QComboBox *picker;
        QCheckBox *full_range;
        bool expanded = false;
        double scale = 1;
        int head = 0;
        Point anchor, moving;
        QPoint press;
        Curve draft;
        int next_color = 0;

        void add(int index);
        void remove(int index);
        void resize_lanes(bool reveal);
        void readouts();
        void cancel_drag();
        Point locate(QPoint pos) const;
        double value_at(int lane, int y) const;
        double ordinate(int lane, double value) const;
        void paintEvent(QPaintEvent *event) override;
        void mousePressEvent(QMouseEvent *event) override;
        void mouseMoveEvent(QMouseEvent *event) override;
        void mouseReleaseEvent(QMouseEvent *event) override;
        void keyPressEvent(QKeyEvent *event) override;
        void focusOutEvent(QFocusEvent *event) override;
    };
} // namespace acmxvk::timeline
