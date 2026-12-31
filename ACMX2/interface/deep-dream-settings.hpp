#ifndef DEEP_DREAM_SETTINGS_HPP
#define DEEP_DREAM_SETTINGS_HPP

#include "deep-dream-configuration.hpp"
#include <QDialog>

class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QLabel;
class QLineEdit;
class QPushButton;
class QSpinBox;

class DeepDreamSettingsDialog : public QDialog {
    Q_OBJECT

  public:
    explicit DeepDreamSettingsDialog(bool gpu_filter_enabled, QWidget *parent = nullptr, const DeepDreamConfiguration *clip = nullptr);
    [[nodiscard]] DeepDreamConfiguration configuration() const;

  signals:
    void settingsApplied();

  private slots:
    void browse_model();
    void randomize_settings();
    void apply_settings();
    void accept_settings();

  private:
    [[nodiscard]] bool validate_settings();
    void commit_editor_values();
    void load_ui_state();
    void load_configuration(const DeepDreamConfiguration &config);
    void save_ui_state();
    void update_enabled_state();
    void refresh_model_metadata(bool report_error);

    bool gpu_filter_available = false;
    bool clip_mode = false;
    QCheckBox *enable_check_box = nullptr;
    QLineEdit *model_file_edit = nullptr;
    QPushButton *browse_model_button = nullptr;
    QLabel *model_metadata_label = nullptr;
    QComboBox *layer_combo_box = nullptr;
    QSpinBox *iterations_spin_box = nullptr;
    QDoubleSpinBox *strength_spin_box = nullptr;
    QDoubleSpinBox *feedback_spin_box = nullptr;
    QDoubleSpinBox *zoom_spin_box = nullptr;
    QDoubleSpinBox *rotation_spin_box = nullptr;
    QCheckBox *native_size_check_box = nullptr;
    QSpinBox *maximum_dimension_spin_box = nullptr;
    QCheckBox *fp16_check_box = nullptr;
    QSpinBox *channel_spin_box = nullptr;
    QSpinBox *octaves_spin_box = nullptr;
    QDoubleSpinBox *octave_scale_spin_box = nullptr;
    QSpinBox *jitter_spin_box = nullptr;
    QSpinBox *smoothing_spin_box = nullptr;
    QCheckBox *gpu_filter_first_check_box = nullptr;
    QCheckBox *deep_original_check_box = nullptr;
};

#endif
