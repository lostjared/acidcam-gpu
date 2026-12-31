#pragma once

#include <QStringList>

struct DeepDreamConfiguration {
    bool enabled = false;
    QString model_file;
    QString layer = "relu4_2";
    int iterations = 1;
    double strength = 0.05;
    double feedback = 0.9;
    double zoom = 1.01;
    double rotation = 0.1;
    int maximum_dimension = 512;
    bool fp16 = false;
    int channel = -1;
    int octaves = 1;
    double octave_scale = 1.4;
    int jitter = 0;
    int smoothing = 0;
    bool gpu_filter_first = false;
    bool deep_original = false;

    QStringList arguments(bool headless) const;
};
