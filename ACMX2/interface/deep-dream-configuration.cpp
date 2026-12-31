#include "deep-dream-configuration.hpp"

QStringList DeepDreamConfiguration::arguments(bool headless) const {
    if (!enabled)
        return {};

    QStringList arguments;
    arguments << "--dream-model" << model_file;
    arguments << "--dream-layer" << layer;
    arguments << "--dream-iterations" << QString::number(iterations);
    arguments << "--dream-strength" << QString::number(strength, 'g', 12);
    arguments << "--dream-feedback" << QString::number(feedback, 'g', 12);
    arguments << "--dream-zoom" << QString::number(zoom, 'g', 12);
    arguments << "--dream-rotation" << QString::number(rotation, 'g', 12);
    arguments << "--dream-size" << QString::number(maximum_dimension);
    if (fp16) {
        arguments << "--dream-fp16";
    }
    arguments << "--dream-channel" << (channel < 0 ? QString("all") : QString::number(channel));
    arguments << "--dream-octaves" << QString::number(octaves);
    arguments << "--dream-octave-scale" << QString::number(octave_scale, 'g', 12);
    arguments << "--dream-jitter" << QString::number(jitter);
    arguments << "--dream-smoothing" << QString::number(smoothing);
    if (gpu_filter_first) {
        arguments << "--gpu-filter-before-dream";
    }
    if (deep_original) {
        arguments << (headless ? "--dream-headless" : "--deep-orig");
    }
    return arguments;
}
