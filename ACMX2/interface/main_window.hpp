// #define BUILD_BUNDLE
// uncomment above if building BUNDLE

#ifndef __APP_WINDOW_H_
#define __APP_WINDOW_H_

/**
 * @file main_window.hpp
 * @brief Main launcher window for ACMX2/ACMXVK shader selection and execution.
 */
#include "../shader_selection_shm.hpp"
#include "backend.hpp"
#include "deep-dream-settings.hpp"
#include "editor.hpp"
#include "effect-pack-controls.hpp"
#include "gpufilter.hpp"
#include "midi-settings.hpp"
#include "playlist.hpp"
#include "prop.hpp"
#include "shader.hpp"
#include "shaderlibrary.hpp"
#include "shaderpass.hpp"
#include "version_info.hpp" //defines VERSION_INFO
#include <QActionGroup>
#include <QDateTime>
#include <QFile>
#include <QHash>
#include <QList>
#include <QMainWindow>
#include <QMenuBar>
#include <QPointer>
#include <QProcess>
#include <QSettings>
#include <QStringList>
#include <QTextEdit>
#include <QTreeWidget>
#include <random>

class CustomUniformDialog;
class DeepDreamSettingsDialog;
class EffectPackBrowser;
class StableDiffusionSettingsDialog;
class LibraryBuilderDialog;
class QDialog;
class QProgressDialog;
class QTabWidget;
class QTimer;
class UniformReferenceDialog;

/**
 * @brief Primary ACMX desktop UI.
 *
 * Manages shader discovery, process launch arguments, and related option dialogs.
 */
class MainWindow : public QMainWindow {
    Q_OBJECT
  public:
    MainWindow(QWidget *parent = 0) : QMainWindow(parent) { initControls(); }
    /// @brief Build menus, actions, widgets, and signal wiring.
    void initControls();
    /// @brief Append timestamped text to the UI log output.
    /// @param message Text to append to the launcher log.
    void Log(const QString &message);
    /// @brief Write raw text to the lower output pane.
    /// @param message Text block to display.
    void Write(const QString &message);
    /// @brief Load shader names from index/cache for the provided path.
    /// @param path Shader directory path to scan.
    /// @param force When true, bypass index timestamp checks and reload.
    /// @return true if shader list was loaded successfully.
    bool loadShaders(const QString &path, bool force = false);
    /// @brief Refresh shader index metadata timestamp.
    void updateIndex();
    QDateTime indexTimestamp;
    QString activeShaderManifestPath;
  public slots:
    void fileOpenProp();
    void menuLoadLibrary();
    void fileExit();
    void runSelected();
    void runAll();
    void copyCommand();
    void cameraSettings();
    /// @brief Handle shader list selection changes.
    /// @param i Selected model index.
    void listClicked(const QModelIndex &i);
    void newList();
    void newShader();
    void menuUp();
    void menuDown();
    void menuRemove();
    void menuSetCurrentShader();
    void menuAudioSettings();
    void menuSort();
    void menuShuffle();
    void menuSearch();
    void menuFindNext();
    void menuGPUFilterSettings();
    void menuDeepDreamSettings();
    void menuStableDiffusionSettings();
    void menuEffectPacks();
    void menuShaderPassSettings();
    void menuPlaylistSettings();
    void menuLibraryBuilder();
    void menuBuildShaderCache();
    void menuFixBuild();
    void menuRunFromCache();
    void menuCleanShaderCache();
    void menuRemoveBroken();
    void menuMidiSettings();
    void menuMetadataViewer();
    void menuWatermarkSettings();
    void menuCustomUniforms();
    void menuUniformReference();
    void menuNewProject();
    void menuSaveProject();
    void menuSaveProjectAs();
    void menuExportProject();
    void menuImportPreset();
    void menuToggleDisplayFilter(bool checked);
    void openCustomStyleEditor();

  protected:
    /// @brief Add shader to list if it is valid and not already present.
    /// @param shaderName Candidate shader identifier.
    /// @return true if the shader was added.
    bool addShaderToList(const QString &shaderName);

    void closeEvent(QCloseEvent *event) override {
        if (process->state() == QProcess::Running) {
            process->terminate();
            if (!process->waitForFinished(10000)) {
                process->kill();
            }
        }
        if (hdr10Process && hdr10Process->state() == QProcess::Running) {
            hdr10Process->terminate();
            if (!hdr10Process->waitForFinished(10000)) {
                hdr10Process->kill();
            }
        }
        if (liveShaderCompileProcess && liveShaderCompileProcess->state() == QProcess::Running) {
            liveShaderCompileProcess->terminate();
            if (!liveShaderCompileProcess->waitForFinished(5000)) {
                liveShaderCompileProcess->kill();
            }
        }
        if (editorPreviewProcess && editorPreviewProcess->state() == QProcess::Running) {
            editorPreviewProcess->kill();
            editorPreviewProcess->waitForFinished(2000);
        }
        for (const QString &path : editorPreviewTemporaryFiles)
            QFile::remove(path);
        if (!liveShaderCompileInput.isEmpty())
            QFile::remove(liveShaderCompileInput);
        cleanupShaderSelectionSharedMemory();
        QMainWindow::closeEvent(event);
    }

  private:
    QTreeWidget *list_view;
    QStringList items;
    QTextEdit *bottomTextBox;
    /// @brief Repopulate the shader tree widget from the current `items` list,
    ///        recomputing Last Modified, Compile Health, and Type columns.
    void populateShaderTree();
    /// @brief Refresh per-shader metadata without rebuilding or reordering the list.
    void refreshShaderTreeMetadata();
    /// @brief Compile-health status for a single shader.
    enum class CompileHealth { Unknown, Cached, Failed, Stale };
    /// @brief Cached map of shader stem -> failed flag for the current library.
    QHash<QString, bool> shaderCacheStatus;
    /// @brief Modification time of the shader cache file when last read.
    QDateTime shaderCacheMTime;
    /// @brief Refresh `shaderCacheStatus` from the on-disk shader cache.
    void refreshShaderCacheStatus();
    /// @brief Return the filename in the Name column for the current selection.
    QString currentShaderName() const;
    /// @brief Return the row index of the current selection, or -1.
    int currentShaderRow() const;
    /// @brief Select the row at @p row and scroll it into view.
    void selectShaderRow(int row);
    /// @brief Open or focus an editor for a shader source location.
    void openShaderEditor(const QString &filePath, int lineNumber = 1, int columnNumber = 0, int matchLength = 0);
    /// @brief Validate, load, persist, and remember a shader library directory.
    bool loadLibraryPath(const QString &path);
    bool savePreset(const QString &path, const QString &outputExtension, bool exportProject = false);
    bool savePresetSynchronously(const QString &path);
    bool importPreset(const QString &path);
    bool applyProjectDocument(const QString &path, const QJsonDocument &document);
    void ensureEffectPackBrowser();
    void set_current_project_path(const QString &path);
    void addRecentPreset(const QString &path);
    void updateRecentPresetsMenu();
    /// @brief Add a library directory to the persisted recent-libraries list.
    void addRecentLibrary(const QString &path);
    /// @brief Rebuild the File > Load Recent submenu from persisted settings.
    void updateRecentLibrariesMenu();
    /// @brief Select the active rendering backend and restore its paths.
    void set_backend(acmx2::Backend backend, bool persist = true);
    /// @brief Update title, actions, and status text for the active backend.
    void update_backend_ui();
    void publishEffectPackToRunningProcess(const QString &manifest_path, const QVector<EffectPackUniformValue> &values, const DeepDreamConfiguration &dream);
    void publishEffectPackUniformsToRunningProcess(const QVector<EffectPackUniformValue> &values);
    DeepDreamConfiguration regular_deep_dream_configuration() const;
    /// @brief Return whether the active backend can be launched.
    bool backend_launch_available() const;
    enum class PendingAcmxvkAction { None, RunSelected, RunAll, RecordPerformance, CopyCommand };
    void launchAll(bool record_performance);
    void openTimeline(const QString &performance = {});
    enum class AcmxvkBuildMode { Strict, Fix, Prune };
    /// @brief Offer to rebuild a stale or incomplete ACMXVK source library.
    void prompt_acmxvk_rebuild(const QString &reason, PendingAcmxvkAction resume_action);
    /// @brief Start a strict, failure-tolerant, or destructive ACMXVK build.
    void start_acmxvk_build(const QString &build_path, AcmxvkBuildMode mode);
    QMenu *fileMenu = nullptr;
    QMenu *projectMenu = nullptr;
    QMenu *loadRecentMenu = nullptr;
    QMenu *backendMenu = nullptr;
    QMenu *cameraMenu = nullptr;
    QMenu *playbackMenu = nullptr;
    QMenu *recentPresetsMenu = nullptr;
    QMenu *runMenu = nullptr;
    QMenu *listMenu = nullptr;
    QMenu *viewMenu = nullptr;
    QMenu *helpMenu = nullptr;
    QAction *fileMenu_loadLibrary = nullptr, *fileMenu_prop = nullptr, *fileMenu_exit = nullptr;
    QAction *cameraSet = nullptr, *audioSet = nullptr;
    QAction *runMenu_select = nullptr, *runMenu_all = nullptr;
    QAction *runMenu_copyCommand = nullptr;
    QActionGroup *backendActionGroup = nullptr;
    QAction *backendAcmx2Action = nullptr;
    QAction *backendAcmxvkAction = nullptr;
    QAction *play_repeat = nullptr, *play_stop = nullptr;
    QAction *normalizedTimeAction = nullptr;
    QAction *listMenu_new = nullptr, *listMenu_shader = nullptr, *listMenu_remove = nullptr, *listMenu_set_current = nullptr, *listMenu_up = nullptr, *listMenu_down = nullptr, *listMenu_shuffle = nullptr, *listMenu_sort = nullptr;
    QAction *libraryBuilderAction = nullptr;
    QAction *effectPacksAction = nullptr;
    QAction *timelineAction = nullptr;
    QAction *recordPerformanceAction = nullptr;
    QString performancePath;
    EffectPackBrowser *effectPackBrowser = nullptr;
    DeepDreamConfiguration active_effect_pack_dream;
    QAction *helpMenu_about = nullptr;
    QAction *helpMenu_uniformReference = nullptr;
    QAction *listMenu_findNext = nullptr;
    QAction *listMenu_findInFiles = nullptr;
    QString lastSearchText;
    int lastFoundIndex = -1;
    acmx2::Backend active_backend = acmx2::Backend::Acmx2;
    QString executable_path;
    bool cuda_available = false;
    bool cuda_device_available = false;
    bool audio_available = false;
    bool midi_available = false;
    bool dnn_available = false;
    bool deep_dream_available = false;
    bool stable_diffusion_available = false;
    void detectCudaSupport();
    void detectFeatureSupport();
    QAction *listMenu_search = nullptr;
    QString shader_path;
    QProcess *process = nullptr;
    QProcess *hdr10Process = nullptr;
    bool convert_to_hdr10 = false;
    QSize camera_res, screen_res;
    unsigned int camera_index;
    QString video_file;
    QString graphics_file;
    QString prefix_path;
    QString output_file;
    QString current_project_path;
    QString project_output_directory;
    QString project_output_filename;
    bool show_shader_library_load_progress = false;
    QPointer<QProgressDialog> shader_library_progress_dialog;
    bool save_output_log = false;
    bool photosensitivity_warning = false;
    QFile output_run_log;
    double output_fps = 24.0f;
    QString encode_preset = "medium";
    QString encode_tune; // empty => "none"
    int encode_crf = 18;
    QString encode_rate_control = "quality";
    QString encode_bitrate = "10M";
    QString encode_codec = "auto";
    QString encode_parameters;
    bool encode_realtime = false;
    bool encode_no_drop = false;
    bool encode_constant_frame_rate = false;
    bool encode_fill_pts_gaps = false;
    bool maximize_fps = false;
    bool use_source_fps = false;
    bool use_source_audio = false;
    /// @brief Join list items into a comma-separated argument string.
    /// @param lst Input list of values.
    /// @return Concatenated string for command-line usage.
    QString concatList(const QStringList lst);
    /// @brief Build acmx2 command-line arguments from current UI state.
    /// @param arguments Output list to populate with command-line tokens.
    /// @param resume_action Action to resume after an ACMXVK build, if needed.
    /// @param include_extra_arguments Append the persisted user arguments when true.
    /// @return true if arguments were built, false on user-facing error.
    bool buildRunArguments(QStringList &arguments, PendingAcmxvkAction resume_action = PendingAcmxvkAction::None, bool include_extra_arguments = true, const QString &output_override = QString());
    void beginOutputRunLog(const QString &command, const QString &run_output_file = QString());
    void appendOutputRunLog(const QString &message);
    void finishOutputRunLog(int exitCode, QProcess::ExitStatus exitStatus);
    /// @brief Run ffmpeg to convert the just-produced acmx2 output (assumed
    ///        HLG HDR) into HDR10 (HEVC NVENC, BT.2020 / SMPTE2084) and pipe
    ///        ffmpeg's stdout/stderr to the main log window.
    void runHdr10Conversion();
    QVector<QPointer<TextEditor>> open_files;
    QPointer<QDialog> shaderEditorWorkspace;
    QTabWidget *shaderEditorTabs = nullptr;
    /// @brief Read an entire text file into memory.
    /// @param filePath Path to source file.
    /// @return File contents, or empty string on failure.
    QString readFileContents(const QString &filePath);
    /// @brief Normalize shader names for filesystem/process safety.
    /// @param name Raw shader name.
    /// @return Sanitized shader name.
    QString sanitizeShaderName(const QString &name);
    void cleanupClosedEditors();
    void ensureShaderEditorWorkspace();
    /// @brief Restore persisted Session Settings into the launcher's runtime state.
    void loadSessionSettings();
    bool audio_enabled = false;
    unsigned int audio_channels = 2;
    float audio_sense = 0.25f;
    bool audio_passthrough = false;
    bool record_audio = false;
    double record_volume = 1.0;
    bool cache_enabled = false;
    int cache_delay = 1;
    int cache_size = 8;
    bool full_screen_value = false;
    bool enable_vsync = false;
    int monitor_index = 0;
    bool copy_audio = false;
    bool enable_3d = false;
    bool onnx_model_enabled = false;
    QString onnx_model;
    int audio_input = -1;
    int audio_output = -1;
    QString audio_file;
    bool audio_trunc = false;
    bool audio_repeat = false;
    bool audio_buffers_enabled = false;
    int audio_buffer_frames = 8;
    double audio_warm_rate = 0.5;
    QString model_file;
    bool gpu_filter_enabled = false;
    QString gpu_filter_indices;
    int gpu_buffer_size = 8;
    QAction *gpuFilterAction;
    QPointer<GPUFilterDialog> gpuFilterDialog;
    bool deep_dream_enabled = false;
    QString deep_dream_model;
    QString deep_dream_layer = "relu4_2";
    int deep_dream_iterations = 1;
    double deep_dream_strength = 0.05;
    double deep_dream_feedback = 0.9;
    double deep_dream_zoom = 1.01;
    double deep_dream_rotation = 0.1;
    int deep_dream_maximum_dimension = 512;
    bool deep_dream_fp16 = false;
    int deep_dream_channel = -1;
    int deep_dream_octaves = 1;
    double deep_dream_octave_scale = 1.4;
    int deep_dream_jitter = 0;
    int deep_dream_smoothing = 0;
    bool deep_dream_gpu_filter_first = false;
    bool deep_dream_original = false;
    QAction *deepDreamAction = nullptr;
    QPointer<DeepDreamSettingsDialog> deepDreamSettingsDialog;
    bool stable_diffusion_enabled = false;
    QString stable_diffusion_model;
    QString stable_diffusion_upscale_model;
    QStringList stable_diffusion_lora_files;
    QList<double> stable_diffusion_lora_multipliers;
    QString stable_diffusion_prompt;
    QString stable_diffusion_negative_prompt;
    QString stable_diffusion_server = "sd-server";
    QString stable_diffusion_server_arguments;
    int stable_diffusion_server_port = 1234;
    int stable_diffusion_width = 576;
    int stable_diffusion_height = 320;
    int stable_diffusion_upscale_working_width = 0;
    int stable_diffusion_upscale_working_height = 0;
    int stable_diffusion_steps = 12;
    double stable_diffusion_strength = 0.35;
    double stable_diffusion_cfg_scale = 5.0;
    int stable_diffusion_seed = 1234;
    QString stable_diffusion_sampler = "euler_a";
    QString stable_diffusion_scheduler = "discrete";
    bool stable_diffusion_upscale = false;
    bool stable_diffusion_upscale_only = false;
    QAction *stableDiffusionAction = nullptr;
    QPointer<StableDiffusionSettingsDialog> stableDiffusionSettingsDialog;
    QAction *shaderPassAction;
    QPointer<ShaderPassDialog> shaderPassDialog;
    QPointer<PlaylistDialog> playlistDialog;
    QPointer<LibraryBuilderDialog> libraryBuilderDialog;
    QAction *styleSheetAction;
    QAction *buildCacheAction;
    QAction *fixBuildAction;
    QAction *runFromCacheAction;
    QAction *cleanShaderCacheAction;
    QAction *removeBrokenAction;
    QString baseAppStyleSheet;
    QString customStyleSheet;
    void applyMainViewStyles(bool customStyleEnabled);
    /// @brief Apply or remove the custom stylesheet override.
    /// @param enable True to apply, false to revert.
    void applyCustomStyleSheet(bool enable);
    bool shader_pass_enabled = false;
    QStringList shader_pass_names;
    /// @brief Map selected shader-pass names back to numeric indices.
    /// @return Comma-separated list of indices used by CLI args.
    QString getShaderPassIndicesFromNames();
    int cuda_device = 0;
    float time_speed = 1.0f;
    bool normalized_time = false;
    bool use_shader_cache = true;
    bool use_yuv = false;
    bool duration_limit_enabled = false;
    double max_duration = 0.0;
    bool max_size_limit_enabled = false;
    double max_size_mb = 0.0;
    float cross_fade_duration = 0.5f;
    bool flip_enabled = false;
    bool rotate_enabled = false;
    QString rotation_mode = "clockwise";
    bool png_output = false;
    QString png_output_directory;
    int png_level = 6;
    bool generate_enabled = false;
    int generate_interval = 30;
    QString png_frame_prefix;
    int max_generated_frames = 0;
    bool watermark_enabled = false;
    QString watermark_text;
    int watermark_r = 255;
    int watermark_g = 0;
    int watermark_b = 150;
    bool display_filter_enabled = false;
    bool photosensitivity_mitigation_enabled = false;
    double photosensitivity_mitigation_strength = 0.45;
    QAction *photosensitivityMitigationAction = nullptr;
    QAction *photosensitivityMitigationStrengthAction = nullptr;
    QString extra_arguments;
    QAction *watermarkAction = nullptr;
    QAction *displayFilterAction = nullptr;
    bool midi_enabled = false;
    QString midi_config_file;
    int midi_device = -1;
    QAction *midiSettingsAction;
    QAction *stayOnTopAction;
    QAction *customUniformsAction = nullptr;
    CustomUniformDialog *customUniformDialog = nullptr;
    QPointer<UniformReferenceDialog> uniformReferenceDialog;
    bool playlist_enabled = false;
    QStringList playlist_names;
    QList<QPair<QString, QStringList>> playlist_tree_data;
    QString playlist_file_path;
    int autopilot_frames = 0;
    bool autopilot_random = false;
    QAction *playlistAction;
    QString stderrBuffer;
    QString stdoutBuffer;
    QString pendingProcessOutput;
    QTimer *processOutputFlushTimer = nullptr;
    /// @brief True while an ACMX2 cache rebuild or ACMXVK source build is running.
    bool cacheBuildInProgress = false;
    PendingAcmxvkAction pending_acmxvk_action = PendingAcmxvkAction::None;
    QString acmxvkPruneLibraryPath;
    QProcess *liveShaderCompileProcess = nullptr;
    QStringList liveShaderCompileQueue;
    QString liveShaderCompileSource;
    QString liveShaderCompileInput;
    QString liveShaderCompileOutput;
    QString liveShaderCompileTemporary;
    QString liveShaderCompileStdout;
    QString liveShaderCompileStderr;
    quint64 liveShaderCompileSequence = 0;
    QProcess *editorPreviewProcess = nullptr;
    QString pendingEditorPreviewPath;
    QString pendingEditorPreviewSource;
    QString editorPreviewPath;
    QString editorPreviewInput;
    QString editorPreviewOutput;
    QString editorPreviewStdout;
    QString editorPreviewStderr;
    QStringList editorPreviewTemporaryFiles;
    quint64 editorPreviewSequence = 0;

    void initShaderSelectionSharedMemory();
    void queueProcessOutput(const QString &message);
    void flushProcessOutput();
    void handleSavedShader(const QString &filePath);
    void queueAcmxvkLiveCompile(const QString &filePath);
    void startNextAcmxvkLiveCompile();
    void queueAcmxvkEditorPreview(const QString &filePath, const QString &source);
    bool publishAcmx2EditorPreview(const QString &filePath, const QString &source);
    void startNextAcmxvkEditorPreview();
    void updateOpenEditorCompileStatus(const QString &sourcePath, bool pending, bool success = false, const QString &diagnostics = QString());
    void updateOpenEditorShaderContexts();
    void publishAcmxvkCompiledShaderReload(const QString &sourcePath, const QString &runtimePath);
    void publishSelectedShaderIndexToRunningProcess();
    void publishShaderReloadToRunningProcess(const QString &filePath);
    void publishMultipassShadersToRunningProcess();
    void publishRepeatStateToRunningProcess();
    void publishRuntimeSettingsToRunningProcess();
    [[nodiscard]] bool validateDeepDreamLaunch(QString &error) const;
    void appendModelArguments(QStringList &arguments) const;
    void appendDeepDreamArguments(QStringList &arguments) const;
    [[nodiscard]] bool validateStableDiffusionLaunch(QString &error) const;
    void appendStableDiffusionArguments(QStringList &arguments) const;
    void publishCustomUniformsToRunningProcess();
    void cleanupShaderSelectionSharedMemory();
    void cleanupShaderSelectionSemaphore();
#if defined(__linux__) || defined(__APPLE__) || defined(_WIN32)
    acmx2::ipc::ShaderSelectionShmData *shaderSelectionShm = nullptr;
#if defined(__linux__) || defined(__APPLE__)
    int shaderSelectionShmFd = -1;
    sem_t *shaderSelectionSemaphore = SEM_FAILED;
#else
    HANDLE shaderSelectionMapping = nullptr;
    HANDLE shaderSelectionSemaphore = nullptr;
#endif
#endif
};

#endif
