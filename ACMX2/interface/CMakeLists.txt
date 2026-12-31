cmake_minimum_required(VERSION 3.10 FATAL_ERROR)
project(acmx2_interface LANGUAGES CXX C)
if(WIN32)
    enable_language(RC)
endif()
include(CTest)
set(LAUNCHER_MAJOR_VERSION 2)
set(LAUNCHER_MINOR_VERSION 142)
set(LAUNCHER_PATCH_VERSION 0)
set(LAUNCHER_VERSION ${LAUNCHER_MAJOR_VERSION}.${LAUNCHER_MINOR_VERSION}.${LAUNCHER_PATCH_VERSION})

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

message(STATUS "============================================")
message(STATUS "Building ${PROJECT_NAME} v${LAUNCHER_VERSION}")
message(STATUS "Build configuration: ${CMAKE_BUILD_TYPE}")
message(STATUS "============================================")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTORCC ON)
set(CMAKE_AUTOUIC ON)

if(CMAKE_BUILD_TYPE STREQUAL "Release")
    if(MSVC)
        list(APPEND COMPILER_FLAGS "/O2")
    else()
        list(APPEND COMPILER_FLAGS "-O3")
    endif()
else()
    message(STATUS "Debug Mode enabled")
    if(MSVC)
        list(APPEND COMPILER_FLAGS "/Zi")
    else()
        list(APPEND COMPILER_FLAGS "-g")
    endif()
endif()

if(UNIX)
    set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)
    set(CMAKE_INSTALL_RPATH "/usr/local/lib;/usr/lib")
endif()

message(STATUS "")
message(STATUS "--- Checking Dependencies ---")

# Find Qt6 or Qt5
find_package(Qt6 COMPONENTS Core Gui Widgets Concurrent Network QUIET)
if(NOT Qt6_FOUND)
    find_package(Qt5 5.15 REQUIRED COMPONENTS Core Gui Widgets Concurrent Network)
    set(QT_VERSION_MAJOR 5)
    message(STATUS "Qt5 Found")
    message(STATUS "  Qt5Core: ${Qt5Core_LIBRARIES}")
    message(STATUS "  Qt5Gui: ${Qt5Gui_LIBRARIES}")
    message(STATUS "  Qt5Widgets: ${Qt5Widgets_LIBRARIES}")
    message(STATUS "  Qt5Concurrent: ${Qt5Concurrent_LIBRARIES}")
    message(STATUS "  Qt5Network: ${Qt5Network_LIBRARIES}")
else()
    set(QT_VERSION_MAJOR 6)
    message(STATUS "Qt6 Found")
    message(STATUS "  Qt6Core: ${Qt6Core_LIBRARIES}")
    message(STATUS "  Qt6Gui: ${Qt6Gui_LIBRARIES}")
    message(STATUS "  Qt6Widgets: ${Qt6Widgets_LIBRARIES}")
    message(STATUS "  Qt6Concurrent: ${Qt6Concurrent_LIBRARIES}")
    message(STATUS "  Qt6Network: ${Qt6Network_LIBRARIES}")
endif()

# Find Threads
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)
if(Threads_FOUND)
    message(STATUS "Threads library found")
else()
    message(FATAL_ERROR "Threads library not found!")
endif()

# Media inspection uses the FFmpeg libraries directly so the interface does
# not depend on a separately installed ffprobe executable.
find_package(PkgConfig QUIET)
find_package(SDL2 CONFIG QUIET)
if(PkgConfig_FOUND)
    pkg_check_modules(INTERFACE_FFMPEG QUIET IMPORTED_TARGET
        libavcodec libavformat libavutil)
endif()
if(TARGET PkgConfig::INTERFACE_FFMPEG)
    set(INTERFACE_FFMPEG_TARGET PkgConfig::INTERFACE_FFMPEG)
else()
    find_path(INTERFACE_FFMPEG_INCLUDE_DIR NAMES libavformat/avformat.h REQUIRED)
    find_library(INTERFACE_AVCODEC_LIBRARY NAMES avcodec REQUIRED)
    find_library(INTERFACE_AVFORMAT_LIBRARY NAMES avformat REQUIRED)
    find_library(INTERFACE_AVUTIL_LIBRARY NAMES avutil REQUIRED)
    add_library(interface_ffmpeg INTERFACE)
    target_include_directories(interface_ffmpeg INTERFACE ${INTERFACE_FFMPEG_INCLUDE_DIR})
    target_link_libraries(interface_ffmpeg INTERFACE
        ${INTERFACE_AVCODEC_LIBRARY} ${INTERFACE_AVFORMAT_LIBRARY} ${INTERFACE_AVUTIL_LIBRARY})
    set(INTERFACE_FFMPEG_TARGET interface_ffmpeg)
endif()

message(STATUS "")
message(STATUS "--- Dependency Check Complete ---")
message(STATUS "")

# Launcher GUI sources
set(LAUNCHER_GUI_HEADERS
    acmxvk-source-manifest.hpp
    audio-playlist.hpp
    audio-window.hpp
    backend.hpp
    custom-uniforms.hpp
    deep-dream-configuration.hpp
    deep-dream-settings.hpp
    stable-diffusion-settings.hpp
    editor.hpp
    effect-pack-browser.hpp
    effect-pack-controls.hpp
    effect-pack-models.hpp
    effect-pack-project.hpp
    effect-pack-transfer.hpp
    find-shader.hpp
    gpufilter.hpp
    library-builder.hpp
    main_window.hpp
    metadata-viewer.hpp
    media-probe.hpp
    midi-settings.hpp
    playlist.hpp
    prop.hpp
    settings.hpp
    shader.hpp
    shader-manifest.hpp
    shaderlibrary.hpp
    shaderpass.hpp
    syntax.hpp
    timeline.hpp
    timeline-editor.hpp
    timeline-automation.hpp
    timeline-playback.hpp
    timeline-preview.hpp
    timeline-queue.hpp
    timeline-queue-dialog.hpp
    timeline-random.hpp
    timeline-waveform.hpp
    timeline-workspace.hpp
    timeline-shortcuts.hpp
    uniform-reference.hpp
    version_info.hpp
)

set(LAUNCHER_GUI_SOURCES
    acmxvk-source-manifest.cpp
    audio-playlist.cpp
    audio-window.cpp
    custom-uniforms.cpp
    deep-dream-configuration.cpp
    deep-dream-settings.cpp
    stable-diffusion-settings.cpp
    editor.cpp
    effect-pack-browser.cpp
    effect-pack-controls.cpp
    effect-pack-models.cpp
    effect-pack-project.cpp
    effect-pack-transfer.cpp
    find-shader.cpp
    gpufilter.cpp
    library-builder.cpp
    main.cpp
    main_window.cpp
    metadata-viewer.cpp
    media-probe.cpp
    midi-settings.cpp
    playlist.cpp
    prop.cpp
    settings.cpp
    shader.cpp
    shader-manifest.cpp
    shaderlibrary.cpp
    shaderpass.cpp
    syntax.cpp
    timeline.cpp
    timeline-transitions.cpp
    timeline-transition-dialog.cpp
    timeline-morph-dialog.cpp
    timeline-random.cpp
    timeline-random-dialog.cpp
    timeline-thumbnails.cpp
    timeline-video.cpp
    timeline-mask.cpp
    timeline-trim.cpp
    timeline-timing.cpp
    timeline-recovery.cpp
    timeline-relink.cpp
    timeline-relink-dialog.cpp
    timeline-mask-dialog.cpp
    timeline-video-dialog.cpp
    timeline-adjustments-dialog.cpp
    timeline-audio.cpp
    timeline-audio-dialog.cpp
    timeline-beats.cpp
    timeline-beats-dialog.cpp
    timeline-markers-dialog.cpp
    timeline-output.cpp
    timeline-properties.cpp
    timeline-editor.cpp
    timeline-presets.cpp
    timeline-automation.cpp
    timeline-keyframes.cpp
    timeline-keyframes-dialog.cpp
    timeline-playback.cpp
    timeline-preview.cpp
    timeline-queue.cpp
    timeline-queue-dialog.cpp
    timeline-performance.cpp
    timeline-waveform.cpp
    timeline-workspace.cpp
    timeline-shortcuts.cpp
    uniform-reference.cpp
)

add_executable(create_acmxvk_source_manifest
    acmxvk-source-manifest-cli.cpp
    acmxvk-source-manifest.cpp
    acmxvk-source-manifest.hpp
)
target_include_directories(create_acmxvk_source_manifest
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
if(QT_VERSION_MAJOR EQUAL 6)
    target_link_libraries(create_acmxvk_source_manifest PRIVATE Qt6::Core)
else()
    target_link_libraries(create_acmxvk_source_manifest PRIVATE Qt5::Core)
endif()

set(LAUNCHER_GUI_RESOURCES
    qresource.qrc
)

add_executable(acmx2_interface
    ${LAUNCHER_GUI_HEADERS}
    ${LAUNCHER_GUI_SOURCES}
    ${LAUNCHER_GUI_RESOURCES}
)

if(BUILD_TESTING)
    add_executable(acmxvk_source_manifest_test
        tests/acmxvk-source-manifest-test.cpp
        acmxvk-source-manifest.cpp
        acmxvk-source-manifest.hpp
        shader-manifest.cpp
        shader-manifest.hpp
    )
    target_include_directories(acmxvk_source_manifest_test
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    if(QT_VERSION_MAJOR EQUAL 6)
        target_link_libraries(acmxvk_source_manifest_test PRIVATE Qt6::Core)
    else()
        target_link_libraries(acmxvk_source_manifest_test PRIVATE Qt5::Core)
    endif()
    add_test(NAME acmxvk_source_manifest COMMAND acmxvk_source_manifest_test)
    add_executable(effect_pack_controls_test
        tests/effect-pack-controls-test.cpp
        effect-pack-controls.cpp
        effect-pack-controls.hpp
    )
    target_include_directories(effect_pack_controls_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    if(QT_VERSION_MAJOR EQUAL 6)
        target_link_libraries(effect_pack_controls_test PRIVATE Qt6::Core Qt6::Gui Qt6::Widgets)
    else()
        target_link_libraries(effect_pack_controls_test PRIVATE Qt5::Core Qt5::Gui Qt5::Widgets)
    endif()
    add_test(NAME effect_pack_controls COMMAND effect_pack_controls_test)
    add_executable(effect_pack_models_test
        tests/effect-pack-models-test.cpp
        effect-pack-models.cpp
        effect-pack-models.hpp
    )
    target_include_directories(effect_pack_models_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    if(QT_VERSION_MAJOR EQUAL 6)
        target_link_libraries(effect_pack_models_test PRIVATE Qt6::Core)
    else()
        target_link_libraries(effect_pack_models_test PRIVATE Qt5::Core)
    endif()
    add_test(NAME effect_pack_models COMMAND effect_pack_models_test)
    add_executable(effect_pack_transfer_test
        tests/effect-pack-transfer-test.cpp
        effect-pack-transfer.cpp
        effect-pack-transfer.hpp)
    target_include_directories(effect_pack_transfer_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    if(QT_VERSION_MAJOR EQUAL 6)
        target_link_libraries(effect_pack_transfer_test PRIVATE Qt6::Core)
    else()
        target_link_libraries(effect_pack_transfer_test PRIVATE Qt5::Core)
    endif()
    add_test(NAME effect_pack_transfer COMMAND effect_pack_transfer_test)
    add_executable(effect_pack_project_test
        tests/effect-pack-project-test.cpp
        effect-pack-project.cpp
        effect-pack-project.hpp
        effect-pack-transfer.cpp
        effect-pack-transfer.hpp)
    target_include_directories(effect_pack_project_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    if(QT_VERSION_MAJOR EQUAL 6)
        target_link_libraries(effect_pack_project_test PRIVATE Qt6::Core)
    else()
        target_link_libraries(effect_pack_project_test PRIVATE Qt5::Core)
    endif()
    add_test(NAME effect_pack_project COMMAND effect_pack_project_test)
    add_executable(acmxvk_timeline_test tests/timeline-test.cpp timeline.cpp timeline-video.cpp timeline-mask.cpp timeline-trim.cpp timeline-timing.cpp timeline-recovery.cpp timeline-relink.cpp timeline-transitions.cpp timeline-random.cpp timeline-audio.cpp timeline-beats.cpp timeline-keyframes.cpp timeline-output.cpp timeline-preview.cpp timeline-queue.cpp timeline-performance.cpp timeline-waveform.cpp deep-dream-configuration.cpp media-probe.cpp shader-manifest.cpp)
    target_include_directories(acmxvk_timeline_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(acmxvk_timeline_test PRIVATE Qt${QT_VERSION_MAJOR}::Core Qt${QT_VERSION_MAJOR}::Gui ${INTERFACE_FFMPEG_TARGET})
    add_test(NAME acmxvk_timeline COMMAND acmxvk_timeline_test)
    add_executable(acmxvk_workspace_test tests/timeline-workspace-test.cpp timeline-workspace.cpp timeline-workspace.hpp)
    target_include_directories(acmxvk_workspace_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(acmxvk_workspace_test PRIVATE Qt${QT_VERSION_MAJOR}::Widgets)
    add_test(NAME acmxvk_workspace COMMAND acmxvk_workspace_test)
    add_executable(acmxvk_shortcuts_test tests/timeline-shortcuts-test.cpp timeline-shortcuts.cpp timeline-shortcuts.hpp)
    target_include_directories(acmxvk_shortcuts_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(acmxvk_shortcuts_test PRIVATE Qt${QT_VERSION_MAJOR}::Widgets)
    add_test(NAME acmxvk_shortcuts COMMAND acmxvk_shortcuts_test)
endif()

target_include_directories(acmx2_interface
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
)

# Audio monitoring is optional for standalone launcher builds.
if(TARGET SDL2::SDL2)
    target_link_libraries(acmx2_interface PRIVATE SDL2::SDL2)
    target_compile_definitions(acmx2_interface PRIVATE ACMX_TIMELINE_AUDIO)
elseif(PkgConfig_FOUND)
    pkg_check_modules(TIMELINE_SDL QUIET IMPORTED_TARGET sdl2)
    if(TARGET PkgConfig::TIMELINE_SDL)
        target_link_libraries(acmx2_interface PRIVATE PkgConfig::TIMELINE_SDL)
        target_compile_definitions(acmx2_interface PRIVATE ACMX_TIMELINE_AUDIO)
    endif()
endif()

if(QT_VERSION_MAJOR EQUAL 6)
    target_link_libraries(acmx2_interface
        PRIVATE
            Qt6::Core
            Qt6::Gui
            Qt6::Widgets
            Qt6::Concurrent
            Qt6::Network
            Threads::Threads
            ${INTERFACE_FFMPEG_TARGET}
    )
else()
    target_link_libraries(acmx2_interface
        PRIVATE
            Qt5::Core
            Qt5::Gui
            Qt5::Widgets
            Qt5::Concurrent
            Qt5::Network
            Threads::Threads
            ${INTERFACE_FFMPEG_TARGET}
    )
endif()

if(WIN32)
    target_sources(acmx2_interface PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/win-icon.rc
        ${CMAKE_CURRENT_SOURCE_DIR}/win-icon.ico
    )
endif()
if(WIN32)
    target_link_libraries(acmx2_interface
        PRIVATE
            ole32
            oleaut32
            strmiids
    )
endif()

target_compile_options(acmx2_interface PRIVATE ${COMPILER_FLAGS})
if(MINGW)
    target_link_options(acmx2_interface PRIVATE -mwindows)
endif()
if(WIN32)
    set_target_properties(acmx2_interface PROPERTIES WIN32_EXECUTABLE TRUE)
endif()
install(TARGETS acmx2_interface create_acmxvk_source_manifest DESTINATION bin)
install(FILES acmx2-interface.desktop DESTINATION share/applications)
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../data/win-icon.png DESTINATION share/acmx2 RENAME acmx2.png)

if(NOT TARGET uninstall)
    configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake_uninstall.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/cmake_uninstall.cmake"
        IMMEDIATE @ONLY
    )
    add_custom_target(uninstall
        COMMAND ${CMAKE_COMMAND} -P "${CMAKE_CURRENT_BINARY_DIR}/cmake_uninstall.cmake"
    )
endif()

message(STATUS "")
message(STATUS "============================================")
message(STATUS "Configuration Summary:")
message(STATUS "  Project: ${PROJECT_NAME} v${LAUNCHER_VERSION}")
message(STATUS "  Build Type: ${CMAKE_BUILD_TYPE}")
message(STATUS "  C++ Standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "  Install Prefix: ${CMAKE_INSTALL_PREFIX}")
message(STATUS "  Target: acmx2_interface")
message(STATUS "============================================")
