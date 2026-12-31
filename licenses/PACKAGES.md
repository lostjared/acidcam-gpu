# Windows package notices

Each package links to its vcpkg notice. Versions include the port revision when present.
The Windows and LibTorch labels refer to the `x64-windows` and
`x64-windows-libtorch-release` installations respectively. The DLLs matched the
installed files byte for byte. A dash marks a header-only, static, supporting or optional
package without a separate DLL in the staging directory.

The three Windows SDK DLLs, `d3dcompiler_47.dll`, `dxcompiler.dll` and `dxil.dll`,
matched Windows SDK 10.0.26100.0. See the [SDK notes](README.md#sdk-terms).

| Package and notice | Version | Installation | Staged DLLs |
| --- | --- | --- | --- |
| [abseil](vcpkg/abseil.txt) | 20260107.1#3 | Windows | `abseil_dll.dll` |
| [asmjit](vcpkg/asmjit.txt) | 2025-10-13 | LibTorch | `asmjit.dll` |
| [brotli](vcpkg/brotli.txt) | 1.2.0 | Windows | `brotlicommon.dll`, `brotlidec.dll` |
| [bzip2](vcpkg/bzip2.txt) | 1.0.8#6 | Windows | `bz2.dll` |
| [concurrentqueue](vcpkg/concurrentqueue.txt) | 1.0.5 | LibTorch | — |
| [cpp-httplib](vcpkg/cpp-httplib.txt) | 0.56.0 | LibTorch | — |
| [cpuinfo](vcpkg/cpuinfo.txt) | 2026-04-13 | LibTorch | — |
| [cudnn-frontend](vcpkg/cudnn-frontend.txt) | 1.29.0 | LibTorch | — |
| [curl](vcpkg/curl.txt) | 8.22.0#1 | Windows | — |
| [double-conversion](vcpkg/double-conversion.txt) | 3.4.0 | Windows | `double-conversion.dll` |
| [egl-registry](vcpkg/egl-registry.txt) | 2025-05-27 | Windows | — |
| [eigen3](vcpkg/eigen3.txt) | 5.0.1 | LibTorch | — |
| [fbgemm](vcpkg/fbgemm.txt) | 1.6.0 | LibTorch | `fbgemm.dll` |
| [ffmpeg](vcpkg/ffmpeg.txt) | 9.0.1#2 | Windows | `avcodec-63.dll`, `avformat-63.dll`, `avutil-61.dll`, `swresample-7.dll`, `swscale-10.dll` |
| [ffnvcodec](vcpkg/ffnvcodec.txt) | 13.0.19.0 | Windows | — |
| [flatbuffers](vcpkg/flatbuffers.txt) | 25.12.19 | Windows | — |
| [fmt](vcpkg/fmt.txt) | 12.2.0#1 | LibTorch | — |
| [fp16](vcpkg/fp16.txt) | 2021-02-21#4 | LibTorch | — |
| [freetype](vcpkg/freetype.txt) | 2.14.3 | Windows | `freetype.dll` |
| [fxdiv](vcpkg/fxdiv.txt) | 2021-02-21#4 | LibTorch | — |
| [glm](vcpkg/glm.txt) | 1.0.3 | Windows | — |
| [harfbuzz](vcpkg/harfbuzz.txt) | 14.4.0 | Windows | `harfbuzz.dll` |
| [icu](vcpkg/icu.txt) | 78.3#2 | Windows | `icudt78.dll`, `icuin78.dll`, `icuuc78.dll` |
| [jsoncpp](vcpkg/jsoncpp.txt) | 1.9.6 | Windows | `jsoncpp.dll` |
| [kineto](vcpkg/kineto.txt) | 2026-06-03 | LibTorch | — |
| [lapack-reference](vcpkg/lapack-reference.txt) | 3.12.1#3 | LibTorch | `liblapack.dll` |
| [libjpeg-turbo](vcpkg/libjpeg-turbo.txt) | 3.2.0 | Windows | `jpeg62.dll` |
| [liblzma](vcpkg/liblzma.txt) | 5.8.4 | Windows | `liblzma.dll` |
| [libogg](vcpkg/libogg.txt) | 1.3.6#1 | Windows | `ogg.dll` |
| [libpng](vcpkg/libpng.txt) | 1.6.58 | Windows | `libpng16.dll` |
| [libtorch](vcpkg/libtorch.txt) | 2.13.0 | LibTorch | `c10.dll`, `c10_cuda.dll`, `caffe2_nvrtc.dll`, `torch.dll`, `torch_cpu.dll`, `torch_cuda.dll` |
| [libvorbis](vcpkg/libvorbis.txt) | 1.3.7#4 | Windows | `vorbis.dll`, `vorbisfile.dll` |
| [libwebp](vcpkg/libwebp.txt) | 1.6.0#3 | Windows | `libsharpyuv.dll`, `libwebp.dll`, `libwebpdecoder.dll`, `libwebpdemux.dll`, `libwebpmux.dll` |
| [magma](vcpkg/magma.txt) | 2.9.0#2 | LibTorch | `magma.dll`, `magma_sparse.dll` |
| [md4c](vcpkg/md4c.txt) | 0.5.3 | Windows | `md4c.dll` |
| [mimalloc](vcpkg/mimalloc.txt) | 3.5.3 | LibTorch | `mimalloc-redirect.dll`, `mimalloc.dll` |
| [nlohmann-json](vcpkg/nlohmann-json.txt) | 3.12.0#2 | LibTorch | — |
| [nvidia-cutlass](vcpkg/nvidia-cutlass.txt) | 4.7.1 | LibTorch | — |
| [onnx](vcpkg/onnx.txt) | 1.19.0 | LibTorch | — |
| [openblas](vcpkg/openblas.txt) | 0.3.33 | LibTorch | `openblas.dll` |
| [opencl](vcpkg/opencl.txt) | 2024.10.24#1 | LibTorch | — |
| [opencv4](vcpkg/opencv4.txt) | 4.12.0#10 | Windows | `opencv_core4.dll`, `opencv_cudaarithm4.dll`, `opencv_cudafilters4.dll`, `opencv_cudaimgproc4.dll`, `opencv_cudawarping4.dll`, `opencv_dnn4.dll`, `opencv_imgcodecs4.dll`, `opencv_imgproc4.dll`, `opencv_videoio4.dll` |
| [openssl](vcpkg/openssl.txt) | 3.6.4 | Windows | `libcrypto-3-x64.dll` |
| [pcre2](vcpkg/pcre2.txt) | 10.47#1 | Windows | `pcre2-16.dll` |
| [pocketfft](vcpkg/pocketfft.txt) | 2024-11-30 | LibTorch | — |
| [protobuf](vcpkg/protobuf.txt) | 6.33.4#2 | Windows | `libprotobuf.dll` |
| [psimd](vcpkg/psimd.txt) | 2021-02-21#4 | LibTorch | — |
| [pthreadpool](vcpkg/pthreadpool.txt) | 2026-04-29 | LibTorch | — |
| [pybind11](vcpkg/pybind11.txt) | 3.1.0 | LibTorch | — |
| [qtbase](vcpkg/qtbase.txt) | 6.11.1#2 | Windows | `qcertonlybackend.dll`, `qgif.dll`, `qico.dll`, `qjpeg.dll`, `qmodernwindowsstyle.dll`, `qnetworklistmanager.dll`, `qschannelbackend.dll`, `qt6core.dll`, `qt6gui.dll`, `qt6network.dll`, `qt6widgets.dll`, `qtuiotouchplugin.dll`, `qwindows.dll` |
| [quirc](vcpkg/quirc.txt) | 1.2 | Windows | — |
| [rtaudio](vcpkg/rtaudio.txt) | 6.0.1#1 | Windows | `rtaudio.dll` |
| [rtmidi](vcpkg/rtmidi.txt) | 6.0.0 | Windows | — |
| [sdl2](vcpkg/sdl2.txt) | 2.32.10#1 | Windows | `sdl2.dll` |
| [sdl2-image](vcpkg/sdl2-image.txt) | 2.8.12 | Windows | — |
| [sdl2-mixer](vcpkg/sdl2-mixer.txt) | 2.8.2 | Windows | `sdl2_mixer.dll` |
| [sdl2-ttf](vcpkg/sdl2-ttf.txt) | 2.24.0 | Windows | `sdl2_ttf.dll` |
| [sdl3](vcpkg/sdl3.txt) | 3.4.16 | Windows | `sdl3.dll` |
| [sdl3-mixer](vcpkg/sdl3-mixer.txt) | 3.2.4 | Windows | — |
| [sdl3-ttf](vcpkg/sdl3-ttf.txt) | 3.2.2#1 | Windows | `sdl3_ttf.dll` |
| [sleef](vcpkg/sleef.txt) | 3.9.0#3 | LibTorch | `sleef.dll`, `sleefquad.dll` |
| [tiff](vcpkg/tiff.txt) | 4.7.2 | Windows | `tiff.dll` |
| [utf8-range](vcpkg/utf8-range.txt) | 6.33.4 | Windows | — |
| [vcpkg-gfortran](vcpkg/vcpkg-gfortran.txt) | 3#3 | Windows | `libgcc_s_seh-1.dll`, `libgfortran-5.dll`, `libquadmath-0.dll`, `libwinpthread-1.dll` |
| [wavpack](vcpkg/wavpack.txt) | 5.9.0 | Windows | `wavpackdll.dll` |
| [x264](vcpkg/x264.txt) | 0.165.3222 | Windows | `libx264-165.dll` |
| [yaml-cpp](vcpkg/yaml-cpp.txt) | 0.9.0#1 | Windows | `yaml-cpp.dll` |
| [zlib](vcpkg/zlib.txt) | 1.3.2#2 | Windows | `z.dll` |
| [zstd](vcpkg/zstd.txt) | 1.5.7 | Windows | `zstd.dll` |
