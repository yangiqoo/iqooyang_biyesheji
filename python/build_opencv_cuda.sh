#!/bin/bash
# Build OpenCV with CUDA support for pythonProject environment

# 设置变量
PYTHON_ENV="D:\study_tool\Anaconda\envs\pythonProject"
OPENCV_VERSION="4.8.1"
BUILD_DIR="$TEMP\opencv-build"
SOURCE_DIR="$TEMP\opencv-source"

echo "=========================================="
echo "开始为 pythonProject 环境编译 OpenCV with CUDA 支持"
echo "=========================================="
echo "Python 环境: $PYTHON_ENV"
echo "OpenCV 版本: $OPENCV_VERSION"
echo ""

# 创建构建目录
mkdir -p "$BUILD_DIR"
mkdir -p "$SOURCE_DIR"

echo "[1/5] 下载 OpenCV 源码..."
cd "$SOURCE_DIR"
if [ -d "opencv-$OPENCV_VERSION" ]; then
    echo "源码已存在，跳过下载"
else
    curl -L -o "opencv-$OPENCV_VERSION.zip" "https://github.com/opencv/opencv/archive/$OPENCV_VERSION.zip"
    unzip -q "opencv-$OPENCV_VERSION.zip"
fi

echo "[2/5] 配置 CMake..."
cd "$BUILD_DIR"
cmake "$SOURCE_DIR/opencv-$OPENCV_VERSION" \
    -G "Visual Studio 17 2022" \
    -A x64 \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$PYTHON_ENV" \
    -DPYTHON3_EXECUTABLE="$PYTHON_ENV/python.exe" \
    -DPYTHON3_INCLUDE_DIR="$PYTHON_ENV/include" \
    -DPYTHON3_LIBRARY="$PYTHON_ENV/libs/python311.lib" \
    -DPYTHON3_CVPY_SUFFIX=".pyd" \
    -DWITH_CUDA=ON \
    -DCUDA_ARCH_BIN="8.9" \
    -DCUDA_ARCH_PTX="8.9" \
    -DCUDA_FAST_MATH=ON \
    -DWITH_CUBLAS=ON \
    -DWITH_CUFFT=ON \
    -DWITH_NVCUVID=ON \
    -DWITH_OPENGL=ON \
    -DWITH_QT=OFF \
    -DBUILD_PYTHON_SUPPORT=ON \
    -DBUILD_TESTS=OFF \
    -DBUILD_PERF_TESTS=OFF \
    -DBUILD_EXAMPLES=OFF

echo "[3/5] 编译..."
cmake --build . --config Release -j$(nproc)

echo "[4/5] 安装..."
cmake --install . --config Release

echo "[5/5] 验证安装..."
"$PYTHON_ENV/python.exe" -c "import cv2; print(f'OpenCV 版本: {cv2.__version__}'); print(f'GPU 支持: {cv2.cuda.getCudaEnabledDeviceCount() > 0}')"

echo ""
echo "=========================================="
echo "OpenCV GPU 版本编译完成！"
echo "=========================================="
