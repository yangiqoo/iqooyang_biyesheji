# Build OpenCV with CUDA support for pythonProject environment
# Run this script in PowerShell

$ErrorActionPreference = "Stop"

# Configuration
$PYTHON_ENV = "D:\study_tool\Anaconda\envs\pythonProject"
$OPENCV_VERSION = "4.8.1"
$BUILD_DIR = "$env:TEMP\opencv-build"
$SOURCE_DIR = "$env:TEMP\opencv-source"
$PYTHON_EXE = "$PYTHON_ENV\python.exe"

Write-Host "===========================================" -ForegroundColor Green
Write-Host "OpenCV with CUDA Support - Build Script" -ForegroundColor Green
Write-Host "===========================================" -ForegroundColor Green
Write-Host "Python Environment: $PYTHON_ENV"
Write-Host "OpenCV Version: $OPENCV_VERSION"
Write-Host "CUDA Compute Capability: 8.9 (RTX 4070)"
Write-Host ""

# Step 1: Check Python environment
Write-Host "[1/5] Checking Python environment..." -ForegroundColor Yellow
if (-not (Test-Path $PYTHON_EXE)) {
    Write-Host "ERROR: Python executable not found at $PYTHON_EXE" -ForegroundColor Red
    exit 1
}
& $PYTHON_EXE --version
Write-Host "✓ Python environment OK" -ForegroundColor Green
Write-Host ""

# Step 2: Download OpenCV source
Write-Host "[2/5] Downloading OpenCV $OPENCV_VERSION source code..." -ForegroundColor Yellow
New-Item -ItemType Directory -Force -Path $BUILD_DIR | Out-Null
New-Item -ItemType Directory -Force -Path $SOURCE_DIR | Out-Null

$opencv_zip = "$SOURCE_DIR\opencv-$OPENCV_VERSION.zip"
$opencv_folder = "$SOURCE_DIR\opencv-$OPENCV_VERSION"

if (-not (Test-Path $opencv_folder)) {
    Write-Host "Downloading from GitHub..."
    $url = "https://github.com/opencv/opencv/archive/refs/tags/$OPENCV_VERSION.zip"
    Invoke-WebRequest -Uri $url -OutFile $opencv_zip -UseBasicParsing
    Write-Host "Extracting..."
    Expand-Archive -Path $opencv_zip -DestinationPath $SOURCE_DIR -Force
} else {
    Write-Host "OpenCV source already exists, skipping download"
}
Write-Host "✓ Source code ready at $opencv_folder" -ForegroundColor Green
Write-Host ""

# Step 3: Configure with CMake
Write-Host "[3/5] Configuring with CMake..." -ForegroundColor Yellow
Push-Location $BUILD_DIR

$cmake_args = @(
    "$opencv_folder",
    '-G Ninja',
    "-DCMAKE_BUILD_TYPE=Release",
    "-DCMAKE_INSTALL_PREFIX=$PYTHON_ENV",
    "-DPYTHON3_EXECUTABLE=$PYTHON_EXE",
    "-DPYTHON3_INCLUDE_DIR=$PYTHON_ENV\include",
    "-DPYTHON3_LIBRARY=$PYTHON_ENV\libs\python311.lib",
    "-DPYTHON3_PACKAGES_PATH=$PYTHON_ENV\Lib\site-packages",
    "-DWITH_CUDA=ON",
    "-DCUDA_ARCH_BIN=8.9",
    "-DCUDA_ARCH_PTX=8.9",
    "-DCUDA_FAST_MATH=ON",
    "-DWITH_CUBLAS=ON",
    "-DWITH_CUFFT=ON",
    "-DBUILD_PYTHON_SUPPORT=ON",
    "-DBUILD_TESTS=OFF",
    "-DBUILD_PERF_TESTS=OFF",
    "-DBUILD_EXAMPLES=OFF",
    "-DBUILD_opencv_python3=ON"
)

Write-Host "Running: cmake $cmake_args" -ForegroundColor Cyan
cmake $cmake_args
if ($LASTEXITCODE -ne 0) {
    Write-Host "CMake configuration failed!" -ForegroundColor Red
    Pop-Location
    exit 1
}
Write-Host "✓ CMake configuration complete" -ForegroundColor Green
Write-Host ""

# Step 4: Build
Write-Host "[4/5] Building OpenCV (this may take 30-60 minutes)..." -ForegroundColor Yellow
Write-Host "This will use CUDA GPU for compilation" -ForegroundColor Cyan
cmake --build . --config Release --parallel 8
if ($LASTEXITCODE -ne 0) {
    Write-Host "Build failed!" -ForegroundColor Red
    Pop-Location
    exit 1
}
Write-Host "✓ Build complete" -ForegroundColor Green
Write-Host ""

# Step 5: Install
Write-Host "[5/5] Installing..." -ForegroundColor Yellow
cmake --install . --config Release
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installation failed!" -ForegroundColor Red
    Pop-Location
    exit 1
}
Write-Host "✓ Installation complete" -ForegroundColor Green

Pop-Location
Write-Host ""

# Verify Installation
Write-Host "[6/5] Verifying installation..." -ForegroundColor Yellow
$verify_script = @"
import cv2
print(f'OpenCV Version: {cv2.__version__}')
print(f'CUDA Build: {cv2.getBuildInformation()}')
if hasattr(cv2, 'cuda'):
    try:
        device_count = cv2.cuda.getCudaEnabledDeviceCount()
        print(f'CUDA Devices Available: {device_count}')
        if device_count > 0:
            print(f'Device 0: {cv2.cuda.printCudaDeviceInfo(0)}')
            print('✓ GPU Support Enabled!')
    except Exception as e:
        print(f'Warning: {e}')
"@

& $PYTHON_EXE -c $verify_script

Write-Host ""
Write-Host "===========================================" -ForegroundColor Green
Write-Host "✓ OpenCV with CUDA compilation complete!" -ForegroundColor Green
Write-Host "===========================================" -ForegroundColor Green
Write-Host ""
Write-Host "Usage in Python:" -ForegroundColor Cyan
Write-Host "    import cv2"
Write-Host "    # 使用 CUDA GPU"
Write-Host "    cuda_img = cv2.cuda_GpuMat()"
Write-Host "    device_count = cv2.cuda.getCudaEnabledDeviceCount()"
Write-Host ""
