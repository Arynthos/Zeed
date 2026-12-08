# build.ps1
# Complete build script for Zeed
# This runs the model export and then creates a standalone executable containing the models.

Write-Host "=========================================="
Write-Host "       Zeed Standalone App Builder        "
Write-Host "=========================================="

# 1. Export ONNX Models
Write-Host "`n[1/3] Generating AI Smart Sort ONNX models..."
if (-Not (Test-Path "models\clip\bpe_simple_vocab_16e6.txt.gz")) {
    Write-Host "Installing export dependencies (open-clip-torch)..."
    .\zeed_env\Scripts\python.exe -m pip install open-clip-torch onnx onnxscript
    
    Write-Host "Exporting models (will download ~350MB weights once)..."
    .\zeed_env\Scripts\python.exe scripts\export_clip_onnx.py
} else {
    Write-Host "Models already exported. Skipping."
}

# 2. Ensure PyInstaller is installed
Write-Host "`n[2/3] Installing PyInstaller..."
.\zeed_env\Scripts\python.exe -m pip install pyinstaller

# 3. Build executable
Write-Host "`n[3/3] Building Zeed executable..."
.\zeed_env\Scripts\pyinstaller zeed.spec --clean

Write-Host "`n=========================================="
Write-Host "Build Complete!"
Write-Host "Your single-file app is ready at: dist\zeed.exe"
Write-Host "=========================================="
