# Setup script for model comparison environment
# Run this in PowerShell: .\setup_env.ps1

Write-Host "=== Setting up Model Comparison Environment ===" -ForegroundColor Cyan
Write-Host ""

# Check if virtual environment already exists
if (Test-Path ".venv") {
    Write-Host "Virtual environment already exists." -ForegroundColor Yellow
    $recreate = Read-Host "Do you want to recreate it? (y/n)"
    if ($recreate -eq "y") {
        Write-Host "Removing existing virtual environment..." -ForegroundColor Yellow
        Remove-Item -Recurse -Force .venv
    } else {
        Write-Host "Using existing virtual environment." -ForegroundColor Green
        Write-Host ""
        Write-Host "To activate it, run:" -ForegroundColor Cyan
        Write-Host "  .\.venv\Scripts\Activate.ps1" -ForegroundColor White
        exit
    }
}

# Create virtual environment
Write-Host "Creating virtual environment..." -ForegroundColor Cyan
python -m venv .venv

if ($LASTEXITCODE -ne 0) {
    Write-Host "Error: Failed to create virtual environment." -ForegroundColor Red
    Write-Host "Make sure Python 3.7+ is installed and in your PATH." -ForegroundColor Yellow
    exit 1
}

Write-Host "Virtual environment created successfully!" -ForegroundColor Green
Write-Host ""

# Activate virtual environment
Write-Host "Activating virtual environment..." -ForegroundColor Cyan
& .\.venv\Scripts\Activate.ps1

# Upgrade pip
Write-Host "Upgrading pip..." -ForegroundColor Cyan
python -m pip install --upgrade pip

# Ask about CUDA support
Write-Host ""
Write-Host "Do you have an NVIDIA GPU and want CUDA support? (recommended for faster inference)" -ForegroundColor Yellow
$cuda = Read-Host "Enter y for GPU/CUDA, n for CPU-only (y/n)"

if ($cuda -eq "y") {
    Write-Host ""
    Write-Host "Select CUDA version:" -ForegroundColor Cyan
    Write-Host "  1) CUDA 11.8"
    Write-Host "  2) CUDA 12.1"
    Write-Host "  3) CPU only (changed mind)"
    $cudaVersion = Read-Host "Enter choice (1-3)"
    
    switch ($cudaVersion) {
        "1" {
            Write-Host "Installing PyTorch with CUDA 11.8..." -ForegroundColor Cyan
            pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
        }
        "2" {
            Write-Host "Installing PyTorch with CUDA 12.1..." -ForegroundColor Cyan
            pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
        }
        default {
            Write-Host "Installing CPU-only PyTorch..." -ForegroundColor Cyan
            pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
        }
    }
} else {
    Write-Host "Installing CPU-only PyTorch..." -ForegroundColor Cyan
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
}

# Install other requirements
Write-Host ""
Write-Host "Installing other dependencies..." -ForegroundColor Cyan
pip install opencv-python numpy ultralytics matplotlib scikit-image

if ($LASTEXITCODE -ne 0) {
    Write-Host "Warning: Some packages may have failed to install." -ForegroundColor Yellow
    Write-Host "You can try installing manually: pip install -r requirements.txt" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "=== Setup Complete! ===" -ForegroundColor Green
Write-Host ""
Write-Host "Next steps:" -ForegroundColor Cyan
Write-Host "  1. Activate the environment (if not already active):" -ForegroundColor White
Write-Host "     .\.venv\Scripts\Activate.ps1" -ForegroundColor Gray
Write-Host ""
Write-Host "  2. Run model comparison:" -ForegroundColor White
Write-Host "     python compare_models_enhanced.py --images 'dataset/images/val' --labels 'dataset/labels/val' --out compare_results" -ForegroundColor Gray
Write-Host ""
Write-Host "  3. Generate analysis plots:" -ForegroundColor White
Write-Host "     python analyze_metrics.py --results compare_results --out analysis_output" -ForegroundColor Gray
Write-Host ""
Write-Host "For more information, see compare_README.md" -ForegroundColor Cyan
