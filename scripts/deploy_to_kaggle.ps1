<#
.SYNOPSIS
    Automatically deploys project source code as a Kaggle Dataset and pushes
    ALL_IN_ONE_KAGGLE_PIPELINE.ipynb as a GPU-enabled Kaggle Kernel via Kaggle CLI 2.x.
#>

$ErrorActionPreference = "Stop"

# Auto-detect authenticated Kaggle username (take last non-warning line)
$username = (python -c "from kaggle.api.kaggle_api_extended import KaggleApi; a = KaggleApi(); a.authenticate(); print(a.config_values.get('username', ''))" 2>$null | Select-Object -Last 1).Trim()
if (-not $username) {
    Write-Error "Could not authenticate Kaggle CLI or detect username. Check ~/.kaggle/access_token or ~/.kaggle/kaggle.json."
    exit 1
}
Write-Host "[OK] Authenticated Kaggle user: $username"

# ---------------------------------------------------------------------------
# 1. Prepare & Push Kaggle Dataset containing project source code
# ---------------------------------------------------------------------------
$dsSlug = "train-model-skin-lesion-code"
$dsStageDir = Join-Path $PSScriptRoot "..\.kaggle_stage_dataset"
if (Test-Path $dsStageDir) { Remove-Item $dsStageDir -Recurse -Force }
New-Item -ItemType Directory -Path $dsStageDir -Force | Out-Null

foreach ($item in @("src", "scripts", "app", "requirements.txt", "README.md")) {
    Copy-Item -Path (Join-Path $PSScriptRoot "..\$item") -Destination $dsStageDir -Recurse -Force
}

$dsMeta = @{
    title    = "Skin Lesion 8-Class ISIC Project Code"
    id       = "$username/$dsSlug"
    licenses = @(@{ name = "CC0-1.0" })
} | ConvertTo-Json -Depth 4
[System.IO.File]::WriteAllText((Join-Path $dsStageDir "dataset-metadata.json"), $dsMeta, (New-Object System.Text.UTF8Encoding $false))

Write-Host "`n>>> Uploading/Updating Kaggle Dataset: $username/$dsSlug ..."
$oldErrPref = $ErrorActionPreference
$ErrorActionPreference = "Continue"
kaggle datasets status "$username/$dsSlug" 2>$null | Out-Null
$dsExists = ($LASTEXITCODE -eq 0)
$ErrorActionPreference = $oldErrPref

if ($dsExists) {
    kaggle datasets version -p $dsStageDir -m "Update project source code" --dir-mode zip
} else {
    kaggle datasets create -p $dsStageDir --dir-mode zip
}

Write-Host "Waiting 12 seconds for Kaggle to finish indexing the dataset..."
Start-Sleep -Seconds 12

# ---------------------------------------------------------------------------
# 2. Prepare & Push Kaggle GPU Notebook Kernel
# ---------------------------------------------------------------------------
$kernelSlug = "skin-lesion-8-class-isic-pipeline"
$kernelStageDir = Join-Path $PSScriptRoot "..\.kaggle_stage_kernel"
if (Test-Path $kernelStageDir) { Remove-Item $kernelStageDir -Recurse -Force }
New-Item -ItemType Directory -Path $kernelStageDir -Force | Out-Null

Copy-Item -Path (Join-Path $PSScriptRoot "..\notebooks\ALL_IN_ONE_KAGGLE_PIPELINE.ipynb") -Destination $kernelStageDir -Force

$kernelMeta = @{
    id                   = "$username/$kernelSlug"
    title                = "Skin Lesion 8-Class ISIC Pipeline"
    code_file            = "ALL_IN_ONE_KAGGLE_PIPELINE.ipynb"
    language             = "python"
    kernel_type          = "notebook"
    is_private           = $true
    enable_gpu           = $true
    enable_tpu           = $false
    enable_internet      = $true
    dataset_sources      = @(
        "kmader/skin-cancer-mnist-ham10000",
        "andrewmvd/isic-2019",
        "$username/$dsSlug"
    )
    competition_sources  = @()
    kernel_sources       = @()
} | ConvertTo-Json -Depth 4
[System.IO.File]::WriteAllText((Join-Path $kernelStageDir "kernel-metadata.json"), $kernelMeta, (New-Object System.Text.UTF8Encoding $false))

Write-Host "`n>>> Pushing & starting Kaggle GPU Kernel (NvidiaTeslaP100): $username/$kernelSlug ..."
kaggle kernels push -p $kernelStageDir --accelerator NvidiaTeslaP100

Write-Host "`n[DONE] Track your running Kaggle notebook at:"
Write-Host "  https://www.kaggle.com/code/$username/$kernelSlug"
