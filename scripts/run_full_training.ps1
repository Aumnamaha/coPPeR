#Requires -Version 5.1
<#
.SYNOPSIS
    Standalone coPPeR full training launcher (Windows PowerShell 5.1).

.DESCRIPTION
    Trains coPPeR (copper-1b or copper-2b via -Arch) from scratch on the
    repacked dataset (data/packed/),
    evaluates it, exports F16 + Q8_0 GGUF v3 binaries, and runs the
    read-only readiness verifier. Designed to be run AFTER unloading
    LM Studio models so the RTX 5070 Ti (12 GB) VRAM is free:

        lms unload --all
        .\scripts\run_full_training.ps1

    The script enforces a VRAM safety gate (>= 9500 MiB free) before it
    touches checkpoints/ or exports/. Nothing is deleted at any point;
    an existing checkpoints/copper_1b_final is copied (never moved) to
    checkpoints/copper_1b_pre34_backup on first run.

.PARAMETER PretrainSteps
    Stage 1 pretrain optimizer steps (default 1000).
.PARAMETER SftSteps
    Stage 2 SFT optimizer steps (default 600).
.PARAMETER BatchSize
    Stage 1 per-device batch size (default 1; low-VRAM default for the
    12 GB RTX 5070 Ti with gradient checkpointing + Adafactor).
.PARAMETER GradAccum
    Stage 1 gradient accumulation micro-steps (default 8; keeps the
    effective batch size at 8 sequences = 16,384 tokens/step).
.PARAMETER SftBatchSize
    Stage 2 per-device batch size (default 1; low-VRAM default).
.PARAMETER SftGradAccum
    Stage 2 gradient accumulation micro-steps (default 8).
.PARAMETER SkipVramCheck
    Bypass the free-VRAM safety gate (NOT recommended).
.PARAMETER Arch
    Model architecture variant: "copper-2b" (default; RAM-offloaded n-gram
    table + MTP head, ~2.1B total / ~1.03B GPU active) or "copper-1b"
    (~1B backbone only). Forwarded to train_copper.py --arch for both
    pretrain and SFT stages.

.EXAMPLE
    .\scripts\run_full_training.ps1
    .\scripts\run_full_training.ps1 -PretrainSteps 2000 -SftSteps 1000
    .\scripts\run_full_training.ps1 -Arch copper-1b
#>
param(
    [int]$PretrainSteps = 1000,
    [int]$SftSteps = 600,
    [int]$BatchSize = 1,
    [int]$GradAccum = 8,
    [int]$SftBatchSize = 1,
    [int]$SftGradAccum = 8,
    [switch]$SkipVramCheck,
    [ValidateSet("copper-1b", "copper-2b")]
    [string]$Arch = "copper-2b"
)

$ErrorActionPreference = "Stop"
$RepoRoot = "C:\Users\Aum Namaha\Documents\Proj\coPPeR"
Set-Location $RepoRoot
$Python = "C:\Users\Aum Namaha\Documents\finalenv\Scripts\python.exe"
$TotalStopwatch = [System.Diagnostics.Stopwatch]::StartNew()

function Write-StepHeader([string]$Title) {
    Write-Host ""
    Write-Host ("=" * 72)
    Write-Host ("== " + $Title)
    Write-Host ("=" * 72)
}

function Invoke-Step {
    param(
        [string]$StepName,
        [string]$Exe,
        [string[]]$StepArgs
    )
    Write-StepHeader $StepName
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    & $Exe @StepArgs
    $code = $LASTEXITCODE
    $sw.Stop()
    if ($code -ne 0) {
        Write-Host ("[FAIL] {0} exited with code {1} after {2}" -f $StepName, $code, $sw.Elapsed.ToString())
        exit $code
    }
    Write-Host ("[OK] {0} finished in {1}" -f $StepName, $sw.Elapsed.ToString())
}

if (-not (Test-Path $Python)) {
    Write-Host "[ABORT] Shared Python not found at $Python"
    exit 1
}

# ---- STEP 0/6: VRAM safety gate --------------------------------------------
Write-StepHeader "STEP 0/6: VRAM safety check"
$nvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($null -eq $nvidiaSmi) {
    Write-Host "[WARN] nvidia-smi not found; cannot verify free VRAM."
    if (-not $SkipVramCheck) {
        Write-Host "[ABORT] Refusing to start training without a VRAM check (use -SkipVramCheck to override)."
        exit 2
    }
} else {
    $memLine = (& nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv,noheader,nounits) | Select-Object -First 1
    $parts = $memLine.Trim() -split ","
    $memTotal = [int]$parts[0].Trim()
    $memUsed = [int]$parts[1].Trim()
    $memFree = [int]$parts[2].Trim()
    Write-Host ("GPU memory: total={0} MiB, used={1} MiB, free={2} MiB" -f $memTotal, $memUsed, $memFree)
    if ($memFree -lt 9500) {
        if ($SkipVramCheck) {
            Write-Host ("[WARN] Free VRAM is {0} MiB but -SkipVramCheck was set; continuing." -f $memFree)
        } else {
            Write-Host ""
            Write-Host ("[ABORT] Free VRAM is {0} MiB; 9500 MiB free required for full 1B training." -f $memFree)
            Write-Host "Unload LM Studio models first with: lms unload --all"
            Write-Host "Then re-run this script. checkpoints/ and exports/ were NOT touched."
            exit 2
        }
    } else {
        Write-Host "[OK] Free VRAM is sufficient."
    }
}

# ---- STEP 1/6: Backup existing checkpoint (copy only, never delete) --------
Write-StepHeader "STEP 1/6: Backup existing checkpoint (if any)"
$CkptFinal = Join-Path $RepoRoot "checkpoints\copper_1b_final"
$CkptBackup = Join-Path $RepoRoot "checkpoints\copper_1b_pre34_backup"
if ((Test-Path $CkptFinal) -and -not (Test-Path $CkptBackup)) {
    Copy-Item -Path $CkptFinal -Destination $CkptBackup -Recurse
    Write-Host ("[OK] Backed up {0} -> {1}" -f $CkptFinal, $CkptBackup)
} elseif (Test-Path $CkptBackup) {
    Write-Host ("[OK] Backup already exists at {0} (left untouched)." -f $CkptBackup)
} else {
    Write-Host "[INFO] No existing checkpoints\copper_1b_final to back up."
}

# ---- STEP 2/6: Stage 1 pretrain ---------------------------------------------
Write-Host ("Architecture: {0}" -f $Arch)
Invoke-Step "STEP 2/6: Stage 1 pretrain ($PretrainSteps steps, arch=$Arch)" $Python @(
    "scripts/train_copper.py",
    "--stage", "pretrain",
    "--arch", "$Arch",
    "--pretrain-steps", "$PretrainSteps",
    "--batch-size", "$BatchSize",
    "--grad-accum", "$GradAccum",
    "--optimizer", "auto",
    "--gradient-checkpointing"
)

# ---- STEP 3/6: Stage 2 SFT (warm-start from stage-1 weights) ----------------
Invoke-Step "STEP 3/6: Stage 2 SFT ($SftSteps steps, arch=$Arch)" $Python @(
    "scripts/train_copper.py",
    "--stage", "sft",
    "--arch", "$Arch",
    "--sft-steps", "$SftSteps",
    "--batch-size", "$SftBatchSize",
    "--grad-accum", "$SftGradAccum",
    "--optimizer", "auto",
    "--gradient-checkpointing",
    "--resume-from", "checkpoints/copper_1b_final"
)

# ---- STEP 4/6: Evaluation -----------------------------------------------------
Invoke-Step "STEP 4/6: Evaluation (perplexity + SFT loss + task probes)" $Python @(
    "scripts/evaluate_copper.py",
    "--checkpoint", "checkpoints/copper_1b_final",
    "--out-report", "exports/eval_report.json"
)

# ---- STEP 5/6: GGUF exports (Q8_0 then F16) ----------------------------------
Invoke-Step "STEP 5/6: GGUF Q8_0 export" $Python @(
    "scripts/export_gguf.py",
    "--checkpoint", "checkpoints/copper_1b_final",
    "--quant", "q8_0"
)
Invoke-Step "STEP 5/6: GGUF F16 export" $Python @(
    "scripts/export_gguf.py",
    "--checkpoint", "checkpoints/copper_1b_final",
    "--quant", "f16"
)

# ---- STEP 6/6: Readiness verification ----------------------------------------
Invoke-Step "STEP 6/6: Readiness verification (verify_copper_1b.py)" $Python @(
    "scripts/verify_copper_1b.py"
)

# ---- Final summary -------------------------------------------------------------
$TotalStopwatch.Stop()
Write-StepHeader "FINAL SUMMARY"
Write-Host ("Total wall-clock: {0}" -f $TotalStopwatch.Elapsed.ToString())

$EvalReport = Join-Path $RepoRoot "exports\eval_report.json"
if (Test-Path $EvalReport) {
    $er = Get-Content $EvalReport -Raw | ConvertFrom-Json
    Write-Host ("Pretrain eval perplexity : {0}" -f $er.pretrain_eval_perplexity)
    Write-Host ("SFT eval loss            : {0}" -f $er.sft_eval_loss)
    Write-Host ("Task probes              : {0}" -f ($er.task_probes | ConvertTo-Json -Compress -Depth 5))
} else {
    Write-Host "[WARN] exports\eval_report.json not found after evaluation."
}

foreach ($gguf in @("exports\copper-1b-q8_0.gguf", "exports\copper-1b-f16.gguf")) {
    $gp = Join-Path $RepoRoot $gguf
    if (Test-Path $gp) {
        $sizeGb = [math]::Round((Get-Item $gp).Length / 1GB, 3)
        Write-Host ("{0} : {1} GB" -f $gguf, $sizeGb)
    } else {
        Write-Host ("[WARN] {0} not found." -f $gguf)
    }
}

$VerifyReport = Join-Path $RepoRoot "exports\verify_1b_report.json"
if (Test-Path $VerifyReport) {
    Write-Host ("Readiness report: {0} (see INCOMPAT items there)" -f $VerifyReport)
} else {
    Write-Host "[WARN] exports\verify_1b_report.json not found."
}
Write-Host ""
Write-Host "Full training pipeline complete."