@echo off
title Comparative Models Runner
echo ======================================================================
echo          IIG INFRARED GAS LEAK COMPARATIVE BENCHMARK SUITE
echo ======================================================================
echo.
echo Select an option:
echo   [1] Run YOLOv8s (FASTEST: ~10-15 mins train, 3 sec eval)
echo   [2] Run Baseline EM-DETR (Base paper model, Wang et al. 2025)
echo   [3] Run Faster R-CNN (Two-stage baseline, Ren et al. 2017)
echo   [4] Summarize all results into Journal Table III
echo   [5] Exit
echo.
set /p opt="Enter choice [1-5]: "

if "%opt%"=="1" (
    echo Launching YOLOv8s Fast Benchmark...
    python run_selected_benchmarks.py --model yolo --epochs 30 --batch 8
    pause
)
if "%opt%"=="2" (
    echo Launching Baseline EM-DETR Benchmark...
    python run_selected_benchmarks.py --model baseline_em_detr --epochs 50 --batch 8
    pause
)
if "%opt%"=="3" (
    echo Launching Faster R-CNN Benchmark...
    python run_selected_benchmarks.py --model faster_rcnn --epochs 30 --batch 4
    pause
)
if "%opt%"=="4" (
    python run_selected_benchmarks.py --summarize
    pause
)
