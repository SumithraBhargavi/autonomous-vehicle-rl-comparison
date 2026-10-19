# Final Experiment Execution Commands

## 1. Full Scientific Benchmark Run
To execute the complete 1,200-episode controlled evaluation, generate all CSV files, tables, and figures:
```powershell
.\.venv-urban312\Scripts\python.exe scripts/run_final_experimental_study.py
```

## 2. Interactive Rich Visual Demonstration
To visually inspect any algorithm under the safety supervisor on the presentation scenario:
```powershell
.\.venv-urban312\Scripts\python.exe scripts/urban_visual_demo.py --presentation-demo --algorithm dqn --seed 101
.\.venv-urban312\Scripts\python.exe scripts/urban_visual_demo.py --presentation-demo --algorithm ppo --seed 101
.\.venv-urban312\Scripts\python.exe scripts/urban_visual_demo.py --presentation-demo --algorithm sac --seed 101
.\.venv-urban312\Scripts\python.exe scripts/urban_visual_demo.py --presentation-demo --algorithm ddpg --seed 101
```

## 3. Automated Regression and Verification Test Suite
```powershell
.\.venv-urban312\Scripts\python.exe -m pytest tests/test_urban_map_switching.py tests/test_urban_presentation_demo.py tests/test_urban_supervisor.py tests/test_urban_demo.py
```
