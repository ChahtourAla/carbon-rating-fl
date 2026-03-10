python -m venv step4_venv
Write-Host "Environment created: step4_venv"
& ".\step4_venv\Scripts\python.exe" -m pip install --upgrade pip
& ".\step4_venv\Scripts\python.exe" -m pip install -r step4_requirements.txt
& ".\step4_venv\Scripts\python.exe" -m ipykernel install --user --name=step4_env --display-name "Python (step4)"
Write-Host "Step 4 environment is ready. Open Jupyter and select kernel: Python (step4)."
