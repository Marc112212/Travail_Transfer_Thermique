@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Creation de l'environnement virtuel pour le TP...
    py -m venv .venv
    if errorlevel 1 (
        echo ERREUR : impossible de creer l'environnement virtuel.
        pause
        exit /b 1
    )
)
.venv\Scripts\python.exe -m pip install -r requirements_interface.txt
if errorlevel 1 (
    echo ERREUR : installation impossible.
    pause
    exit /b 1
)
.venv\Scripts\python.exe -m streamlit run app_streamlit.py
pause
