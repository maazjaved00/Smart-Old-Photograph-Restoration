@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv || goto error
)
if not exist ".venv\installed.ok" (
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto error
  echo ready >".venv\installed.ok"
)
".venv\Scripts\python.exe" -m streamlit run app.py --server.port 8504
pause
exit /b
:error
echo Check Python 3.12, the Windows py launcher and internet for first installation.
pause
exit /b 1
