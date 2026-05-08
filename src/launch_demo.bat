@echo off
cd /d %~dp0
streamlit run deployment_app.py
pause