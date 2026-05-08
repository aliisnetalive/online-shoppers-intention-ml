@echo off
cd /d %~dp0
streamlit run deployment_app_production.py
pause