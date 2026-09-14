@echo off
set /p url="Enter YouTube URL: "
.\.venv\Scripts\python.exe test_pipeline.py "%url%" --layout split --max-shorts 3
pause