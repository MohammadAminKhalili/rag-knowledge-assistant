@echo off
REM ══════════════════════════════════════════════════════════════════════════
REM RAG Project — Full Pipeline Runner (Windows)
REM ══════════════════════════════════════════════════════════════════════════
REM Usage: scripts\run_pipeline.bat
REM Set ANTHROPIC_API_KEY before running for Claude API support.

echo.
echo ═══════════════════════════════════════════════════════
echo   RAG Knowledge Assistant — Full Pipeline (Windows)
echo ═══════════════════════════════════════════════════════
echo.

SET PYTHON=python
SET SRC=%~dp0..\src

echo ── Step 1: Dataset Download
%PYTHON% %SRC%\step1_download_datasets.py
if errorlevel 1 goto :error
echo [OK] Step 1 complete

echo.
echo ── Step 2: Preprocessing
%PYTHON% %SRC%\step2_preprocess.py
if errorlevel 1 goto :error
echo [OK] Step 2 complete

echo.
echo ── Step 3: Embed and Index
%PYTHON% %SRC%\step3_embed_index.py
if errorlevel 1 goto :error
echo [OK] Step 3 complete

echo.
echo ── Step 4: Retriever Test
%PYTHON% %SRC%\step4_retriever.py
if errorlevel 1 goto :error
echo [OK] Step 4 complete

echo.
echo ── Step 5: RAG Pipeline Demo
%PYTHON% %SRC%\step5_rag_pipeline.py --llm auto --mode demo
if errorlevel 1 goto :error
echo [OK] Step 5 complete

echo.
echo ── Step 6: Chatbot UI
%PYTHON% %SRC%\step6_chatbot.py --llm auto
if errorlevel 1 goto :error

echo.
echo ═══════════════════════════════════════════════════════
echo   All steps complete! Open http://localhost:7860
echo ═══════════════════════════════════════════════════════
goto :end

:error
echo.
echo [ERROR] Pipeline failed. Check the output above.
exit /b 1

:end
