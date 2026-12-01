@echo off
REM Same as run_aeci.bat but loads the Round 5 implicit-help model (models\implicit_clf_v5). run_aeci.bat is unchanged (loads models\implicit_clf, the round-4 model).
REM Starts the AECI GUI tuned for a 6 GB GPU (RTX 3050).
REM ASR runs on the CPU (same model and weights; only slower), so the GPU holds just the Qwen2.5 LLM + LoRA.
REM Edit AECI_SERVICE_LORA to the folder that holds adapter_config.json / adapter_model.safetensors.
set AECI_SERVICE_LORA=D:\Final_year_project\claude_finetune\service_recommender_v2_lora
set AECI_ASR_DEVICE=cpu
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
REM Optional, only if the LLM still runs out of memory (needs bitsandbytes):  set AECI_LLM_4BIT=1
set AECI_IH_CLF=models\implicit_clf_v5
echo Implicit-help model: %AECI_IH_CLF%
python -m streamlit run gui_app.py
