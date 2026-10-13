#!/bin/bash

## set up llama cpp library
localdir="$(dirname "$LLM_LLAMACPP_HOME")"
mkdir -p $localdir
cd $localdir
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
make

#### download models
mkdir -p $LLM_STORAGE_DIR
cd $LLM_STORAGE_DIR
(wget https://huggingface.co/TheBloke/Mistral-7B-v0.1-GGUF/resolve/main/mistral-7b-v0.1.Q6_K.gguf) &
(wget https://huggingface.co/TheBloke/Llama-2-7b-chat-GGUF/resolve/main/llama-2-7b-chat.Q6_K.gguf) &
(wget https://huggingface.co/TheBloke/Llama-2-13B-chat-GGUF/resolve/main/llama-2-13b-chat.Q6_K.gguf) &
(wget https://huggingface.co/TheBloke/Llama-2-70B-chat-GGUF/resolve/main/llama-2-70b-chat.Q5_K_M.gguf) &
(wget https://huggingface.co/bartowski/Meta-Llama-3-8B-Instruct-GGUF/resolve/main/Meta-Llama-3-8B-Instruct-Q6_K.gguf) &


### set up python interpreter and appropriate virtualenv
cd $LLM_CD_SOURCE_DIR
python3 -m venv venv
source venv/bin/activate

# x86 linux...
pip install --no-cache-dir https://download.pytorch.org/whl/cpu/torch-1.13.0%2Bcpu-cp310-cp310-linux_x86_64.whl
# or, a macOS M2 specific wheel...
# pip install --no-cache-dir https://download.pytorch.org/whl/cpu/torch-1.13.0-cp310-none-macosx_11_0_arm64.whl

pip install -r requirements.txt

