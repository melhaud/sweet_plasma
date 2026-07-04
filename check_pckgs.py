# from llama_cpp import Llama
import torch

# Check if CUDA (NVIDIA GPU) is available
is_gpu = torch.cuda.is_available()
print(f"GPU Available: {is_gpu}")

if is_gpu:
    print(f"GPU Count: {torch.cuda.device_count()}")
    print(f"GPU Name: {torch.cuda.get_device_name(0)}")

from llama_cpp import Llama
# This initialized model will output system information to your console
model_path='C:/Users/Admin/AppData/Local/nomic.ai/GPT4All/qwen2.5-coder-7b-instruct-q4_0.gguf'
llm = Llama(model_path=model_path, verbose=True)