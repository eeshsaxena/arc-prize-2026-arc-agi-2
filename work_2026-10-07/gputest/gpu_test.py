import subprocess, os, glob
print(subprocess.run(["nvidia-smi","-L"],capture_output=True,text=True).stdout)
print(os.listdir("/kaggle/input"))
print(glob.glob("/kaggle/input/**/layers-0.safetensors", recursive=True)[:2])
print(glob.glob("/kaggle/input/**/vllm-0.27.1-*.whl", recursive=True)[:2])
print("GPU_TEST_OK")
