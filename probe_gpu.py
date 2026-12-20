import torch
print("GPU:", torch.cuda.get_device_name(0), "VRAM_GB:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2), "BF16:", torch.cuda.is_bf16_supported())
