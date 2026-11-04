import torch
print("cuda:", torch.cuda.is_available(), "n:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("dev0:", torch.cuda.get_device_name(0))
