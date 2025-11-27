import torch
import mmcv
import mmdet

print(torch.cuda.is_available())  # 检查CUDA是否可用
print(torch.cuda.current_device())  # 获取当前CUDA设备索引
print(torch.cuda.device_count())  # 获取CUDA设备数量
print(torch.cuda.get_device_name(0))  # 获取指定CUDA设备名称
print(torch.__version__)
print(torch.version.cuda)

print(mmcv.__version__)
print(mmdet.__version__)

