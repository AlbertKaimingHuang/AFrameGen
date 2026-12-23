# ┌── Claude 新增 · Task 4 预训练模型 RIFE 的调用（本文件全部）──────────
"""模型代码来自 third_party/rife（未修改），来源和权重下载方法见其中的 SOURCE.md。"""
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "weights" / "rife" / "flownet.pkl"


@lru_cache(maxsize=None)
def unavailable_reason():
	"""可用时返回 None，否则返回原因。"""
	if not WEIGHTS.is_file():
		return f"没有找到权重 {WEIGHTS}，下载方法见 third_party/rife/SOURCE.md"
	# 有的环境导入 torch 时会直接终止进程（如 OpenMP 库冲突），无法用 try 捕获，所以先在子进程里试
	probe = subprocess.run([sys.executable, "-c", "import torch"], capture_output=True)
	if probe.returncode:
		return "当前 Python 环境无法导入 PyTorch"
	return None

def has_gpu():
	import torch
	return torch.cuda.is_available()


class Rife:
	def __init__(self, device):
		import torch
		if str(ROOT / "third_party" / "rife") not in sys.path:
			sys.path.insert(0, str(ROOT / "third_party" / "rife"))
		from model import IFNet, warplayer
		self.torch, self.warplayer = torch, warplayer
		self.device = torch.device(device)
		# weights_only 禁止执行 pkl 中夹带的代码
		state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
		self.net = IFNet.IFNet()
		self.net.load_state_dict({k.replace("module.", "", 1): v for k, v in state.items()})
		self.net.eval().to(self.device)

	def __call__(self, frame0, frame2):
		"""输入 BGR uint8，返回中间帧 BGR float32（0~255），与 framegen 中的方法一致。"""
		torch = self.torch
		# 原代码在有 GPU 时固定把网格放到 GPU，这里改为跟随当前设备
		self.warplayer.device = self.device
		h, w = frame0.shape[:2]
		def to_tensor(frame):
			rgb = np.ascontiguousarray(frame[..., ::-1])
			return torch.from_numpy(rgb).to(self.device).permute(2, 0, 1)[None].float() / 255
		with torch.inference_mode():
			pair = torch.cat([to_tensor(frame0), to_tensor(frame2)], 1)
			# 网络要求边长是 32 的倍数，在右侧和下方补边，输出时裁掉
			pair = torch.nn.functional.pad(pair, (0, -w % 32, 0, -h % 32), mode="replicate")
			merged = self.net(pair, scale=[4, 2, 1])[2][2]
			# 取回内存会等待 GPU 算完，所以在外部计时是准确的
			output = merged[0, :, :h, :w].permute(1, 2, 0).cpu().numpy()
		return output[..., ::-1] * 255


@lru_cache(maxsize=None)
def load(device):
	return Rife(device)

def interpolate(frame0, frame2):
	"""供界面使用：第一次调用时加载模型，有 GPU 时用 GPU。"""
	return load("cuda" if has_gpu() else "cpu")(frame0, frame2)
# └── Claude 结束 · Task 4 RIFE ─────────────────────────────────────
