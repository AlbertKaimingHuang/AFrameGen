import cv2
import numpy as np

def frame_average(frame0, frame2):
	output = (frame0.astype(np.float32) + frame2.astype(np.float32)) / 2
	return output

# ┌── Claude 新增 · Task 2 光流插帧：估计双向光流 → 变形到中间时刻 → 融合
def estimate_flow(frame0, frame2):
	"""Farneback 稠密光流，返回 (0→2, 2→0)，单位为像素。"""
	gray0 = cv2.cvtColor(frame0, cv2.COLOR_BGR2GRAY)
	gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
	def flow(a, b):
		return cv2.calcOpticalFlowFarneback(a, b, None, pyr_scale=0.5, levels=5, winsize=21,
				iterations=3, poly_n=7, poly_sigma=1.5, flags=0)
	return flow(gray0, gray2), flow(gray2, gray0)

def warp_to_middle(frame, flow, iterations=3):
	"""把一帧反向变形到中间时刻，返回 (变形结果 float32, 有效掩码 bool)。

	局部线性运动下，源像素 p 在中间时刻位于 x = p + flow(p) / 2。
	已知 x 求采样坐标 p，用定点迭代 p ← x - flow(p) / 2，初值 p = x。
	p 超出边缘像素的覆盖范围（画面外 0.5 像素）时无效。
	"""
	h, w = frame.shape[:2]
	x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
	px, py = x, y
	for _ in range(iterations):
		half = cv2.remap(flow, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) / 2
		px, py = x - half[..., 0], y - half[..., 1]
	warped = cv2.remap(frame.astype(np.float32), px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
	valid = (px >= -0.5) & (px <= w - 0.5) & (py >= -0.5) & (py <= h - 0.5)
	return warped, valid

def fuse(warped0, valid0, warped2, valid2, fallback):
	"""两侧都有效时各占一半，只有一侧有效时用该侧，都无效时用 fallback。"""
	weight0 = valid0.astype(np.float32)[..., None]
	weight2 = valid2.astype(np.float32)[..., None]
	total = weight0 + weight2
	output = (warped0 * weight0 + warped2 * weight2) / np.maximum(total, 1)
	return np.where(total > 0, output, fallback)

def optical_flow_based(frame0, frame2):
	flow02, flow20 = estimate_flow(frame0, frame2)
	warped0, valid0 = warp_to_middle(frame0, flow02)
	warped2, valid2 = warp_to_middle(frame2, flow20)
	# 都无效的位置退回到帧平均
	return fuse(warped0, valid0, warped2, valid2, frame_average(frame0, frame2))
# └── Claude 结束 · Task 2 光流插帧
