import cv2
import numpy as np

def frame_average(frame0, frame2):
	output = (frame0.astype(np.float32) + frame2.astype(np.float32)) / 2
	return output

# ┌── Claude 新增 · Task 2 光流插帧：估计双向光流 → 变形到中间时刻 → 融合
def estimate_flow(frame0, frame2):
	"""DIS 稠密光流（OpenCV，medium 预设），返回 (0→2, 2→0)，单位为像素。"""
	gray0 = cv2.cvtColor(frame0, cv2.COLOR_BGR2GRAY)
	gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
	dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
	return dis.calc(gray0, gray2, None), dis.calc(gray2, gray0, None)

def warp_to_middle(frame, flow, iterations=3):
	"""把一帧反向变形到中间时刻，返回 (变形结果 float32, 有效掩码 bool, 采样坐标)。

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
	return warped, valid, (px, py)

def fuse(warped0, weight0, warped2, weight2, fallback):
	"""按权重加权平均，权重都为 0 的位置用 fallback。

	Task 2 直接传入有效掩码：两侧都有效时各占一半，只有一侧有效时用该侧。
	"""
	weight0 = weight0.astype(np.float32)[..., None]
	weight2 = weight2.astype(np.float32)[..., None]
	total = weight0 + weight2
	output = (warped0 * weight0 + warped2 * weight2) / np.where(total > 0, total, 1)
	return np.where(total > 0, output, fallback)

def optical_flow_based(frame0, frame2):
	flow02, flow20 = estimate_flow(frame0, frame2)
	warped0, valid0, _ = warp_to_middle(frame0, flow02)
	warped2, valid2, _ = warp_to_middle(frame2, flow20)
	# 都无效的位置退回到帧平均
	return fuse(warped0, valid0, warped2, valid2, frame_average(frame0, frame2))
# └── Claude 结束 · Task 2 光流插帧

# ┌── Claude 新增 · Task 3 遮挡处理：光流、变形、无效位置的处理与 Task 2 相同，只改融合权重
def reliability(source, target, flow, coords, sigma=20.0):
	"""中间帧每个位置上，source 一侧预测的可靠性，范围 (0, 1]。

	coords 是 source 中的采样坐标 p。沿完整光流走到 target 的 p + flow(p)，
	比较两处颜色：e 为各通道平方差的均值，可靠性为 1 / (1 + e / sigma²)。
	遮挡或光流出错时两处颜色对不上，可靠性下降。sigma 的单位是灰度级。
	"""
	px, py = coords
	def sample(image, x, y):
		return cv2.remap(image, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
	motion = sample(flow, px, py)
	start = sample(source.astype(np.float32), px, py)
	end = sample(target.astype(np.float32), px + motion[..., 0], py + motion[..., 1])
	error = np.mean((start - end) ** 2, axis=-1)
	return 1 / (1 + error / sigma ** 2)

def fuse_by_reliability(frame0, frame2):
	"""返回 (融合结果, 变形后的 frame0, 变形后的 frame2)。"""
	flow02, flow20 = estimate_flow(frame0, frame2)
	warped0, valid0, coords0 = warp_to_middle(frame0, flow02)
	warped2, valid2, coords2 = warp_to_middle(frame2, flow20)
	weight0 = valid0 * reliability(frame0, frame2, flow02, coords0)
	weight2 = valid2 * reliability(frame2, frame0, flow20, coords2)
	output = fuse(warped0, weight0, warped2, weight2, frame_average(frame0, frame2))
	return output, warped0, warped2

def occlusion_aware(frame0, frame2):
	return fuse_by_reliability(frame0, frame2)[0]
# └── Claude 结束 · Task 3 遮挡处理

# ┌── Claude 新增 · HUD 处理（课程要求之外的扩展）：固定在屏幕上的血条、准星等不随背景运动
def still_weight(frame0, frame2, warped0, warped2, window=5, sigma=8.0):
	"""每个位置用“静止”代替光流结果的权重，范围 [0, 1)。

	still 是两个输入帧同一位置的平方差，moving 是两个变形结果的平方差，都在 window×window 内取平均。
	still 更小说明“这里没动”更能解释前后两帧，此时权重为 moving² / (moving² + still²)，否则为 0。
	sigma 的单位是灰度级，避免两者都很小时被噪声左右。
	"""
	def error(a, b):
		squared = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2, axis=-1)
		return cv2.blur(squared, (window, window)) + sigma ** 2
	still, moving = error(frame0, frame2), error(warped0, warped2)
	return np.where(still < moving, moving ** 2 / (moving ** 2 + still ** 2), 0)

def hud_aware(frame0, frame2):
	"""在 Task 3 的结果上，把判断为静止的位置换成两帧平均。"""
	output, warped0, warped2 = fuse_by_reliability(frame0, frame2)
	weight = still_weight(frame0, frame2, warped0, warped2)[..., None]
	return output * (1 - weight) + frame_average(frame0, frame2) * weight
# └── Claude 结束 · HUD 处理
