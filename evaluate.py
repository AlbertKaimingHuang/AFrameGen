# ┌── Claude 新增 · Task 5 评估脚本（本文件全部）──────────────────────
"""在一段 60 fps 游戏视频上比较各插帧方法。

用法：
	python evaluate.py 视频路径 [--start 起始帧] [--width 640] [--out output]

RIFE 需要 PyTorch 和权重（见 third_party/rife/SOURCE.md），缺少时自动跳过。
有 GPU 时画质和图片用 GPU 结果，另外再测一次 CPU 耗时，便于与其他方法公平比较。

取 61 个连续帧，偶数帧作为输入，30 个奇数帧只用于评估。输出：
	summary.md            平均 PSNR 与耗时表，含硬件、分辨率和帧号
	psnr.csv              每个生成帧的 PSNR
	task1_example.png     输入帧、帧平均结果与真实帧
	task2_flow.png        双向光流、变形结果与融合结果
	task3_reliability.png 可靠性图，以及与 Task 2 的局部对比
	hud_weight.png        HUD 处理的静止权重，以及与 Task 3 的局部对比
	task5_crops.png       典型帧和失败案例的局部对比
	comparison.mp4        60 fps 对比视频
"""
import argparse
import csv
import platform
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

import framegen
import rife

COUNT = 61
WARMUP = 5

# 新方法加到这里即可，接口为 f(frame0, frame2) -> 中间帧，BGR、0~255。RIFE 在 main 中按环境加入
METHODS = {
	"Frame Average": framegen.frame_average,
	"Optical Flow": framegen.optical_flow_based,
	"Flow + Occlusion": framegen.occlusion_aware,
	"Flow + Occ. + HUD": framegen.hud_aware,
}


# ── 读取与检查 ──
def read_frames(path, start, width):
	"""顺序读取 COUNT 帧，不用随机定位，保证帧号准确。返回 (帧列表, 原始尺寸, 片源帧率)。"""
	cap = cv2.VideoCapture(str(path))
	if not cap.isOpened():
		raise SystemExit(f"无法打开视频：{path}")
	try:
		fps = cap.get(cv2.CAP_PROP_FPS)
		for i in range(start):
			if not cap.grab():
				raise SystemExit(f"视频只有 {i} 帧，起始帧 {start} 超出范围。")
		frames = []
		while len(frames) < COUNT:
			ok, frame = cap.read()
			if not ok:
				raise SystemExit(f"从第 {start} 帧起只有 {len(frames)} 帧，需要连续 {COUNT} 帧。")
			frames.append(frame)
	finally:
		cap.release()
	h, w = frames[0].shape[:2]
	if w > width:
		size = (width, round(h * width / w))
		frames = [cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in frames]
	return frames, (w, h), fps

def check_sequence(frames, fps):
	"""检查片段是否符合要求，返回警告列表。只是提示，不能代替人工查看。"""
	warnings = []
	if not abs(fps - 60) < 1:
		warnings.append(f"片源帧率是 {fps:.2f} fps，要求 60 fps。")
	diffs = np.array([np.mean(cv2.absdiff(a, b)) for a, b in zip(frames, frames[1:])])
	repeated = int((diffs < 0.1).sum())
	if repeated:
		warnings.append(f"有 {repeated} 对相邻帧几乎相同，画面可能静止，或实际帧率低于 60 fps。")
	cuts = np.flatnonzero((diffs > 20) & (diffs > 4 * np.median(diffs)))
	if len(cuts):
		warnings.append(f"第 {', '.join(str(i + 1) for i in cuts)} 帧处画面突变，可能有切镜。")
	return warnings


# ── 评估 ──
def psnr(prediction, truth):
	"""RGB 归一化到 [0, 1] 并截断，MSE 对所有像素和通道取平均。"""
	p = np.clip(prediction.astype(np.float64) / 255, 0, 1)
	mse = np.mean((p - truth.astype(np.float64) / 255) ** 2)
	return float("inf") if mse == 0 else -10 * np.log10(mse)

def evaluate(method, frames):
	"""返回 (30 个生成帧, 各帧 PSNR, 平均耗时 ms)。计时包含光流估计和 GPU 传输，不含预热、模型加载和读写。"""
	pairs = [(frames[i], frames[i + 2]) for i in range(0, COUNT - 1, 2)]
	for pair in pairs[:WARMUP]:
		method(*pair)
	outputs, elapsed = [], 0.0
	for pair in pairs:
		begin = perf_counter()
		output = method(*pair)
		elapsed += perf_counter() - begin
		outputs.append(output)
	scores = [psnr(o, frames[2 * k + 1]) for k, o in enumerate(outputs)]
	return outputs, scores, elapsed / len(pairs) * 1000

def rife_methods():
	"""返回 (参与对比的 RIFE, 只用于补测 CPU 耗时的 RIFE)，模型在这里加载，不计入耗时。"""
	reason = rife.unavailable_reason()
	if reason:
		print(f"跳过 RIFE：{reason}")
		return {}, {}
	if rife.has_gpu():
		return {"RIFE": rife.load("cuda")}, {"RIFE (CPU)": rife.load("cpu")}
	return {"RIFE": rife.load("cpu")}, {}

def cpu_name():
	try:
		import winreg
		with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
			return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
	except (ImportError, OSError):
		return platform.processor() or platform.machine()


# ── 作图 ──
def to_image(frame):
	return np.rint(np.clip(frame, 0, 255)).astype(np.uint8)

def tile(image, text):
	"""转成 BGR 图，并在上方加标题栏。"""
	image = to_image(image)
	if image.ndim == 2:
		image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
	bar = np.full((26, image.shape[1], 3), 32, np.uint8)
	cv2.putText(bar, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (241, 237, 237), 1, cv2.LINE_AA)
	return np.vstack([bar, image])

def grid(tiles, columns):
	blank = np.zeros_like(tiles[0])
	tiles = tiles + [blank] * (-len(tiles) % columns)
	return np.vstack([np.hstack(tiles[i:i + columns]) for i in range(0, len(tiles), columns)])

def save_image(path, image):
	# cv2.imwrite 在 Windows 上不支持中文路径
	cv2.imencode(".png", image)[1].tofile(str(path))

def flow_image(flow, limit):
	"""色相表示方向，亮度表示大小，limit 对应最亮。"""
	magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
	hsv = np.zeros((*flow.shape[:2], 3), np.uint8)
	hsv[..., 0] = angle * 90 / np.pi
	hsv[..., 1] = 255
	hsv[..., 2] = np.clip(magnitude / limit, 0, 1) * 255
	return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

def find_region(score):
	"""score 平均值最大的窗口，边长为画面的 1/4，返回切片。"""
	h, w = score.shape
	rh, rw = h // 4, w // 4
	total = cv2.integral(score.astype(np.float64))
	sums = total[rh:, rw:] - total[:-rh, rw:] - total[rh:, :-rw] + total[:-rh, :-rw]
	y, x = np.unravel_index(sums.argmax(), sums.shape)
	return np.s_[y:y + rh, x:x + rw]

def crop(image, region, scale=3):
	return cv2.resize(to_image(image)[region], None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)

def squared_error(output, truth):
	return np.mean((np.clip(output, 0, 255) - truth.astype(np.float32)) ** 2, axis=-1)

def save_figures(out, frames, results, example, failure):
	"""example 和 failure 是生成帧的帧号（奇数）。"""
	frame0, truth, frame2 = frames[example - 1:example + 2]
	average = framegen.frame_average(frame0, frame2)
	save_image(out / "task1_example.png", grid([
		tile(frame0, f"Input {example - 1}"), tile(frame2, f"Input {example + 1}"),
		tile(average, f"Frame Average {example}"), tile(truth, f"Ground Truth {example}")], 2))

	flow02, flow20 = framegen.estimate_flow(frame0, frame2)
	warped0, valid0, coords0 = framegen.warp_to_middle(frame0, flow02)
	warped2, valid2, coords2 = framegen.warp_to_middle(frame2, flow20)
	task2 = framegen.optical_flow_based(frame0, frame2)
	limit = max(1.0, float(np.percentile(np.linalg.norm(np.stack([flow02, flow20]), axis=-1), 99)))
	save_image(out / "task2_flow.png", grid([
		tile(flow_image(flow02, limit), f"Forward flow (brightest = {limit:.1f} px)"),
		tile(flow_image(flow20, limit), f"Backward flow (brightest = {limit:.1f} px)"),
		tile(warped0 * valid0[..., None], "Warped input 0 (black = invalid)"),
		tile(warped2 * valid2[..., None], "Warped input 2 (black = invalid)"),
		tile(task2, "Optical Flow"), tile(truth, "Ground Truth")], 2))

	task3 = framegen.occlusion_aware(frame0, frame2)
	r0 = framegen.reliability(frame0, frame2, flow02, coords0)
	r2 = framegen.reliability(frame2, frame0, flow20, coords2)
	region = find_region(np.abs(task3 - task2).mean(axis=-1))
	save_image(out / "task3_reliability.png", np.vstack([
		grid([tile(r0 * 255, "Reliability of input 0"), tile(r2 * 255, "Reliability of input 2")], 2),
		fit_width(grid([tile(crop(task2, region), "Optical Flow"), tile(crop(task3, region), "Flow + Occlusion"),
			tile(crop(truth, region), "Ground Truth")], 3), 2 * frame0.shape[1])]))

	hud = framegen.hud_aware(frame0, frame2)
	still = framegen.still_weight(frame0, frame2, warped0, warped2)
	region = find_region(np.abs(hud - task3).mean(axis=-1))
	save_image(out / "hud_weight.png", np.vstack([
		grid([tile(still * 255, "Still weight (white = keep in place)"), tile(hud, "Flow + Occ. + HUD")], 2),
		fit_width(grid([tile(crop(task3, region), "Flow + Occlusion"), tile(crop(hud, region), "Flow + Occ. + HUD"),
			tile(crop(truth, region), "Ground Truth")], 3), 2 * frame0.shape[1])]))

	rows = []
	for index, name in ((example, "typical"), (failure, "failure")):
		truth = frames[index]
		outputs = {m: r[0][index // 2] for m, r in results.items()}
		region = find_region(sum(squared_error(o, truth) for o in outputs.values()))
		rows += [tile(crop(truth, region), f"Truth {index} ({name})")]
		rows += [tile(crop(o, region), f"{m} {results[m][1][index // 2]:.2f} dB") for m, o in outputs.items()]
	save_image(out / "task5_crops.png", grid(rows, len(results) + 1))

def fit_width(image, width):
	h, w = image.shape[:2]
	return cv2.resize(image, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)

def save_video(path, frames, results, loops):
	"""真实帧与各方法并排。保留帧原样插回，奇数帧换成生成帧。"""
	columns = 2 if len(results) < 4 else 3
	sheets = []
	for i, frame in enumerate(frames):
		kind = "generated" if i % 2 else "input"
		tiles = [tile(frame, f"Ground Truth  {i}")]
		tiles += [tile(r[0][i // 2] if i % 2 else frame, f"{m}  {i} {kind}") for m, r in results.items()]
		sheet = grid(tiles, columns)
		sheets.append(sheet[:sheet.shape[0] // 2 * 2, :sheet.shape[1] // 2 * 2])
	h, w = sheets[0].shape[:2]
	writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 60, (w, h))
	if not writer.isOpened():
		raise SystemExit(f"无法写入视频：{path}")
	for _ in range(loops):
		for sheet in sheets:
			writer.write(sheet)
	writer.release()


# ── 汇总 ──
def summarize(args, frames, size, fps, results, timing_only, example, failure, warnings):
	h, w = frames[0].shape[:2]
	lines = ["# 评估结果", "", "| 方法 | 平均 PSNR (dB) | 平均耗时 (ms/帧) |", "|---|---|---|"]
	lines += [f"| {name} | {np.mean(scores):.2f} | {ms:.1f} |" for name, (_, scores, ms) in {**results, **timing_only}.items()]
	hardware = [f"{cpu_name()}，OpenCV {cv2.__version__}，{cv2.getNumThreads()} 线程"]
	if "RIFE" in results:
		import torch
		hardware.append(f"PyTorch {torch.__version__}，CPU {torch.get_num_threads()} 线程")
		if timing_only:
			hardware.append(f"GPU {torch.cuda.get_device_name(0)}（只用于 RIFE 一行，其余均为 CPU）")
	lines += ["",
		f"- 视频：{args.video.name}，原始分辨率 {size[0]}×{size[1]}，{fps:.2f} fps",
		f"- 片段：原视频第 {args.start}–{args.start + COUNT - 1} 帧，重新编号为 0–{COUNT - 1}",
		f"- 评估分辨率：{w}×{h}" + ("（INTER_AREA 缩小）" if (w, h) != size else "（未缩放）"),
		f"- 评估帧：{COUNT // 2} 个奇数帧，PSNR 在视频编码之前计算",
		f"- 计时：预热 {WARMUP} 次后取 {COUNT // 2} 帧的平均值，含光流估计和 GPU 传输，不含模型加载和读写",
		f"- 硬件：{'；'.join(hardware)}",
		f"- 图中的典型帧：{example}；失败案例：{failure}"]
	lines += [f"- **警告：** {text}" for text in warnings]
	return "\n".join(lines) + "\n"

def main():
	parser = argparse.ArgumentParser(description="在一段 60 fps 视频上比较各插帧方法")
	parser.add_argument("video", type=Path)
	parser.add_argument("--start", type=int, default=0, help="片段在原视频中的起始帧，默认 0")
	parser.add_argument("--width", type=int, default=640, help="宽度上限，超过时等比缩小，默认 640")
	parser.add_argument("--out", type=Path, default=Path("output"), help="输出目录，默认 output")
	parser.add_argument("--example", type=int, help="典型帧的帧号（1–59 的奇数），默认取 PSNR 居中的一帧")
	parser.add_argument("--loops", type=int, default=5, help="对比视频的循环次数，默认 5")
	args = parser.parse_args()
	if args.start < 0 or args.width < 64 or args.loops < 1:
		parser.error("--start 不能为负，--width 至少 64，--loops 至少 1")
	if args.example is not None and not (args.example % 2 and 0 < args.example < COUNT):
		parser.error("--example 必须是 1–59 的奇数")

	frames, size, fps = read_frames(args.video, args.start, args.width)
	warnings = check_sequence(frames, fps)
	neural, neural_cpu = rife_methods()
	def run(methods):
		scores = {}
		for name, method in methods.items():
			print(f"正在评估 {name} …", flush=True)
			scores[name] = evaluate(method, frames)
		return scores
	results = run({**METHODS, **neural})
	timing_only = run(neural_cpu)

	# 按 Task 3 方法的分数排序：中位数作为典型帧，最低分作为失败案例
	order = np.argsort(results["Flow + Occlusion"][1])
	failure = int(order[0]) * 2 + 1
	example = args.example or int(order[len(order) // 2]) * 2 + 1

	args.out.mkdir(parents=True, exist_ok=True)
	with open(args.out / "psnr.csv", "w", newline="", encoding="utf-8-sig") as file:
		writer = csv.writer(file)
		writer.writerow(["frame", *results])
		for k in range(COUNT // 2):
			writer.writerow([2 * k + 1, *(f"{r[1][k]:.4f}" for r in results.values())])
	save_figures(args.out, frames, results, example, failure)
	save_video(args.out / "comparison.mp4", frames, results, args.loops)
	summary = summarize(args, frames, size, fps, results, timing_only, example, failure, warnings)
	(args.out / "summary.md").write_text(summary, encoding="utf-8")
	print("\n" + summary + f"\n结果已保存到 {args.out.resolve()}")


if __name__ == "__main__":
	main()
# └── Claude 结束 · Task 5 评估脚本 ─────────────────────────────────
