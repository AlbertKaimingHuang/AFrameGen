import tkinter as tk
from tkinter import filedialog
from tkinter import ttk
import cv2
import numpy as np
from PIL import Image, ImageTk

from video import Player
from framegen import frame_average
from framegen import optical_flow_based
from framegen import occlusion_aware
from framegen import hud_aware
import rife
#######

# ┌── Codex 新增 · 窗口和时间轴组件
from pathlib import Path
from time import perf_counter
from math import isfinite
from tkinter import messagebox
from filmstrip import Filmstrip, stamp
# └── Codex 结束 · 窗口和时间轴组件

root = tk.Tk()
root.title("AFrameGen")
root.geometry("1500x900")

player = Player()

# ┌── Codex 新增 · 工具栏只负责横向排列，保留系统外观
root.minsize(760, 560)
toolbar = tk.Frame(root)
toolbar.pack(fill="x", padx=20, pady=(9, 0))
assets = Path(__file__).resolve().parent / "assets"
# └── Codex 结束 · 工具栏

# update preview
def update_preview(event=None):
	v = player.video
	if v is None: return

	frame0, _, frame2 = v.frames
	frame1 = v.frames[v.position - v.start]

	method = select_method()
	gen_frame = method(frame0, frame2) if v.position % 2 else frame1

	# update main
	show_frame(label_frame0, frame0)
	show_frame(label_frame1, frame2)
	show_frame(label_framegen, gen_frame)
	show_frame(label_groundtruth, frame1)
	# ┌── Codex 新增 · 标签、时钟、播放头与画面同帧
	time_text.set(f"{stamp(v.position, v.fps)} / {stamp(v.last, v.fps)}")
	# ┌── Codex 新增 · 显示左下角的帧来源，固定字宽避免切换时跳动
	if v.position % 2 == 0:
		source = "Original"
	else:
		source = "Repeated" if gen_frame is frame0 else "Generated"
	digits = len(str(v.last))
	gap = "\n" if controls.winfo_width() < 855 else "  "
	frame_text.set(f"{source:<9}{gap}{v.position:>{digits}} / {v.last}")
	# └── Codex 结束 · 帧来源提示
	strip.move()
	# └── Codex 结束 · 同步信息
#######


# method box
methods = {
	"Frame Average": frame_average,
	"Optical Flow Based Frame Generation": optical_flow_based,
	"Optical Flow + Occlusion Handling": occlusion_aware,
	"Optical Flow + Occlusion + HUD": hud_aware,
}
# ┌── Claude 新增 · 有权重和 PyTorch 时才显示 RIFE
if rife.unavailable_reason() is None:
	methods["RIFE (Pretrained)"] = rife.interpolate
# └── Claude 结束 · RIFE 菜单项

def select_method():
	framegen_method = methods[method_box.get()]
	return framegen_method

# ┌── Codex 调整 · 算法菜单放到顶栏右侧
method_box = ttk.Combobox(toolbar, values=list(methods.keys()), state="readonly", width=34)
method_box.pack(side="right")
# └── Codex 结束 · 算法菜单
method_box.current(0)
method_box.bind("<<ComboboxSelected>>", update_preview)

# ┌── Codex 新增 · 帧率控制下排的对照视频，倍速仍由底部菜单独立控制
fps_choice = tk.StringVar(value="Original")
fps_options = {}

def change_output_fps(label):
	v = player.video
	if v is None or v.source_fps is None:
		return
	was_playing = playing.get()
	pause()
	if v.set_output_fps(fps_options[label]):
		if v.source_index(v.last) != strip.source_last:
			strip.load(strip.path, v)
		else:
			strip.draw()
		update_preview()
	else:
		fps_choice.set(next(name for name, rate in fps_options.items() if rate == v.fps))
		messagebox.showerror("AFrameGen", "Cannot read frames at this rate.", parent=root)
	if was_playing and v.position < v.last:
		toggle_play()
	root.focus_set()

fps_box = ttk.OptionMenu(toolbar, fps_choice, "Original", "Original", command=change_output_fps)
fps_box.configure(state="disabled", width=20)
fps_box.pack(side="right", padx=(0, 10))

def reset_output_fps(v):
	# 每次换片都回到原始帧率。严格比较原始值，不把 29.97 向上取整到 30。
	fps_options.clear()
	original = "Original"
	if v.source_fps is not None:
		number = f"{v.source_fps:.3f}".rstrip("0").rstrip(".")
		original = f"Original ({number} FPS)"
	fps_options[original] = v.source_fps
	fps_options.update({f"{rate} FPS": rate for rate in (30, 60, 120)})
	fps_box.set_menu(original, *fps_options)
	for index, rate in enumerate(fps_options.values()):
		if index and v.last_at(rate) < 2:
			fps_box["menu"].entryconfigure(index, state="disabled")
	fps_box.configure(state="normal")
# └── Codex 结束 · 帧率菜单


#######


# select video button
def select_video():
	# ┌── Codex 调整 · 选片前暂停，取消时保留原位置
	was_playing = playing.get()
	pause()
	video_path = filedialog.askopenfilename(parent=root, title="Select Video",
			initialdir=assets if assets.is_dir() else None,
			filetypes=[("Video", "*.mp4 *.mov *.mkv *.avi *.webm *.m4v"), ("All files", "*")])
	if not video_path:
		if was_playing:
			toggle_play()
		return
	open_video(video_path)

def open_video(video_path):
	pause()
	try:
		opened = player.open(str(video_path))
	except (cv2.error, ValueError, OverflowError):
		opened = False
	if not opened:
		messagebox.showerror("AFrameGen", "Choose a readable video with at least three frames.", parent=root)
		return
	v = player.video
	if not isfinite(v.fps) or v.fps <= 0:
		v.fps = 30.0
	# ┌── Codex 新增 · 按新片源刷新可选帧率
	reset_output_fps(v)
	# └── Codex 结束 · 刷新帧率
	strip.load(str(video_path), v)
	for control in playback_buttons:
		control.configure(state="normal")
	update_preview()
	# └── Codex 结束 · 打开视频


# ┌── Codex 调整 · 把选片按钮移到左侧
select_video_button = tk.Button(toolbar, text="Select Video", command=select_video)
select_video_button.pack(side="left")
# └── Codex 结束 · 选片按钮
#######


# timeline
timeline = tk.Canvas(root, height=80, bg="#202020", highlightthickness=0)
#######


# player
playing = tk.BooleanVar(value=False)
# ┌── Codex 调整 · 用下方播放条替换复选框
time_text = tk.StringVar(value="00:00.000 / 00:00.000")
frame_text = tk.StringVar(value="— / —")
speed = tk.DoubleVar(value=1.0)
timer = resize_timer = None
anchor = 0.0
# └── Codex 结束 · 播放状态
#######


# show 4 pictures
def show_frame(label, frame):
		# ┌── Codex 调整 · 原帧已是 uint8。只缩放显示副本，保留原始分辨率
		width, height = label.winfo_width()-12, label.winfo_height()-36
		if width <= 0 or height <= 0: return
		if (getattr(label, "last_source", None) is frame
				and label.last_size == (width, height)):
			return
		label.last_source, label.last_size = frame, (width, height)
		h, w = frame.shape[:2]
		scale = min(width/w, height/h, 1)
		if scale < 1:
			frame = cv2.resize(frame, (max(1, round(w*scale)), max(1, round(h*scale))))
		if frame.dtype != np.uint8:
			frame = np.rint(frame).astype(np.uint8)
		# └── Codex 结束 · 预览缩放
		rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
		img = Image.fromarray(rgb_frame)
		photo = ImageTk.PhotoImage(img)
		label.configure(image=photo)
		label.image = photo


preview = tk.Frame(root)
preview.configure(bg="#15171B")
preview.rowconfigure(0, weight=1, uniform="col")
preview.rowconfigure(1, weight=2, uniform="col")
preview.columnconfigure(0, weight=2, uniform="column")
preview.columnconfigure(1, weight=2, uniform="column")

label_frame0 = tk.Label(preview, text="Frame 0", compound="top")
label_frame0.grid(row=0, column=0,padx=10, pady=10, sticky="nsew")

label_frame1 = tk.Label(preview, text="Frame 1", compound="top")
label_frame1.grid(row=0, column=1, padx=10, pady=10, sticky="nsew")

label_framegen = tk.Label(preview, text="Generation Result", compound="bottom")
label_framegen.grid(row=1, column=0, padx=10, pady=10, sticky="nsew")

label_groundtruth = tk.Label(preview, text="Ground Truth", compound="bottom")
label_groundtruth.grid(row=1, column=1, padx=10, pady=10, sticky="nsew")

for label in (label_frame0, label_frame1, label_framegen, label_groundtruth):
	label.configure(bg="#252932", fg="#EDF1F7")

# ┌── Codex 调整 · 替换原来的固定 100 ms 轮询。两个视频只用一个时钟
def pause():
	global timer
	if timer is not None:
		root.after_cancel(timer)
		timer = None
	playing.set(False)
	play_button.configure(text="Play")

def seek(index, *, manual=True):
	v = player.video
	if v is None:
		return False
	if manual and playing.get():
		pause()
	if v.position == index:
		return True
	if not v.seek(index):
		pause()
		frame_text.set("Failed to read frame")
		return False
	update_preview()
	return True

def step(delta):
	if player.video is not None:
		seek(player.video.position + delta)

def tick():
	global timer
	timer = None
	v = player.video
	if not playing.get() or v is None:
		return
	rate = v.fps * speed.get()
	# 用实际经过的时间决定目标帧，避免每次绘图的耗时累积成延迟。
	target = min(v.last, int((perf_counter() - anchor) * rate))
	if target > v.position and not seek(target, manual=False):
		return
	if v.position == v.last:
		pause()
		return
	deadline = anchor + (v.position + 1) / rate
	timer = root.after(max(1, round((deadline - perf_counter()) * 1000)), tick)

def toggle_play():
	global anchor
	v = player.video
	if v is None:
		return
	if playing.get():
		pause()
		return
	if v.position == v.last and not seek(0):
		return
	anchor = perf_counter() - v.position / (v.fps * speed.get())
	playing.set(True)
	play_button.configure(text="Pause")
	tick()

def change_speed(event=None):
	if event is not None:
		speed.set(rates[speed_box.current()])
		root.focus_set()
	else:
		speed_box.current(rates.index(speed.get()))
	if playing.get():
		pause()
		toggle_play()

def redraw(event=None):
	global resize_timer
	if resize_timer is not None:
		root.after_cancel(resize_timer)
	def refresh():
		global resize_timer
		resize_timer = None
		update_preview()
	resize_timer = root.after(70, refresh)

def close_app():
	pause()
	if resize_timer is not None:
		root.after_cancel(resize_timer)
	strip.cancel()
	if player.video is not None:
		player.video.close()
	root.destroy()
# └── Codex 结束 · 播放时钟与关闭处理

# ┌── Codex 新增 · 将四格、播放条、时间轴和快捷键接入同一预览
strip = Filmstrip(timeline, seek)
controls = tk.Frame(root)
controls.pack(side="bottom", fill="x", padx=20, pady=(1, 6))
controls.columnconfigure(0, weight=1, uniform="sides")
controls.columnconfigure(2, weight=1, uniform="sides")
tk.Label(controls, textvariable=time_text, font="TkFixedFont").grid(row=0, column=0, sticky="w")

buttons = tk.Frame(controls)
buttons.grid(row=0, column=1)
prev_button = ttk.Button(buttons, text="◀", width=4, command=lambda: step(-1))
play_button = ttk.Button(buttons, text="Play", width=8, command=toggle_play)
next_button = ttk.Button(buttons, text="▶", width=4, command=lambda: step(1))
playback_buttons = (prev_button, play_button, next_button)
for button in playback_buttons:
	button.configure(state="disabled", takefocus=False)
	button.pack(side="left", padx=2)

options = tk.Frame(controls)
options.grid(row=0, column=2, sticky="e")
tk.Label(options, textvariable=frame_text, font="TkFixedFont").pack(side="left", padx=10)
rates = (0.25, 0.5, 1, 2)
speed_box = ttk.Combobox(options, state="readonly", width=6, values=[f"{rate}×" for rate in rates])
speed_box.current(2)
speed_box.bind("<<ComboboxSelected>>", change_speed)
speed_box.pack(side="left")

preview.grid_propagate(False)
preview.bind("<Configure>", redraw)
root.protocol("WM_DELETE_WINDOW", close_app)
root.bind("<space>", lambda event: toggle_play() if event.widget not in playback_buttons else None)
root.bind("<Left>", lambda event: step(-1))
root.bind("<Right>", lambda event: step(1))
root.bind("<Home>", lambda event: seek(0))
root.bind("<End>", lambda event: player.video and seek(player.video.last))
root.bind("<Command-o>" if root.tk.call("tk", "windowingsystem") == "aqua" else "<Control-o>",
          lambda event: select_video())
method_box.bind("<<ComboboxSelected>>", lambda e: root.focus_set(), add="+")
# └── Codex 结束 · 界面连接

preview.pack(fill="both", expand=True, padx=20, pady=10)
#######

root.mainloop()
