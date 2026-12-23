import tkinter as tk
from tkinter import filedialog
from tkinter import ttk
import cv2
import numpy as np
from PIL import Image, ImageTk

from video import read_first_three_frames
from framegen import frame_average
from framegen import optical_flow_based
#######


root = tk.Tk()
root.title("AFrameGen")
root.geometry("1500x900")

current_frames = None

# update preview
def update_preview(event=None):
	if current_frames is None: return
	frame0, frame1, frame2 = current_frames

	# frame generation
	framegen_method = select_method()
	gen_frame = framegen_method(frame0, frame2)

	# update main
	show_frame(label_frame0, frame0)
	show_frame(label_frame1, frame2)
	show_frame(label_framegen, gen_frame)
	show_frame(label_groundtruth, frame1)
#######


# method box
methods = {
	"Frame Average": frame_average,
	"Optical Flow Based Frame Generation": optical_flow_based,
}

method_box = ttk.Combobox(root, values=list(methods.keys()), state="readonly")
method_box.current(0)
method_box.pack()
method_box.bind("<<ComboboxSelected>>", update_preview)

def select_method():
	framegen_method = methods[method_box.get()]
	return framegen_method
#######


# select video button
def select_video():
	global current_frames

	# capture the video
	video_path = filedialog.askopenfilename()
	if not video_path:
		return

	# read the video
	all_ret, frame0, frame1, frame2 = read_first_three_frames(video_path)
	if not all_ret:
		print("Failed to Read the Video")
		return

	# save current_frames
	current_frames = (frame0, frame1, frame2)

	# update preview
	update_preview()

select_video_button = tk.Button(root, text="Select Video", command=select_video)
select_video_button.pack()
#######


# timeline
timeline = tk.Canvas(root, height=80, bg="#202020", highlightthickness=0)
#######


# show 4 pictures
def show_frame(label, frame):
		frame = np.rint(frame).astype(np.uint8)
		rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
		img = Image.fromarray(rgb_frame)
		width = label.winfo_width() - 12
		height = label.winfo_height() - 36
		if width <= 0 or height <= 0: return
		img.thumbnail((width, height))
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

preview.pack(fill="both", expand=True, padx=20, pady=10)
#######

root.mainloop()
