import tkinter as tk
from tkinter import filedialog
import cv2
import numpy as np
from PIL import Image, ImageTk

from video import read_first_three_frames
from framegen import frame_average

root = tk.Tk()
root.title("AFrameGen")
root.geometry("1500x900")


framegen_mod = frame_average

def select_framegen_mode():
	framegen_mod = frame_average
	return framegen_mod

def select_video():
	# capture the video
	video_path = filedialog.askopenfilename()
	if not video_path:
		return

	# read the video
	all_ret, frame0, frame1, frame2 = read_first_three_frames(video_path)
	if not all_ret:
		print("Failed to Read the Video")
		return

	# framegen
	gen_frame = framegen_mod(frame1, frame2)

	# update main
	show_frame(label_frame0, frame0)
	show_frame(label_frame1, frame2)
	show_frame(label_framegen, gen_frame)
	show_frame(label_groundtruth, frame1)

select_video_button = tk.Button(root, text="Select Video", command=select_video)
select_video_button.pack()


def show_frame(label, frame):
		frame = np.rint(frame).astype(np.uint8)
		rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
		img = Image.fromarray(rgb_frame)
		img.thumbnail((640, 360))
		photo = ImageTk.PhotoImage(img)
		label.configure(image=photo)
		label.image = photo


preview = tk.Frame(root)

label_frame0 = tk.Label(preview, text="Frame 0", compound="top")
label_frame0.grid(row=0, column=0,padx=10, pady=10)

label_frame1 = tk.Label(preview, text="Frame 1", compound="top")
label_frame1.grid(row=0, column=1, padx=10, pady=10)

label_framegen = tk.Label(preview, text="FrameGen", compound="bottom")
label_framegen.grid(row=1, column=0, padx=10, pady=10)

label_groundtruth = tk.Label(preview, text="Ground Truth", compound="bottom")
label_groundtruth.grid(row=1, column=1, padx=10, pady=10)


preview.pack()


root.mainloop()