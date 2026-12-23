import numpy as np

def frame_average(frame1, frame2):
	output = (frame1.astype(np.float32) + frame2.astype(np.float32)) / 2
	return output

def aframegen():
	pass