import numpy as np

def frame_average(frame0, frame2):
	output = (frame0.astype(np.float32) + frame2.astype(np.float32)) / 2
	return output

def optical_flow_based(frame0, frame2):
	# need to finish
	return frame0
