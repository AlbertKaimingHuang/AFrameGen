import cv2

def read_first_three_frames(path):
	cap = cv2.VideoCapture(path)
	ret0, frame0 = cap.read()
	ret1, frame1 = cap.read()
	ret2, frame2 = cap.read()
	all_ret = ret0 and ret1 and ret2

	cap.release()
	return (all_ret, frame0, frame1, frame2)