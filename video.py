import cv2

def read_first_three_frames(path):
	cap = cv2.VideoCapture(path)
	ret0, frame0 = cap.read()
	ret1, frame1 = cap.read()
	ret2, frame2 = cap.read()
	all_ret = ret0 and ret1 and ret2

	cap.release()
	return (all_ret, frame0, frame1, frame2)

class Video:
	def __init__(self, path):
		self.cap = cv2.VideoCapture(path)
		self.fps = self.cap.get(cv2.CAP_PROP_FPS)
		self.count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

		self.last = ((self.count-1) // 2) * 2
		self.position = None
		self.start = None
		self.frames = None

	def seek(self, i):
		if not self.cap.isOpened() or self.count < 3:
			return False
		i = max(0, min(int(i), self.last))
		start = min(i - i % 2, self.last - 2)

		if start != self.start:
			if not self.cap.set(cv2.CAP_PROP_POS_FRAMES, start):
				return False

			frames = []
			for _ in range(3):
				ok, frame = self.cap.read()
				if not ok:
					return False
				frames.append(frame)
			self.frames = tuple(frames)
			self.start = start
		self.position = i
		return True

	def close(self):
		self.cap.release()

class Player:
	def __init__(self):
		self.video = None

	def open(self, path):
		v = Video(path)
		if not v.seek(1):
			v.close()
			return False
		if self.video is not None:
			self.video.close()
		self.video = v
		return True
