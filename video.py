import cv2
# ┌── Codex 新增 · 输出帧率与时间换算
from math import ceil, isfinite
# └── Codex 结束 · 输出帧率与时间换算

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

		# ┌── Codex 新增 · source_fps 始终是片源的帧率，fps 表示下排播放帧率
		self.source_fps = self.fps if isfinite(self.fps) and self.fps > 0 else None
		self._next_source = 0
		# └── Codex 结束 · 视频帧率

	# ┌── Codex 新增 · 从输出时间点找原片帧。先降采样，再按输出帧号的奇偶插帧
	def last_at(self, fps):
		# 最近邻取样：有效原片坐标必须小于 count - 0.5。
		# 只保留有完整左右输入的一段，末尾仍为偶数帧。
		if not self.source_fps or fps is None or not 0 < fps <= self.source_fps:
			return -1
		if fps == self.source_fps:
			return ((self.count - 1) // 2) * 2
		n = ceil((self.count - 0.5) * fps / self.source_fps)
		return ((n - 1) // 2) * 2

	def source_index(self, index):
		if self.source_fps is None or self.fps == self.source_fps:
			return index
		return int(index * self.source_fps / self.fps + 0.5)

	def set_output_fps(self, fps):
		"""切换时保留当前时间；失败时仍能继续使用旧的三帧。"""
		last = self.last_at(fps)
		if last < 2:
			return False
		if fps == self.fps:
			return True
		position = int((self.position or 0) * fps / self.fps + 0.5)
		previous = self.fps, self.last, self.start
		self.fps, self.last, self.start = fps, last, None
		try:
			if self.seek(position):
				return True
		except cv2.error:
			self._next_source = None
		self.fps, self.last, self.start = previous
		return False

	def _read_source(self, index):
		# 连续播放用 grab 跳过不采样的帧，拖动或倒退才随机定位。
		if self._next_source is None or not 0 <= index - self._next_source <= 12:
			if not self.cap.set(cv2.CAP_PROP_POS_FRAMES, index):
				self._next_source = None
				return None
			self._next_source = index
		while self._next_source < index:
			if not self.cap.grab():
				self._next_source = None
				return None
			self._next_source += 1
		ok, frame = self.cap.read()
		self._next_source = index + 1 if ok else None
		return frame if ok else None
	# └── Codex 结束 · 采样与定位

	def seek(self, i):
		if not self.cap.isOpened() or self.count < 3:
			return False
		i = max(0, min(int(i), self.last))
		start = min(i - i % 2, self.last - 2)

		if start != self.start:
			# ┌── Codex 调整 · 同一时间轴上取三帧。若两组相邻，沿用上一组的末帧
			frames = []
			if self.start is not None and start == self.start + 2:
				frames.append(self.frames[2])
			for index in range(start + len(frames), start + 3):
				frame = self._read_source(self.source_index(index))
				if frame is None:
					return False
				frames.append(frame)
			# └── Codex 结束 · 三帧读取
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
