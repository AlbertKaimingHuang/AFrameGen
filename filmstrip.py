# ┌── Codex 新增 · 缩略图时间轴（本文件全部）──────────────────────
"""时间轴只发出定位请求，不推进自己的播放时钟。"""
from queue import Queue, Empty
from threading import Event, Thread

import cv2
from PIL import Image, ImageOps, ImageTk

# 沿用 main.py 预览框和时间轴已有的颜色。
BG, PANEL, FG = "#202020", "#252932", "#EDF1F7"


def stamp(frame, fps, detail=True):
    ms = round(frame * 1000 / fps)
    seconds, millis = divmod(ms, 1000)
    minutes, seconds = divmod(seconds, 60)
    return f"{minutes:02}:{seconds:02}" + (f".{millis:03}" if detail else "")


def sample(path, last, count, stop, messages):
    """单独的解码器负责抽图。后台线程不访问 Tk 控件。"""
    cap = cv2.VideoCapture(path)
    try:
        for j in range(count):
            if stop.is_set():
                break
            index = round((j + 0.5) * last / count)
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
                continue
            ok, frame = cap.read()
            if ok:
                h, w = frame.shape[:2]
                scale = min(1, 256 / max(h,w))
                small = cv2.resize(frame, (max(1,round(w*scale)),max(1,round(h*scale))),
                                   interpolation=cv2.INTER_AREA)
                messages.put((j,cv2.cvtColor(small,cv2.COLOR_BGR2RGB)))
    except cv2.error:
        pass  # 预览仍可使用，无法抽取的格子保留底色。
    finally:
        cap.release()
        messages.put(None)


class Filmstrip:
    def __init__(self, canvas, seek):
        self.canvas = c = canvas
        self.seek = seek
        self.video = None
        self.samples = {}
        self.photos = {}
        self.count = 12
        self.stop = Event()
        self.poll = self.pending = None
        c.configure(height=96)
        c.pack(side="bottom",fill="x",padx=20,pady=(0,12))
        c.bind("<Configure>",self.draw)
        c.bind("<Button-1>",self.jump)
        c.bind("<B1-Motion>",self.drag)
        c.bind("<ButtonRelease-1>",self.jump)
        c.bind("<Motion>",self.hover)
        c.bind("<Leave>",lambda event: c.delete("hover"))

    def cancel(self):
        self.stop.set()
        for job in (self.poll,self.pending):
            if job is not None:
                self.canvas.after_cancel(job)
        self.poll = self.pending = None

    def load(self,path,video):
        self.cancel()
        self.video = video
        self.canvas.configure(cursor="hand2")
        self.count = max(1,min(video.last+1,24,round(self.canvas.winfo_width()/120)))
        self.samples.clear()
        self.draw()
        self.stop, self.messages = Event(), Queue()
        # ┌── Codex 新增 · 缩略图解码器使用原片帧号，降帧后以实际预览终点为准
        self.path = path
        self.source_last = video.source_index(video.last)
        Thread(target=sample, args=(path,self.source_last,self.count,self.stop,self.messages),
               daemon=True).start()
        # └── Codex 结束 · 时间轴抽样终点
        self.poll = self.canvas.after(30,self.receive)

    def receive(self):
        self.poll = None
        while True:
            try:
                item = self.messages.get_nowait()
            except Empty:
                self.poll = self.canvas.after(40,self.receive)
                break
            if item is None:
                break
            j, rgb = item
            self.samples[j] = Image.fromarray(rgb)
            self.tile(j)
        self.canvas.tag_raise("head")
        self.canvas.tag_raise("hover")

    @property
    def width(self):
        return max(1,self.canvas.winfo_width()-2)

    def tile(self,j):
        left = round(j*self.width/self.count)+1
        width = max(1,round((j+1)*self.width/self.count) - left)
        image = ImageOps.fit(self.samples[j], (width,60), method=Image.Resampling.BILINEAR)
        self.photos[j] = ImageTk.PhotoImage(image)
        self.canvas.create_image(left,26,anchor="nw",image=self.photos[j])

    def draw(self,event=None):
        c, w = self.canvas, self.width
        c.delete("all")
        self.photos.clear()
        c.create_rectangle(0,26,w+1,86,outline="",fill=PANEL)
        if self.video is None:
            return
        for j in self.samples:
            self.tile(j)
        n = max(2,min(w//140,12))
        for j in range(n+1):
            x = 1+round(w*j/n)
            anchor = "w" if j == 0 else "e" if j == n else "center"
            t = stamp(self.video.last*j/n, self.video.fps, self.video.last/self.video.fps < 30)
            c.create_text(x,9,text=t,fill=FG,font="TkSmallCaptionFont",anchor=anchor)
        for j in range(n*5+1):
            x = 1+round(w*j/(n*5))
            c.create_line(x,17 if j%5==0 else 21,x,24,fill=FG)
        c.create_line(1,89,w+1,89, fill=PANEL,width=2)
        self.played = c.create_line(0,89,1,89,fill=FG,width=1,tags="head")
        self.shadow = c.create_line(0,24,0,90,fill=BG,width=4,tags="head")
        self.line = c.create_line(0,24,0,90,fill=FG,width=2,tags="head")
        self.tip = c.create_polygon(0,0,1,0,1,1,fill=FG,tags="head")
        self.move()

    def move(self):
        if self.video is None:
            return
        c = self.canvas
        x = 1 + round(self.width*self.video.position/self.video.last)
        c.coords(self.played,0,89,x,89)
        for item in (self.shadow,self.line):
            c.coords(item,x,24,x,91)
        c.coords(self.tip,x-6,17,x+6,17,x+6,22,x,29,x-6,22)

    def frame_at(self,x):
        ratio = min(1,max(0,(x-1)/self.width))
        return round(ratio*self.video.last)

    def hover(self,event):
        c = self.canvas
        c.delete("hover")
        if self.video is None:
            return
        x = min(self.width-60,max(60,event.x))
        c.create_line(event.x,26,event.x,87,fill=FG,tags="hover")
        c.create_rectangle(x-50,41,x+50,68,fill=BG,outline="",tags="hover")
        c.create_text(x,54,text=stamp(self.frame_at(event.x),self.video.fps),
                      font="TkFixedFont",fill=FG,tags="hover")

    def jump(self,event):
        self.canvas.delete("hover")
        if self.pending is not None:
            self.canvas.after_cancel(self.pending)
            self.pending = None
        if self.video is not None:
            self.seek(self.frame_at(event.x))

    def drag(self,event):
        self.x = event.x
        if self.pending is None:
            self.pending = self.canvas.after(30,self.flush)

    def flush(self):
        self.pending = None
        if self.video is not None:
            self.seek(self.frame_at(self.x))
# └── Codex 结束 · 缩略图时间轴 ───────────────────────────────────
