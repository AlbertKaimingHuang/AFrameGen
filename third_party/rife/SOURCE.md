# 来源

- 仓库：https://github.com/hzwer/ECCV2022-RIFE
- 提交：`5d8adbdd40e12c2c8f91930eff838aebe561c086`
- 许可证：MIT，见 `LICENSE`
- 论文：Huang et al., "Real-Time Intermediate Flow Estimation for Video Frame Interpolation", ECCV 2022

这里只包含推理需要的 `model/IFNet.py`、`model/refine.py` 和 `model/warplayer.py`，内容未修改。
调用代码在仓库根目录的 `rife.py`。

# 权重

权重不在仓库里，需要自行下载：

1. 从作者的 Google Drive 下载论文版模型 `RIFE_trained_v6.zip`（约 38 MB）：
   https://drive.google.com/file/d/1h42aGYPNJn2q8j_GVkS_yDu__G_UZ2GX/view
2. 只取出其中的 `train_log/flownet.pkl`，放到 `weights/rife/flownet.pkl`。

`flownet.pkl` 的 SHA-256：
`2b48d6f7c7c09c109ad50372e9d9dc722a75859dc20e8832a62826ecede35ad3`
