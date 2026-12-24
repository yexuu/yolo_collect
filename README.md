# yolo_collect

对机场录制的视频抽帧，同一帧分别交给 YOLO（pt 权重）和 VLX-Seek 识别水尺与
水尺数字；两边结果不一致的帧，把原图和左右对比图上传到 Cloudreve，用作后续
训练的自采样本。

## 工作方式

1. 只处理 `<视频根目录>/<机场编号>_<YYYYMMDD-HHMMSS>/video/*.mp4`，机场编号在
   `[paths] dock_sns` 里配置。
2. 每 `frame_interval` 帧取一帧（默认 60），同一帧先给 pt、再给 VLX-Seek。
3. 多个 pt 的结果按 `classes` 映射成统一类别后合并，再与 VLX-Seek 比对。
   比对分两级且互相独立：水尺（`draft_scale`）、数字（`0`-`9`、`M`）。数字
   识别作用于整张图，不限于水尺范围。 抽样帧如果与上一个已检测的帧
   画面几乎相同（`[dedup] hamming_threshold`），直接跳过不送检测，以节省时间。
4. 同类别的框按 IoU（默认 0.5）配对，任一侧有配不上的框即判为不一致；两侧
   都没有框视为一致。VLX-Seek 输出被截断或单帧报错的帧在统计里也计为不一致。
5. 其中 pt 漏检的帧（见第 6 条）存两张图：原图，和左 pt、右 VLX-Seek 的对比图（配上的框绿色，
   没配上的红色）。与同一视频、同一类型上一张已保存帧几乎相同的帧不再保存。
6. 上传路径：`<root_dir>/YYYYMMDD/<类型>/origin/<视频名>_f<帧号>.jpg` 和
   `<root_dir>/YYYYMMDD/<类型>/compare/<视频名>_f<帧号>.jpg`，日期取目录名里的
   录制日期。`<类型>` 就是配置里 `[pt:<名称>]` 的名称（默认 `draft_scale` 和 `digits`），
   新增一个 pt 段就多一个类型目录。**只保存 pt 漏检的帧**：某类型里 VLX-Seek
   识别出来、pt 没有匹配框的才保存；pt 有而 VLX-Seek 没有的不保存，VLX-Seek
   截断/报错的帧也按同一规则。多个类型都满足的帧在各类型目录各存一份，对比图只画
   该类型的框。
   上传后校验远端文件大小，确认成功才删除本地文件；失败的留在
   `data/outbox/`，下一轮自动重传。

## 两种运行模式

| `[schedule] run_time` | 行为 |
|---|---|
| 留空 | 把所有未处理的视频检测一遍，然后退出 |
| `HH:MM`（如 `09:00`） | 常驻。每天到点检测录制日期在昨天及更早、尚未处理的视频 |

定时模式下一轮最多跑 `max_round_hours` 小时（默认 8）。超时后处理完当前视频
即暂停，剩下的等下一次到点接着跑，不会并发。`max_round_hours` 留空则不限
时长，一轮一直检测到全部待处理视频跑完；跑的过程中错过的执行时间不补跑，
跑完后等下一次到点。已处理的视频记录在
`data/processed.jsonl`，删掉其中一行可让对应视频重新检测。

## 离线部署

联网的构建机（架构需与目标机一致）：

```bash
./package.sh pack --with-models /path/to/models   # 部署包含模型
./package.sh pack                                 # 不含模型，目标机自备
```

模型目录结构：

```
models/
├── pt/skyx-ship2.0.3.pt、skyx-digits2.0.1.pt
└── vlx_seek/
    ├── VLX-Seek-1.5-10B/
    └── wedetect_base_uni.pth
```

把 `dist/yolo_collect_<版本>_<架构>/` 整个目录拷到目标机。目标机需要 docker
和 NVIDIA Container Toolkit，显存不少于 24G。然后：

```bash
vi config/config.ini      # 至少填 dock_sns、[deploy] video_dir、[cloudreve]
./package.sh deploy       # 导入镜像并启动
./package.sh logs         # 看日志
```

其余子命令：`start`、`restart`（改完配置后用）、`stop`、`status`。

构建参数可用环境变量覆盖：`BASE_IMAGE`（默认经 `docker.1ms.run` 拉取）、
`PIP_INDEX_URL`（默认腾讯云镜像，不能带用户名密码）。镜像站不是官方仓库，
要求更严格时可把 `BASE_IMAGE` 写成 `...@sha256:<官方仓库公布的摘要>` 固定内容。

## 本机直接运行

```bash
pip install -r requirements.txt          # 另需带 CUDA 的 torch、torchvision
python3 -m venv --system-site-packages .venv_vlx
.venv_vlx/bin/pip install -r requirements-vlx.txt
cp config/config.example.ini config/config.ini   # 按实际路径修改
python3 -m app.main --config config/config.ini
python3 -m pytest tests -q               # 运行测试
```

Python 3.9 及以上。

## 数据目录

```
data/
├── processed.jsonl        已处理视频记录
├── outbox/YYYYMMDD/       待上传（或未配置 Cloudreve 时留存）的图片
├── logs/yolo_collect.log  主进程日志（10MB × 5 轮转）
└── vlx_worker.log         VLX-Seek 子进程日志
```

## 实测参考

RTX 5090，两个 960×720、30fps 的视频（约 7 分钟和 9.5 分钟），每 60 帧一检：

- 抽样 494 帧，不一致 137 帧（28%），截断或报错 0 帧，去重拦下 11 帧，
  保存 126 组图片（共 51M）。
- VLX-Seek 加载约 20 秒，占显存约 20.5G；单帧约 3 秒，总耗时约 26 分钟。
- 据此估算：1 小时视频约需 1.5 小时处理。视频量大时调大 `frame_interval`。

## 常见问题

- **权重文件不存在**：`[pt:*] path` 与实际文件名不一致，日志会写出完整路径。
- **图片没有上传**：`[cloudreve] base_url` 为空时只落盘。配好后重启，
  `outbox` 里的图片会自动补传。
- **截断帧很多**：调大 `[vlx] max_new_tokens`。
- **全量模式容器跑完就停**：这是预期行为，`./package.sh status` 可看到退出码 0。
