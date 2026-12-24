# yolo_collect 设计文档：水尺难例图片自采

日期：2026-12-22　状态：待确认

## 1. 意图

从机场录制的视频里自动挑出"YOLO 模型与 VLX-Seek 意见不一致"的帧，
作为难例图片上传到 Cloudreve，供后续标注和再训练。人不参与挑图。

## 2. 目标 / 非目标 / 反目标

目标（均为用户明确要求）：

1. 配置文件使用 ini 格式。
2. 支持多个自定义 pt 文件和 VLX-Seek。
3. 每 N 帧检测一次（默认 60），pt 与 VLX-Seek 识别的必须是同一帧。
4. 结果不一致时，原图上传 Cloudreve。
5. 结果不一致时，两侧结果分别画在两张图上并拼成一张，上传 Cloudreve。
6. 可配置每日执行时间（如 9:00），到点处理前一天的全部视频；
   不配置则处理全部视频。
7. 离线 Docker 部署；镜像加速默认 `docker.1ms.run`，
   pip 源默认 `https://mirrors.cloud.tencent.com/pypi/simple/`。
8. sh 脚本一键打出离线安装包。
9. 只处理带机场编号的目录下的视频。

非目标：Web 界面、人工复核、自动标注文件导出、训练、多机分布式。

反目标：

- 两侧模型看到的不是同一帧像素（比对失去意义）。
- 上传失败导致图片丢失或整个任务中断。
- 同一视频被重复处理、重复上传。

## 3. 约束与现状

- 视频根目录结构见 `log/tree.log`：
  `<机场SN>_<YYYYMMDD-HHMMSS>/video/main_<毫秒时间戳>.mp4`；
  另有 `pending_all/pending_<ts>/video/...`，不处理。
  目录名时间为北京时间（已与 mp4 文件名时间戳核对）。
- 现有模型（`wdm/yolo`）：`skyx-ship2.0.3.pt` 检测，类别 `draft_scale`；
  `skyx-digits2.0.1.pt` 检测，类别 `0`-`9`、`M`。
- VLX-Seek 需要 transformers 5.x，必须在独立 venv 的子进程里跑。
  `wdm/yolo/yolo_auto_label` 已有可用实现：
  `app/models/vlx_seek.py`（主进程端）、`app/models/vlx_worker.py`
  （子进程，管道协议见其文件头）、`third_party/vlx_seek/`（656K 代码）、
  `docker/Dockerfile`、`package.sh`、`requirements-vlx.txt`。
  VLX 权重：`VLX-Seek-1.5-10B/` 与 `wedetect_base_uni.pth`
  （位于 `wdm/weights/vlx_seek/`）。
- Cloudreve 走 WebDAV，`wdm/dreve/webdav_tool.py` 有已实测的
  MKCOL / PUT / 重试 / HEAD 校验写法（注意 `Accept-Encoding: identity`）。
- 遵守 `wdm/CLAUDE.md`：Python 3.9+、PEP8、类型提示、Google 风格
  docstring、logging、禁止裸 except、中文注释与文档。

## 4. 方案取舍

| 方案 | 做法 | 取舍 |
|---|---|---|
| A 单容器 + VLX 子进程（**已选**） | 主进程解码一帧，同一份内存图像先给 YOLO，再经管道给 VLX 子进程 | 自包含、同帧保证最直接；镜像约 10～20G |
| B 调用已部署的 yolo_auto_label 服务 | 本项目只跑 YOLO，VLX 走 HTTP | 镜像小，但离线要装两套、依赖对方在线 |
| C 先抽帧落盘再分别识别 | 两遍处理 | 绝大多数一致帧白占磁盘 |

用户选择 A。

## 5. 用户已决定的行为

### 5.1 两级比对

对每个被抽到的帧，在**整帧**上做两级独立比对：

- 水尺级：pt 的水尺框 vs VLX-Seek 的水尺框。
- 数字级：pt 的数字框 vs VLX-Seek 的数字框，**逐类**比较
  `0`-`9`、`M`（数字识别作用于整张图片，不裁剪水尺范围）。

任意一级不一致，该帧即为不一致帧。

不一致判定（按框匹配）：同一类别内，两侧的框按 IoU 贪心一一匹配
（阈值可配，默认 0.5）；任一侧存在未匹配的框即不一致。
两侧都没有框视为一致。

### 5.2 多个 pt

多个 pt 是分工关系（如一个检水尺、一个检数字）。每个 pt 在 ini 里
声明自己的类别名到统一类别的映射，全部 pt 的结果合并为一份
"pt 侧结果"，再与 VLX-Seek 比一次。

### 5.3 上传

- 原图：`<根目录>/YYYYMMDD/<类型>/origin/<视频名>_f<帧号>.jpg`
- 对比图：`<根目录>/YYYYMMDD/<类型>/compare/<视频名>_f<帧号>.jpg`
- `<类型>` 取自配置段 `[pt:<名称>]` 的名称（默认 `draft_scale`、
  `digits`），每个 pt 是一个类型，只比对它的 `classes` 映射到的统一
  类别；一个统一类别只能属于一个 pt 段。
- **只保存 pt 漏检的帧**：某类型里存在 VLX-Seek 识别出来、pt 侧没有
  匹配框（同类别且 IoU 达到阈值）的框才保存；pt 有而 VLX-Seek 没有的
  不保存。VLX-Seek 截断或报错的帧不再特殊对待，按同一规则判断
  （取代此前“截断或报错当作不一致上传”的决定）。多个类型都满足
  的帧在各类型目录各存一份。各目录的对比图只画该类型的框，去重
  按类型分别进行。
- `YYYYMMDD` 取视频录制日期，即会话目录名里的日期。
- `<视频名>` 为 mp4 文件名去扩展名，如 `main_1796758439717`。
- 相邻帧去重作用于两处，都用差值哈希、同一个阈值、只在同一视频内：
  1. **检测前**：抽样帧与上一个已检测帧画面相同则跳过，不送 pt 和
     VLX-Seek（为提速加入，取代最初“去重只作用于上传环节”的决定）。
  2. **保存前**：待保存帧与同类型上一张已保存帧画面相同则不保存。

### 5.4 调度

- ini 配了执行时间（如 `09:00`）：常驻，每天到点处理目录名日期
  **≤ 昨天且尚未处理**的全部视频。出错、当时仍在录制、停机或上一轮
  没跑完的视频因此会在下一轮自动补上；首次启动会连同历史存量一起处理。
  任何时候只跑一轮，不并发。一轮跑满 8 小时（上限可配，留空为不限时长、一直跑到完）仍未完成的，
  直接暂停；剩余视频留到下一次到点启动时接着处理（用户决定）。
  暂停点在视频之间：当前视频处理完再停，不在视频中途打断
  （我的决定）。该上限只作用于定时模式。
- 未配：处理根目录下全部符合条件的视频，完成后退出。

### 5.5 VLX-Seek 结果不可信的帧

VLX-Seek 输出被截断（`truncated=true`）或该帧推理报错时，
**一律当作不一致帧上传**。对比图右侧画出 VLX 已返回的框（报错时为空），
并在图上标注"截断"或"报错"（标注方式为我的决定）。

### 5.6 VLX 子进程生命周期

每轮任务开始时启动 VLX 子进程，本轮结束后关闭并释放显存；
定时模式的空闲期不占显存。每轮因此多出几分钟模型加载时间。

## 6. 我做的决定（请审阅）

1. **抽帧方式**：顺序解码，按帧序号取第 0、N、2N… 帧；不用 seek
   （部分 mp4 seek 会落到关键帧，帧号不准）。未抽中的帧只 `grab`
   不解码成图。
2. **同帧保证**：解码得到的同一个 ndarray 先交 YOLO，再转 RGB 字节
   发给 VLX 子进程；中间不落盘、不重新编码。
3. **VLX 查询**：每帧一次查询，关键词为水尺 + 11 个数字类。
   每个统一类别对应的 VLX 关键词在 ini 里可配。
4. **统一类别**：`draft_scale`、`0`…`9`、`M`，共 12 类。
5. **对比图**：左 pt 结果、右 VLX-Seek 结果，左右拼接；匹配的框绿色，
   未匹配的框红色，框旁标类别名，图上方标注来源（pt / vlx-seek）。
6. **去重算法**：对每个视频，记住上一张已上传帧的差值哈希
   （dHash，64 位）；新的不一致帧与之汉明距离 ≤ 阈值（默认 5，可配）
   则跳过上传。原图与对比图同进同退。
7. **机场编号目录的识别**（用户决定）：机场编号在 ini 的
   `[paths] dock_sns` 里配置（逗号分隔，可多个）。根目录下一级目录名
   为 `<已配置的机场编号>_<YYYYMMDD-HHMMSS>` 的才处理，只取其
   `video/*.mp4`；未配置任何编号时启动即报错退出。
8. **状态记录**：每个视频处理完写入状态文件，再次运行时跳过；
   定时模式和全量模式共用。最近 5 分钟内仍被修改的视频视为
   录制中，本轮跳过。
9. **上传可靠性**：图片先写本地待传目录，上传成功并校验大小后删除；
   重试 3 次仍失败则保留，下次运行开头补传。上传失败不中断检测。
10. **原图格式**：JPEG，质量 95。
11. **凭据**：WebDAV 地址、账号、密码写在 ini 里（用户要求 ini 配置）；
    仓库只提交 `config.example.ini`，真实 ini 不入库。
12. **模型不进镜像**，运行时只读挂载；`package.sh pack --with-models`
    可把模型一并拷进离线包。
13. **运行环境**：沿用 yolo_auto_label 的基础镜像
    （CUDA 13，DGX Spark arm64；x86 机器可通过 `BASE_IMAGE` 覆盖）。
14. **VLX 代码复用方式**：把 `third_party/vlx_seek/`、`vlx_worker.py`
    与主进程端封装拷入本项目并按需裁剪，不跨项目引用。
15. **单视频出错**（文件损坏、解码失败、推理异常）：记 ERROR，跳过该
    视频，不记入已处理，继续下一个；该视频已生成的图片先放暂存目录，
    整段成功才进入待传目录，失败则丢弃。读出的帧数明显少于文件声明
    的帧数时记 WARNING，按已读出的部分处理并记为已处理。VLX 子进程
    崩溃：重启并重做当前视频，再次崩溃则跳过该视频；连续两个视频都
    如此则本轮终止（全量模式以非零码退出，定时模式等下一轮）。
16. **上传熔断**：一次上传中连续 3 个文件失败即停止，其余留到下次，
    不占用检测时间。

## 7. 配置草案（`config/config.ini`）

```ini
[paths]
video_root = /data/videos
data_dir = /app/data
; 机场编号，逗号分隔；只处理 <机场编号>_<日期-时间> 目录
dock_sns = DOCK0000000001

[sample]
frame_interval = 60

[schedule]
; 留空 = 全部检测一次后退出；HH:MM = 每天到点检测前一天的视频
run_time =
; 定时模式下一轮最多跑多少小时，超过即暂停，剩余的下一轮接着跑
max_round_hours = 8

[compare]
iou_threshold = 0.5

[pt:draft_scale]
path = /models/pt/skyx-ship2.0.3.pt
conf = 0.25
; pt 类别名 = 统一类别名
classes = draft_scale=draft_scale

[pt:digits]
path = /models/pt/skyx-digits2.0.1.pt
conf = 0.25
classes = 0=0,1=1,2=2,3=3,4=4,5=5,6=6,7=7,8=8,9=9,M=M

[vlx]
repo_dir = /app/third_party/vlx_seek
model_dir = /models/vlx_seek/VLX-Seek-1.5-10B
wedetect = /models/vlx_seek/wedetect_base_uni.pth
python = /opt/vlx_venv/bin/python
ready_timeout = 600
request_timeout = 300
; 统一类别名 = VLX 关键词
keywords = draft_scale=draft scale,0=digit 0,1=digit 1, ...

[cloudreve]
base_url = https://your-domain.com/dav
username =
password =
root_dir = /yolo_collect
timeout = 60
retries = 3

[dedup]
hamming_threshold = 5

[deploy]
container_name = yolo_collect
video_dir = /path/on/host/videos
models_dir = ./models
data_dir = ./data
```

## 8. 留给实现者

- 模块划分、状态文件与待传目录的具体格式。
- VLX 关键词的默认措辞（需用真实视频试出效果较好的写法）。
- 单元测试范围：框匹配、目录筛选、日期筛选、去重、远程路径拼接，
  VLX 用假子进程注入。
- README（含运行步骤、依赖清单、预计执行时间）。

## 9. 已知风险

- VLX-Seek 在**整帧**上逐类区分 `0`-`9` 的可靠性未实测；数字 pt 的
  训练图是水尺裁剪条带，在整帧上的效果也未实测。两者都可能使大量
  帧被判不一致。上线前先用一两个视频看采集比例，再调阈值和关键词。
- VLX-Seek 单帧耗时未实测，一天视频量的总耗时需小规模试跑后估算。
