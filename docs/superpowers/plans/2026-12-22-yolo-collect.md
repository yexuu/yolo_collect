# yolo_collect 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 扫描机场录制视频，按帧间隔抽帧，比对 YOLO（多个 pt）与 VLX-Seek
的识别结果，把不一致的帧（原图 + 对比图）上传 Cloudreve；支持定时、
离线 Docker 部署与一键打包。

**Architecture:** 单进程批处理。主进程顺序解码视频，同一帧 ndarray 先给
YOLO，再经管道发给独立 venv 里的 VLX-Seek 子进程；比对后把不一致帧写入
本地待传目录，再经 WebDAV 上传。每轮启动并关闭一次 VLX 子进程。

**Tech Stack:** Python 3.9+、ultralytics、opencv-python-headless、numpy、
requests、configparser、pytest；VLX-Seek 子进程用 transformers 5.13
（独立 venv）；Docker（CUDA 13 基础镜像）、bash。

**Spec:** `docs/superpowers/specs/2026-12-22-yolo-collect-design.md`

## Global Constraints

- 遵守 `/home/josephzhou/AIProject/wdm/CLAUDE.md`：PEP8、单行 ≤ 80 字符、
  全部函数有类型提示和 Google 风格 docstring、函数 ≤ 50 行、用 logging
  不用 print、禁止裸 except、文件读写指定 `encoding='utf-8'`、
  注释和文档用中文、入口文件头部写用法。
- 配置只用 ini。仓库提交 `config/config.example.ini`，真实
  `config/config.ini` 进 `.gitignore`。
- 帧间隔默认 60；IoU 阈值默认 0.5；去重汉明距离阈值默认 5；
  原图 JPEG 质量 95；`max_round_hours` 默认 8。
- 统一类别共 12 个：`draft_scale`、`0`…`9`、`M`。
- 远程路径：`<root_dir>/YYYYMMDD/origin/<视频名>_f<帧号>.jpg` 与
  `<root_dir>/YYYYMMDD/compare/<视频名>_f<帧号>.jpg`；日期取会话目录名。
  帧号不补零（如 `main_1797820087742_f120.jpg`）。
- 镜像加速默认 `docker.1ms.run`；pip 源默认
  `https://mirrors.cloud.tencent.com/pypi/simple/`。
- 网络请求必须有 timeout 和 3 次重试。
- 本目录不是 git 仓库，计划中不含提交步骤；每个任务以测试通过为完成。
- 本机实测环境：x86_64、RTX 5090 32G。测试视频在 `test/`
  （机场编号 `DOCK0000000001`，2 个视频，960×720，30 帧/秒）。
- 不读取任何 `.env` 文件；不向真实 Cloudreve 上传（见任务 6 的空地址行为）。

## Review Focus

1. ini 里执行时间写成 `9:00` 或全角冒号 `9：00`（用户原话即全角）
   → 都解析为 09:00。（任务 1）
2. 机场编号前缀相同或目录日期非法（如 `DOCK0000000001X_...`、
   `..._20261340-000000`）→ 不处理，不崩溃。（任务 2）
3. 零面积或越界的框 → IoU 为 0，不除零。（任务 4）
4. VLX-Seek 返回未请求的类别名 → 丢弃该框并继续。（任务 7）
5. 整轮 Cloudreve 都连不上 → 图片留在待传目录，本轮正常结束，
   下轮开头补传。（任务 6、8）

---

## 文件结构

```
app/__init__.py
app/main.py          入口：用法说明、日志初始化、调度循环
app/config.py        读 ini → Settings
app/schema.py         Box、VlxResult、MatchResult
app/discovery.py     会话目录筛选、视频列举
app/state.py         已处理视频记录
app/sampler.py       顺序解码抽帧
app/compare.py       按类别 IoU 贪心匹配
app/dedup.py         dHash 相邻帧去重
app/render.py        对比图绘制
app/uploader.py      待传目录 + WebDAV 上传
app/pt_detector.py   多 pt 推理并合并
app/vlx_seek.py      VLX 子进程封装（改自 yolo_auto_label）
app/vlx_worker.py    VLX 子进程（改自 yolo_auto_label）
app/pipeline.py      单轮编排
third_party/vlx_seek/  从 yolo_auto_label 原样拷贝
config/config.example.ini  config/config.docker.ini
docker/Dockerfile  package.sh  VERSION  README.md
requirements.txt  requirements-vlx.txt  .gitignore  .dockerignore
tests/
```

---

### Task 1: 配置与公共类型

**Files:**
- Create: `app/__init__.py`, `app/schema.py`, `app/config.py`,
  `config/config.example.ini`, `requirements.txt`, `.gitignore`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces（`app/schema.py`）：
  ```python
  @dataclass(frozen=True)
  class Box:
      label: str                                  # 统一类别名
      xyxy: Tuple[float, float, float, float]     # 整帧像素坐标

  @dataclass(frozen=True)
  class VlxResult:
      boxes: List[Box]
      flag: Optional[str]      # None / "truncated" / "error"

  @dataclass(frozen=True)
  class MatchResult:
      pt_matched: List[bool]   # 与 pt 框一一对应
      vlx_matched: List[bool]
      @property
      def consistent(self) -> bool: ...   # 两个列表全为 True
  ```
- Produces（`app/config.py`）：
  ```python
  class ConfigError(Exception): ...

  @dataclass(frozen=True)
  class PtModel:
      name: str; path: Path; conf: float
      classes: Dict[str, str]          # pt 类别名 -> 统一类别名

  @dataclass(frozen=True)
  class Settings:
      video_root: Path; data_dir: Path; dock_sns: Tuple[str, ...]
      frame_interval: int
      run_time: Optional[datetime.time]; max_round_hours: float
      iou_threshold: float
      pt_models: Tuple[PtModel, ...]
      vlx_repo_dir: Path; vlx_model_dir: Path; vlx_wedetect: Path
      vlx_python: Path; vlx_ready_timeout: float
      vlx_request_timeout: float; vlx_max_new_tokens: int
      vlx_keywords: Dict[str, str]     # 统一类别名 -> VLX 关键词
      dav_base_url: str; dav_username: str; dav_password: str
      dav_root_dir: str; dav_timeout: float; dav_retries: int
      hamming_threshold: int

  def load_settings(path: Path) -> Settings: ...
  def parse_run_time(text: str) -> Optional[datetime.time]: ...
  ```
- ini 段与键见 Spec 第 7 节，另加 `[vlx] max_new_tokens = 4096`。
  `[pt:<name>]` 段可有多个；`classes` 与 `keywords` 为逗号分隔的
  `左=右`。

- [ ] **Step 1: 写失败测试** `tests/test_config.py`
  - `test_parse_run_time`：`"9:00"`、`"09:00"`、`"9：00"` → `time(9, 0)`；
    `""` 和 `"  "` → `None`；`"25:00"`、`"abc"` → `ConfigError`。
  - `test_load_example`：加载 `config/config.example.ini`，断言
    `frame_interval == 60`、`iou_threshold == 0.5`、
    `hamming_threshold == 5`、`max_round_hours == 8`、
    `len(pt_models) == 2`、`set(vlx_keywords) ==` 12 个统一类别、
    `dock_sns == ("DOCK0000000001",)`。
  - `test_missing_dock_sns`：`dock_sns` 为空 → `ConfigError`，
    消息含 `dock_sns`。
  - `test_multiple_dock_sns`：`"A1, B2 ,"` → `("A1", "B2")`。
  - `test_no_pt_section`：没有任何 `[pt:*]` 段 → `ConfigError`。
  - `test_keywords_must_cover_pt_classes`：某个 pt 映射到的统一类别
    在 `keywords` 里没有 → `ConfigError`。
  - `test_bad_interval`：`frame_interval = 0` → `ConfigError`。
- [ ] **Step 2:** `pytest tests/test_config.py -v` → 全部 FAIL（模块不存在）
- [ ] **Step 3:** 实现 `app/schema.py`、`app/config.py`，写
  `config/config.example.ini`（默认关键词：
  `draft_scale=draft scale`，数字 `N=digit N`，`M=letter M`；
  `dock_sns = DOCK0000000001`）、`requirements.txt`
  （`ultralytics==8.4.150`、`opencv-python-headless`、`numpy`、
  `requests`、`pytest`）、`.gitignore`（`config/config.ini`、`data/`、
  `dist/`、`__pycache__/`、`test/`）。
- [ ] **Step 4:** `pytest tests/test_config.py -v` → 全部 PASS

### Task 2: 视频发现与已处理记录

**Files:**
- Create: `app/discovery.py`, `app/state.py`
- Test: `tests/test_discovery.py`, `tests/test_state.py`

**Interfaces:**
- Produces：
  ```python
  @dataclass(frozen=True)
  class Video:
      path: Path          # mp4 绝对路径
      rel: str            # 相对 video_root 的路径，作状态键
      name: str           # 文件名去扩展名
      date: datetime.date # 会话目录名里的日期

  RECORDING_GRACE_SECONDS = 300

  def find_videos(root: Path, dock_sns: Sequence[str],
                  max_date: Optional[datetime.date],
                  now_ts: float) -> List[Video]: ...
  ```
  只看 `root` 的一级子目录；目录名须为
  `<dock_sns 中的某一项>_<YYYYMMDD>-<HHMMSS>`（编号整段相等）；
  取其 `video/*.mp4`；`max_date` 非空时只留 `date <= max_date`；
  mtime 距 `now_ts` 不足 300 秒的跳过并记 INFO；结果按 `rel` 排序。
  ```python
  class ProcessedStore:
      def __init__(self, path: Path) -> None: ...
      def contains(self, rel: str) -> bool: ...
      def add(self, rel: str, frames: int, mismatches: int) -> None: ...
  ```
  文件为 JSON Lines，每行 `{"rel", "finished_at", "frames",
  "mismatches"}`；`add` 追加写并 flush；损坏的行跳过并记 WARNING。

- [ ] **Step 1: 写失败测试**（用 `tmp_path` 造目录，`os.utime` 设 mtime）
  - `test_only_configured_sn`：`DOCK0000000001_20261209-033252`、
    `OTHERSN_20261209-033252`、`pending_all/pending_1/video/a.mp4`、
    `DOCK0000000001X_20261209-033252` 并存 → 只返回第一个下的视频。
  - `test_bad_date_ignored`：`DOCK0000000001_20261340-000000` → 不返回、
    不抛异常。
  - `test_max_date`：日期 12-08、12-09、12-10 三个会话，
    `max_date=12-09` → 返回前两个。
  - `test_skip_recording`：mtime 为 `now_ts - 60` 的视频被跳过，
    `now_ts - 600` 的返回。
  - `test_only_mp4_in_video_dir`：`video/main.timing.json`、
    `video/main.ffmpeg.log` 不返回；会话根目录下的 mp4 不返回。
  - `test_store_roundtrip`：`add` 后新建实例 `contains` 为 True。
  - `test_store_corrupt_line`：文件里夹一行非 JSON → 其余行仍生效。
- [ ] **Step 2:** `pytest tests/test_discovery.py tests/test_state.py -v` → FAIL
- [ ] **Step 3:** 实现两个模块
- [ ] **Step 4:** 同上命令 → PASS

### Task 3: 抽帧

**Files:**
- Create: `app/sampler.py`
- Test: `tests/test_sampler.py`

**Interfaces:**
- Produces：
  ```python
  class VideoError(Exception): ...

  def iter_frames(video: Path, interval: int
                  ) -> Iterator[Tuple[int, np.ndarray]]: ...
  ```
  产出 `(帧号, BGR 帧)`，帧号为 0、interval、2×interval…。
  用 `cv2.VideoCapture` 顺序读：未抽中的帧只 `grab()`，抽中的帧
  `retrieve()`；不调用 `set(CAP_PROP_POS_FRAMES)`。打不开 →
  `VideoError`；`grab()` 返回 False 即正常结束；结束时 `release()`。

- [ ] **Step 1: 写失败测试**（fixture 用 `cv2.VideoWriter` 写 150 帧
  64×48 的 mp4v 视频，第 i 帧整幅灰度值为 `i`）
  - `test_frame_indices`：`interval=60` → 帧号为 `[0, 60, 120]`。
  - `test_frame_content`：每个产出帧的均值与其帧号相差 < 3
    （证明取到的确实是该序号的帧）。
  - `test_interval_one`：`interval=1` → 150 帧。
  - `test_open_failure`：传入内容为文本的 `.mp4` → `VideoError`。
- [ ] **Step 2:** `pytest tests/test_sampler.py -v` → FAIL
- [ ] **Step 3:** 实现 `app/sampler.py`
- [ ] **Step 4:** 同上命令 → PASS

### Task 4: 框匹配

**Files:**
- Create: `app/compare.py`
- Test: `tests/test_compare.py`

**Interfaces:**
- Consumes: `Box`、`MatchResult`（任务 1）
- Produces：
  ```python
  def iou(a: Tuple[float, float, float, float],
          b: Tuple[float, float, float, float]) -> float: ...
  def match_boxes(pt: Sequence[Box], vlx: Sequence[Box],
                  iou_threshold: float) -> MatchResult: ...
  ```
  只在 `label` 相同的框之间匹配；把所有 IoU ≥ 阈值的同类框对按 IoU
  降序排列，依次取两端都未被占用的对。

- [ ] **Step 1: 写失败测试**
  - `test_iou_values`：相同框 → 1.0；不相交 → 0.0；
    `(0,0,10,10)` 与 `(5,0,15,10)` → 约 1/3。
  - `test_iou_degenerate`：零面积框、坐标颠倒的框 → 0.0，不抛异常。
  - `test_both_empty_consistent`：两侧为空 → `consistent` 为 True。
  - `test_same_boxes_consistent`
  - `test_label_mismatch`：位置相同、类别 `6` 对 `8` →
    两侧均未匹配，`consistent` 为 False。
  - `test_missing_on_one_side`：pt 两个框、vlx 一个 →
    `pt_matched == [True, False]`。
  - `test_below_threshold`：IoU 0.4、阈值 0.5 → 未匹配。
  - `test_greedy_prefers_higher_iou`：一个 vlx 框与两个 pt 框都超阈值
    → 匹配 IoU 较高的那个。
  - `test_gauge_and_digit_independent`：水尺一致、数字不一致 →
    `consistent` 为 False 且水尺框标为已匹配。
- [ ] **Step 2:** `pytest tests/test_compare.py -v` → FAIL
- [ ] **Step 3:** 实现 `app/compare.py`
- [ ] **Step 4:** 同上命令 → PASS

### Task 5: 去重与对比图

**Files:**
- Create: `app/dedup.py`, `app/render.py`
- Test: `tests/test_dedup.py`, `tests/test_render.py`

**Interfaces:**
- Consumes: `Box`、`MatchResult`
- Produces：
  ```python
  def dhash(frame: np.ndarray) -> int: ...        # 64 位，9×8 灰度差值
  def hamming(a: int, b: int) -> int: ...

  class Deduper:
      def __init__(self, threshold: int) -> None: ...
      def should_upload(self, video_name: str,
                        frame: np.ndarray) -> bool: ...
  ```
  `should_upload`：该视频没有记录，或与该视频上一张**已放行**帧的
  汉明距离 > 阈值时返回 True 并更新记录；否则返回 False、不更新。
  ```python
  def render_compare(frame: np.ndarray, pt: Sequence[Box],
                     vlx: Sequence[Box], match: MatchResult,
                     vlx_flag: Optional[str]) -> np.ndarray: ...
  ```
  左半画 pt、右半画 vlx，`np.hstack` 拼接；已匹配框绿色
  `(0, 200, 0)`、未匹配框红色 `(0, 0, 255)`，框旁写类别名；左上角
  分别写 `pt` 与 `vlx-seek`，`vlx_flag` 非空时右侧标题写成
  `vlx-seek [truncated]` 或 `vlx-seek [error]`。文字只用 ASCII
  （`cv2.putText` 不支持中文）。不修改传入的 `frame`。

- [ ] **Step 1: 写失败测试**
  - `test_dhash_identical`：同一图 → 距离 0。
  - `test_dhash_different`：左黑右白 对 左白右黑 → 距离 > 5。
  - `test_deduper_first_passes`、`test_deduper_blocks_similar`、
    `test_deduper_passes_after_change`。
  - `test_deduper_per_video`：视频 A 放行后，同一帧在视频 B 仍放行。
  - `test_deduper_blocked_does_not_update`：帧 1 放行、相似帧 2 被拦、
    帧 3 与帧 1 差异大 → 放行。
  - `test_render_shape`：输入 720×960×3 → 输出 720×1920×3。
  - `test_render_colors`：左半未匹配框的边线像素为红色，
    已匹配框为绿色。
  - `test_render_does_not_mutate`：调用前后 `frame` 相等。
  - `test_render_flag_differs`：`vlx_flag="truncated"` 与 `None` 的
    输出不同。
- [ ] **Step 2:** `pytest tests/test_dedup.py tests/test_render.py -v` → FAIL
- [ ] **Step 3:** 实现两个模块
- [ ] **Step 4:** 同上命令 → PASS

### Task 6: 待传目录与 WebDAV 上传

**Files:**
- Create: `app/uploader.py`
- Test: `tests/test_uploader.py`
- 参考（只读，取 MKCOL / PUT / HEAD 校验写法）：
  `/home/josephzhou/AIProject/wdm/dreve/webdav_tool.py`

**Interfaces:**
- Consumes: `Settings`
- Produces：
  ```python
  JPEG_QUALITY = 95

  def save_pair(outbox: Path, date: datetime.date, stem: str,
                origin: np.ndarray, compare: np.ndarray) -> None: ...
  ```
  写 `outbox/YYYYMMDD/origin/<stem>.jpg` 与
  `outbox/YYYYMMDD/compare/<stem>.jpg`（自动建目录，写后校验文件
  存在且非空，失败抛 `OSError`）。
  ```python
  def remote_url(base_url: str, root_dir: str, rel: str) -> str: ...

  class WebDavUploader:
      def __init__(self, settings: Settings,
                   session: Optional[requests.Session] = None) -> None: ...
      def flush(self, outbox: Path) -> Tuple[int, int]: ...  # (成功, 失败)
  ```
  `flush` 遍历 `outbox` 下全部 jpg：逐级 MKCOL（201/405 视为成功，
  同一目录本次只建一次）→ PUT → HEAD 带 `Accept-Encoding: identity`
  比对 `Content-Length` → 一致则删本地文件。单文件重试
  `dav_retries` 次、指数退避，仍失败记 ERROR 并保留文件，继续下一个。
  `dav_base_url` 为空：不发任何请求，记一条 WARNING，返回 `(0, 0)`
  （本机实测用，图片留在待传目录）。`flush` 不向外抛网络异常。

- [ ] **Step 1: 写失败测试**（`session` 用 `unittest.mock.Mock` 注入；
  退避用 monkeypatch 把 `time.sleep` 换成空函数）
  - `test_save_pair_layout`：两个文件路径符合上述布局，
    `cv2.imread` 能读回且尺寸正确。
  - `test_remote_url`：`("https://h/dav/", "/yolo_collect",
    "20261221/origin/main_1_f60.jpg")` →
    `"https://h/dav/yolo_collect/20261221/origin/main_1_f60.jpg"`；
    `root_dir` 写成 `"yolo_collect/"`、`"/"` 时不出现 `//`。
  - `test_flush_success_deletes_local`：全部 2xx、HEAD 长度一致 →
    返回 `(2, 0)`，本地文件被删，请求顺序含 MKCOL、PUT、HEAD。
  - `test_flush_size_mismatch_keeps_file`：HEAD 长度不符 →
    重试 3 次后计入失败，本地文件保留。
  - `test_flush_network_error_keeps_file`：`session.request` 一直抛
    `requests.exceptions.ConnectionError` → 返回 `(0, 2)`，
    不抛异常，文件保留。
  - `test_flush_retry_then_ok`：前两次 PUT 抛异常、第三次成功 → 成功。
  - `test_flush_empty_base_url`：`dav_base_url=""` →
    `session.request` 零调用，文件保留。
  - `test_mkcol_405_ok`：MKCOL 返回 405 → 继续 PUT。
- [ ] **Step 2:** `pytest tests/test_uploader.py -v` → FAIL
- [ ] **Step 3:** 实现 `app/uploader.py`
- [ ] **Step 4:** 同上命令 → PASS

### Task 7: 两侧检测器

**Files:**
- Create: `app/pt_detector.py`, `app/vlx_seek.py`, `app/vlx_worker.py`,
  `requirements-vlx.txt`, `third_party/vlx_seek/`（整目录拷贝）
- Test: `tests/test_vlx_seek.py`, `tests/fake_vlx_worker.py`,
  `tests/test_pt_detector.py`
- 来源（只读）：
  `/home/josephzhou/AIProject/wdm/yolo/yolo_auto_label/app/models/vlx_seek.py`、
  `.../app/models/vlx_worker.py`、`.../third_party/vlx_seek/`、
  `.../requirements-vlx.txt`

**Interfaces:**
- Consumes: `Settings`、`PtModel`、`Box`、`VlxResult`
- Produces：
  ```python
  class PtDetector:
      def __init__(self, models: Sequence[PtModel]) -> None: ...
      def predict(self, frame: np.ndarray) -> List[Box]: ...
  ```
  构造时用 `ultralytics.YOLO` 逐个加载；`predict` 对每个模型按其
  `conf` 推理整帧，只保留类别名在 `classes` 映射里的框，映射为统一
  类别名后合并。pt 文件不存在 → `ConfigError`。
  ```python
  class VlxDead(Exception): ...

  class VlxSeek:
      def __init__(self, settings: Settings,
                   command: Optional[List[str]] = None) -> None: ...
      def predict(self, frame: np.ndarray,
                  keywords: Dict[str, str]) -> VlxResult: ...
      def close(self) -> None: ...
  ```
  由 yolo_auto_label 的 `VlxSeekDetector` 改写：入参改为 BGR ndarray
  （内部转 RGB 字节）；`keywords` 的值发给子进程，返回的 label
  （去空格、忽略大小写）映射回键；不认识的 label 丢弃并记 WARNING；
  坐标保持像素值。回复含 `truncated` → `flag="truncated"`；
  回复含 `error` → `VlxResult([], "error")`；子进程已退出或超时 →
  `VlxDead`。子进程日志写 `data_dir/vlx_worker.log`。
  `vlx_worker.py`：原样拷贝后只改一处——`MAX_NEW_TOKENS` 常量改为
  命令行参数 `--max-new-tokens`（默认 1024），由
  `settings.vlx_max_new_tokens` 传入。

- [ ] **Step 1:** 拷贝 `third_party/vlx_seek/`、`requirements-vlx.txt`、
  `vlx_worker.py`；写 `tests/fake_vlx_worker.py`：按同一管道协议应答的
  假子进程，启动即输出 `{"ready": true}`，行为由环境变量
  `FAKE_VLX_MODE` 决定（`echo`：对每个请求类别返回一个固定框；
  `truncated`；`error`；`stranger`：多返回一个未请求的 label；
  `die`：读到请求后直接退出）。
- [ ] **Step 2: 写失败测试** `tests/test_vlx_seek.py`
  （`command=[sys.executable, "tests/fake_vlx_worker.py"]`）
  - `test_predict_maps_labels`：`echo` 模式 → 返回的 `Box.label` 是
    统一类别名而非关键词，坐标为像素值，`flag is None`。
  - `test_truncated_flag`、`test_error_flag`。
  - `test_stranger_label_dropped`：`stranger` 模式 → 该框不在结果里，
    不抛异常。
  - `test_dead_worker_raises`：`die` 模式 → `VlxDead`。
  - `test_close_idempotent`：`close()` 调两次不抛异常，子进程已退出。
  - `test_rgb_bytes_sent`：假子进程把收到的首像素回写进回复 →
    传入 BGR `(1, 2, 3)` 的帧时收到 `(3, 2, 1)`。

  `tests/test_pt_detector.py`（monkeypatch `ultralytics.YOLO` 为假类）
  - `test_merge_and_map`：两个假模型分别出 `draft_scale` 和 `8` →
    合并为两个 `Box`，label 为统一类别名。
  - `test_unmapped_class_dropped`：模型出了映射里没有的类别 → 不返回。
  - `test_missing_pt_file`：路径不存在 → `ConfigError`。
- [ ] **Step 3:** `pytest tests/test_vlx_seek.py tests/test_pt_detector.py -v` → FAIL
- [ ] **Step 4:** 实现 `app/pt_detector.py`、`app/vlx_seek.py`，
  修改 `app/vlx_worker.py`
- [ ] **Step 5:** 同上命令 → PASS

### Task 8: 单轮编排

**Files:**
- Create: `app/pipeline.py`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: 任务 1～7 的全部公开接口
- Produces：
  ```python
  @dataclass
  class RoundStats:
      videos: int = 0; frames: int = 0; mismatches: int = 0
      flagged: int = 0; deduped: int = 0
      uploaded: int = 0; upload_failed: int = 0
      paused: bool = False; remaining: int = 0

  def run_round(settings: Settings,
                max_date: Optional[datetime.date],
                max_hours: Optional[float] = None,
                pt_factory: Callable[[], PtDetector] = ...,
                vlx_factory: Callable[[], VlxSeek] = ...,
                uploader: Optional[WebDavUploader] = None,
                clock: Callable[[], float] = time.monotonic
                ) -> RoundStats: ...
  ```
  流程：
  1. `uploader.flush(data_dir/"outbox")`（补传上轮遗留）。
  2. `find_videos(...)`，去掉 `ProcessedStore` 里已有的；没有待处理
     视频则直接返回，**不加载模型**。
  3. 建 `PtDetector`、`VlxSeek`、`Deduper`。
  4. 开始处理每个视频**之前**检查用时：`max_hours` 非空且自本轮开始
     已超过 `max_hours` 小时 → 记 WARNING（含剩余视频数），置
     `paused=True`、`remaining=剩余数`，停止本轮。不在视频中途打断。
     剩余视频没有已处理记录，下一轮自动接着处理。
  5. 逐抽样帧：`pt.predict(frame)` → `vlx.predict(frame,
     settings.vlx_keywords)`（同一个 `frame` 对象）→ `match_boxes`。
     `not match.consistent` 或 `vlx.flag` 非空即为不一致帧。
     不一致帧过 `Deduper.should_upload`，放行的 `render_compare` 后
     `save_pair(outbox, video.date, f"{video.name}_f{帧号}", ...)`。
  6. 每个视频结束：`flush` 一次，`store.add(...)`，记 INFO 汇总。
  7. `VideoError`：记 ERROR，不写 `store`，继续下一个视频。
  8. `VlxDead`：关闭并重建 `VlxSeek` 一次，当前视频从头重做；
     本轮内再次 `VlxDead` 则向上抛出。
  9. `finally`：`vlx.close()`。

  状态文件 `data_dir/processed.jsonl`，待传目录 `data_dir/outbox`。

- [ ] **Step 1: 写失败测试**（假 pt/vlx 通过 factory 注入；视频用
  任务 3 的 fixture 写法生成到 `tmp_path/<SN>_<日期>/video/`，
  mtime 设为 1 小时前；uploader 用 `dav_base_url=""`）
  - `test_consistent_video_saves_nothing`：两侧返回相同框 →
    待传目录为空，`processed.jsonl` 有该视频。
  - `test_mismatch_saved`：vlx 少一个框 → 待传目录下
    `YYYYMMDD/origin/<name>_f0.jpg` 与对应 compare 存在，
    compare 宽度是 origin 的 2 倍。
  - `test_same_frame_object`：假 pt 与假 vlx 记录收到的 `id(frame)`
    → 每帧两者相同。
  - `test_flagged_frame_saved`：两侧框一致但 `flag="truncated"` →
    仍保存，`stats.flagged == 1`。
  - `test_dedup_applies_only_to_upload`：全片画面相同且每帧不一致
    （3 个抽样帧）→ `stats.mismatches == 3`、`stats.deduped == 2`，
    待传目录只有 1 对图。
  - `test_processed_video_skipped`：第二次 `run_round` 时两个 factory
    都未被调用。
  - `test_corrupt_video_not_marked`：一个坏视频加一个好视频 →
    好视频入 `processed.jsonl`，坏视频不入，不抛异常。
  - `test_max_date_filter`：`max_date` 早于视频日期 → 不处理。
  - `test_pause_after_budget`：两个视频，`max_hours=8`，假 `clock`
    在第一个视频处理后跳到 8 小时零 1 秒 → 只有第一个入
    `processed.jsonl`，`stats.paused is True`、`stats.remaining == 1`，
    vlx 被 `close()`。
  - `test_resume_after_pause`：接上例再调一次 `run_round`（`clock`
    正常）→ 第二个视频被处理，第一个不重复处理。
  - `test_no_budget_when_max_hours_none`：`max_hours=None`、`clock`
    跳到 100 小时 → 两个视频都处理完，`paused is False`。
  - `test_vlx_restart_once`：假 vlx 第一次 `predict` 抛 `VlxDead` →
    `vlx_factory` 被调用 2 次，视频最终入 `processed.jsonl`。
  - `test_vlx_dead_twice_raises`：始终抛 `VlxDead` → `run_round` 抛出，
    视频不入 `processed.jsonl`，两个 vlx 实例都被 `close()`。
  - `test_upload_failure_does_not_stop`：uploader 的 `flush` 返回
    `(0, 2)` → 本轮正常结束，文件仍在待传目录，
    `stats.upload_failed == 2`。
  - `test_outbox_flushed_at_start`：待传目录预置一张图 → `flush` 在
    任何 `predict` 之前被调用过。
- [ ] **Step 2:** `pytest tests/test_pipeline.py -v` → FAIL
- [ ] **Step 3:** 实现 `app/pipeline.py`
- [ ] **Step 4:** `pytest tests -v` → 全部 PASS

### Task 9: 入口与调度

**Files:**
- Create: `app/main.py`
- Test: `tests/test_main.py`

**Interfaces:**
- Consumes: `load_settings`、`run_round`
- Produces：
  ```python
  def seconds_until(now: datetime.datetime,
                    run_time: datetime.time) -> float: ...
  def main(argv: Optional[Sequence[str]] = None) -> int: ...
  ```
  `python -m app.main [--config PATH]`，默认读环境变量 `APP_CONFIG`，
  再默认 `config/config.ini`。
  - `run_time` 为空：`run_round(settings, None, max_hours=None)` 一次，
    返回 0。
  - 否则循环：睡到下一个 `run_time` → `run_round(settings,
    今天 - 1 天, max_hours=settings.max_round_hours)` → 再睡到下一个
    `run_time`。一轮被暂停时不立即续跑，等下一次到点。循环内
    `run_round` 抛出的异常记 ERROR（含堆栈）后继续下一轮，
    不让容器退出。
  - 配置错误：记 ERROR，返回 2。全量模式下 `run_round` 抛异常：
    记 ERROR，返回 1。
  - 日志同时输出到标准错误和 `data_dir/logs/yolo_collect.log`
    （`RotatingFileHandler`，10MB × 5）。
  - 文件头 docstring 写明用法与两种模式。

- [ ] **Step 1: 写失败测试**
  - `test_seconds_until_later_today`：现在 08:00、`run_time` 09:00 →
    3600。
  - `test_seconds_until_tomorrow`：现在 09:00:01 → 约 86399。
  - `test_main_once`：`run_time` 为空，monkeypatch `run_round` →
    被调用一次，`max_date is None`、`max_hours is None`，返回 0。
  - `test_main_config_error`：配置文件不存在 → 返回 2。
  - `test_main_once_failure`：`run_round` 抛 `RuntimeError` → 返回 1。
  - `test_scheduled_args`：monkeypatch 睡眠函数与 `run_round`
    （第二次调用时抛 `KeyboardInterrupt` 以结束循环）→ 第一次调用的
    `max_date == 今天 - 1 天`、`max_hours == 8`。
  - `test_scheduled_sleeps_between_rounds`：第一轮返回
    `paused=True` → 第二次 `run_round` 之前睡眠函数又被调用了一次
    （不立即续跑）。
  - `test_scheduled_survives_round_error`：第一次 `run_round` 抛
    `RuntimeError` → 循环继续，发生第二次调用。
- [ ] **Step 2:** `pytest tests/test_main.py -v` → FAIL
- [ ] **Step 3:** 实现 `app/main.py`
- [ ] **Step 4:** `pytest tests -v` → 全部 PASS

### Task 10: 本机实测（真实模型 + 测试视频）

**Files:**
- Create: `config/config.ini`（本机用，不入库）

本任务不写产品代码，目的是在打包前验证整条链路，并拿到设计文档
第 9 节两个风险的实测数字。

- [ ] **Step 1:** 准备环境。主环境需能 `import ultralytics, cv2,
  requests`；VLX 解释器优先用现成的
  `/home/josephzhou/AIProject/wdm/yolo/yolo_auto_label/.venv_vlx/bin/python`
  （先确认存在且能 `import transformers.models.qwen3_5`）。两者都不
  具备时停下来报告，不自行安装大依赖。
- [ ] **Step 2:** 写 `config/config.ini`：`video_root` 指向 `test/`，
  `data_dir = ./data`，pt 指向
  `/home/josephzhou/AIProject/wdm/yolo/yolo_shuichi/skyx-ship2.0.3.pt`
  与 `/home/josephzhou/AIProject/wdm/yolo/yolo_digits/skyx-digits2.0.1.pt`，
  VLX 权重指向 `/home/josephzhou/AIProject/wdm/weights/vlx_seek/`，
  `run_time` 留空，`dav_base_url` 留空（只落盘不上传）。
- [ ] **Step 3:** `python -m app.main --config config/config.ini`
  预期：退出码 0；日志里有两个视频各自的汇总行；
  `data/processed.jsonl` 两行；`data/outbox/20261221/origin/` 与
  `compare/` 下文件一一对应。
- [ ] **Step 4:** 打开 3 张以上 compare 图目视检查：左右两半是同一帧、
  框位置合理、颜色与标题正确。
- [ ] **Step 5:** 记录并向用户报告：抽样帧总数、不一致帧数、
  其中截断数与报错数、去重拦下数、单帧 VLX 平均耗时、整轮耗时。
  截断比例高时，调大 `max_new_tokens` 重跑一次对比（重跑前删除
  `data/processed.jsonl` 与 `data/outbox`）。
- [ ] **Step 6:** 再跑一次同样命令 → 日志显示无待处理视频，
  不加载模型，数秒内退出。

### Task 11: Docker 与离线打包

**Files:**
- Create: `docker/Dockerfile`, `package.sh`, `VERSION`,
  `config/config.docker.ini`, `.dockerignore`, `README.md`
- 参考（只读）：
  `/home/josephzhou/AIProject/wdm/yolo/yolo_auto_label/docker/Dockerfile`、
  `.../package.sh`

**要求：**
- `VERSION`：`1.0.0`。
- Dockerfile：沿用参考文件的结构（`ARG BASE_IMAGE=docker.1ms.run/
  nvidia/cuda:13.0.2-cudnn-runtime-ubuntu24.04`、`ARG PIP_INDEX_URL=
  https://mirrors.cloud.tencent.com/pypi/simple/`、apt 换源、torch
  版本固定与约束文件、`/opt/vlx_venv` 用 `--system-site-packages`
  安装 `requirements-vlx.txt`）。去掉 LocateAnything / SAM / Web 相关
  内容、`EXPOSE` 与 `HEALTHCHECK`。加 `ENV TZ=Asia/Shanghai` 并安装
  `tzdata`。镜像内不含模型和 `tests/`。
  `CMD ["python3", "-m", "app.main"]`。
- `config/config.docker.ini`：容器内路径（`/data/videos`、`/app/data`、
  `/models/pt/...`、`/models/vlx_seek/...`、`/opt/vlx_venv/bin/python`），
  含 `[deploy]` 段：`container_name`、`video_dir`、`models_dir`、
  `data_dir`。
- `package.sh`（`set -euo pipefail`，文件头写用法）子命令：
  - `build`：构建 `yolo_collect:<VERSION>`，支持环境变量 `BASE_IMAGE`、
    `PIP_INDEX_URL` 覆盖。
  - `pack [--with-models DIR]`：构建并导出到
    `dist/yolo_collect_<VERSION>_<arch>/`：`image/*.tar.gz` 与
    `SHA256SUMS`、`config/config.ini`（来自 `config.docker.ini`）、
    `package.sh`、`VERSION`、`README.md`、空的 `data/`；给了 `DIR`
    时把 `DIR/pt/*.pt` 与 `DIR/vlx_seek/` 拷到 `models/`。
    输出目录已存在则报错退出。
  - `deploy`：校验 SHA256 → `docker load`（镜像已存在则跳过）→ `start`。
  - `start` / `restart`：读 `[deploy]`，校验 `video_dir` 与模型文件
    存在，`docker run -d --init --gpus all --ipc=host`；重启策略按
    `[schedule] run_time` 决定：配了时间用 `--restart unless-stopped`
    （常驻），留空用 `--restart no`（全量跑完即退出，
    `unless-stopped` 会让已正常退出的容器反复重启）。挂载 `video_dir:/data/videos:ro`、
    `models_dir:/models:ro`、`data_dir:/app/data`、
    `config.ini:/app/config/config.ini:ro`；启动 5 秒后容器不在运行
    且退出码非 0 则打印最后 50 行日志并以非零码退出。
  - `stop` / `status` / `logs`。
- README：功能、配置项逐项说明、两种运行模式、8 小时暂停与续跑规则、
  离线部署步骤、依赖清单与 pip 安装命令、Python 版本、预计执行时间
  （填任务 10 的实测区间）、常见问题（WebDAV 401/403、截断过多、
  显存不足）。

- [ ] **Step 1:** 写上述文件。
- [ ] **Step 2:** `bash -n package.sh` → 无输出；`./package.sh` 不带
  参数 → 打印用法并以非零码退出。
- [ ] **Step 3:** `./package.sh build` → 镜像构建成功
  （首次约 10～30 分钟，取决于网络）。构建失败时报告原因，
  不改动宿主机 docker 配置。
- [ ] **Step 4:** 验证镜像环境：
  `docker run --rm yolo_collect:1.0.0 python3 -c
  "import app.main, app.pipeline, ultralytics, cv2"` 成功；
  `docker run --rm yolo_collect:1.0.0 /opt/vlx_venv/bin/python -c
  "import transformers.models.qwen3_5"` 成功。
- [ ] **Step 5:** 用测试视频做一次容器实跑：临时目录里放一份
  `config.ini`（`video_dir` 指向 `test/`，`run_time` 与 `base_url`
  留空），`./package.sh start`，`docker logs` 显示两个视频处理完、
  容器以 0 退出；数据目录下结果与任务 10 一致。结束后只删除本任务
  启动的 `yolo_collect` 容器。
- [ ] **Step 6:** `./package.sh pack` → `dist/` 下目录结构符合上述
  要求，`sha256sum -c` 通过。
