#!/usr/bin/env bash
# yolo_collect 打包 / 离线部署工具
#
# 用法（联网构建机；镜像架构与构建机一致）：
#   ./package.sh build                        构建镜像 yolo_collect:<版本>
#   ./package.sh pack [--with-models DIR]     构建并导出离线部署包到 dist/
#        给出 DIR 时把模型一并拷进部署包 models/（约 20G）。DIR 的结构：
#          DIR/pt/*.pt
#          DIR/vlx_seek/VLX-Seek-1.5-10B/
#          DIR/vlx_seek/wedetect_base_uni.pth
# 用法（离线目标机，在部署包目录内执行）：
#   ./package.sh deploy                       导入镜像（如未导入）并启动容器
#   ./package.sh start | stop | restart | status | logs
#
# 启动前编辑 config/config.ini：
#   [deploy]    宿主机侧的视频目录、模型目录、数据目录、容器名
#   [paths]     dock_sns 填机场编号
#   [schedule]  run_time 留空 = 全量跑一遍后容器退出；HH:MM = 常驻、每天到点跑
#   [cloudreve] WebDAV 地址与账号
# 改完配置后执行 ./package.sh restart 生效。
#
# 可用环境变量覆盖构建参数：BASE_IMAGE、PIP_INDEX_URL。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP=yolo_collect
VERSION="$(cat "$ROOT/VERSION")"
IMAGE="$APP:$VERSION"
CFG="$ROOT/config/config.ini"

log()  { echo "[$(date '+%F %T')] [INFO] $*"; }
die()  { echo "[$(date '+%F %T')] [ERROR] $*" >&2; exit 1; }

# 读取 ini 配置项：ini_get <section> <key> <file>
ini_get() {
    awk -F '=' -v s="[$1]" -v k="$2" '
        /^[[:space:]]*[;#]/ { next }
        /^[[:space:]]*\[/ { in_s = ($0 ~ "^[[:space:]]*\\" s "[[:space:]]*$"); next }
        in_s && $1 ~ "^[[:space:]]*" k "[[:space:]]*$" {
            sub(/^[^=]*=[[:space:]]*/, ""); sub(/[[:space:]]+$/, ""); print; exit }
    ' "$3"
}

# 相对路径按部署包目录解析
abs_path() { case "$1" in /*) echo "$1" ;; *) echo "$ROOT/${1#./}" ;; esac; }

arch_name() { uname -m | sed 's/x86_64/amd64/;s/aarch64/arm64/'; }

need_docker() {
    command -v docker >/dev/null || die "未安装 docker"
    docker info >/dev/null 2>&1 \
        || die "无法连接 docker（权限不足可用 sudo 执行或加入 docker 组）"
}

# 校验模型目录结构
check_models() {
    local dir="$1"
    [[ -d "$dir" ]] || die "模型目录不存在：$dir"
    compgen -G "$dir/pt/*.pt" >/dev/null || die "$dir/pt/ 下没有 pt 文件"
    [[ -f "$dir/vlx_seek/VLX-Seek-1.5-10B/config.json" ]] \
        || die "缺少 $dir/vlx_seek/VLX-Seek-1.5-10B/（含 config.json）"
    [[ -f "$dir/vlx_seek/wedetect_base_uni.pth" ]] \
        || die "缺少 $dir/vlx_seek/wedetect_base_uni.pth"
}

cmd_build() {
    need_docker
    [[ -f "$ROOT/docker/Dockerfile" ]] \
        || die "缺少 docker/Dockerfile，build 需在源码目录执行"
    # 构建参数会留在镜像历史和环境变量里，带凭据的源地址会随镜像泄露
    [[ "${PIP_INDEX_URL:-}" != *://*@* ]] \
        || die "PIP_INDEX_URL 不能带用户名密码（会被写进镜像）"
    log "构建镜像 $IMAGE（架构 $(uname -m)）"
    docker build -t "$IMAGE" -f "$ROOT/docker/Dockerfile" \
        ${BASE_IMAGE:+--build-arg BASE_IMAGE="$BASE_IMAGE"} \
        ${PIP_INDEX_URL:+--build-arg PIP_INDEX_URL="$PIP_INDEX_URL"} "$ROOT"
    log "镜像构建完成：$IMAGE"
}

cmd_pack() {
    local models_src="" out
    if [[ "${1:-}" == "--with-models" ]]; then
        models_src="${2:?--with-models 需要模型根目录}"
        command -v rsync >/dev/null || die "拷贝模型需要 rsync"
        check_models "$models_src"    # 构建前先校验，避免构建导出后才失败
    elif [[ $# -gt 0 ]]; then
        die "未知参数：$1（只支持 --with-models DIR）"
    fi
    out="$ROOT/dist/${APP}_${VERSION}_$(arch_name)"
    [[ -e "$out" ]] && die "输出目录已存在，请先移走：$out"
    cmd_build
    mkdir -p "$out/image" "$out/config" "$out/data"
    log "导出镜像到 $out/image（约 10～20G，需数分钟）"
    docker save "$IMAGE" | gzip -1 > "$out/image/$APP-$VERSION.tar.gz"
    (cd "$out/image" && sha256sum "$APP-$VERSION.tar.gz" > SHA256SUMS)
    cp "$ROOT/package.sh" "$ROOT/VERSION" "$ROOT/README.md" "$out/"
    cp "$ROOT/config/config.docker.ini" "$out/config/config.ini"
    if [[ -n "$models_src" ]]; then
        log "拷贝模型（约 20G）"
        mkdir -p "$out/models/pt" "$out/models/vlx_seek"
        rsync -aL "$models_src"/pt/*.pt "$out/models/pt/"
        rsync -aL --exclude '.cache' "$models_src/vlx_seek/" \
            "$out/models/vlx_seek/"
        log "部署包已生成（含模型）：$out"
    else
        log "部署包已生成（不含模型）：$out"
        log "拷到目标机后，在 config/config.ini [deploy] models_dir 填模型根目录"
    fi
    log "目标机执行：cd $(basename "$out") && ./package.sh deploy"
}

load_image() {
    if docker image inspect "$IMAGE" >/dev/null 2>&1; then
        log "镜像 $IMAGE 已存在，跳过导入"
        return
    fi
    local tarball="$ROOT/image/$APP-$VERSION.tar.gz"
    [[ -f "$tarball" ]] || die "找不到镜像文件 $tarball"
    log "校验镜像文件"
    (cd "$ROOT/image" && sha256sum -c SHA256SUMS) \
        || die "镜像文件校验失败，请重新拷贝"
    log "导入镜像（需数分钟）"
    gunzip -c "$tarball" | docker load
}

cmd_start() {
    need_docker
    [[ -f "$CFG" ]] || die "缺少配置文件 $CFG"
    local name videos models data run_time restart state
    name="$(ini_get deploy container_name "$CFG")"
    videos="$(ini_get deploy video_dir "$CFG")"
    models="$(abs_path "$(ini_get deploy models_dir "$CFG")")"
    data="$(abs_path "$(ini_get deploy data_dir "$CFG")")"
    run_time="$(ini_get schedule run_time "$CFG")"
    [[ -n "$name" ]] || die "config.ini [deploy] 缺少 container_name"
    [[ -n "$(ini_get deploy models_dir "$CFG")" ]] \
        || die "config.ini [deploy] 缺少 models_dir"
    [[ -n "$(ini_get deploy data_dir "$CFG")" ]] \
        || die "config.ini [deploy] 缺少 data_dir"
    # 相对路径会被 docker 当成卷名，挂进去的是空卷
    [[ "$videos" == /* ]] || die "[deploy] video_dir 必须是绝对路径：$videos"
    [[ -d "$videos" ]] || die "视频目录不存在：$videos（[deploy] video_dir）"
    check_models "$models"
    mkdir -p "$data"
    # 定时模式常驻并随 docker 自启；全量模式跑完即退出，不能自动重启
    if [[ -n "$run_time" ]]; then restart=unless-stopped; else restart=no; fi
    docker rm -f "$name" >/dev/null 2>&1 || true
    log "启动容器 $name（视频 $videos，模型 $models，数据 $data，重启策略 $restart）"
    docker run -d --name "$name" --restart "$restart" --init \
        --gpus all --ipc=host \
        -v "$videos:/data/videos:ro" \
        -v "$models:/models:ro" \
        -v "$data:/app/data" \
        -v "$CFG:/app/config/config.ini:ro" "$IMAGE" >/dev/null
    sleep 5
    state="$(docker inspect -f '{{.State.Running}} {{.State.ExitCode}}' "$name")"
    if [[ "$state" != "true 0" && "$state" != "false 0" ]]; then
        docker logs --tail 50 "$name" >&2 || true
        die "容器启动失败（状态 $state），日志见上"
    fi
    log "容器已启动。查看日志：./package.sh logs"
}

container_name() { ini_get deploy container_name "$CFG"; }

case "${1:-}" in
    build)   cmd_build ;;
    pack)    shift; cmd_pack "$@" ;;
    deploy)  need_docker; load_image; cmd_start ;;
    start|restart) cmd_start ;;
    stop)    need_docker; docker stop "$(container_name)" && log "已停止" ;;
    status)  need_docker; docker ps -a --filter "name=^$(container_name)$" ;;
    logs)    need_docker; docker logs -f --tail 200 "$(container_name)" ;;
    *)       sed -n '2,22p' "$0"; exit 1 ;;
esac
