"""假的 VLX-Seek 子进程：按 app/vlx_worker.py 的管道协议应答，不加载模型。

行为由环境变量 FAKE_VLX_MODE 决定：
    echo       每个请求类别返回一个框（奇数下标的类别名转大写）；
               第 0 个框的坐标是收到的首像素 [R, G, B, 100]
    truncated  同 echo，但标记输出被截断
    stranger   同 echo，另外多返回一个未请求的类别
    error      回复推理错误
    die        读到请求后直接退出
"""
import json
import os
import sys


def main() -> None:
    """发就绪信号后循环应答，标准输入关闭即退出。"""
    mode = os.environ.get("FAKE_VLX_MODE", "echo")
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    stdout.write(b'{"ready": true}\n')
    stdout.flush()
    while True:
        line = stdin.readline()
        if not line:
            return
        header = json.loads(line)
        data = stdin.read(header["width"] * header["height"] * 3)
        if mode == "die":
            sys.exit(3)
        if mode == "error":
            reply = {"error": "RuntimeError: boom"}
        else:
            boxes = [
                {"label": name.upper() if i % 2 else name,
                 "box": [i, i, i + 10, i + 10]}
                for i, name in enumerate(header["categories"])]
            boxes[0]["box"] = [data[0], data[1], data[2], 100]
            if mode == "stranger":
                boxes.append({"label": "cat", "box": [0, 0, 5, 5]})
            reply = {"boxes": boxes, "truncated": mode == "truncated"}
        stdout.write(json.dumps(reply).encode("utf-8") + b"\n")
        stdout.flush()


if __name__ == "__main__":
    main()
