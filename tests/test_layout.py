"""项目布局约束。"""
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "app"


def test_no_module_shadows_stdlib() -> None:
    """vlx_worker.py 以脚本方式启动，app/ 排在模块搜索路径最前。

    app/ 下任何与标准库同名的文件都会让子进程在启动时导入失败。
    """
    names = {p.stem for p in APP.glob("*.py")}
    assert names & set(sys.stdlib_module_names) == set()
