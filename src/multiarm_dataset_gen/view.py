"""Read-only Viser 3D inspector (recipe, diagnostic point-cloud, and sample views).

职责：
  提供纯只读 3D 观察器（基于 Viser），不包含任何编辑/写盘/后台任务状态机。
  支持三类视图：
    - ``RECIPE``：渲染底图场景、采样 ``regions`` 边界框与 ``extra_obstacles`` 摆位区；
    - ``DIAGNOSTIC``：加载诊断 ``trace`` 文件渲染成功/失败点云，支持
      ``REGION_AGGREGATED``（按 region 局部坐标聚合看分布）与
      ``SAMPLE_ATTEMPT``（按 sample/attempt 还原现场看原因）两层；
    - ``SAMPLE``：支持单份 ``problem.yaml`` 或包含 ``manifest.yaml`` 的数据集目录，
      提供样本切换、``visual`` / ``collision`` 几何切换与现场 IK 姿态展示。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path


class ViewMode(StrEnum):
    """Inspection mode supported by the read-only Viser viewer."""

    RECIPE = "recipe"
    DIAGNOSTIC = "diagnostic"
    SAMPLE = "sample"


class DiagnosticLayer(StrEnum):
    """Sub-view layer when ``ViewMode.DIAGNOSTIC`` is active."""

    REGION_AGGREGATED = "region_aggregated"
    SAMPLE_ATTEMPT = "sample_attempt"


@dataclass(frozen=True, slots=True)
class ViewConfig:
    """Configuration for launching the read-only Viser 3D inspector."""

    mode: ViewMode
    target: Path
    host: str = "127.0.0.1"
    port: int = 8080
    diagnostic_layer: DiagnosticLayer = DiagnosticLayer.REGION_AGGREGATED


def serve_view(config: ViewConfig) -> None:
    """Start the blocking read-only Viser 3D inspector server for ``config``.

    职责与行为约定：
      - 严格只读：绝不修改 ``config.target`` 或其同目录下的任何配方/数据/trace 文件。
      - 根据 ``config.mode`` 加载对应输入并在 ``http://{config.host}:{config.port}``
        启动 Viser 服务，直到收到 ``KeyboardInterrupt`` 优雅退出。
      - ``ViewMode.DIAGNOSTIC`` 下默认以 ``config.diagnostic_layer`` 打开，并允许在
        UI 内切换 ``REGION_AGGREGATED`` 与 ``SAMPLE_ATTEMPT`` 两层视图。

    输入要求：
      - ``config.target`` 存在且与 ``config.mode`` 匹配（``recipe.yaml`` / 诊断
        ``DiagnosticBundle`` JSON / 成品 ``problem.yaml`` 或含 ``manifest.yaml`` 的数据集目录）。
      - ``1 <= config.port <= 65535``。

    边界情况与失败方式：
      - ``config.target`` 不存在时抛出 ``FileNotFoundError``。
      - 目标文件内容与 ``config.mode`` 不兼容或端口非法时抛出 ``ValueError``。
    """
    raise NotImplementedError
