"""
信号与线性系统分析 - 核心模块包

包含以下模块：
- signal_generation: 信号生成与基本运算
- system_modeling: LTI 系统建模
- time_domain: 时域分析（冲激响应、卷积）
- frequency_domain: 频域分析（傅里叶变换、拉普拉斯变换）
- visualization: 可视化工具
"""

__version__ = "0.1.0"
__author__ = "Signal & Systems Teaching Team"

# 导出主要功能
from .signal_generation import *
from .system_modeling import *
from .time_domain import *
from .frequency_domain import *
from .visualization import *
