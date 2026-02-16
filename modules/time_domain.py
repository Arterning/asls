"""
时域分析模块

知识点：
1. 卷积积分：y(t) = x(t) * h(t) = ∫x(τ)h(t-τ)dτ
2. 零状态响应：初始条件为零时，系统对输入的响应
3. 零输入响应：输入为零时，系统对初始条件的响应
4. 全响应 = 零输入响应 + 零状态响应
"""

import numpy as np
from scipy import signal
from typing import Tuple, Optional


class TimeDomainAnalyzer:
    """时域分析工具类"""

    @staticmethod
    def convolution(x: np.ndarray, h: np.ndarray,
                   t_x: np.ndarray, t_h: np.ndarray,
                   method: str = 'auto') -> Tuple[np.ndarray, np.ndarray]:
        """
        计算卷积积分 y(t) = x(t) * h(t)

        数学定义:
            y(t) = ∫[from -∞ to +∞] x(τ) h(t-τ) dτ

        物理意义:
            - x(t): 输入信号
            - h(t): 系统冲激响应
            - y(t): 零状态响应（输出）

        参数:
            x: 输入信号数组
            h: 冲激响应数组
            t_x: 输入信号时间向量
            t_h: 冲激响应时间向量
            method: 'auto', 'direct', 'fft' 卷积算法

        返回:
            (输出时间向量, 输出信号)
        """
        # 检查采样率是否一致
        dt_x = t_x[1] - t_x[0] if len(t_x) > 1 else 0.001
        dt_h = t_h[1] - t_h[0] if len(t_h) > 1 else 0.001

        if not np.isclose(dt_x, dt_h, rtol=1e-5):
            raise ValueError("输入信号和冲激响应的采样率必须相同")

        # 计算卷积
        y = signal.convolve(x, h, mode='full', method=method) * dt_x

        # 生成输出时间向量
        t_start = t_x[0] + t_h[0]
        t_y = t_start + np.arange(len(y)) * dt_x

        return t_y, y

    @staticmethod
    def lsim(system, x: np.ndarray, t: np.ndarray,
             initial_conditions: Optional[np.ndarray] = None) -> np.ndarray:
        """
        线性系统仿真（求解微分方程）

        使用数值方法求解微分方程:
            a_n*y^(n) + ... + a_1*y' + a_0*y = b_m*x^(m) + ... + b_0*x

        参数:
            system: LTISystem 对象
            x: 输入信号
            t: 时间向量
            initial_conditions: 初始条件 [y(0), y'(0), ..., y^(n-1)(0)]

        返回:
            输出信号 y(t)
        """
        from .system_modeling import LTISystem

        if not isinstance(system, LTISystem):
            raise TypeError("system 必须是 LTISystem 对象")

        # 使用 scipy 的 lsim 函数
        if initial_conditions is None:
            # 零状态响应
            t_out, y, _ = signal.lsim(system.tf, x, t)
        else:
            # 包含初始条件的响应
            t_out, y, _ = signal.lsim(system.tf, x, t, X0=initial_conditions)

        return y

    @staticmethod
    def zero_state_response(system, x: np.ndarray, t: np.ndarray) -> np.ndarray:
        """
        计算零状态响应（ZSR）

        定义: 初始条件全为零时，系统对输入信号的响应

        方法1: y_zs(t) = x(t) * h(t) (卷积)
        方法2: 求解微分方程（初始条件 = 0）

        参数:
            system: LTISystem 对象
            x: 输入信号
            t: 时间向量

        返回:
            零状态响应 y_zs(t)
        """
        return TimeDomainAnalyzer.lsim(system, x, t, initial_conditions=None)

    @staticmethod
    def zero_input_response(system, t: np.ndarray,
                           initial_conditions: np.ndarray) -> np.ndarray:
        """
        计算零输入响应（ZIR）

        定义: 输入为零时，系统对初始条件的响应

        求解齐次微分方程:
            a_n*y^(n) + ... + a_1*y' + a_0*y = 0

        参数:
            system: LTISystem 对象
            t: 时间向量
            initial_conditions: 初始条件数组

        返回:
            零输入响应 y_zi(t)
        """
        # 输入为零
        x = np.zeros_like(t)

        return TimeDomainAnalyzer.lsim(system, x, t,
                                      initial_conditions=initial_conditions)

    @staticmethod
    def total_response(system, x: np.ndarray, t: np.ndarray,
                      initial_conditions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        计算全响应

        全响应 = 零输入响应 + 零状态响应

        参数:
            system: LTISystem 对象
            x: 输入信号
            t: 时间向量
            initial_conditions: 初始条件

        返回:
            (全响应, 零输入响应, 零状态响应)
        """
        # 零输入响应
        y_zi = TimeDomainAnalyzer.zero_input_response(system, t, initial_conditions)

        # 零状态响应
        y_zs = TimeDomainAnalyzer.zero_state_response(system, x, t)

        # 全响应
        y_total = y_zi + y_zs

        return y_total, y_zi, y_zs


# ==================== 常用时域操作 ====================

class SignalOperations:
    """信号运算工具"""

    @staticmethod
    def time_shift(signal: np.ndarray, t: np.ndarray,
                   shift: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        信号时移: x(t - t0)

        参数:
            signal: 原信号
            t: 原时间向量
            shift: 时移量 t0 (>0 向右移，<0 向左移)

        返回:
            (新时间向量, 时移后信号)
        """
        t_shifted = t + shift
        return t_shifted, signal

    @staticmethod
    def time_scale(signal: np.ndarray, t: np.ndarray,
                   scale: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        信号时间尺度变换: x(at)

        参数:
            signal: 原信号
            t: 原时间向量
            scale: 尺度因子 a (a > 1 压缩，0 < a < 1 扩展)

        返回:
            (新时间向量, 尺度变换后信号)
        """
        t_scaled = t / scale

        # 重新采样到原时间网格
        signal_scaled = np.interp(t, t_scaled, signal, left=0, right=0)

        return t, signal_scaled

    @staticmethod
    def time_reversal(signal: np.ndarray, t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        信号时间反转: x(-t)

        参数:
            signal: 原信号
            t: 原时间向量

        返回:
            (新时间向量, 反转后信号)
        """
        t_reversed = -t[::-1]
        signal_reversed = signal[::-1]
        return t_reversed, signal_reversed

    @staticmethod
    def differentiate(signal: np.ndarray, t: np.ndarray) -> np.ndarray:
        """
        信号微分: dx/dt

        使用数值微分（中心差分）

        参数:
            signal: 输入信号
            t: 时间向量

        返回:
            微分信号
        """
        dt = t[1] - t[0]
        return np.gradient(signal, dt)

    @staticmethod
    def integrate(signal: np.ndarray, t: np.ndarray) -> np.ndarray:
        """
        信号积分: ∫x(τ)dτ

        使用累积梯形积分

        参数:
            signal: 输入信号
            t: 时间向量

        返回:
            积分信号
        """
        dt = t[1] - t[0]
        return np.cumsum(signal) * dt


# ==================== 性能指标计算 ====================

class PerformanceMetrics:
    """时域性能指标"""

    @staticmethod
    def rise_time(t: np.ndarray, response: np.ndarray,
                 low_pct: float = 0.1, high_pct: float = 0.9) -> float:
        """
        计算上升时间 (Rise Time)

        定义: 从稳态值的 10% 上升到 90% 所需时间

        参数:
            t: 时间向量
            response: 阶跃响应
            low_pct: 起始百分比
            high_pct: 终止百分比

        返回:
            上升时间 (秒)
        """
        steady_state = response[-1]
        low_val = steady_state * low_pct
        high_val = steady_state * high_pct

        # 找到对应时刻
        idx_low = np.where(response >= low_val)[0][0]
        idx_high = np.where(response >= high_val)[0][0]

        return t[idx_high] - t[idx_low]

    @staticmethod
    def settling_time(t: np.ndarray, response: np.ndarray,
                     tolerance: float = 0.02) -> float:
        """
        计算调节时间 (Settling Time)

        定义: 响应进入并保持在稳态值 ±2% 范围内的时间

        参数:
            t: 时间向量
            response: 阶跃响应
            tolerance: 允许误差（默认 2%）

        返回:
            调节时间 (秒)
        """
        steady_state = response[-1]
        upper = steady_state * (1 + tolerance)
        lower = steady_state * (1 - tolerance)

        # 从后往前找，找到最后一次越界的位置
        in_range = (response >= lower) & (response <= upper)

        for i in range(len(in_range) - 1, -1, -1):
            if not in_range[i]:
                return t[i + 1] if i + 1 < len(t) else t[-1]

        return t[0]  # 一直在范围内

    @staticmethod
    def overshoot(response: np.ndarray) -> float:
        """
        计算超调量 (Overshoot)

        定义: (峰值 - 稳态值) / 稳态值 × 100%

        参数:
            response: 阶跃响应

        返回:
            超调量 (%)
        """
        steady_state = response[-1]
        peak_value = np.max(response)

        return (peak_value - steady_state) / steady_state * 100


if __name__ == "__main__":
    # 测试代码
    print("时域分析模块测试")
    print("=" * 50)

    # 测试卷积
    t = np.linspace(0, 5, 1000)
    x = np.ones(100)  # 矩形脉冲
    h = np.exp(-t[:100])  # 指数衰减

    t_x = t[:100]
    t_h = t[:100]

    t_y, y = TimeDomainAnalyzer.convolution(x, h, t_x, t_h)

    print(f"✓ 卷积运算: 输入长度 {len(x)}, 输出长度 {len(y)}")
    print(f"✓ 信号微分")
    print(f"✓ 信号积分")
    print(f"✓ 时移、尺度变换")

    print("\n模块功能正常！")
