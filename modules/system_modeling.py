"""
系统建模模块

知识点：
1. LTI 系统的数学描述：微分方程、系统函数 H(s)
2. 常见滤波器模型：低通、高通、带通、带阻
3. 系统特性：极点、零点、稳定性
4. 频率响应：幅频特性、相频特性
"""

import numpy as np
from scipy import signal
from typing import Tuple, List, Optional


class LTISystem:
    """线性时不变（LTI）系统类"""

    def __init__(self, num: List[float], den: List[float]):
        """
        初始化 LTI 系统

        系统函数（拉普拉斯域）:
            H(s) = (b_m*s^m + ... + b_1*s + b_0) / (a_n*s^n + ... + a_1*s + a_0)

        对应微分方程:
            a_n*y^(n) + ... + a_1*y' + a_0*y = b_m*x^(m) + ... + b_1*x' + b_0*x

        参数:
            num: 分子多项式系数 [b_m, ..., b_1, b_0]
            den: 分母多项式系数 [a_n, ..., a_1, a_0]
        """
        self.num = np.array(num, dtype=float)
        self.den = np.array(den, dtype=float)

        # 归一化：使最高次系数为 1
        if self.den[0] != 1.0:
            self.num = self.num / self.den[0]
            self.den = self.den / self.den[0]

        # 创建 scipy 的传递函数对象
        self.tf = signal.TransferFunction(self.num, self.den)

    def __repr__(self):
        return f"LTISystem(num={self.num}, den={self.den})"

    # ==================== 系统属性 ====================

    def poles(self) -> np.ndarray:
        """
        计算系统极点

        极点：使分母为零的 s 值，即方程 den(s) = 0 的根

        返回:
            极点数组（复数）
        """
        return np.roots(self.den)

    def zeros(self) -> np.ndarray:
        """
        计算系统零点

        零点：使分子为零的 s 值，即方程 num(s) = 0 的根

        返回:
            零点数组（复数）
        """
        if len(self.num) == 1:
            return np.array([])  # 无零点
        return np.roots(self.num)

    def is_stable(self) -> bool:
        """
        判断系统稳定性

        稳定性条件：所有极点的实部 < 0（位于 s 平面左半平面）

        返回:
            True 表示稳定，False 表示不稳定
        """
        poles = self.poles()
        return np.all(np.real(poles) < 0)

    def impulse_response(self, t: np.ndarray) -> np.ndarray:
        """
        计算冲激响应 h(t)

        定义: h(t) = L^(-1)[H(s)]

        参数:
            t: 时间向量

        返回:
            冲激响应数组
        """
        # 使用 scipy 计算冲激响应
        t_out, h = signal.impulse(self.tf, T=t)
        return h

    def step_response(self, t: np.ndarray) -> np.ndarray:
        """
        计算阶跃响应 s(t)

        定义: s(t) = ∫h(τ)dτ from 0 to t

        参数:
            t: 时间向量

        返回:
            阶跃响应数组
        """
        t_out, s = signal.step(self.tf, T=t)
        return s

    def frequency_response(self, frequencies: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算频率响应 H(jω)

        参数:
            frequencies: 频率数组 (Hz)

        返回:
            (幅度响应, 相位响应(度))
        """
        omega = 2 * np.pi * frequencies  # 转换为角频率
        w, h = signal.freqs(self.num, self.den, worN=omega)

        magnitude = np.abs(h)
        phase = np.angle(h, deg=True)

        return magnitude, phase

    def bode_plot_data(self, freq_range: Tuple[float, float] = (0.1, 100),
                       num_points: int = 1000) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        生成 Bode 图数据

        参数:
            freq_range: 频率范围 (Hz)
            num_points: 采样点数

        返回:
            (频率数组, 幅度(dB), 相位(度))
        """
        frequencies = np.logspace(np.log10(freq_range[0]),
                                 np.log10(freq_range[1]),
                                 num_points)

        mag, phase = self.frequency_response(frequencies)

        # 转换为 dB
        mag_db = 20 * np.log10(mag + 1e-10)  # 避免 log(0)

        return frequencies, mag_db, phase


# ==================== 滤波器设计函数 ====================

class FilterDesigner:
    """滤波器设计工具类"""

    @staticmethod
    def butterworth_lowpass(order: int, cutoff_freq: float,
                           analog: bool = True) -> LTISystem:
        """
        设计 Butterworth 低通滤波器

        特点: 通带内幅频响应最平坦

        参数:
            order: 滤波器阶数
            cutoff_freq: 截止频率 (Hz)，即 -3dB 频率
            analog: True 返回连续系统，False 返回离散系统

        返回:
            LTISystem 对象
        """
        # 转换为角频率
        wc = 2 * np.pi * cutoff_freq

        if analog:
            # 设计模拟滤波器
            num, den = signal.butter(order, wc, btype='low', analog=True)
        else:
            # 设计数字滤波器（需要采样频率）
            raise NotImplementedError("数字滤波器设计请使用 scipy.signal.butter")

        return LTISystem(num, den)

    @staticmethod
    def butterworth_highpass(order: int, cutoff_freq: float) -> LTISystem:
        """
        设计 Butterworth 高通滤波器

        参数:
            order: 滤波器阶数
            cutoff_freq: 截止频率 (Hz)

        返回:
            LTISystem 对象
        """
        wc = 2 * np.pi * cutoff_freq
        num, den = signal.butter(order, wc, btype='high', analog=True)
        return LTISystem(num, den)

    @staticmethod
    def butterworth_bandpass(order: int, low_freq: float,
                            high_freq: float) -> LTISystem:
        """
        设计 Butterworth 带通滤波器

        参数:
            order: 滤波器阶数
            low_freq: 下截止频率 (Hz)
            high_freq: 上截止频率 (Hz)

        返回:
            LTISystem 对象
        """
        wc = [2 * np.pi * low_freq, 2 * np.pi * high_freq]
        num, den = signal.butter(order, wc, btype='band', analog=True)
        return LTISystem(num, den)

    @staticmethod
    def chebyshev_lowpass(order: int, cutoff_freq: float,
                         ripple_db: float = 0.5) -> LTISystem:
        """
        设计 Chebyshev I 型低通滤波器

        特点: 通带内有纹波，但过渡带更陡峭

        参数:
            order: 滤波器阶数
            cutoff_freq: 截止频率 (Hz)
            ripple_db: 通带纹波 (dB)

        返回:
            LTISystem 对象
        """
        wc = 2 * np.pi * cutoff_freq
        num, den = signal.cheby1(order, ripple_db, wc, btype='low', analog=True)
        return LTISystem(num, den)

    @staticmethod
    def first_order_lowpass(cutoff_freq: float) -> LTISystem:
        """
        一阶低通滤波器（RC 电路）

        传递函数:
            H(s) = ωc / (s + ωc)

        微分方程:
            y'(t) + ωc*y(t) = ωc*x(t)

        参数:
            cutoff_freq: 截止频率 fc (Hz)

        返回:
            LTISystem 对象
        """
        wc = 2 * np.pi * cutoff_freq
        num = [wc]
        den = [1, wc]
        return LTISystem(num, den)

    @staticmethod
    def second_order_lowpass(natural_freq: float,
                            damping_ratio: float) -> LTISystem:
        """
        二阶低通滤波器

        传递函数:
            H(s) = ωn² / (s² + 2ζωn*s + ωn²)

        参数:
            natural_freq: 自然频率 fn (Hz)
            damping_ratio: 阻尼比 ζ
                          ζ < 1: 欠阻尼（有振荡）
                          ζ = 1: 临界阻尼
                          ζ > 1: 过阻尼

        返回:
            LTISystem 对象
        """
        wn = 2 * np.pi * natural_freq
        num = [wn**2]
        den = [1, 2 * damping_ratio * wn, wn**2]
        return LTISystem(num, den)


# ==================== 预定义系统示例 ====================

def create_rc_lowpass(R: float, C: float) -> LTISystem:
    """
    创建 RC 低通滤波器电路模型

    电路: R--C (输出从电容两端取)

    传递函数:
        H(s) = 1 / (RCs + 1)

    截止频率:
        fc = 1 / (2πRC)

    参数:
        R: 电阻值 (Ω)
        C: 电容值 (F)

    返回:
        LTISystem 对象
    """
    tau = R * C  # 时间常数
    num = [1]
    den = [tau, 1]
    return LTISystem(num, den)


def create_rlc_bandpass(R: float, L: float, C: float) -> LTISystem:
    """
    创建 RLC 带通滤波器电路模型

    传递函数:
        H(s) = (R/L)*s / (s² + (R/L)*s + 1/(LC))

    参数:
        R: 电阻值 (Ω)
        L: 电感值 (H)
        C: 电容值 (F)

    返回:
        LTISystem 对象
    """
    num = [R/L, 0]
    den = [1, R/L, 1/(L*C)]
    return LTISystem(num, den)


if __name__ == "__main__":
    # 测试代码
    print("系统建模模块测试")
    print("=" * 50)

    # 设计二阶 Butterworth 低通滤波器
    lpf = FilterDesigner.butterworth_lowpass(order=2, cutoff_freq=10.0)

    print(f"✓ 系统函数: H(s) = {lpf.num} / {lpf.den}")
    print(f"✓ 极点: {lpf.poles()}")
    print(f"✓ 零点: {lpf.zeros()}")
    print(f"✓ 稳定性: {'稳定' if lpf.is_stable() else '不稳定'}")

    # 一阶 RC 滤波器
    rc_filter = create_rc_lowpass(R=1000, C=1e-6)  # 159 Hz 截止频率
    fc = 1 / (2 * np.pi * 1000 * 1e-6)
    print(f"\n✓ RC 滤波器截止频率: {fc:.2f} Hz")

    print("\n模块功能正常！")
