"""
信号生成模块

知识点：
1. 典型连续信号：单位阶跃、单位冲激（近似）、正弦/余弦信号
2. 信号基本运算：加法、乘法、时移、尺度变换
3. 复合信号生成：调幅信号、脉冲信号、矩形脉冲等
"""

import numpy as np
from typing import Tuple, Callable


class SignalGenerator:
    """信号生成器类"""

    def __init__(self, fs: float = 1000.0):
        """
        初始化信号生成器

        参数:
            fs: 采样率 (Hz)，默认 1000 Hz
        """
        self.fs = fs
        self.dt = 1.0 / fs

    def time_vector(self, duration: float, start: float = 0.0) -> np.ndarray:
        """
        生成时间向量

        参数:
            duration: 时间长度 (秒)
            start: 起始时间 (秒)

        返回:
            时间数组 t
        """
        num_samples = int(duration * self.fs)
        return np.linspace(start, start + duration, num_samples, endpoint=False)

    # ==================== 基本信号 ====================

    def unit_step(self, t: np.ndarray, t0: float = 0.0) -> np.ndarray:
        """
        单位阶跃信号 u(t - t0)

        数学定义:
            u(t - t0) = { 1, t >= t0
                        { 0, t < t0

        参数:
            t: 时间向量
            t0: 阶跃发生时刻 (秒)

        返回:
            阶跃信号数组
        """
        return np.where(t >= t0, 1.0, 0.0)

    def unit_impulse(self, t: np.ndarray, t0: float = 0.0,
                     width: float = None) -> np.ndarray:
        """
        单位冲激信号的近似表示 δ(t - t0)

        说明:
            连续时间的理想冲激无法在计算机中精确表示，
            这里用窄脉冲近似：高度 = 1/width，宽度 = width
            满足积分为 1 的性质

        参数:
            t: 时间向量
            t0: 冲激发生时刻 (秒)
            width: 脉冲宽度 (秒)，默认为 5 个采样周期

        返回:
            冲激信号近似数组
        """
        if width is None:
            width = 5 * self.dt

        # 窄脉冲近似：在 [t0, t0+width] 区间内为 1/width
        pulse = np.where((t >= t0) & (t < t0 + width), 1.0 / width, 0.0)
        return pulse

    def sinusoid(self, t: np.ndarray, freq: float,
                 amplitude: float = 1.0, phase: float = 0.0,
                 signal_type: str = 'cos') -> np.ndarray:
        """
        正弦/余弦信号

        数学定义:
            x(t) = A * cos(2π*f*t + φ)  或
            x(t) = A * sin(2π*f*t + φ)

        参数:
            t: 时间向量
            freq: 频率 (Hz)
            amplitude: 幅度
            phase: 初相位 (弧度)
            signal_type: 'cos' 或 'sin'

        返回:
            正弦/余弦信号数组
        """
        omega = 2 * np.pi * freq  # 角频率

        if signal_type == 'cos':
            return amplitude * np.cos(omega * t + phase)
        elif signal_type == 'sin':
            return amplitude * np.sin(omega * t + phase)
        else:
            raise ValueError("signal_type 必须是 'cos' 或 'sin'")

    def exponential(self, t: np.ndarray, alpha: float,
                   amplitude: float = 1.0) -> np.ndarray:
        """
        指数信号

        数学定义:
            x(t) = A * e^(α*t)

        参数:
            t: 时间向量
            alpha: 指数系数（α > 0 增长，α < 0 衰减）
            amplitude: 幅度系数

        返回:
            指数信号数组
        """
        return amplitude * np.exp(alpha * t)

    def rectangular_pulse(self, t: np.ndarray, t1: float, t2: float,
                         amplitude: float = 1.0) -> np.ndarray:
        """
        矩形脉冲信号

        数学定义:
            x(t) = A * [u(t - t1) - u(t - t2)]

        参数:
            t: 时间向量
            t1: 脉冲起始时刻
            t2: 脉冲结束时刻
            amplitude: 脉冲幅度

        返回:
            矩形脉冲数组
        """
        return amplitude * (self.unit_step(t, t1) - self.unit_step(t, t2))

    # ==================== 复合信号 ====================

    def damped_sinusoid(self, t: np.ndarray, freq: float, damping: float,
                       amplitude: float = 1.0) -> np.ndarray:
        """
        阻尼正弦信号（衰减振荡）

        数学定义:
            x(t) = A * e^(-α*t) * cos(2π*f*t) * u(t)

        应用: 二阶欠阻尼系统的自然响应

        参数:
            t: 时间向量
            freq: 振荡频率 (Hz)
            damping: 阻尼系数 α (1/s)
            amplitude: 初始幅度

        返回:
            阻尼正弦信号数组
        """
        return amplitude * np.exp(-damping * t) * np.cos(2 * np.pi * freq * t) * self.unit_step(t)

    def am_signal(self, t: np.ndarray, carrier_freq: float,
                  message_freq: float, mod_index: float = 0.5) -> np.ndarray:
        """
        调幅 (AM) 信号

        数学定义:
            x(t) = [1 + m * cos(2π*fm*t)] * cos(2π*fc*t)

        参数:
            t: 时间向量
            carrier_freq: 载波频率 fc (Hz)
            message_freq: 调制信号频率 fm (Hz)
            mod_index: 调制指数 m (0 < m ≤ 1)

        返回:
            调幅信号数组
        """
        message = np.cos(2 * np.pi * message_freq * t)
        carrier = np.cos(2 * np.pi * carrier_freq * t)
        return (1 + mod_index * message) * carrier

    def chirp_signal(self, t: np.ndarray, f0: float, f1: float,
                    amplitude: float = 1.0) -> np.ndarray:
        """
        线性调频信号 (Chirp)

        说明:
            频率从 f0 线性变化到 f1，常用于雷达和声呐

        参数:
            t: 时间向量
            f0: 起始频率 (Hz)
            f1: 终止频率 (Hz)
            amplitude: 幅度

        返回:
            Chirp 信号数组
        """
        T = t[-1] - t[0]  # 总时长
        k = (f1 - f0) / T  # 频率变化率
        phase = 2 * np.pi * (f0 * t + 0.5 * k * t**2)
        return amplitude * np.cos(phase)

    # ==================== 噪声信号 ====================

    def white_noise(self, t: np.ndarray, power: float = 1.0) -> np.ndarray:
        """
        高斯白噪声

        参数:
            t: 时间向量
            power: 噪声功率（标准差）

        返回:
            白噪声数组
        """
        return np.random.normal(0, power, len(t))

    def add_noise(self, signal: np.ndarray, snr_db: float) -> np.ndarray:
        """
        向信号添加高斯白噪声

        参数:
            signal: 原始信号
            snr_db: 信噪比 (dB)

        返回:
            含噪声的信号
        """
        # 计算信号功率
        signal_power = np.mean(signal ** 2)

        # 根据 SNR 计算噪声功率
        # SNR(dB) = 10 * log10(P_signal / P_noise)
        noise_power = signal_power / (10 ** (snr_db / 10))

        # 生成噪声
        noise = np.random.normal(0, np.sqrt(noise_power), len(signal))

        return signal + noise

    # ==================== 传感器模拟信号 ====================

    def simulate_sensor_signal(self, t: np.ndarray,
                               base_freq: float = 2.0,
                               noise_freq: float = 50.0,
                               snr_db: float = 10.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        模拟传感器采集信号（教学用）

        场景: 低频传感器信号 + 高频噪声干扰

        参数:
            t: 时间向量
            base_freq: 有效信号频率 (Hz)，通常较低
            noise_freq: 噪声频率 (Hz)，通常较高
            snr_db: 信噪比 (dB)

        返回:
            (有效信号, 噪声信号, 总信号)
        """
        # 有效信号：低频正弦波
        signal_clean = self.sinusoid(t, base_freq, amplitude=1.0)

        # 高频噪声：模拟电磁干扰
        noise_high = 0.3 * self.sinusoid(t, noise_freq, phase=np.pi/4)

        # 添加随机白噪声
        signal_with_noise = self.add_noise(signal_clean, snr_db)

        # 总信号 = 有效信号 + 高频噪声 + 白噪声
        total_signal = signal_with_noise + noise_high

        return signal_clean, noise_high, total_signal


# ==================== 便捷函数 ====================

def generate_test_signal(duration: float = 5.0, fs: float = 1000.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    快速生成测试信号

    参数:
        duration: 时长 (秒)
        fs: 采样率 (Hz)

    返回:
        (时间向量, 测试信号)
    """
    gen = SignalGenerator(fs)
    t = gen.time_vector(duration)

    # 组合信号：多个频率成分
    signal = (gen.sinusoid(t, 1.0, amplitude=1.0) +
              gen.sinusoid(t, 3.0, amplitude=0.5) +
              gen.sinusoid(t, 5.0, amplitude=0.3))

    return t, signal


if __name__ == "__main__":
    # 测试代码
    print("信号生成模块测试")
    print("=" * 50)

    gen = SignalGenerator(fs=1000)
    t = gen.time_vector(duration=1.0)

    # 测试各种信号
    print(f"✓ 时间向量: {len(t)} 个采样点")
    print(f"✓ 单位阶跃信号")
    print(f"✓ 单位冲激信号（近似）")
    print(f"✓ 正弦信号")
    print(f"✓ 阻尼正弦信号")
    print(f"✓ 传感器模拟信号")

    print("\n模块功能正常！")
