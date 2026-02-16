"""
频域分析模块

知识点：
1. 傅里叶变换（FT）：时域 ↔ 频域转换
2. 傅里叶级数（FS）：周期信号的频谱
3. 频谱分析：幅度谱、相位谱、功率谱
4. 拉普拉斯变换：系统函数、极点、稳定性
5. 频域滤波：H(jω) × X(jω) = Y(jω)
"""

import numpy as np
from scipy import signal, fft
from typing import Tuple, Optional


class FrequencyDomainAnalyzer:
    """频域分析工具类"""

    @staticmethod
    def fourier_transform(x: np.ndarray, t: np.ndarray,
                         freq_range: Optional[Tuple[float, float]] = None
                         ) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算连续时间信号的傅里叶变换（数值近似）

        数学定义:
            X(f) = ∫ x(t) e^(-j2πft) dt

        参数:
            x: 时域信号
            t: 时间向量
            freq_range: 频率范围 (Hz)，None 表示使用默认范围

        返回:
            (频率数组, 频谱复数数组)
        """
        dt = t[1] - t[0]
        N = len(x)

        # 使用 FFT 计算
        X = fft.fft(x) * dt
        freqs = fft.fftfreq(N, dt)

        # 只保留正频率部分
        positive_freq_idx = freqs >= 0
        freqs = freqs[positive_freq_idx]
        X = X[positive_freq_idx]

        # 如果指定频率范围，进行截取
        if freq_range is not None:
            freq_mask = (freqs >= freq_range[0]) & (freqs <= freq_range[1])
            freqs = freqs[freq_mask]
            X = X[freq_mask]

        return freqs, X

    @staticmethod
    def inverse_fourier_transform(X: np.ndarray, freqs: np.ndarray,
                                  t: np.ndarray) -> np.ndarray:
        """
        计算傅里叶逆变换

        数学定义:
            x(t) = ∫ X(f) e^(j2πft) df

        参数:
            X: 频谱复数数组
            freqs: 频率数组
            t: 目标时间向量

        返回:
            时域信号
        """
        # 使用 IFFT
        df = freqs[1] - freqs[0] if len(freqs) > 1 else 1.0
        x = fft.ifft(X) / df
        return np.real(x[:len(t)])

    @staticmethod
    def magnitude_spectrum(x: np.ndarray, t: np.ndarray,
                          in_db: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算幅度谱 |X(f)|

        参数:
            x: 时域信号
            t: 时间向量
            in_db: 是否转换为 dB 单位

        返回:
            (频率数组, 幅度谱数组)
        """
        freqs, X = FrequencyDomainAnalyzer.fourier_transform(x, t)
        magnitude = np.abs(X)

        if in_db:
            magnitude = 20 * np.log10(magnitude + 1e-10)  # 避免 log(0)

        return freqs, magnitude

    @staticmethod
    def phase_spectrum(x: np.ndarray, t: np.ndarray,
                      in_degrees: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算相位谱 ∠X(f)

        参数:
            x: 时域信号
            t: 时间向量
            in_degrees: True 返回角度，False 返回弧度

        返回:
            (频率数组, 相位谱数组)
        """
        freqs, X = FrequencyDomainAnalyzer.fourier_transform(x, t)
        phase = np.angle(X, deg=in_degrees)

        return freqs, phase

    @staticmethod
    def power_spectrum(x: np.ndarray, t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算功率谱密度（PSD）|X(f)|²

        参数:
            x: 时域信号
            t: 时间向量

        返回:
            (频率数组, 功率谱数组)
        """
        freqs, X = FrequencyDomainAnalyzer.fourier_transform(x, t)
        psd = np.abs(X) ** 2

        return freqs, psd

    @staticmethod
    def periodogram(x: np.ndarray, fs: float,
                   window: str = 'hann') -> Tuple[np.ndarray, np.ndarray]:
        """
        使用 Welch 方法估计功率谱密度

        优点: 减少方差，更平滑的谱估计

        参数:
            x: 时域信号
            fs: 采样率 (Hz)
            window: 窗函数类型

        返回:
            (频率数组, 功率谱密度)
        """
        freqs, psd = signal.welch(x, fs, window=window, nperseg=min(256, len(x)))
        return freqs, psd

    @staticmethod
    def spectrogram(x: np.ndarray, fs: float,
                   window_size: int = 256) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        计算短时傅里叶变换（STFT）/时频谱

        用于分析时变信号的频率内容

        参数:
            x: 时域信号
            fs: 采样率 (Hz)
            window_size: 窗口大小

        返回:
            (频率数组, 时间数组, 时频谱矩阵)
        """
        f, t, Sxx = signal.spectrogram(x, fs, nperseg=window_size)
        return f, t, Sxx


class FilterAnalyzer:
    """滤波器频域分析"""

    @staticmethod
    def frequency_domain_filtering(x: np.ndarray, t: np.ndarray,
                                   system) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        频域滤波方法

        原理:
            1. X(f) = FT[x(t)]  (时域 → 频域)
            2. Y(f) = H(f) × X(f)  (频域相乘)
            3. y(t) = IFT[Y(f)]  (频域 → 时域)

        等价于时域卷积: y(t) = x(t) * h(t)

        参数:
            x: 输入信号
            t: 时间向量
            system: LTISystem 对象

        返回:
            (输出信号, 输入频谱, 输出频谱)
        """
        from .system_modeling import LTISystem

        if not isinstance(system, LTISystem):
            raise TypeError("system 必须是 LTISystem 对象")

        # 1. 计算输入信号的傅里叶变换
        freqs, X = FrequencyDomainAnalyzer.fourier_transform(x, t)

        # 2. 计算系统的频率响应
        H_mag, _ = system.frequency_response(freqs)

        # 对于复数频率响应
        omega = 2 * np.pi * freqs
        _, H_complex = signal.freqs(system.num, system.den, worN=omega)

        # 只使用正频率部分
        if len(H_complex) > len(X):
            H_complex = H_complex[:len(X)]

        # 3. 频域相乘
        Y = X * H_complex

        # 4. 逆傅里叶变换（近似）
        # 实际实现中直接用时域卷积更准确
        y = FrequencyDomainAnalyzer.inverse_fourier_transform(Y, freqs, t)

        return y, X, Y

    @staticmethod
    def analyze_filtering_effect(x: np.ndarray, y: np.ndarray,
                                 t: np.ndarray) -> dict:
        """
        分析滤波效果

        参数:
            x: 输入信号
            y: 输出信号
            t: 时间向量

        返回:
            包含各种指标的字典
        """
        # 频谱分析
        freqs_x, X_mag = FrequencyDomainAnalyzer.magnitude_spectrum(x, t)
        freqs_y, Y_mag = FrequencyDomainAnalyzer.magnitude_spectrum(y, t)

        # 能量比较
        energy_in = np.sum(x ** 2)
        energy_out = np.sum(y ** 2)
        energy_ratio = energy_out / (energy_in + 1e-10)

        # 主频率成分
        main_freq_in = freqs_x[np.argmax(X_mag)]
        main_freq_out = freqs_y[np.argmax(Y_mag)]

        return {
            'energy_ratio': energy_ratio,
            'main_freq_in': main_freq_in,
            'main_freq_out': main_freq_out,
            'snr_improvement': 10 * np.log10(energy_ratio),  # dB
        }


class LaplaceAnalyzer:
    """拉普拉斯变换分析工具"""

    @staticmethod
    def analyze_stability(poles: np.ndarray) -> dict:
        """
        分析系统稳定性（基于极点位置）

        稳定性判据:
            - 所有极点实部 < 0: 稳定
            - 存在极点实部 > 0: 不稳定
            - 极点在虚轴上: 临界稳定

        参数:
            poles: 极点数组（复数）

        返回:
            分析结果字典
        """
        real_parts = np.real(poles)
        imag_parts = np.imag(poles)

        # 判断稳定性
        if np.all(real_parts < 0):
            stability = "稳定"
        elif np.any(real_parts > 0):
            stability = "不稳定"
        else:
            stability = "临界稳定"

        # 主导极点（实部最大的极点）
        dominant_pole_idx = np.argmax(real_parts)
        dominant_pole = poles[dominant_pole_idx]

        # 自然频率和阻尼比（对于复共轭极点对）
        conjugate_pairs = []
        for i, p in enumerate(poles):
            if np.imag(p) != 0:
                # 检查是否有共轭极点
                conjugate = np.conj(p)
                if np.any(np.isclose(poles, conjugate)):
                    if (np.real(p), np.abs(np.imag(p))) not in conjugate_pairs:
                        conjugate_pairs.append((np.real(p), np.abs(np.imag(p))))

        results = {
            'stability': stability,
            'poles': poles,
            'dominant_pole': dominant_pole,
            'num_conjugate_pairs': len(conjugate_pairs),
        }

        # 如果有复共轭极点对，计算阻尼参数
        if conjugate_pairs:
            sigma, omega_d = conjugate_pairs[0]  # 取第一对
            omega_n = np.sqrt(sigma**2 + omega_d**2)  # 自然频率
            zeta = -sigma / omega_n  # 阻尼比

            results['natural_freq'] = omega_n
            results['damping_ratio'] = zeta
            results['damped_freq'] = omega_d

        return results

    @staticmethod
    def partial_fraction_expansion(num: np.ndarray, den: np.ndarray) -> Tuple:
        """
        部分分式展开

        将 H(s) = N(s)/D(s) 展开为部分分式之和

        参数:
            num: 分子多项式系数
            den: 分母多项式系数

        返回:
            (留数, 极点, 常数项)
        """
        residues, poles, direct = signal.residue(num, den)
        return residues, poles, direct


# ==================== 常用频域操作 ====================

def compute_bandwidth(freqs: np.ndarray, magnitude: np.ndarray,
                     cutoff_db: float = -3.0) -> float:
    """
    计算带宽（-3dB 带宽）

    参数:
        freqs: 频率数组
        magnitude: 幅度响应（线性）
        cutoff_db: 截止点 (dB)

    返回:
        带宽 (Hz)
    """
    # 转换为 dB
    mag_db = 20 * np.log10(magnitude + 1e-10)
    max_db = np.max(mag_db)

    # 找到 -3dB 点
    cutoff_level = max_db + cutoff_db

    # 找到第一个低于截止点的频率
    idx = np.where(mag_db < cutoff_level)[0]

    if len(idx) > 0:
        return freqs[idx[0]]
    else:
        return freqs[-1]


def compute_snr(signal: np.ndarray, noise: np.ndarray) -> float:
    """
    计算信噪比 (SNR)

    SNR(dB) = 10 * log10(P_signal / P_noise)

    参数:
        signal: 纯净信号
        noise: 噪声信号

    返回:
        SNR (dB)
    """
    signal_power = np.mean(signal ** 2)
    noise_power = np.mean(noise ** 2)

    snr_db = 10 * np.log10(signal_power / (noise_power + 1e-10))
    return snr_db


if __name__ == "__main__":
    # 测试代码
    print("频域分析模块测试")
    print("=" * 50)

    # 生成测试信号
    fs = 1000
    t = np.linspace(0, 1, fs, endpoint=False)
    x = np.sin(2 * np.pi * 10 * t) + 0.5 * np.sin(2 * np.pi * 20 * t)

    # 傅里叶变换
    freqs, X = FrequencyDomainAnalyzer.fourier_transform(x, t)
    print(f"✓ 傅里叶变换: {len(freqs)} 个频率点")

    # 幅度谱
    freqs, mag = FrequencyDomainAnalyzer.magnitude_spectrum(x, t)
    print(f"✓ 幅度谱计算")

    # 功率谱
    freqs, psd = FrequencyDomainAnalyzer.power_spectrum(x, t)
    print(f"✓ 功率谱密度计算")

    # 稳定性分析
    poles = np.array([-1+2j, -1-2j, -5])
    stability = LaplaceAnalyzer.analyze_stability(poles)
    print(f"✓ 稳定性分析: {stability['stability']}")

    print("\n模块功能正常！")
