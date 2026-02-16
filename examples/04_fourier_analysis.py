"""
示例 4: 傅里叶变换与频域分析

学习目标:
1. 理解傅里叶变换：时域 ↔ 频域
2. 掌握频谱分析：幅度谱、相位谱、功率谱
3. 理解频域滤波原理：Y(f) = H(f)·X(f)
4. 分析信号频率成分与滤波效果

知识点:
- 傅里叶变换: X(f) = ∫x(t)e^(-j2πft)dt
- 幅度谱: |X(f)|
- 相位谱: ∠X(f)
- 频域卷积定理: y(t) = x(t)*h(t) ↔ Y(f) = X(f)·H(f)
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
from modules.signal_generation import SignalGenerator
from modules.system_modeling import FilterDesigner
from modules.frequency_domain import FrequencyDomainAnalyzer, compute_snr
from modules.visualization import SignalVisualizer


def example_fourier_basics():
    """演示傅里叶变换基础"""
    print("=" * 70)
    print("示例 4.1: 傅里叶变换基础")
    print("=" * 70)

    gen = SignalGenerator(fs=1000)
    t = gen.time_vector(duration=2.0)

    # 单频信号
    f0 = 5.0  # Hz
    x_single = gen.sinusoid(t, freq=f0, amplitude=1.0)

    # 计算傅里叶变换
    freqs, X = FrequencyDomainAnalyzer.fourier_transform(x_single, t)
    magnitude = np.abs(X)
    phase = np.angle(X, deg=True)

    print(f"\n测试信号: cos(2π·{f0}·t)")
    print(f"频谱峰值位置: {freqs[np.argmax(magnitude)]:.2f} Hz")

    # 可视化
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10))

    # 时域
    ax1.plot(t[:200], x_single[:200], 'b-', linewidth=1.5)
    ax1.set_xlabel('时间 (s)')
    ax1.set_ylabel('幅度')
    ax1.set_title('时域信号: cos(2π·5·t)', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)

    # 幅度谱
    ax2.stem(freqs[freqs <= 20], magnitude[freqs <= 20], basefmt=' ')
    ax2.set_xlabel('频率 (Hz)')
    ax2.set_ylabel('幅度')
    ax2.set_title('幅度谱 |X(f)|', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, 20)

    # 相位谱
    ax3.stem(freqs[freqs <= 20], phase[freqs <= 20], basefmt=' ')
    ax3.set_xlabel('频率 (Hz)')
    ax3.set_ylabel('相位 (度)')
    ax3.set_title('相位谱 ∠X(f)', fontsize=14, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    ax3.set_xlim(0, 20)

    plt.tight_layout()
    plt.savefig('outputs/04_fourier_basics.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("\n✓ 单频信号在频域表现为一个峰值")
    print("✓ 幅度谱: 显示各频率成分的强度")
    print("✓ 相位谱: 显示各频率成分的初相位")


def example_multi_frequency():
    """演示多频信号的频谱"""
    print("\n" + "=" * 70)
    print("示例 4.2: 多频信号的频谱分析")
    print("=" * 70)

    gen = SignalGenerator(fs=1000)
    t = gen.time_vector(duration=3.0)

    # 多频信号：三个正弦波叠加
    f1, f2, f3 = 3.0, 7.0, 12.0
    A1, A2, A3 = 1.0, 0.6, 0.3

    x = (A1 * gen.sinusoid(t, f1) +
         A2 * gen.sinusoid(t, f2) +
         A3 * gen.sinusoid(t, f3))

    print(f"\n信号组成:")
    print(f"  x(t) = {A1}·cos(2π·{f1}·t)")
    print(f"       + {A2}·cos(2π·{f2}·t)")
    print(f"       + {A3}·cos(2π·{f3}·t)")

    # 频谱分析
    freqs, magnitude = FrequencyDomainAnalyzer.magnitude_spectrum(x, t)

    # 找到峰值
    peaks_idx = np.where((magnitude[1:-1] > magnitude[:-2]) &
                         (magnitude[1:-1] > magnitude[2:]))[0] + 1
    peak_freqs = freqs[peaks_idx]
    peak_mags = magnitude[peaks_idx]

    # 只保留显著峰值
    significant = peak_mags > 0.1 * np.max(peak_mags)
    peak_freqs = peak_freqs[significant]
    peak_mags = peak_mags[significant]

    print(f"\n检测到的频率成分:")
    for f, mag in zip(peak_freqs[:10], peak_mags[:10]):
        if f <= 20:  # 只显示低频部分
            print(f"  {f:.2f} Hz (幅度: {mag:.3f})")

    # 可视化
    vis = SignalVisualizer()

    # 时域
    vis.plot_time_domain(
        t, {'多频信号': x},
        title=f"多频信号: {f1}Hz + {f2}Hz + {f3}Hz",
        save_name="04_multi_freq_time.png",
        show=True
    )

    # 频域
    vis.plot_frequency_domain(
        freqs, {'幅度谱': magnitude},
        title="多频信号频谱",
        xlim=(0, 20),
        save_name="04_multi_freq_spectrum.png",
        show=True
    )

    print("\n✓ 傅里叶变换将时域信号分解为不同频率成分")
    print("✓ 频谱图清晰显示各频率成分的存在")


def example_filtering_in_frequency_domain():
    """演示频域滤波"""
    print("\n" + "=" * 70)
    print("示例 4.3: 频域滤波原理")
    print("=" * 70)

    gen = SignalGenerator(fs=1000)
    t = gen.time_vector(duration=2.0)

    # 生成含噪声信号
    signal_clean, noise, signal_noisy = gen.simulate_sensor_signal(
        t, base_freq=2.0, noise_freq=50.0, snr_db=5.0
    )

    print("\n信号组成:")
    print("  有效信号: 2 Hz")
    print("  噪声频率: 50 Hz")

    # 设计低通滤波器
    fc = 10.0  # 截止频率
    lpf = FilterDesigner.butterworth_lowpass(order=4, cutoff_freq=fc)

    print(f"\n滤波器: 4阶 Butterworth 低通")
    print(f"  截止频率: {fc} Hz")

    # 时域滤波（卷积）
    from modules.time_domain import TimeDomainAnalyzer
    y_filtered = TimeDomainAnalyzer.zero_state_response(lpf, signal_noisy, t)

    # 频域分析
    freqs_x, X = FrequencyDomainAnalyzer.fourier_transform(signal_noisy, t)
    freqs_y, Y = FrequencyDomainAnalyzer.fourier_transform(y_filtered, t)

    # 系统频率响应
    H_mag, _ = lpf.frequency_response(freqs_x)

    # 计算信噪比改善
    snr_before = compute_snr(signal_clean, signal_noisy - signal_clean)
    snr_after = compute_snr(signal_clean[:len(y_filtered)],
                            y_filtered - signal_clean[:len(y_filtered)])

    print(f"\n滤波效果:")
    print(f"  滤波前 SNR: {snr_before:.2f} dB")
    print(f"  滤波后 SNR: {snr_after:.2f} dB")
    print(f"  SNR 改善: {snr_after - snr_before:.2f} dB")

    # 可视化
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 时域 - 滤波前
    axes[0, 0].plot(t, signal_noisy, 'b-', alpha=0.7, label='含噪声')
    axes[0, 0].plot(t, signal_clean, 'r--', linewidth=2, label='纯净信号')
    axes[0, 0].set_xlabel('时间 (s)')
    axes[0, 0].set_ylabel('幅度')
    axes[0, 0].set_title('时域 - 滤波前', fontsize=12, fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # 时域 - 滤波后
    axes[0, 1].plot(t, y_filtered, 'g-', alpha=0.7, label='滤波后')
    axes[0, 1].plot(t, signal_clean, 'r--', linewidth=2, label='纯净信号')
    axes[0, 1].set_xlabel('时间 (s)')
    axes[0, 1].set_ylabel('幅度')
    axes[0, 1].set_title('时域 - 滤波后', fontsize=12, fontweight='bold')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # 频域 - 输入频谱
    axes[1, 0].plot(freqs_x, np.abs(X), 'b-', label='|X(f)|')
    axes[1, 0].plot(freqs_x, H_mag * np.max(np.abs(X)), 'r--', label='|H(f)|')
    axes[1, 0].set_xlabel('频率 (Hz)')
    axes[1, 0].set_ylabel('幅度')
    axes[1, 0].set_title('频域 - 输入与滤波器', fontsize=12, fontweight='bold')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_xlim(0, 100)

    # 频域 - 输出频谱
    axes[1, 1].plot(freqs_y, np.abs(Y), 'g-', label='|Y(f)|')
    axes[1, 1].axvline(fc, color='r', linestyle='--', label=f'fc={fc}Hz')
    axes[1, 1].set_xlabel('频率 (Hz)')
    axes[1, 1].set_ylabel('幅度')
    axes[1, 1].set_title('频域 - 输出频谱', fontsize=12, fontweight='bold')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_xlim(0, 100)

    plt.tight_layout()
    plt.savefig('outputs/04_frequency_filtering.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("\n✓ 频域滤波: Y(f) = H(f) × X(f)")
    print("✓ 低通滤波器保留低频，衰减高频")
    print("✓ 噪声（高频）被显著抑制")


def example_parseval_theorem():
    """演示帕斯瓦尔定理"""
    print("\n" + "=" * 70)
    print("示例 4.4: 帕斯瓦尔定理（能量守恒）")
    print("=" * 70)

    gen = SignalGenerator(fs=1000)
    t = gen.time_vector(duration=1.0)

    # 测试信号
    x = gen.sinusoid(t, freq=5.0, amplitude=2.0)

    # 时域能量
    E_time = np.sum(x ** 2) * (t[1] - t[0])

    # 频域能量
    freqs, X = FrequencyDomainAnalyzer.fourier_transform(x, t)
    df = freqs[1] - freqs[0] if len(freqs) > 1 else 1.0
    E_freq = np.sum(np.abs(X) ** 2) * df

    print(f"\n帕斯瓦尔定理: ∫|x(t)|²dt = ∫|X(f)|²df")
    print(f"\n时域能量: {E_time:.4f}")
    print(f"频域能量: {E_freq:.4f}")
    print(f"相对误差: {abs(E_time - E_freq) / E_time * 100:.2f}%")

    print("\n✓ 时域能量 = 频域能量（能量守恒）")
    print("✓ 帕斯瓦尔定理是傅里叶变换的重要性质")


def example_power_spectrum():
    """演示功率谱密度"""
    print("\n" + "=" * 70)
    print("示例 4.5: 功率谱密度分析")
    print("=" * 70)

    gen = SignalGenerator(fs=1000)
    t = gen.time_vector(duration=10.0)  # 更长的信号用于谱估计

    # 生成随机信号 + 周期信号
    periodic = (gen.sinusoid(t, 10.0, amplitude=1.0) +
               gen.sinusoid(t, 25.0, amplitude=0.5))
    noise = gen.white_noise(t, power=0.2)
    signal = periodic + noise

    print("\n信号组成:")
    print("  周期成分: 10 Hz + 25 Hz")
    print("  随机噪声: 白噪声")

    # 计算功率谱密度
    freqs_psd, psd = FrequencyDomainAnalyzer.periodogram(signal, fs=1000)

    # 可视化
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

    # 时域
    ax1.plot(t[:2000], signal[:2000], 'b-', linewidth=0.8)
    ax1.set_xlabel('时间 (s)')
    ax1.set_ylabel('幅度')
    ax1.set_title('时域信号（周期 + 噪声）', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)

    # 功率谱密度
    ax2.semilogy(freqs_psd, psd, 'r-', linewidth=1.5)
    ax2.set_xlabel('频率 (Hz)')
    ax2.set_ylabel('功率谱密度 (dB/Hz)')
    ax2.set_title('功率谱密度（Welch 方法）', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, 50)

    plt.tight_layout()
    plt.savefig('outputs/04_power_spectrum.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("\n✓ 功率谱密度: 显示信号功率在频率上的分布")
    print("✓ 周期成分表现为尖峰")
    print("✓ 白噪声表现为平坦的功率谱")


def main():
    """运行所有示例"""
    print("\n")
    print("╔" + "═" * 68 + "╗")
    print("║" + " " * 17 + "示例 4: 傅里叶变换与频域分析" + " " * 18 + "║")
    print("╚" + "═" * 68 + "╝")

    example_fourier_basics()
    example_multi_frequency()
    example_filtering_in_frequency_domain()
    example_parseval_theorem()
    example_power_spectrum()

    print("\n" + "=" * 70)
    print("示例 4 完成！")
    print("=" * 70)
    print("\n📚 知识回顾:")
    print("  1. 傅里叶变换: 时域 ↔ 频域")
    print("  2. 频谱分析: 幅度谱、相位谱、功率谱")
    print("  3. 频域滤波: Y(f) = H(f)·X(f)")
    print("  4. 能量守恒: 帕斯瓦尔定理")
    print("\n➡️  下一步: 运行 05_laplace_analysis.py 学习拉普拉斯变换")
    print()


if __name__ == "__main__":
    main()
