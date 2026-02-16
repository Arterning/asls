"""
示例 1: 信号基础与生成

学习目标:
1. 理解典型连续信号：阶跃、冲激、正弦波
2. 掌握信号基本运算：时移、尺度变换、叠加
3. 生成复合信号：调幅信号、阻尼振荡信号
4. 模拟传感器信号（有效信号 + 噪声）

知识点:
- 单位阶跃函数 u(t)
- 单位冲激函数 δ(t) 的数值近似
- 正弦信号 A·cos(2πft + φ)
- 信号能量与功率
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from modules.signal_generation import SignalGenerator
from modules.visualization import SignalVisualizer


def example_basic_signals():
    """演示基本信号"""
    print("=" * 70)
    print("示例 1.1: 基本信号生成")
    print("=" * 70)

    gen = SignalGenerator(fs=1000)
    vis = SignalVisualizer()

    # 生成时间向量
    t = gen.time_vector(duration=2.0, start=-0.5)

    # 1. 单位阶跃信号 u(t)
    u = gen.unit_step(t, t0=0.0)

    # 2. 单位冲激信号 δ(t) 的近似
    delta = gen.unit_impulse(t, t0=0.5)

    # 3. 正弦信号 cos(2πft)
    sine = gen.sinusoid(t, freq=2.0, amplitude=1.0, signal_type='cos')

    # 绘制
    signals = {
        'u(t) - 单位阶跃': u,
        'δ(t) - 单位冲激（近似）': delta * 0.1,  # 缩放以便显示
        'cos(4πt) - 正弦波': sine,
    }

    vis.plot_time_domain(
        t, signals,
        title="基本连续信号",
        save_name="01_basic_signals.png",
        show=True
    )

    print("\n✓ 单位阶跃 u(t): t < 0 时为 0, t ≥ 0 时为 1")
    print("✓ 单位冲激 δ(t): 理论上在 t=0 处无穷大，面积为 1")
    print("✓ 正弦信号: 周期性振荡信号，频率 f=2Hz，周期 T=0.5s")


def example_signal_operations():
    """演示信号运算"""
    print("\n" + "=" * 70)
    print("示例 1.2: 信号基本运算")
    print("=" * 70)

    gen = SignalGenerator(fs=1000)
    vis = SignalVisualizer()

    t = gen.time_vector(duration=3.0, start=0)

    # 原始信号
    x = gen.rectangular_pulse(t, t1=0.5, t2=1.5, amplitude=1.0)

    # 时移: x(t - 1)
    x_shifted = gen.rectangular_pulse(t, t1=1.5, t2=2.5, amplitude=1.0)

    # 叠加: x(t) + x(t-1)
    x_sum = x + x_shifted

    signals = {
        'x(t)': x,
        'x(t-1) - 时移': x_shifted,
        'x(t) + x(t-1) - 叠加': x_sum,
    }

    vis.plot_time_domain(
        t, signals,
        title="信号时移与叠加运算",
        save_name="01_signal_operations.png",
        show=True
    )

    print("\n✓ 时移: x(t - t0) 将信号向右平移 t0")
    print("✓ 叠加: x1(t) + x2(t) 满足线性叠加原理")
    print("✓ 矩形脉冲: u(t - t1) - u(t - t2)")


def example_composite_signals():
    """演示复合信号"""
    print("\n" + "=" * 70)
    print("示例 1.3: 复合信号生成")
    print("=" * 70)

    gen = SignalGenerator(fs=1000)
    vis = SignalVisualizer()

    t = gen.time_vector(duration=5.0)

    # 1. 阻尼正弦信号（欠阻尼系统的自然响应）
    damped = gen.damped_sinusoid(t, freq=2.0, damping=0.5, amplitude=1.0)

    # 2. 调幅 (AM) 信号
    am = gen.am_signal(t, carrier_freq=20.0, message_freq=2.0, mod_index=0.8)

    # 3. 线性调频信号 (Chirp)
    chirp = gen.chirp_signal(t, f0=1.0, f1=10.0, amplitude=0.8)

    # 分别绘制
    fig_damped = {
        '阻尼正弦: e^(-αt)·cos(2πft)·u(t)': damped,
    }

    fig_am = {
        'AM 信号: [1 + m·cos(2πfₘt)]·cos(2πfₒt)': am,
    }

    fig_chirp = {
        'Chirp 信号: 频率从 1Hz 变到 10Hz': chirp,
    }

    vis.plot_time_domain(
        t, fig_damped,
        title="阻尼正弦信号（二阶欠阻尼系统响应）",
        save_name="01_damped_sinusoid.png",
        show=True
    )

    vis.plot_time_domain(
        t, fig_am,
        title="调幅 (AM) 信号",
        save_name="01_am_signal.png",
        show=True
    )

    vis.plot_time_domain(
        t, fig_chirp,
        title="线性调频 (Chirp) 信号",
        save_name="01_chirp_signal.png",
        show=True
    )

    print("\n✓ 阻尼正弦: 振幅随时间指数衰减，常见于 RLC 电路")
    print("✓ AM 调幅: 低频信号调制高频载波，用于无线通信")
    print("✓ Chirp: 频率随时间线性变化，用于雷达和声呐")


def example_sensor_signal():
    """演示传感器信号模拟"""
    print("\n" + "=" * 70)
    print("示例 1.4: 传感器信号模拟（含噪声）")
    print("=" * 70)

    gen = SignalGenerator(fs=1000)
    vis = SignalVisualizer()

    t = gen.time_vector(duration=2.0)

    # 模拟传感器信号：低频有效信号 + 高频噪声
    signal_clean, noise_high, signal_noisy = gen.simulate_sensor_signal(
        t,
        base_freq=2.0,      # 有效信号 2Hz（低频）
        noise_freq=50.0,    # 噪声 50Hz（高频）
        snr_db=10.0         # 信噪比 10dB
    )

    signals = {
        '纯净信号 (2Hz)': signal_clean,
        '高频噪声 (50Hz)': noise_high,
        '含噪声信号': signal_noisy,
    }

    vis.plot_time_domain(
        t, signals,
        title="传感器信号模拟：有效信号 + 高频噪声",
        save_name="01_sensor_signal.png",
        show=True
    )

    # 计算信噪比
    signal_power = np.mean(signal_clean ** 2)
    noise_power = np.mean((signal_noisy - signal_clean) ** 2)
    snr_measured = 10 * np.log10(signal_power / noise_power)

    print(f"\n✓ 有效信号频率: 2 Hz（低频，需要保留）")
    print(f"✓ 噪声频率: 50 Hz（高频，需要滤除）")
    print(f"✓ 实际信噪比: {snr_measured:.2f} dB")
    print("\n💡 目标: 设计低通滤波器，保留 2Hz 信号，滤除 50Hz 噪声")


def main():
    """运行所有示例"""
    print("\n")
    print("╔" + "═" * 68 + "╗")
    print("║" + " " * 20 + "示例 1: 信号基础与生成" + " " * 22 + "║")
    print("╚" + "═" * 68 + "╝")

    example_basic_signals()
    example_signal_operations()
    example_composite_signals()
    example_sensor_signal()

    print("\n" + "=" * 70)
    print("示例 1 完成！")
    print("=" * 70)
    print("\n📚 知识回顾:")
    print("  1. 典型信号: u(t), δ(t), sin(ωt)")
    print("  2. 信号运算: 时移、尺度变换、叠加")
    print("  3. 复合信号: 阻尼振荡、调幅、Chirp")
    print("  4. 实际应用: 传感器信号建模")
    print("\n➡️  下一步: 运行 02_lti_system.py 学习系统建模")
    print()


if __name__ == "__main__":
    main()
