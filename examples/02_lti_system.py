"""
示例 2: LTI 系统建模与特性分析

学习目标:
1. 理解 LTI 系统的数学描述：微分方程 ↔ 系统函数 H(s)
2. 掌握系统特性：极点、零点、稳定性
3. 设计常见滤波器：Butterworth、Chebyshev
4. 分析频率响应：幅频特性、相频特性（Bode 图）

知识点:
- 微分方程: aₙy⁽ⁿ⁾ + ... + a₀y = bₘx⁽ᵐ⁾ + ... + b₀x
- 系统函数: H(s) = Y(s)/X(s) = N(s)/D(s)
- 极点: 分母为零的 s 值
- 稳定性: 所有极点实部 < 0
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from modules.system_modeling import (
    LTISystem, FilterDesigner,
    create_rc_lowpass, create_rlc_bandpass
)
from modules.visualization import SignalVisualizer
from modules.frequency_domain import LaplaceAnalyzer


def example_first_order_system():
    """演示一阶系统"""
    print("=" * 70)
    print("示例 2.1: 一阶 RC 低通滤波器")
    print("=" * 70)

    # RC 电路参数
    R = 1000  # 欧姆
    C = 1e-6  # 法拉

    # 计算截止频率
    fc = 1 / (2 * np.pi * R * C)

    print(f"\n电路参数:")
    print(f"  R = {R} Ω")
    print(f"  C = {C * 1e6} μF")
    print(f"  时间常数 τ = RC = {R * C * 1000:.3f} ms")
    print(f"  截止频率 fc = 1/(2πRC) = {fc:.2f} Hz")

    # 创建系统
    rc_filter = create_rc_lowpass(R, C)

    print(f"\n系统函数:")
    print(f"  H(s) = {rc_filter.num} / {rc_filter.den}")
    print(f"  即: H(s) = 1 / ({R * C}s + 1)")

    print(f"\n极点分析:")
    poles = rc_filter.poles()
    print(f"  极点: s = {poles}")
    print(f"  稳定性: {'稳定 ✓' if rc_filter.is_stable() else '不稳定 ✗'}")

    # 可视化
    vis = SignalVisualizer()

    # Bode 图
    vis.plot_bode(
        rc_filter,
        freq_range=(1, 10000),
        title=f"一阶 RC 低通滤波器 Bode 图 (fc={fc:.1f}Hz)",
        save_name="02_rc_filter_bode.png",
        show=True
    )

    # 极零点图
    vis.plot_pole_zero(
        rc_filter,
        title="一阶 RC 滤波器极零点分布",
        save_name="02_rc_filter_pole_zero.png",
        show=True
    )

    # 冲激响应和阶跃响应
    t = np.linspace(0, 5 * R * C, 1000)
    h = rc_filter.impulse_response(t)
    s = rc_filter.step_response(t)

    signals_impulse = {'h(t) - 冲激响应': h}
    signals_step = {'s(t) - 阶跃响应': s}

    vis.plot_time_domain(
        t, signals_impulse,
        title="一阶系统冲激响应 h(t) = (1/τ)e^(-t/τ)u(t)",
        xlabel="时间 (s)",
        save_name="02_rc_impulse_response.png",
        show=True
    )

    vis.plot_time_domain(
        t, signals_step,
        title="一阶系统阶跃响应 s(t) = [1 - e^(-t/τ)]u(t)",
        xlabel="时间 (s)",
        save_name="02_rc_step_response.png",
        show=True
    )

    print("\n✓ 一阶系统特点: 无振荡，单调上升/下降")
    print("✓ 时间常数 τ: 达到稳态值的 63.2% 所需时间")


def example_second_order_system():
    """演示二阶系统"""
    print("\n" + "=" * 70)
    print("示例 2.2: 二阶 Butterworth 低通滤波器")
    print("=" * 70)

    # 设计参数
    order = 2
    fc = 10.0  # Hz

    print(f"\n设计参数:")
    print(f"  滤波器类型: Butterworth（最平坦响应）")
    print(f"  阶数: {order}")
    print(f"  截止频率: {fc} Hz")

    # 设计滤波器
    lpf = FilterDesigner.butterworth_lowpass(order=order, cutoff_freq=fc)

    print(f"\n系统函数:")
    print(f"  分子: {lpf.num}")
    print(f"  分母: {lpf.den}")

    # 极点分析
    poles = lpf.poles()
    print(f"\n极点:")
    for i, p in enumerate(poles):
        print(f"  s{i+1} = {p.real:.2f} + {p.imag:.2f}j")

    # 稳定性分析
    stability_info = LaplaceAnalyzer.analyze_stability(poles)

    print(f"\n稳定性分析:")
    print(f"  系统状态: {stability_info['stability']}")
    print(f"  主导极点: {stability_info['dominant_pole']}")

    if 'natural_freq' in stability_info:
        print(f"  自然频率 ωn: {stability_info['natural_freq']:.2f} rad/s")
        print(f"  阻尼比 ζ: {stability_info['damping_ratio']:.3f}")
        print(f"  阻尼振荡频率 ωd: {stability_info['damped_freq']:.2f} rad/s")

    # 可视化
    vis = SignalVisualizer()

    vis.plot_bode(
        lpf,
        freq_range=(0.1, 100),
        title=f"二阶 Butterworth 低通滤波器 Bode 图 (fc={fc}Hz)",
        save_name="02_butterworth_bode.png",
        show=True
    )

    vis.plot_pole_zero(
        lpf,
        title="二阶 Butterworth 滤波器极零点分布",
        save_name="02_butterworth_pole_zero.png",
        show=True
    )

    # 阶跃响应
    t = np.linspace(0, 1, 1000)
    step_resp = lpf.step_response(t)

    vis.plot_time_domain(
        t, {'阶跃响应': step_resp},
        title="二阶 Butterworth 滤波器阶跃响应",
        save_name="02_butterworth_step.png",
        show=True
    )

    print("\n✓ Butterworth 特点: 通带内幅频响应最平坦")
    print("✓ 二阶系统: 可能有振荡（取决于阻尼比）")


def example_filter_comparison():
    """演示不同滤波器对比"""
    print("\n" + "=" * 70)
    print("示例 2.3: 不同类型滤波器对比")
    print("=" * 70)

    fc = 10.0  # Hz
    order = 3

    # 设计不同类型的滤波器
    butter = FilterDesigner.butterworth_lowpass(order, fc)
    cheby = FilterDesigner.chebyshev_lowpass(order, fc, ripple_db=0.5)

    print(f"\n对比参数:")
    print(f"  截止频率: {fc} Hz")
    print(f"  滤波器阶数: {order}")

    # 计算频率响应
    freqs = np.logspace(-1, 2, 1000)

    mag_butter, _ = butter.frequency_response(freqs)
    mag_cheby, _ = cheby.frequency_response(freqs)

    # 转换为 dB
    mag_butter_db = 20 * np.log10(mag_butter + 1e-10)
    mag_cheby_db = 20 * np.log10(mag_cheby + 1e-10)

    # 绘制对比图
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # 线性坐标
    ax1.plot(freqs, mag_butter, 'b-', label='Butterworth', linewidth=2)
    ax1.plot(freqs, mag_cheby, 'r--', label='Chebyshev I', linewidth=2)
    ax1.axvline(fc, color='k', linestyle=':', label=f'fc={fc}Hz')
    ax1.axhline(1/np.sqrt(2), color='g', linestyle=':', label='-3dB')
    ax1.set_xlabel('频率 (Hz)', fontsize=12)
    ax1.set_ylabel('幅度', fontsize=12)
    ax1.set_title('幅频响应对比（线性）', fontsize=14)
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    ax1.set_xlim(0, 50)

    # 对数坐标
    ax2.semilogx(freqs, mag_butter_db, 'b-', label='Butterworth', linewidth=2)
    ax2.semilogx(freqs, mag_cheby_db, 'r--', label='Chebyshev I', linewidth=2)
    ax2.axvline(fc, color='k', linestyle=':', label=f'fc={fc}Hz')
    ax2.axhline(-3, color='g', linestyle=':', label='-3dB')
    ax2.set_xlabel('频率 (Hz)', fontsize=12)
    ax2.set_ylabel('幅度 (dB)', fontsize=12)
    ax2.set_title('幅频响应对比（对数）', fontsize=14)
    ax2.grid(True, which='both', alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig('outputs/02_filter_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("\n✓ Butterworth: 通带最平坦，但过渡带较缓")
    print("✓ Chebyshev I: 通带有纹波，但过渡带更陡峭")
    print("✓ 选择准则: 根据应用需求权衡平坦性和选择性")


def example_system_properties():
    """演示系统性质验证"""
    print("\n" + "=" * 70)
    print("示例 2.4: LTI 系统性质验证")
    print("=" * 70)

    # 创建测试系统
    lpf = FilterDesigner.butterworth_lowpass(order=2, cutoff_freq=5.0)

    # 生成测试信号
    from modules.signal_generation import SignalGenerator
    gen = SignalGenerator(fs=1000)
    t = gen.time_vector(duration=2.0)

    x1 = gen.sinusoid(t, freq=2.0, amplitude=1.0)
    x2 = gen.sinusoid(t, freq=3.0, amplitude=0.5)

    # 1. 线性性质: H[a·x1 + b·x2] = a·H[x1] + b·H[x2]
    from modules.time_domain import TimeDomainAnalyzer

    y1 = TimeDomainAnalyzer.lsim(lpf, x1, t)
    y2 = TimeDomainAnalyzer.lsim(lpf, x2, t)

    a, b = 2.0, 3.0
    y_combined = TimeDomainAnalyzer.lsim(lpf, a * x1 + b * x2, t)
    y_linear = a * y1 + b * y2

    error = np.max(np.abs(y_combined - y_linear))

    print(f"\n线性性质验证:")
    print(f"  输入: x(t) = {a}·x1(t) + {b}·x2(t)")
    print(f"  左侧: H[{a}·x1 + {b}·x2]")
    print(f"  右侧: {a}·H[x1] + {b}·H[x2]")
    print(f"  误差: {error:.2e}")
    print(f"  结论: {'✓ 满足线性性质' if error < 1e-6 else '✗ 不满足'}")

    # 2. 时不变性质: y(t - t0) = H[x(t - t0)]
    t0 = 0.5
    x_shifted = np.interp(t, t + t0, x1, left=0, right=0)
    y_shifted = TimeDomainAnalyzer.lsim(lpf, x_shifted, t)

    y_original = TimeDomainAnalyzer.lsim(lpf, x1, t)
    y_time_shifted = np.interp(t, t + t0, y_original, left=0, right=0)

    error_ti = np.max(np.abs(y_shifted - y_time_shifted))

    print(f"\n时不变性质验证:")
    print(f"  输入时移: x(t - {t0})")
    print(f"  误差: {error_ti:.2e}")
    print(f"  结论: {'✓ 满足时不变性质' if error_ti < 1e-2 else '✗ 不满足'}")

    print("\n✓ LTI 系统满足线性和时不变性质")
    print("✓ 这两个性质使得系统分析变得可行")


def main():
    """运行所有示例"""
    print("\n")
    print("╔" + "═" * 68 + "╗")
    print("║" + " " * 17 + "示例 2: LTI 系统建模与特性分析" + " " * 17 + "║")
    print("╚" + "═" * 68 + "╝")

    example_first_order_system()
    example_second_order_system()
    example_filter_comparison()
    example_system_properties()

    print("\n" + "=" * 70)
    print("示例 2 完成！")
    print("=" * 70)
    print("\n📚 知识回顾:")
    print("  1. 系统函数 H(s): 微分方程的拉普拉斯变换")
    print("  2. 极点与稳定性: Re(极点) < 0 → 稳定")
    print("  3. 滤波器设计: Butterworth, Chebyshev")
    print("  4. LTI 性质: 线性 + 时不变")
    print("\n➡️  下一步: 运行 03_convolution.py 学习卷积与时域分析")
    print()


if __name__ == "__main__":
    main()
