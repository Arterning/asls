"""
示例 5: 拉普拉斯变换与系统分析

学习目标:
1. 理解拉普拉斯变换与傅里叶变换的关系
2. 掌握系统函数 H(s) 的极点零点分析
3. 理解极点位置与系统特性的关系
4. 掌握稳定性判据

知识点:
- 拉普拉斯变换: X(s) = ∫x(t)e^(-st)dt, s = σ + jω
- 系统函数: H(s) = Y(s)/X(s) = N(s)/D(s)
- 极点: D(s) = 0 的根
- 稳定性: Re(极点) < 0
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
from modules.system_modeling import FilterDesigner, LTISystem
from modules.frequency_domain import LaplaceAnalyzer
from modules.visualization import SignalVisualizer
from modules.signal_generation import SignalGenerator


def example_pole_location_and_response():
    """演示极点位置与系统响应的关系"""
    print("=" * 70)
    print("示例 5.1: 极点位置与时域响应")
    print("=" * 70)

    vis = SignalVisualizer()
    gen = SignalGenerator(fs=1000)
    t = gen.time_vector(duration=3.0)

    # 情况1: 实极点（左半平面）
    print("\n情况1: 实极点 s = -2")
    sys1 = LTISystem([1], [1, 2])  # H(s) = 1/(s+2)
    h1 = sys1.impulse_response(t)

    # 情况2: 复极点（欠阻尼）
    print("情况2: 复共轭极点 s = -1±2j")
    sys2 = LTISystem([1], [1, 2, 5])  # H(s) = 1/(s² + 2s + 5)
    h2 = sys2.impulse_response(t)

    # 情况3: 极点接近虚轴（弱阻尼）
    print("情况3: 复共轭极点 s = -0.5±3j（弱阻尼）")
    sys3 = LTISystem([1], [1, 1, 9.25])
    h3 = sys3.impulse_response(t)

    # 可视化冲激响应
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].plot(t, h1, 'b-', linewidth=2)
    axes[0].set_title('实极点 → 单调衰减', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('时间 (s)')
    axes[0].set_ylabel('h(t)')
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, h2, 'g-', linewidth=2)
    axes[1].set_title('复极点 → 阻尼振荡', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('时间 (s)')
    axes[1].set_ylabel('h(t)')
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(t, h3, 'r-', linewidth=2)
    axes[2].set_title('弱阻尼 → 持续振荡', fontsize=12, fontweight='bold')
    axes[2].set_xlabel('时间 (s)')
    axes[2].set_ylabel('h(t)')
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('outputs/05_pole_location_response.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 绘制极点图
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for ax, sys, title in zip(axes, [sys1, sys2, sys3],
                               ['实极点', '复共轭极点', '弱阻尼复极点']):
        poles = sys.poles()

        ax.plot(np.real(poles), np.imag(poles), 'rx',
               markersize=12, markeredgewidth=2)
        ax.axvline(0, color='k', linestyle='--', linewidth=1)
        ax.axhline(0, color='k', linestyle='--', linewidth=1)

        # 稳定区域
        ylim = ax.get_ylim()
        ax.axvspan(-5, 0, alpha=0.1, color='green', label='稳定区域')

        ax.set_xlabel('实部 σ')
        ax.set_ylabel('虚部 jω')
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.axis('equal')
        ax.set_xlim(-5, 2)
        ax.legend()

    plt.tight_layout()
    plt.savefig('outputs/05_pole_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("\n✓ 实极点 (实轴上): 单调衰减/增长")
    print("✓ 复共轭极点: 振荡衰减/增长")
    print("✓ 极点越靠近虚轴 → 衰减越慢/振荡越持久")


def example_stability_analysis():
    """演示稳定性分析"""
    print("\n" + "=" * 70)
    print("示例 5.2: 系统稳定性判断")
    print("=" * 70)

    # 测试不同的系统
    test_systems = [
        ("稳定系统", LTISystem([1], [1, 3, 2])),  # s² + 3s + 2
        ("临界稳定", LTISystem([1], [1, 0, 4])),  # s² + 4 (极点在虚轴)
        ("不稳定系统", LTISystem([1], [1, -2, 1])),  # s² - 2s + 1
    ]

    print("\n" + "-" * 70)

    for name, sys in test_systems:
        print(f"\n{name}:")
        print(f"  分母多项式: {sys.den}")

        poles = sys.poles()
        print(f"  极点:")
        for i, p in enumerate(poles):
            print(f"    s{i+1} = {p.real:.2f} + {p.imag:.2f}j")

        is_stable = sys.is_stable()
        print(f"  稳定性: {'✓ 稳定' if is_stable else '✗ 不稳定/临界稳定'}")

        # 详细分析
        analysis = LaplaceAnalyzer.analyze_stability(poles)
        print(f"  判据: {analysis['stability']}")

        if 'damping_ratio' in analysis:
            print(f"  阻尼比 ζ = {analysis['damping_ratio']:.3f}")

    print("\n" + "-" * 70)

    print("\n✓ 稳定性判据: 所有极点 Re(s) < 0")
    print("✓ 极点在右半平面 → 不稳定（响应发散）")
    print("✓ 极点在虚轴上 → 临界稳定（等幅振荡）")


def example_s_plane_visualization():
    """演示 s 平面可视化"""
    print("\n" + "=" * 70)
    print("示例 5.3: s 平面与系统特性")
    print("=" * 70)

    # 创建不同特性的系统
    systems = {
        '过阻尼 (ζ>1)': FilterDesigner.second_order_lowpass(5.0, damping_ratio=1.5),
        '临界阻尼 (ζ=1)': FilterDesigner.second_order_lowpass(5.0, damping_ratio=1.0),
        '欠阻尼 (ζ<1)': FilterDesigner.second_order_lowpass(5.0, damping_ratio=0.3),
    }

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for ax, (name, sys) in zip(axes, systems.items()):
        poles = sys.poles()

        # 绘制极点
        ax.plot(np.real(poles), np.imag(poles), 'rx',
               markersize=15, markeredgewidth=3, label='极点')

        # 绘制坐标轴
        ax.axhline(0, color='k', linewidth=1)
        ax.axvline(0, color='k', linewidth=2, label='虚轴')

        # 稳定区域
        ax.axvspan(-20, 0, alpha=0.15, color='green', label='稳定区域')

        # 等阻尼比线（对于欠阻尼）
        if '欠阻尼' in name:
            zeta = 0.3
            theta = np.arccos(zeta)
            sigma = np.linspace(-20, 0, 100)
            omega = -sigma * np.tan(theta)
            ax.plot(sigma, omega, 'b--', alpha=0.5, label=f'ζ={zeta}线')
            ax.plot(sigma, -omega, 'b--', alpha=0.5)

        ax.set_xlabel('实部 σ (衰减率)', fontsize=11)
        ax.set_ylabel('虚部 jω (振荡频率)', fontsize=11)
        ax.set_title(name, fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
        ax.set_xlim(-20, 5)
        ax.set_ylim(-20, 20)

        # 标注极点值
        for p in poles:
            ax.annotate(f'{p.real:.1f}{p.imag:+.1f}j',
                       xy=(p.real, p.imag),
                       xytext=(10, 10), textcoords='offset points',
                       fontsize=9, bbox=dict(boxstyle='round,pad=0.3',
                       facecolor='yellow', alpha=0.5))

    plt.tight_layout()
    plt.savefig('outputs/05_s_plane.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("\n✓ s 平面（复频域）: 横轴 = 衰减，纵轴 = 振荡")
    print("✓ 过阻尼: 两个实极点")
    print("✓ 临界阻尼: 两个重极点")
    print("✓ 欠阻尼: 一对复共轭极点")


def example_partial_fraction():
    """演示部分分式展开"""
    print("\n" + "=" * 70)
    print("示例 5.4: 部分分式展开（求逆变换）")
    print("=" * 70)

    # 系统函数
    sys = LTISystem([1, 2], [1, 5, 6])  # H(s) = (s+2)/(s² + 5s + 6)

    print("\n系统函数:")
    print(f"  H(s) = (s + 2) / (s² + 5s + 6)")
    print(f"       = (s + 2) / [(s + 2)(s + 3)]")
    print(f"       = 1 / (s + 3)")

    # 部分分式展开
    residues, poles, direct = LaplaceAnalyzer.partial_fraction_expansion(
        sys.num, sys.den
    )

    print(f"\n部分分式展开:")
    print(f"  H(s) = ", end="")

    for i, (r, p) in enumerate(zip(residues, poles)):
        if i > 0:
            print(" + ", end="")
        print(f"{r:.3f}/(s - ({p:.3f}))", end="")

    if len(direct) > 0 and direct[0] != 0:
        print(f" + {direct[0]:.3f}", end="")

    print()

    print(f"\n逆拉普拉斯变换:")
    print(f"  h(t) = ", end="")
    for i, (r, p) in enumerate(zip(residues, poles)):
        if i > 0:
            print(" + ", end="")
        print(f"{r:.3f}·e^({p:.3f}t)", end="")
    print(" ·u(t)")

    # 验证：计算冲激响应
    gen = SignalGenerator(fs=1000)
    t = gen.time_vector(duration=2.0)
    h_computed = sys.impulse_response(t)

    # 理论冲激响应
    h_theory = np.zeros_like(t)
    for r, p in zip(residues, poles):
        h_theory += np.real(r * np.exp(p * t))

    error = np.max(np.abs(h_computed - h_theory))

    print(f"\n验证（与冲激响应对比）:")
    print(f"  最大误差: {error:.2e}")
    print(f"  结论: {'✓ 一致' if error < 1e-3 else '存在误差'}")

    print("\n✓ 部分分式展开: 将复杂 H(s) 分解为简单项")
    print("✓ 便于求逆拉普拉斯变换")


def example_frequency_response_from_poles():
    """演示从极点推导频率响应"""
    print("\n" + "=" * 70)
    print("示例 5.5: 极零点与频率响应的关系")
    print("=" * 70)

    # 二阶低通滤波器
    sys = FilterDesigner.butterworth_lowpass(order=2, cutoff_freq=10.0)

    poles = sys.poles()
    zeros = sys.zeros()

    print(f"\n系统特性:")
    print(f"  类型: 2阶 Butterworth 低通")
    print(f"  极点: {poles}")
    print(f"  零点: {zeros if len(zeros) > 0 else '无'}")

    # 在 s = jω 上计算 H(s)
    freqs = np.logspace(-1, 2, 1000)
    omega = 2 * np.pi * freqs
    s = 1j * omega

    # 方法1: 直接从极零点计算
    H_from_poles = np.ones_like(s, dtype=complex)

    # 分子（零点贡献）
    for z in zeros:
        H_from_poles *= (s - z)

    # 分母（极点贡献）
    for p in poles:
        H_from_poles /= (s - p)

    # 归一化
    H_from_poles *= sys.num[-1] / sys.den[-1]

    # 方法2: 使用 scipy
    mag_scipy, _ = sys.frequency_response(freqs)

    # 对比
    mag_from_poles = np.abs(H_from_poles)
    error = np.max(np.abs(mag_scipy - mag_from_poles))

    print(f"\n频率响应计算对比:")
    print(f"  从极零点直接计算")
    print(f"  从系统函数计算（scipy）")
    print(f"  最大误差: {error:.2e}")

    # 可视化
    vis = SignalVisualizer()
    vis.plot_bode(sys, title="从极零点推导频率响应",
                 save_name="05_freq_from_poles.png")

    print("\n✓ H(jω) 可从极零点直接计算")
    print("✓ |H(jω)| 由极零点到 jω 的距离决定")
    print("✓ ∠H(jω) 由极零点到 jω 的角度决定")


def main():
    """运行所有示例"""
    print("\n")
    print("╔" + "═" * 68 + "╗")
    print("║" + " " * 18 + "示例 5: 拉普拉斯变换与系统分析" + " " * 17 + "║")
    print("╚" + "═" * 68 + "╝")

    example_pole_location_and_response()
    example_stability_analysis()
    example_s_plane_visualization()
    example_partial_fraction()
    example_frequency_response_from_poles()

    print("\n" + "=" * 70)
    print("示例 5 完成！")
    print("=" * 70)
    print("\n📚 知识回顾:")
    print("  1. 拉普拉斯变换: s = σ + jω")
    print("  2. 极点位置决定时域特性")
    print("  3. 稳定性: Re(极点) < 0")
    print("  4. s 平面: 左半平面稳定")
    print("  5. 部分分式: 便于求逆变换")
    print("\n➡️  下一步: 运行最终项目 final_project/sensor_noise_filtering.py")
    print()


if __name__ == "__main__":
    main()
