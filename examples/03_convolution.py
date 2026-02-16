"""
示例 3: 卷积与时域分析

学习目标:
1. 理解卷积积分的物理意义
2. 掌握卷积运算: y(t) = x(t) * h(t)
3. 计算零状态响应、零输入响应、全响应
4. 分析系统时域性能指标

知识点:
- 卷积积分: y(t) = ∫x(τ)h(t-τ)dτ
- 零状态响应 (ZSR): 初始条件为零
- 零输入响应 (ZIR): 输入为零
- 全响应 = ZIR + ZSR
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
from modules.signal_generation import SignalGenerator
from modules.system_modeling import FilterDesigner
from modules.time_domain import TimeDomainAnalyzer, PerformanceMetrics
from modules.visualization import SignalVisualizer


def example_convolution_basics():
    """演示卷积基础"""
    print("=" * 70)
    print("示例 3.1: 卷积积分的图形理解")
    print("=" * 70)

    gen = SignalGenerator(fs=1000)
    vis = SignalVisualizer()

    # 输入: 矩形脉冲
    t_x = gen.time_vector(duration=1.0)
    x = gen.rectangular_pulse(t_x, t1=0.1, t2=0.4, amplitude=1.0)

    # 冲激响应: 指数衰减
    t_h = gen.time_vector(duration=1.0)
    h = gen.exponential(t_h, alpha=-5.0) * gen.unit_step(t_h)

    print("\n输入信号 x(t): 矩形脉冲 [0.1s, 0.4s]")
    print("冲激响应 h(t): e^(-5t)·u(t)")

    # 计算卷积
    t_y, y = TimeDomainAnalyzer.convolution(x, h, t_x, t_h)

    print(f"\n卷积运算:")
    print(f"  输入长度: {len(x)} 个采样点")
    print(f"  冲激响应长度: {len(h)} 个采样点")
    print(f"  输出长度: {len(y)} 个采样点")

    # 可视化
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))

    # 输入信号
    axes[0].plot(t_x, x, 'b-', linewidth=2)
    axes[0].set_ylabel('x(t)', fontsize=12)
    axes[0].set_title('输入信号（矩形脉冲）', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim(0, 1)

    # 冲激响应
    axes[1].plot(t_h, h, 'g-', linewidth=2)
    axes[1].set_ylabel('h(t)', fontsize=12)
    axes[1].set_title('系统冲激响应（指数衰减）', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim(0, 1)

    # 卷积输出
    axes[2].plot(t_y, y, 'r-', linewidth=2)
    axes[2].set_xlabel('时间 (s)', fontsize=12)
    axes[2].set_ylabel('y(t)', fontsize=12)
    axes[2].set_title('输出信号 y(t) = x(t) * h(t)（卷积）', fontsize=14, fontweight='bold')
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('outputs/03_convolution_basic.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("\n✓ 卷积物理意义: 系统对每个瞬时输入的响应叠加")
    print("✓ 输出时长 = 输入时长 + 冲激响应时长 - 1")


def example_zero_state_response():
    """演示零状态响应"""
    print("\n" + "=" * 70)
    print("示例 3.2: 零状态响应（卷积法 vs 微分方程法）")
    print("=" * 70)

    # 创建二阶系统
    lpf = FilterDesigner.butterworth_lowpass(order=2, cutoff_freq=5.0)

    # 生成输入信号
    gen = SignalGenerator(fs=1000)
    t = gen.time_vector(duration=3.0)
    x = gen.rectangular_pulse(t, t1=0.5, t2=1.5, amplitude=1.0)

    # 方法1: 卷积法
    h = lpf.impulse_response(t)
    t_conv, y_conv = TimeDomainAnalyzer.convolution(x, h, t, t)

    # 方法2: 微分方程法（lsim）
    y_lsim = TimeDomainAnalyzer.zero_state_response(lpf, x, t)

    print("\n两种计算方法对比:")
    print("  方法1: 卷积积分 y(t) = x(t) * h(t)")
    print("  方法2: 求解微分方程（零初始条件）")

    # 对齐长度进行比较
    min_len = min(len(y_lsim), len(y_conv))
    error = np.max(np.abs(y_lsim[:min_len] - y_conv[:min_len]))

    print(f"\n计算误差: {error:.2e}")
    print(f"结论: {'✓ 两种方法等价' if error < 1e-3 else '存在数值误差'}")

    # 可视化
    vis = SignalVisualizer()

    signals = {
        '输入 x(t)': x,
        '冲激响应 h(t)': h,
        '零状态响应（lsim）': y_lsim,
    }

    vis.plot_time_domain(
        t, signals,
        title="零状态响应计算",
        save_name="03_zero_state_response.png",
        show=True
    )

    print("\n✓ 零状态响应: 系统初始状态为零时的输出")
    print("✓ 卷积法与微分方程法结果一致（理论等价）")


def example_zero_input_response():
    """演示零输入响应"""
    print("\n" + "=" * 70)
    print("示例 3.3: 零输入响应（自由响应）")
    print("=" * 70)

    # 二阶欠阻尼系统
    lpf = FilterDesigner.second_order_lowpass(natural_freq=5.0, damping_ratio=0.3)

    gen = SignalGenerator(fs=1000)
    t = gen.time_vector(duration=2.0)

    # 设置初始条件 [y(0), y'(0)]
    initial_conditions = [1.0, 0.0]  # y(0)=1, y'(0)=0

    print(f"\n系统参数:")
    print(f"  自然频率 fn = 5 Hz")
    print(f"  阻尼比 ζ = 0.3（欠阻尼）")

    print(f"\n初始条件:")
    print(f"  y(0) = {initial_conditions[0]}")
    print(f"  y'(0) = {initial_conditions[1]}")

    # 计算零输入响应
    y_zi = TimeDomainAnalyzer.zero_input_response(lpf, t, initial_conditions)

    # 可视化
    vis = SignalVisualizer()

    signals = {
        '零输入响应 y_zi(t)': y_zi,
    }

    vis.plot_time_domain(
        t, signals,
        title="零输入响应（欠阻尼振荡衰减）",
        save_name="03_zero_input_response.png",
        show=True
    )

    print("\n✓ 零输入响应: 输入为零，仅由初始条件引起")
    print("✓ 欠阻尼系统: 振荡衰减至零")
    print("✓ 物理意义: 系统的自由振动")


def example_total_response():
    """演示全响应"""
    print("\n" + "=" * 70)
    print("示例 3.4: 全响应 = 零输入响应 + 零状态响应")
    print("=" * 70)

    # 创建系统
    lpf = FilterDesigner.second_order_lowpass(natural_freq=5.0, damping_ratio=0.5)

    # 输入信号
    gen = SignalGenerator(fs=1000)
    t = gen.time_vector(duration=3.0)
    x = gen.unit_step(t, t0=0.5)  # 阶跃输入

    # 初始条件
    initial_conditions = [0.5, -1.0]

    print(f"\n测试条件:")
    print(f"  输入: u(t - 0.5) 阶跃信号")
    print(f"  初始条件: y(0) = {initial_conditions[0]}, y'(0) = {initial_conditions[1]}")

    # 计算全响应
    y_total, y_zi, y_zs = TimeDomainAnalyzer.total_response(
        lpf, x, t, initial_conditions
    )

    # 验证叠加性
    y_sum = y_zi + y_zs
    error = np.max(np.abs(y_total - y_sum))

    print(f"\n叠加性验证:")
    print(f"  全响应 = 零输入响应 + 零状态响应")
    print(f"  误差: {error:.2e}")
    print(f"  结论: {'✓ 满足叠加性' if error < 1e-6 else '✗ 不满足'}")

    # 可视化
    vis = SignalVisualizer()

    signals = {
        '零输入响应 y_zi(t)': y_zi,
        '零状态响应 y_zs(t)': y_zs,
        '全响应 y(t)': y_total,
    }

    vis.plot_time_domain(
        t, signals,
        title="全响应分解",
        save_name="03_total_response.png",
        show=True
    )

    print("\n✓ 全响应 = ZIR + ZSR（叠加原理）")
    print("✓ ZIR: 由初始条件引起")
    print("✓ ZSR: 由输入引起（零初始条件）")


def example_performance_metrics():
    """演示时域性能指标"""
    print("\n" + "=" * 70)
    print("示例 3.5: 时域性能指标分析")
    print("=" * 70)

    # 测试不同阻尼比的系统
    damping_ratios = [0.2, 0.5, 0.7, 1.0]
    colors = ['r', 'g', 'b', 'k']

    gen = SignalGenerator(fs=1000)
    t = gen.time_vector(duration=2.0)

    plt.figure(figsize=(14, 8))

    print("\n系统阶跃响应性能指标:")
    print("-" * 70)

    for zeta, color in zip(damping_ratios, colors):
        # 创建系统
        sys = FilterDesigner.second_order_lowpass(natural_freq=5.0, damping_ratio=zeta)

        # 计算阶跃响应
        step_resp = sys.step_response(t)

        # 计算性能指标
        try:
            tr = PerformanceMetrics.rise_time(t, step_resp)
            ts = PerformanceMetrics.settling_time(t, step_resp)
            overshoot = PerformanceMetrics.overshoot(step_resp)

            print(f"\nζ = {zeta}:")
            print(f"  上升时间 tr = {tr:.3f} s")
            print(f"  调节时间 ts = {ts:.3f} s")
            print(f"  超调量 Mp = {overshoot:.1f} %")
        except:
            print(f"\nζ = {zeta}: 无法计算（过阻尼或临界阻尼）")

        # 绘制
        label = f'ζ={zeta}, Mp={overshoot:.1f}%' if zeta < 1 else f'ζ={zeta}'
        plt.plot(t, step_resp, color=color, linewidth=2, label=label)

    plt.axhline(y=1.0, color='gray', linestyle='--', label='稳态值')
    plt.axhline(y=1.02, color='gray', linestyle=':', alpha=0.5)
    plt.axhline(y=0.98, color='gray', linestyle=':', alpha=0.5, label='±2% 误差带')

    plt.xlabel('时间 (s)', fontsize=12)
    plt.ylabel('输出', fontsize=12)
    plt.title('不同阻尼比的阶跃响应对比', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig('outputs/03_performance_metrics.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("\n" + "-" * 70)
    print("\n✓ 上升时间 tr: 从 10% 上升到 90% 稳态值")
    print("✓ 调节时间 ts: 进入 ±2% 误差带")
    print("✓ 超调量 Mp: (峰值 - 稳态值) / 稳态值 × 100%")
    print("✓ 阻尼比越小 → 振荡越明显，超调越大")


def main():
    """运行所有示例"""
    print("\n")
    print("╔" + "═" * 68 + "╗")
    print("║" + " " * 21 + "示例 3: 卷积与时域分析" + " " * 21 + "║")
    print("╚" + "═" * 68 + "╝")

    example_convolution_basics()
    example_zero_state_response()
    example_zero_input_response()
    example_total_response()
    example_performance_metrics()

    print("\n" + "=" * 70)
    print("示例 3 完成！")
    print("=" * 70)
    print("\n📚 知识回顾:")
    print("  1. 卷积: y(t) = x(t) * h(t)")
    print("  2. 零状态响应: 初始条件为零")
    print("  3. 零输入响应: 输入为零")
    print("  4. 全响应 = ZIR + ZSR")
    print("  5. 性能指标: tr, ts, Mp")
    print("\n➡️  下一步: 运行 04_fourier_analysis.py 学习频域分析")
    print()


if __name__ == "__main__":
    main()
