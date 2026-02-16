"""
最终综合项目: 传感器信号噪声滤波

项目场景:
    某传感器采集的信号含有高频噪声干扰，需要设计低通滤波器
    将噪声滤除，同时保留有效的低频信号。

知识串联:
    1. 信号生成 → 模拟传感器采集信号（有效信号 + 噪声）
    2. 系统建模 → 设计 Butterworth 低通滤波器
    3. 时域分析 → 计算冲激响应、卷积求零状态响应
    4. 频域分析 → 傅里叶变换观察滤波效果
    5. 稳定性验证 → 分析极点位置

项目流程:
    ┌─────────────┐
    │ 1. 信号生成  │ → 模拟传感器信号（2Hz + 50Hz噪声）
    └─────────────┘
           ↓
    ┌─────────────┐
    │ 2. 滤波器设计│ → 4阶 Butterworth (截止频率 10Hz)
    └─────────────┘
           ↓
    ┌─────────────┐
    │ 3. 时域滤波  │ → 卷积: y(t) = x(t) * h(t)
    └─────────────┘
           ↓
    ┌─────────────┐
    │ 4. 频域分析  │ → 对比滤波前后频谱
    └─────────────┘
           ↓
    ┌─────────────┐
    │ 5. 性能评估  │ → SNR改善、波形对比
    └─────────────┘
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
from modules.signal_generation import SignalGenerator
from modules.system_modeling import FilterDesigner
from modules.time_domain import TimeDomainAnalyzer
from modules.frequency_domain import FrequencyDomainAnalyzer, compute_snr
from modules.visualization import SignalVisualizer


class SensorNoiseFilter:
    """传感器噪声滤波器（完整流程）"""

    def __init__(self):
        self.gen = SignalGenerator(fs=1000)
        self.vis = SignalVisualizer(output_dir="outputs")

        # 项目参数
        self.signal_freq = 2.0      # 有效信号频率 (Hz)
        self.noise_freq = 50.0      # 噪声频率 (Hz)
        self.cutoff_freq = 10.0     # 滤波器截止频率 (Hz)
        self.filter_order = 4       # 滤波器阶数
        self.duration = 3.0         # 信号时长 (s)
        self.snr_db = 5.0          # 初始信噪比 (dB)

        print("\n" + "=" * 80)
        print(" " * 25 + "传感器信号噪声滤波项目")
        print("=" * 80)
        print(f"\n项目参数配置:")
        print(f"  有效信号频率: {self.signal_freq} Hz（低频，需保留）")
        print(f"  噪声频率: {self.noise_freq} Hz（高频，需滤除）")
        print(f"  初始 SNR: {self.snr_db} dB")
        print(f"  滤波器类型: {self.filter_order}阶 Butterworth 低通")
        print(f"  截止频率: {self.cutoff_freq} Hz")

    def step1_generate_signal(self):
        """步骤1: 信号生成"""
        print("\n" + "-" * 80)
        print("步骤 1: 信号生成（模拟传感器采集）")
        print("-" * 80)

        # 生成时间向量
        self.t = self.gen.time_vector(duration=self.duration)

        # 生成传感器信号（有效信号 + 噪声）
        self.signal_clean, self.noise, self.signal_noisy = \
            self.gen.simulate_sensor_signal(
                self.t,
                base_freq=self.signal_freq,
                noise_freq=self.noise_freq,
                snr_db=self.snr_db
            )

        # 计算实际信噪比
        self.snr_before = compute_snr(self.signal_clean,
                                      self.signal_noisy - self.signal_clean)

        print(f"\n✓ 信号生成完成:")
        print(f"  采样点数: {len(self.t)}")
        print(f"  采样率: {self.gen.fs} Hz")
        print(f"  信号时长: {self.duration} s")
        print(f"  实际 SNR: {self.snr_before:.2f} dB")

        # 可视化
        signals = {
            '纯净信号 (2Hz)': self.signal_clean,
            '高频噪声 (50Hz)': self.noise * 2,  # 放大显示
            '含噪声信号': self.signal_noisy,
        }

        self.vis.plot_time_domain(
            self.t, signals,
            title="步骤1: 传感器信号模拟",
            save_name="final_01_signal_generation.png",
            show=True
        )

    def step2_design_filter(self):
        """步骤2: 滤波器设计"""
        print("\n" + "-" * 80)
        print("步骤 2: 低通滤波器设计")
        print("-" * 80)

        # 设计 Butterworth 低通滤波器
        self.lpf = FilterDesigner.butterworth_lowpass(
            order=self.filter_order,
            cutoff_freq=self.cutoff_freq
        )

        print(f"\n✓ 滤波器设计完成:")
        print(f"  类型: Butterworth（最大平坦）")
        print(f"  阶数: {self.filter_order}")
        print(f"  截止频率: {self.cutoff_freq} Hz")

        # 系统函数
        print(f"\n系统函数 H(s):")
        print(f"  分子: {self.lpf.num}")
        print(f"  分母: {self.lpf.den}")

        # 极点分析
        poles = self.lpf.poles()
        print(f"\n极点分析:")
        for i, p in enumerate(poles):
            print(f"  s{i+1} = {p.real:.4f} + {p.imag:.4f}j")

        # 稳定性
        is_stable = self.lpf.is_stable()
        print(f"\n稳定性: {'✓ 稳定' if is_stable else '✗ 不稳定'}")

        # 可视化 Bode 图
        self.vis.plot_bode(
            self.lpf,
            freq_range=(0.1, 100),
            title="步骤2: 滤波器频率响应（Bode图）",
            save_name="final_02_filter_bode.png",
            show=True
        )

        # 极零点图
        self.vis.plot_pole_zero(
            self.lpf,
            title="步骤2: 滤波器极零点分布",
            save_name="final_02_filter_poles.png",
            show=True
        )

    def step3_time_domain_filtering(self):
        """步骤3: 时域滤波（卷积）"""
        print("\n" + "-" * 80)
        print("步骤 3: 时域滤波（卷积运算）")
        print("-" * 80)

        # 计算冲激响应
        self.h = self.lpf.impulse_response(self.t)

        print(f"\n✓ 冲激响应 h(t) 计算完成")

        # 零状态响应（卷积）
        self.y_filtered = TimeDomainAnalyzer.zero_state_response(
            self.lpf, self.signal_noisy, self.t
        )

        print(f"✓ 零状态响应 y(t) = x(t) * h(t) 计算完成")

        # 可视化冲激响应
        self.vis.plot_time_domain(
            self.t, {'h(t) - 冲激响应': self.h},
            title="步骤3: 系统冲激响应",
            save_name="final_03_impulse_response.png",
            show=True
        )

        # 滤波前后对比（时域）
        comparison = {
            '含噪声信号': self.signal_noisy,
            '滤波后信号': self.y_filtered,
            '理想信号': self.signal_clean,
        }

        self.vis.plot_time_domain(
            self.t, comparison,
            title="步骤3: 时域滤波效果",
            save_name="final_03_time_filtering.png",
            show=True
        )

    def step4_frequency_domain_analysis(self):
        """步骤4: 频域分析"""
        print("\n" + "-" * 80)
        print("步骤 4: 频域分析（傅里叶变换）")
        print("-" * 80)

        # 计算频谱
        freqs_x, X = FrequencyDomainAnalyzer.fourier_transform(
            self.signal_noisy, self.t)
        freqs_y, Y = FrequencyDomainAnalyzer.fourier_transform(
            self.y_filtered, self.t)

        print(f"\n✓ 傅里叶变换计算完成")
        print(f"  频率分辨率: {freqs_x[1] - freqs_x[0]:.3f} Hz")

        # 找到主要频率成分
        X_mag = np.abs(X)
        Y_mag = np.abs(Y)

        # 输入频谱峰值
        peaks_x = freqs_x[(X_mag > 0.1 * np.max(X_mag)) & (freqs_x < 60)]
        peaks_y = freqs_y[(Y_mag > 0.1 * np.max(Y_mag)) & (freqs_y < 60)]

        print(f"\n输入信号主要频率成分:")
        for f in peaks_x[:5]:
            print(f"  {f:.1f} Hz")

        print(f"\n输出信号主要频率成分:")
        for f in peaks_y[:5]:
            print(f"  {f:.1f} Hz")

        # 可视化频谱
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

        # 输入频谱
        ax1.plot(freqs_x, X_mag, 'b-', linewidth=1.5, label='输入频谱')
        ax1.axvline(self.signal_freq, color='g', linestyle='--',
                   label=f'有效信号 {self.signal_freq}Hz')
        ax1.axvline(self.noise_freq, color='r', linestyle='--',
                   label=f'噪声 {self.noise_freq}Hz')
        ax1.axvline(self.cutoff_freq, color='orange', linestyle=':',
                   linewidth=2, label=f'截止频率 {self.cutoff_freq}Hz')
        ax1.set_xlabel('频率 (Hz)', fontsize=12)
        ax1.set_ylabel('幅度', fontsize=12)
        ax1.set_title('滤波前频谱', fontsize=14, fontweight='bold')
        ax1.set_xlim(0, 70)
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        # 输出频谱
        ax2.plot(freqs_y, Y_mag, 'g-', linewidth=1.5, label='输出频谱')
        ax2.axvline(self.signal_freq, color='g', linestyle='--',
                   label=f'保留 {self.signal_freq}Hz')
        ax2.axvline(self.noise_freq, color='r', linestyle='--',
                   alpha=0.3, label=f'抑制 {self.noise_freq}Hz')
        ax2.axvline(self.cutoff_freq, color='orange', linestyle=':',
                   linewidth=2, label=f'截止 {self.cutoff_freq}Hz')
        ax2.set_xlabel('频率 (Hz)', fontsize=12)
        ax2.set_ylabel('幅度', fontsize=12)
        ax2.set_title('滤波后频谱', fontsize=14, fontweight='bold')
        ax2.set_xlim(0, 70)
        ax2.grid(True, alpha=0.3)
        ax2.legend()

        plt.tight_layout()
        plt.savefig('outputs/final_04_frequency_analysis.png',
                   dpi=300, bbox_inches='tight')
        plt.show()

        print(f"\n✓ 频域分析显示: 50Hz 噪声被显著抑制")

    def step5_performance_evaluation(self):
        """步骤5: 性能评估"""
        print("\n" + "-" * 80)
        print("步骤 5: 滤波性能评估")
        print("-" * 80)

        # 计算滤波后 SNR
        self.snr_after = compute_snr(
            self.signal_clean[:len(self.y_filtered)],
            self.y_filtered - self.signal_clean[:len(self.y_filtered)]
        )

        snr_improvement = self.snr_after - self.snr_before

        # 计算均方误差
        mse_before = np.mean((self.signal_noisy - self.signal_clean) ** 2)
        mse_after = np.mean(
            (self.y_filtered - self.signal_clean[:len(self.y_filtered)]) ** 2
        )

        # 计算相关系数
        correlation_before = np.corrcoef(
            self.signal_clean, self.signal_noisy
        )[0, 1]
        correlation_after = np.corrcoef(
            self.signal_clean[:len(self.y_filtered)], self.y_filtered
        )[0, 1]

        # 输出评估结果
        print(f"\n性能指标对比:")
        print(f"{'指标':<20} {'滤波前':<15} {'滤波后':<15} {'改善':<15}")
        print("-" * 65)
        print(f"{'信噪比 (SNR)':<20} {self.snr_before:<15.2f} "
              f"{self.snr_after:<15.2f} {snr_improvement:<15.2f} dB")
        print(f"{'均方误差 (MSE)':<20} {mse_before:<15.4f} "
              f"{mse_after:<15.4f} {(1-mse_after/mse_before)*100:<15.1f} %")
        print(f"{'相关系数':<20} {correlation_before:<15.4f} "
              f"{correlation_after:<15.4f}")
        print("-" * 65)

        print(f"\n✓ SNR 提升: {snr_improvement:.2f} dB")
        print(f"✓ 噪声抑制效果显著")

        # 综合对比图
        self.vis.plot_comparison(
            self.t,
            signal_before=self.signal_noisy,
            signal_after=self.y_filtered,
            title="步骤5: 滤波前后综合对比",
            label_before="滤波前（含噪声）",
            label_after="滤波后（噪声抑制）",
            save_name="final_05_comparison.png",
            show=True
        )

    def generate_comprehensive_report(self):
        """生成综合分析报告"""
        print("\n" + "-" * 80)
        print("生成综合分析图")
        print("-" * 80)

        self.vis.plot_comprehensive(
            self.t,
            x=self.signal_noisy,
            y=self.y_filtered,
            h=self.h,
            t_h=self.t,
            system=self.lpf,
            title="传感器噪声滤波 - 综合分析",
            save_name="final_comprehensive.png",
            show=True
        )

        print("\n✓ 综合分析图生成完成")

    def run(self):
        """运行完整流程"""
        print("\n开始执行项目流程...\n")

        # 执行各步骤
        self.step1_generate_signal()
        self.step2_design_filter()
        self.step3_time_domain_filtering()
        self.step4_frequency_domain_analysis()
        self.step5_performance_evaluation()
        self.generate_comprehensive_report()

        # 项目总结
        print("\n" + "=" * 80)
        print(" " * 30 + "项目完成总结")
        print("=" * 80)

        print("\n✅ 完成的任务:")
        print("  1. ✓ 信号生成 - 模拟传感器采集信号（有效信号 + 噪声）")
        print("  2. ✓ 系统建模 - 设计 Butterworth 低通滤波器")
        print("  3. ✓ 时域分析 - 计算冲激响应和卷积")
        print("  4. ✓ 频域分析 - 傅里叶变换观察频谱变化")
        print("  5. ✓ 性能评估 - 量化滤波效果")

        print("\n📊 关键结果:")
        print(f"  信噪比提升: {self.snr_after - self.snr_before:.2f} dB")
        print(f"  滤波前 SNR: {self.snr_before:.2f} dB")
        print(f"  滤波后 SNR: {self.snr_after:.2f} dB")
        print(f"  噪声频率抑制: 50Hz 成分显著降低")

        print("\n🎓 涉及的理论知识:")
        print("  • 信号与系统: 线性时不变系统、卷积定理")
        print("  • 傅里叶变换: 时域 ↔ 频域转换")
        print("  • 拉普拉斯变换: 系统函数、极点、稳定性")
        print("  • 滤波器设计: Butterworth 最大平坦响应")
        print("  • 频域滤波: Y(f) = H(f)·X(f)")

        print("\n💡 实际应用价值:")
        print("  • 传感器信号处理")
        print("  • 电源噪声滤除（50/60Hz 工频干扰）")
        print("  • 生物医学信号（心电、脑电）去噪")
        print("  • 通信系统信号调理")

        print("\n" + "=" * 80)
        print("所有图形已保存至 outputs/ 目录")
        print("=" * 80 + "\n")


def main():
    """主函数"""
    print("\n")
    print("╔" + "═" * 78 + "╗")
    print("║" + " " * 78 + "║")
    print("║" + " " * 20 + "最终综合项目: 传感器信号噪声滤波" + " " * 20 + "║")
    print("║" + " " * 78 + "║")
    print("║" + " " * 15 + "串联所有知识点的完整信号处理流程" + " " * 21 + "║")
    print("║" + " " * 78 + "║")
    print("╚" + "═" * 78 + "╝")

    # 创建并运行项目
    project = SensorNoiseFilter()
    project.run()

    print("\n🎉 恭喜！你已完成《信号与线性系统分析》教学项目的全部内容！\n")


if __name__ == "__main__":
    main()
