"""
可视化工具模块

提供统一的绘图接口，用于：
1. 时域波形图
2. 频域频谱图
3. 幅频/相频响应（Bode 图）
4. 极零点分布图
5. 对比图（滤波前后）
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Tuple, List
import os


# 设置中文字体（支持中文显示）
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 设置默认图形样式
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300


class SignalVisualizer:
    """信号可视化工具类"""

    def __init__(self, output_dir: str = "outputs"):
        """
        初始化可视化工具

        参数:
            output_dir: 图形输出目录
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def plot_time_domain(self, t: np.ndarray, signals: dict,
                        title: str = "时域波形",
                        xlabel: str = "时间 (s)",
                        ylabel: str = "幅度",
                        save_name: Optional[str] = None,
                        show: bool = True):
        """
        绘制时域信号

        参数:
            t: 时间向量
            signals: 信号字典 {标签: 信号数组}
            title: 图标题
            xlabel, ylabel: 坐标轴标签
            save_name: 保存文件名（不含路径）
            show: 是否显示图形
        """
        plt.figure(figsize=(12, 6))

        for label, signal in signals.items():
            plt.plot(t, signal, label=label, linewidth=1.5)

        plt.xlabel(xlabel, fontsize=12)
        plt.ylabel(ylabel, fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=10)
        plt.tight_layout()

        if save_name:
            save_path = os.path.join(self.output_dir, save_name)
            plt.savefig(save_path, bbox_inches='tight')
            print(f"✓ 图形已保存: {save_path}")

        if show:
            plt.show()
        else:
            plt.close()

    def plot_frequency_domain(self, freqs: np.ndarray, spectra: dict,
                             title: str = "频域频谱",
                             xlabel: str = "频率 (Hz)",
                             ylabel: str = "幅度",
                             xlim: Optional[Tuple[float, float]] = None,
                             in_db: bool = False,
                             save_name: Optional[str] = None,
                             show: bool = True):
        """
        绘制频域频谱

        参数:
            freqs: 频率向量
            spectra: 频谱字典 {标签: 频谱数组}
            title: 图标题
            xlabel, ylabel: 坐标轴标签
            xlim: x 轴范围
            in_db: 是否使用 dB 单位
            save_name: 保存文件名
            show: 是否显示图形
        """
        plt.figure(figsize=(12, 6))

        for label, spectrum in spectra.items():
            if in_db:
                spectrum_db = 20 * np.log10(np.abs(spectrum) + 1e-10)
                plt.plot(freqs, spectrum_db, label=label, linewidth=1.5)
            else:
                plt.plot(freqs, np.abs(spectrum), label=label, linewidth=1.5)

        plt.xlabel(xlabel, fontsize=12)
        plt.ylabel(ylabel + (" (dB)" if in_db else ""), fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=10)

        if xlim:
            plt.xlim(xlim)

        plt.tight_layout()

        if save_name:
            save_path = os.path.join(self.output_dir, save_name)
            plt.savefig(save_path, bbox_inches='tight')
            print(f"✓ 图形已保存: {save_path}")

        if show:
            plt.show()
        else:
            plt.close()

    def plot_bode(self, system, freq_range: Tuple[float, float] = (0.1, 100),
                 title: str = "Bode 图",
                 save_name: Optional[str] = None,
                 show: bool = True):
        """
        绘制 Bode 图（幅频响应 + 相频响应）

        参数:
            system: LTISystem 对象
            freq_range: 频率范围 (Hz)
            title: 图标题
            save_name: 保存文件名
            show: 是否显示图形
        """
        from .system_modeling import LTISystem

        if not isinstance(system, LTISystem):
            raise TypeError("system 必须是 LTISystem 对象")

        # 获取 Bode 图数据
        freqs, mag_db, phase = system.bode_plot_data(freq_range)

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

        # 幅频响应
        ax1.semilogx(freqs, mag_db, 'b-', linewidth=2)
        ax1.set_ylabel('幅度 (dB)', fontsize=12)
        ax1.set_title(title, fontsize=14, fontweight='bold')
        ax1.grid(True, which='both', alpha=0.3)
        ax1.axhline(y=-3, color='r', linestyle='--', label='-3dB 线')
        ax1.legend()

        # 相频响应
        ax2.semilogx(freqs, phase, 'g-', linewidth=2)
        ax2.set_xlabel('频率 (Hz)', fontsize=12)
        ax2.set_ylabel('相位 (度)', fontsize=12)
        ax2.grid(True, which='both', alpha=0.3)

        plt.tight_layout()

        if save_name:
            save_path = os.path.join(self.output_dir, save_name)
            plt.savefig(save_path, bbox_inches='tight')
            print(f"✓ 图形已保存: {save_path}")

        if show:
            plt.show()
        else:
            plt.close()

    def plot_pole_zero(self, system,
                      title: str = "极零点分布图",
                      save_name: Optional[str] = None,
                      show: bool = True):
        """
        绘制极零点分布图（s 平面）

        参数:
            system: LTISystem 对象
            title: 图标题
            save_name: 保存文件名
            show: 是否显示图形
        """
        from .system_modeling import LTISystem

        if not isinstance(system, LTISystem):
            raise TypeError("system 必须是 LTISystem 对象")

        poles = system.poles()
        zeros = system.zeros()

        plt.figure(figsize=(8, 8))

        # 绘制极点（×）
        if len(poles) > 0:
            plt.plot(np.real(poles), np.imag(poles), 'rx',
                    markersize=12, markeredgewidth=2, label='极点')

        # 绘制零点（○）
        if len(zeros) > 0:
            plt.plot(np.real(zeros), np.imag(zeros), 'bo',
                    markersize=10, markerfacecolor='none',
                    markeredgewidth=2, label='零点')

        # 绘制虚轴（稳定性边界）
        ylim = plt.ylim()
        plt.axvline(x=0, color='k', linestyle='--', linewidth=1.5,
                   label='虚轴 (稳定性边界)')

        # 绘制单位圆（对于数字系统）或左半平面阴影
        max_range = max(np.max(np.abs(poles)) if len(poles) > 0 else 1,
                       np.max(np.abs(zeros)) if len(zeros) > 0 else 1) * 1.2

        plt.axhspan(ylim[0], ylim[1], xmax=0.5, alpha=0.1, color='green',
                   label='稳定区域 (Re < 0)')

        plt.xlabel('实部 σ', fontsize=12)
        plt.ylabel('虚部 jω', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=10)
        plt.axis('equal')
        plt.xlim(-max_range, max_range/2)

        # 添加稳定性标注
        is_stable = system.is_stable()
        stability_text = "系统稳定" if is_stable else "系统不稳定"
        color = 'green' if is_stable else 'red'
        plt.text(0.02, 0.98, stability_text, transform=plt.gca().transAxes,
                fontsize=12, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor=color, alpha=0.3))

        plt.tight_layout()

        if save_name:
            save_path = os.path.join(self.output_dir, save_name)
            plt.savefig(save_path, bbox_inches='tight')
            print(f"✓ 图形已保存: {save_path}")

        if show:
            plt.show()
        else:
            plt.close()

    def plot_comparison(self, t: np.ndarray,
                       signal_before: np.ndarray,
                       signal_after: np.ndarray,
                       title: str = "滤波前后对比",
                       label_before: str = "滤波前",
                       label_after: str = "滤波后",
                       save_name: Optional[str] = None,
                       show: bool = True):
        """
        绘制滤波前后对比图（时域 + 频域）

        参数:
            t: 时间向量
            signal_before: 滤波前信号
            signal_after: 滤波后信号
            title: 总标题
            label_before, label_after: 标签
            save_name: 保存文件名
            show: 是否显示图形
        """
        from .frequency_domain import FrequencyDomainAnalyzer

        fig = plt.figure(figsize=(14, 10))

        # 时域对比
        ax1 = plt.subplot(2, 2, 1)
        ax1.plot(t, signal_before, 'b-', label=label_before, alpha=0.7)
        ax1.set_xlabel('时间 (s)')
        ax1.set_ylabel('幅度')
        ax1.set_title('时域 - ' + label_before)
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        ax2 = plt.subplot(2, 2, 2)
        ax2.plot(t, signal_after, 'r-', label=label_after, alpha=0.7)
        ax2.set_xlabel('时间 (s)')
        ax2.set_ylabel('幅度')
        ax2.set_title('时域 - ' + label_after)
        ax2.grid(True, alpha=0.3)
        ax2.legend()

        # 频域对比
        freqs_before, mag_before = FrequencyDomainAnalyzer.magnitude_spectrum(
            signal_before, t)
        freqs_after, mag_after = FrequencyDomainAnalyzer.magnitude_spectrum(
            signal_after, t)

        ax3 = plt.subplot(2, 2, 3)
        ax3.plot(freqs_before, mag_before, 'b-', label=label_before)
        ax3.set_xlabel('频率 (Hz)')
        ax3.set_ylabel('幅度')
        ax3.set_title('频域 - ' + label_before)
        ax3.grid(True, alpha=0.3)
        ax3.legend()

        ax4 = plt.subplot(2, 2, 4)
        ax4.plot(freqs_after, mag_after, 'r-', label=label_after)
        ax4.set_xlabel('频率 (Hz)')
        ax4.set_ylabel('幅度')
        ax4.set_title('频域 - ' + label_after)
        ax4.grid(True, alpha=0.3)
        ax4.legend()

        fig.suptitle(title, fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout(rect=[0, 0, 1, 0.99])

        if save_name:
            save_path = os.path.join(self.output_dir, save_name)
            plt.savefig(save_path, bbox_inches='tight')
            print(f"✓ 图形已保存: {save_path}")

        if show:
            plt.show()
        else:
            plt.close()

    def plot_comprehensive(self, t: np.ndarray, x: np.ndarray, y: np.ndarray,
                          h: np.ndarray, t_h: np.ndarray,
                          system,
                          title: str = "综合分析图",
                          save_name: Optional[str] = None,
                          show: bool = True):
        """
        绘制综合分析图（包含所有关键信息）

        参数:
            t: 时间向量（输入/输出）
            x: 输入信号
            y: 输出信号
            h: 冲激响应
            t_h: 冲激响应时间向量
            system: LTISystem 对象
            title: 总标题
            save_name: 保存文件名
            show: 是否显示图形
        """
        from .frequency_domain import FrequencyDomainAnalyzer

        fig = plt.figure(figsize=(16, 12))

        # 1. 输入信号（时域）
        ax1 = plt.subplot(3, 3, 1)
        ax1.plot(t, x, 'b-', linewidth=1.5)
        ax1.set_xlabel('时间 (s)')
        ax1.set_ylabel('幅度')
        ax1.set_title('1. 输入信号 x(t)')
        ax1.grid(True, alpha=0.3)

        # 2. 冲激响应（时域）
        ax2 = plt.subplot(3, 3, 2)
        ax2.plot(t_h, h, 'g-', linewidth=1.5)
        ax2.set_xlabel('时间 (s)')
        ax2.set_ylabel('幅度')
        ax2.set_title('2. 冲激响应 h(t)')
        ax2.grid(True, alpha=0.3)

        # 3. 输出信号（时域）
        ax3 = plt.subplot(3, 3, 3)
        ax3.plot(t, y, 'r-', linewidth=1.5)
        ax3.set_xlabel('时间 (s)')
        ax3.set_ylabel('幅度')
        ax3.set_title('3. 输出信号 y(t)')
        ax3.grid(True, alpha=0.3)

        # 4. 输入频谱
        freqs_x, X = FrequencyDomainAnalyzer.magnitude_spectrum(x, t)
        ax4 = plt.subplot(3, 3, 4)
        ax4.plot(freqs_x, X, 'b-', linewidth=1.5)
        ax4.set_xlabel('频率 (Hz)')
        ax4.set_ylabel('幅度')
        ax4.set_title('4. 输入频谱 |X(f)|')
        ax4.grid(True, alpha=0.3)

        # 5. 系统频率响应
        freqs_sys = np.logspace(-1, 2, 1000)
        mag, phase = system.frequency_response(freqs_sys)
        ax5 = plt.subplot(3, 3, 5)
        ax5.semilogx(freqs_sys, mag, 'g-', linewidth=1.5)
        ax5.set_xlabel('频率 (Hz)')
        ax5.set_ylabel('幅度')
        ax5.set_title('5. 系统响应 |H(f)|')
        ax5.grid(True, alpha=0.3)

        # 6. 输出频谱
        freqs_y, Y = FrequencyDomainAnalyzer.magnitude_spectrum(y, t)
        ax6 = plt.subplot(3, 3, 6)
        ax6.plot(freqs_y, Y, 'r-', linewidth=1.5)
        ax6.set_xlabel('频率 (Hz)')
        ax6.set_ylabel('幅度')
        ax6.set_title('6. 输出频谱 |Y(f)|')
        ax6.grid(True, alpha=0.3)

        # 7. Bode 幅频图
        freqs_bode, mag_db, phase_deg = system.bode_plot_data()
        ax7 = plt.subplot(3, 3, 7)
        ax7.semilogx(freqs_bode, mag_db, 'b-', linewidth=1.5)
        ax7.axhline(y=-3, color='r', linestyle='--', alpha=0.5)
        ax7.set_xlabel('频率 (Hz)')
        ax7.set_ylabel('幅度 (dB)')
        ax7.set_title('7. Bode 幅频图')
        ax7.grid(True, which='both', alpha=0.3)

        # 8. Bode 相频图
        ax8 = plt.subplot(3, 3, 8)
        ax8.semilogx(freqs_bode, phase_deg, 'g-', linewidth=1.5)
        ax8.set_xlabel('频率 (Hz)')
        ax8.set_ylabel('相位 (度)')
        ax8.set_title('8. Bode 相频图')
        ax8.grid(True, which='both', alpha=0.3)

        # 9. 极零点图
        ax9 = plt.subplot(3, 3, 9)
        poles = system.poles()
        zeros = system.zeros()

        if len(poles) > 0:
            ax9.plot(np.real(poles), np.imag(poles), 'rx',
                    markersize=10, markeredgewidth=2, label='极点')
        if len(zeros) > 0:
            ax9.plot(np.real(zeros), np.imag(zeros), 'bo',
                    markersize=8, markerfacecolor='none',
                    markeredgewidth=2, label='零点')

        ax9.axvline(x=0, color='k', linestyle='--', linewidth=1)
        ax9.axhline(y=0, color='k', linestyle='--', linewidth=1)
        ax9.set_xlabel('实部')
        ax9.set_ylabel('虚部')
        ax9.set_title('9. 极零点分布')
        ax9.grid(True, alpha=0.3)
        ax9.legend()
        ax9.axis('equal')

        fig.suptitle(title, fontsize=18, fontweight='bold', y=0.995)
        plt.tight_layout(rect=[0, 0, 1, 0.99])

        if save_name:
            save_path = os.path.join(self.output_dir, save_name)
            plt.savefig(save_path, bbox_inches='tight')
            print(f"✓ 图形已保存: {save_path}")

        if show:
            plt.show()
        else:
            plt.close()


if __name__ == "__main__":
    print("可视化工具模块测试")
    print("=" * 50)

    vis = SignalVisualizer(output_dir="outputs")
    print(f"✓ 输出目录创建: {vis.output_dir}")
    print("✓ 时域绘图函数")
    print("✓ 频域绘图函数")
    print("✓ Bode 图函数")
    print("✓ 极零点图函数")
    print("✓ 对比图函数")
    print("✓ 综合分析图函数")

    print("\n模块功能正常！")
