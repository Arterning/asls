"""
信号与线性系统分析 - 教学项目主入口

使用方法:
    python main.py              # 显示菜单
    python main.py --example 1  # 运行示例1
    python main.py --final      # 运行最终项目
    python main.py --all        # 运行所有示例
"""

import sys
import os
import subprocess


def print_banner():
    """打印项目横幅"""
    print("\n")
    print("╔" + "═" * 78 + "╗")
    print("║" + " " * 78 + "║")
    print("║" + " " * 20 + "信号与线性系统分析 - 教学项目" + " " * 22 + "║")
    print("║" + " " * 78 + "║")
    print("║" + " " * 15 + "Signal and Linear System Analysis Tutorial" + " " * 16 + "║")
    print("║" + " " * 78 + "║")
    print("╚" + "═" * 78 + "╝")
    print()


def print_menu():
    """打印菜单"""
    print("📚 学习路径（推荐按顺序学习）:")
    print()
    print("  基础示例:")
    print("  ├─ 01. 信号基础与生成          (examples/01_signal_basics.py)")
    print("  ├─ 02. LTI 系统建模与特性分析   (examples/02_lti_system.py)")
    print("  ├─ 03. 卷积与时域分析          (examples/03_convolution.py)")
    print("  ├─ 04. 傅里叶变换与频域分析     (examples/04_fourier_analysis.py)")
    print("  └─ 05. 拉普拉斯变换与系统分析   (examples/05_laplace_analysis.py)")
    print()
    print("  综合项目:")
    print("  └─ 最终项目: 传感器噪声滤波     (final_project/sensor_noise_filtering.py)")
    print()
    print("=" * 80)
    print()
    print("🚀 快速开始:")
    print()
    print("  python main.py --example 1    # 运行示例1（信号基础）")
    print("  python main.py --example 2    # 运行示例2（LTI系统）")
    print("  python main.py --example 3    # 运行示例3（卷积）")
    print("  python main.py --example 4    # 运行示例4（傅里叶分析）")
    print("  python main.py --example 5    # 运行示例5（拉普拉斯分析）")
    print()
    print("  python main.py --final        # 运行最终综合项目")
    print("  python main.py --all          # 运行所有示例（耗时较长）")
    print()
    print("=" * 80)
    print()


def run_example(example_num):
    """运行指定示例"""
    examples = {
        1: "examples/01_signal_basics.py",
        2: "examples/02_lti_system.py",
        3: "examples/03_convolution.py",
        4: "examples/04_fourier_analysis.py",
        5: "examples/05_laplace_analysis.py",
    }

    if example_num not in examples:
        print(f"❌ 错误: 示例编号必须是 1-5")
        return False

    example_path = examples[example_num]

    if not os.path.exists(example_path):
        print(f"❌ 错误: 找不到文件 {example_path}")
        return False

    print(f"\n▶️  运行示例 {example_num}...")
    print(f"    文件: {example_path}")
    print()

    try:
        subprocess.run([sys.executable, example_path], check=True)
        return True
    except subprocess.CalledProcessError:
        print(f"\n❌ 示例 {example_num} 运行出错")
        return False
    except KeyboardInterrupt:
        print(f"\n⚠️  用户中断")
        return False


def run_final_project():
    """运行最终项目"""
    final_path = "final_project/sensor_noise_filtering.py"

    if not os.path.exists(final_path):
        print(f"❌ 错误: 找不到文件 {final_path}")
        return False

    print(f"\n▶️  运行最终综合项目...")
    print(f"    文件: {final_path}")
    print()

    try:
        subprocess.run([sys.executable, final_path], check=True)
        return True
    except subprocess.CalledProcessError:
        print(f"\n❌ 最终项目运行出错")
        return False
    except KeyboardInterrupt:
        print(f"\n⚠️  用户中断")
        return False


def run_all_examples():
    """运行所有示例"""
    print("\n▶️  运行所有示例（共5个示例 + 1个最终项目）...")
    print("    这可能需要几分钟时间，请耐心等待。\n")

    for i in range(1, 6):
        print(f"\n{'=' * 80}")
        print(f"运行示例 {i}/5")
        print(f"{'=' * 80}\n")

        success = run_example(i)
        if not success:
            print(f"\n⚠️  示例 {i} 失败，是否继续？(y/n): ", end="")
            response = input().strip().lower()
            if response != 'y':
                return False

        print(f"\n✓ 示例 {i} 完成\n")

    # 运行最终项目
    print(f"\n{'=' * 80}")
    print(f"运行最终综合项目")
    print(f"{'=' * 80}\n")

    success = run_final_project()

    if success:
        print(f"\n🎉 所有示例和最终项目运行完成！")
        return True
    else:
        return False


def main():
    """主函数"""
    print_banner()

    # 解析命令行参数
    if len(sys.argv) == 1:
        # 无参数，显示菜单
        print_menu()
        return

    if len(sys.argv) >= 2:
        command = sys.argv[1]

        if command == "--help" or command == "-h":
            print_menu()

        elif command == "--example" and len(sys.argv) >= 3:
            try:
                example_num = int(sys.argv[2])
                run_example(example_num)
            except ValueError:
                print(f"❌ 错误: 示例编号必须是数字 (1-5)")

        elif command == "--final":
            run_final_project()

        elif command == "--all":
            run_all_examples()

        else:
            print(f"❌ 未知命令: {command}")
            print(f"    使用 'python main.py --help' 查看帮助\n")


if __name__ == "__main__":
    main()
