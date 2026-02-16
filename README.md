# 信号与线性系统分析 - 教学项目

## 📚 项目简介

本项目是一个面向《信号与线性系统分析》课程的 Python 教学项目，通过代码实践帮助学生理解信号处理和线性时不变系统的核心概念。

## 🎯 教学目标

通过本项目，学生将掌握：
1. **信号生成与运算** - 典型信号（阶跃、冲激、正弦）及其基本运算
2. **系统建模** - LTI 系统的微分方程与系统函数 H(s)
3. **时域分析** - 冲激响应、卷积、零状态响应
4. **频域分析** - 傅里叶变换、频谱分析
5. **拉普拉斯变换** - 系统稳定性分析
6. **实际应用** - 传感器信号噪声滤波

## 📂 项目结构

```
colledge/
├── modules/                      # 核心知识点模块
│   ├── signal_generation.py     # 信号生成
│   ├── system_modeling.py       # 系统建模
│   ├── time_domain.py           # 时域分析
│   ├── frequency_domain.py      # 频域分析
│   └── visualization.py         # 可视化工具
│
├── examples/                     # 分步教学示例
│   ├── 01_signal_basics.py      # 基础信号生成
│   ├── 02_lti_system.py         # LTI 系统建模
│   ├── 03_convolution.py        # 卷积运算
│   ├── 04_fourier_analysis.py   # 傅里叶分析
│   └── 05_laplace_analysis.py   # 拉普拉斯分析
│
├── final_project/                # 综合应用项目
│   └── sensor_noise_filtering.py # 传感器噪声滤波
│
└── outputs/                      # 可视化输出
```

## 🚀 快速开始

### 安装依赖

```bash
# 使用 pip
pip install -e .

# 或使用 uv
uv sync
```

### 运行示例

```bash
# 运行单个示例（按顺序学习）
python examples/01_signal_basics.py
python examples/02_lti_system.py
python examples/03_convolution.py
python examples/04_fourier_analysis.py
python examples/05_laplace_analysis.py

# 运行最终综合项目
python final_project/sensor_noise_filtering.py
```

## 📖 知识点串联

### 完整学习路径

```
信号生成 → 系统建模 → 时域分析 → 频域分析 → 综合应用
   ↓          ↓          ↓          ↓          ↓
典型信号    微分方程    冲激响应    傅里叶变换   噪声滤波
+ 运算     + H(s)     + 卷积     + 频谱分析   + 信号还原
```

### 最终项目场景

**问题**: 传感器采集的信号含有高频噪声，如何滤除？

**解决方案**:
1. 生成模拟传感器信号（低频有效信号 + 高频噪声）
2. 设计二阶 Butterworth 低通滤波器（LTI 系统）
3. 时域分析：求冲激响应并通过卷积得到滤波输出
4. 频域分析：观察滤波前后的频谱变化
5. 验证系统稳定性（极点位置）

## 🔧 依赖项

- Python >= 3.9
- NumPy >= 1.24.0 (数值计算)
- SciPy >= 1.10.0 (信号处理)
- Matplotlib >= 3.7.0 (可视化)

## 📊 可视化示例

每个示例都会生成丰富的可视化图形：
- 时域波形图
- 频域频谱图
- 幅频/相频响应
- 极零点分布图
- 滤波前后对比图

## 🎓 适用对象

- 信号与系统课程学生
- 数字信号处理初学者
- 对信号分析感兴趣的工程师

## 📝 学习建议

1. **按顺序学习**: 从 `examples/01_*.py` 开始，逐步进阶
2. **阅读注释**: 每个文件都有详细的中文注释
3. **修改参数**: 尝试修改信号参数、系统参数，观察变化
4. **理解可视化**: 仔细观察每张图，理解其物理意义
5. **综合应用**: 最后运行 `final_project` 看完整流程

## 📄 License

MIT License - 自由用于教学和学习

## 🤝 贡献

欢迎提出问题和改进建议！
