# 快速开始指南

## 📦 安装依赖

### 方法1: 使用 pip

```bash
# 安装项目依赖
pip install numpy scipy matplotlib

# 或使用 requirements 文件（推荐）
pip install -e .
```

### 方法2: 使用 uv（推荐，更快）

```bash
uv sync
```

## 🚀 运行示例

### 查看帮助菜单

```bash
python main.py
```

### 运行单个示例

```bash
# 示例1: 信号基础
python main.py --example 1

# 示例2: LTI系统建模
python main.py --example 2

# 示例3: 卷积与时域分析
python main.py --example 3

# 示例4: 傅里叶分析
python main.py --example 4

# 示例5: 拉普拉斯分析
python main.py --example 5
```

### 运行最终综合项目

```bash
python main.py --final
```

### 运行所有示例（耗时较长）

```bash
python main.py --all
```

## 📂 项目结构

```
colledge/
├── main.py                          # 主入口文件
├── README.md                        # 项目说明
├── QUICKSTART.md                    # 本文件
├── pyproject.toml                   # 项目配置
│
├── modules/                         # 核心模块
│   ├── __init__.py
│   ├── signal_generation.py         # 信号生成模块
│   ├── system_modeling.py           # 系统建模模块
│   ├── time_domain.py               # 时域分析模块
│   ├── frequency_domain.py          # 频域分析模块
│   └── visualization.py             # 可视化工具
│
├── examples/                        # 教学示例
│   ├── 01_signal_basics.py          # 信号基础
│   ├── 02_lti_system.py             # LTI系统
│   ├── 03_convolution.py            # 卷积
│   ├── 04_fourier_analysis.py       # 傅里叶分析
│   └── 05_laplace_analysis.py       # 拉普拉斯分析
│
├── final_project/                   # 最终项目
│   └── sensor_noise_filtering.py    # 传感器噪声滤波
│
└── outputs/                         # 输出目录（自动创建）
    └── *.png                        # 生成的图形
```

## 📖 学习路径

### 推荐学习顺序

1. **示例1: 信号基础** → 了解基本信号类型和运算
2. **示例2: LTI系统** → 学习系统建模和频率响应
3. **示例3: 卷积** → 掌握时域分析方法
4. **示例4: 傅里叶分析** → 理解频域分析
5. **示例5: 拉普拉斯分析** → 深入系统稳定性
6. **最终项目** → 综合应用所有知识点

### 每个示例的学习时间

- 示例1-5: 每个约 10-15 分钟
- 最终项目: 约 20-30 分钟
- 总计: 约 1.5-2 小时

## 🎯 学习目标

完成本项目后，你将能够：

✅ 生成和分析各种典型信号
✅ 建立和分析 LTI 系统模型
✅ 使用卷积计算系统响应
✅ 进行傅里叶变换和频谱分析
✅ 分析系统极点和稳定性
✅ 设计和实现数字滤波器
✅ 应用信号处理解决实际问题

## 💡 使用技巧

### 1. 修改参数实验

每个示例中的参数都可以修改，尝试：
- 改变信号频率
- 调整滤波器阶数和截止频率
- 修改采样率
- 改变噪声水平

### 2. 保存的图形

所有图形自动保存在 `outputs/` 目录中，可以：
- 用于报告和作业
- 对比不同参数的效果
- 深入理解物理意义

### 3. 直接运行示例文件

也可以直接运行单个文件：

```bash
python examples/01_signal_basics.py
python final_project/sensor_noise_filtering.py
```

## 🔧 故障排除

### 问题1: 导入模块错误

**错误信息**: `ModuleNotFoundError: No module named 'modules'`

**解决方法**: 确保在项目根目录下运行命令

```bash
cd C:\Users\ningh\Desktop\coding\colledge
python main.py --example 1
```

### 问题2: 缺少依赖包

**错误信息**: `ModuleNotFoundError: No module named 'numpy'`

**解决方法**: 安装依赖

```bash
pip install numpy scipy matplotlib
```

### 问题3: 中文显示乱码

**解决方法**: 安装中文字体或修改 `modules/visualization.py` 中的字体设置

```python
# 在 visualization.py 顶部修改
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
```

### 问题4: 图形不显示

**解决方法**:

```bash
# 设置 matplotlib 后端
export MPLBACKEND=TkAgg  # Linux/Mac
set MPLBACKEND=TkAgg     # Windows
```

或在代码中设置：

```python
import matplotlib
matplotlib.use('TkAgg')
```

## 📝 练习建议

### 初级练习

1. 修改示例1中的信号参数，观察波形变化
2. 在示例2中设计不同截止频率的滤波器
3. 在示例3中改变阻尼比，观察响应特性

### 中级练习

4. 设计一个带通滤波器（保留10-20Hz）
5. 分析不同阶数滤波器的性能差异
6. 用自己的数据替换传感器信号

### 高级练习

7. 实现一个 Chebyshev II 型滤波器
8. 设计一个自适应滤波器
9. 添加实时信号处理功能

## 🆘 获取帮助

- 查看代码注释（每个函数都有详细中文注释）
- 阅读 README.md 中的理论说明
- 参考课程教材对照学习

## 🎓 进阶学习

完成本项目后，建议学习：

- 数字信号处理 (DSP)
- 自适应滤波器
- 小波变换
- 时频分析
- 现代控制理论

---

**祝学习愉快！ 🎉**
