#!/bin/bash
# 中介变量汇总方法消融实验批量运行脚本

set -e  # 遇到错误时退出

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXPERIMENT_DIR="$(dirname "$SCRIPT_DIR")"
CONFIG_FILE="$EXPERIMENT_DIR/config.yaml"

echo "=========================================="
echo "中介变量汇总方法消融实验 - 批量运行"
echo "=========================================="
echo "实验目录: $EXPERIMENT_DIR"
echo "配置文件: $CONFIG_FILE"
echo ""

# 检查配置文件是否存在
if [ ! -f "$CONFIG_FILE" ]; then
    echo "错误: 配置文件不存在: $CONFIG_FILE"
    exit 1
fi

# 创建结果目录
RESULTS_DIR="$EXPERIMENT_DIR/results"
mkdir -p "$RESULTS_DIR"
echo "结果目录: $RESULTS_DIR"
echo ""

# 运行实验
echo "开始运行中介变量汇总方法消融实验..."
echo ""

python3 "$SCRIPT_DIR/run_mediator_summary.py" --config "$CONFIG_FILE"

echo ""
echo "=========================================="
echo "实验完成!"
echo "结果保存在: $RESULTS_DIR"
echo "=========================================="

# 显示生成的文件
echo ""
echo "生成的文件:"
ls -la "$RESULTS_DIR/" | grep -v "^total"