#!/bin/bash

# 视频处理自动化管道 - Shell脚本版本
# 按顺序运行以下程序：
# 1. 使用llm-env环境运行1.降噪.py
# 2. 使用llm-env环境运行2.切分.py
# 3. 使用leech_video环境运行3.中文字幕.py
# 4. 使用llm-env环境运行批量检测画外音-gpu.py

set -e  # 遇到错误时停止执行

# 定义路径变量 - 使用相对路径，基于脚本所在位置
BASE_DIR="$(cd "$(dirname "$0")" && pwd)"
NOISE_REDUCTION_SCRIPT="${BASE_DIR}/1.降噪.py"
VIDEO_SPLIT_SCRIPT="${BASE_DIR}/2.切分.py"   # 优化版切分
# SUBTITLE_SCRIPT="${BASE_DIR}/3.中文字幕.py"
VOICE_DETECTION_SCRIPT="${BASE_DIR}/Light-ASD-main/003.py"
FINAL_OUTPUT_DIR="${BASE_DIR}/最终输出"
# HIGH_SCORE_VIDEOS_DIR="${BASE_DIR}/中间结果/字幕分析结果/high_score_videos"

# 彩色输出函数
echo_green() {
    echo -e "\033[32m$1\033[0m"
}

echo_yellow() {
    echo -e "\033[33m$1\033[0m"
}

echo_red() {
    echo -e "\033[31m$1\033[0m"
}

echo_blue() {
    echo -e "\033[34m$1\033[0m"
}

# 确保目录存在
# 基础目录结构
mkdir -p "${BASE_DIR}/原始视频"
mkdir -p "${BASE_DIR}/中间结果"

# 降噪相关目录
mkdir -p "${BASE_DIR}/中间结果/降噪结果"

# 切分相关目录
mkdir -p "${BASE_DIR}/中间结果/切分结果"

# 字幕分析相关目录
# mkdir -p "${BASE_DIR}/中间结果/字幕分析结果"
# mkdir -p "${BASE_DIR}/中间结果/字幕分析结果/high_score_videos"
# mkdir -p "${BASE_DIR}/中间结果/字幕分析结果/low_score_videos"

# 最终输出目录及子目录
mkdir -p "${FINAL_OUTPUT_DIR}"
mkdir -p "${FINAL_OUTPUT_DIR}/results"  # 确保results目录存在，用于文件分类脚本

# 显示创建的目录结构
echo_blue "📁 已创建必要的目录结构："
echo "   - 原始视频目录: ${BASE_DIR}/原始视频"
echo "   - 降噪结果目录: ${BASE_DIR}/中间结果/降噪结果"
echo "   - 切分结果目录: ${BASE_DIR}/中间结果/切分结果"
# echo "   - 字幕分析结果目录: ${BASE_DIR}/中间结果/字幕分析结果"
# echo "   - 高分视频目录: ${BASE_DIR}/中间结果/字幕分析结果/high_score_videos"
# echo "   - 低分视频目录: ${BASE_DIR}/中间结果/字幕分析结果/low_score_videos"
echo "   - 最终输出目录: ${FINAL_OUTPUT_DIR}"
echo "   - 结果子目录: ${FINAL_OUTPUT_DIR}/results"
# echo "   - 高比例视频输出: ${FINAL_OUTPUT_DIR}/high_ratio_videos"
# echo "   - 低比例视频输出: ${FINAL_OUTPUT_DIR}/low_ratio_videos"

# 显示分隔线
display_separator() {
    echo "=================================================="
}

# 执行带环境的命令
run_with_env() {
    local env_name=$1
    shift
    local command="$@"
    
    display_separator
    echo_blue "开始运行: $command"
    echo_blue "使用环境: $env_name"
    echo_blue "工作目录: $(pwd)"
    display_separator
    
    # 使用conda run运行命令
    if conda run --no-capture-output -n "$env_name" $command; then
        display_separator
        echo_green "命令运行成功!"
        display_separator
        return 0
    else
        display_separator
        echo_red "命令运行失败!"
        display_separator
        return 1
    fi
}

# 主函数
main() {
    echo_blue "开始执行视频处理管道"
    echo_blue "基础目录: ${BASE_DIR}"
    echo_blue "最终输出目录: ${FINAL_OUTPUT_DIR}"
    
    cd "${BASE_DIR}"
    
    # 步骤1: 运行降噪脚本
    # echo_yellow "\n[步骤1] 开始降噪处理..."
    # if ! run_with_env "llm-env" python "${NOISE_REDUCTION_SCRIPT}"; then
    #     echo_red "错误: 降噪处理失败，终止流程"
    #     return 1
    # fi
    
    # 步骤2: 运行视频切分脚本
    echo_yellow "\n[步骤2] 开始视频切分处理..."
    if ! run_with_env "llm-env" python "${VIDEO_SPLIT_SCRIPT}"; then
        echo_red "错误: 视频切分处理失败，终止流程"
        return 1
    fi
    
    # # 步骤3: 运行字幕生成和流畅度分析脚本
    # echo_yellow "\n[步骤3] 开始字幕生成和流畅度分析..."
    # # 设置较低的并行度以避免CUDA内存不足
    # export MAX_WORKERS=2
    # if ! run_with_env "leech_video" python "${SUBTITLE_SCRIPT}"; then
    #     echo_red "错误: 字幕生成和流畅度分析失败，终止流程"
    #     return 1
    # fi
    
    # 步骤3: 运行画外音检测脚本
    echo_yellow "\n[步骤3] 开始画外音检测..."
    cd "${BASE_DIR}/Light-ASD-main"
    # 清理GPU内存后再运行下一步
    echo_blue "清理GPU内存..."
    nvidia-smi --gpu-reset || true
    # 确保FINAL_OUTPUT_DIR存在
    mkdir -p "${FINAL_OUTPUT_DIR}"
    # 运行active_speaker_detection_core.py，设置输入和输出参数
    if ! run_with_env "llm-env" python "${VOICE_DETECTION_SCRIPT}"; then
        echo_red "错误: 画外音检测失败，终止流程"
        return 1
    fi
    
    # 步骤4: 运行文件分类脚本
    echo_yellow "\n[步骤4] 开始文件分类处理..."
    # 定义分类脚本路径
    FILE_ORGANIZER_SCRIPT="${BASE_DIR}/parallel_file_organizer.py"
    # 确保脚本存在
    if [ -f "${FILE_ORGANIZER_SCRIPT}" ]; then
        # 直接调用原始脚本，不需要复制
        cd "${BASE_DIR}"
        if ! run_with_env "llm-env" python "${FILE_ORGANIZER_SCRIPT}"; then
            echo_red "错误: 文件分类处理失败，终止流程"
            return 1
        fi
    else
        echo_red "错误: 找不到parallel_file_organizer.py脚本: ${FILE_ORGANIZER_SCRIPT}"
        return 1
    fi
    
    # 所有步骤完成
    display_separator
    echo_green "🎉 视频处理管道执行完成！"
    echo_green "📁 最终结果保存在: ${FINAL_OUTPUT_DIR}"
    display_separator
    
    # 统计最终输出目录中的文件
    echo_blue "📊 处理结果统计:"
    
    # 统计高比例视频数量（100%+和70-100%目录）
    high_count=$(ls -1 "${FINAL_OUTPUT_DIR}/100%+" "${FINAL_OUTPUT_DIR}/70-100%" 2>/dev/null | wc -l || echo 0)
    echo "   - 高比例视频数量: ${high_count}"
    
    # 统计低比例视频数量（0-25%和25-70%目录）
    low_count=$(ls -1 "${FINAL_OUTPUT_DIR}/0-25%" "${FINAL_OUTPUT_DIR}/25-70%" 2>/dev/null | wc -l || echo 0)
    echo "   - 低比例视频数量: ${low_count}"
    
    # 查找最新的CSV结果文件
    csv_files=$(find "${FINAL_OUTPUT_DIR}" -name "video_analysis_results_*.csv" 2>/dev/null)
    csv_count=$(echo "${csv_files}" | grep -v "^$" | wc -l || echo 0)
    echo "   - 分析结果CSV文件: ${csv_count}"
    
    if [ ${csv_count} -gt 0 ]; then
        latest_csv=$(echo "${csv_files}" | sort -r | head -n 1)
        echo "   - 最新结果文件: $(basename "${latest_csv}")"
    fi
    
    return 0
}

# 执行主函数
if main; then
    exit 0
else
    exit 1
fi
