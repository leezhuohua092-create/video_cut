import os
import json
import subprocess
import argparse
from tqdm import tqdm
from funasr import AutoModel
import concurrent.futures
import shutil
import threading
import multiprocessing

# 进程级别的模型缓存（每个进程一个）
_process_model = None
_process_gpu_id = None
_model_init_lock = threading.Lock()

# ==============================================================
# 命令行参数解析
# ==============================================================
def parse_args():
    parser = argparse.ArgumentParser(description='视频切分工具 - 支持文件夹批量处理和GPU并行')
    parser.add_argument('--input_path', type=str, default=r"./原始视频", 
                      help='输入路径，可以是单个视频文件或视频文件夹')
    parser.add_argument('--output_dir', type=str, default=r"./中间结果/切分结果", 
                      help='切分结果输出根目录')
    parser.add_argument('--denoised_dir', type=str, default=r"./中间结果/降噪结果", 
                      help='降噪音频目录')
    parser.add_argument('--max_workers', type=int, default=2, 
                      help='并行处理的最大工作线程数')
    parser.add_argument('--preserve_structure', action='store_true', 
                      help='保留输入文件夹的结构')
    return parser.parse_args()

# ==============================================================
# 获取视频文件列表
# ==============================================================
def get_video_files(input_path):
    """获取输入路径中的所有视频文件，支持单个文件或文件夹"""
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv']
    video_files = []
    
    # 确保路径是绝对路径
    input_path = os.path.abspath(input_path)
    
    if os.path.isfile(input_path):
        # 单个文件输入
        if any(input_path.lower().endswith(ext) for ext in video_extensions):
            video_files.append(input_path)
        else:
            print(f"⚠️ 文件 {input_path} 不是支持的视频格式")
    elif os.path.isdir(input_path):
        # 文件夹输入，递归查找所有视频文件
        print(f"🔍 正在扫描文件夹 {input_path} 中的视频文件...")
        for root, _, files in os.walk(input_path):
            for file in files:
                if any(file.lower().endswith(ext) for ext in video_extensions):
                    full_path = os.path.join(root, file)
                    video_files.append(full_path)
                    print(f"  找到: {os.path.relpath(full_path, input_path)}")
    else:
        print(f"❌ 输入路径不存在: {input_path}")
    
    return video_files

# ==============================================================
# 检查可用GPU
# ==============================================================
def get_available_gpus():
    """检查系统中可用的GPU设备"""
    try:
        # 使用nvidia-smi命令检查可用GPU
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=index', '--format=csv,noheader'],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        
        if result.returncode == 0:
            gpus = [int(gpu.strip()) for gpu in result.stdout.strip().split('\n') if gpu.strip()]
            print(f"🖥️  检测到 {len(gpus)} 个可用GPU: {gpus}")
            return gpus
        else:
            print("⚠️  未检测到NVIDIA GPU，将使用CPU处理")
            return []
    except Exception as e:
        print(f"⚠️  检查GPU时出错: {str(e)}，将使用CPU处理")
        return []

# ==============================================================
# 初始化 FunASR 模型（支持指定GPU，使用进程级缓存避免重复加载）
# ==============================================================
def init_model(gpu_id=None):
    global _process_model, _process_gpu_id
    
    # 检查当前进程是否已经为相同的GPU加载了模型
    with _model_init_lock:
        if _process_model is not None and _process_gpu_id == gpu_id:
            print(f"✅ 复用当前进程已加载的模型 (GPU: {gpu_id})")
            return _process_model
    
    print(f"🎙️ 正在加载 FunASR 模型 (GPU: {gpu_id})，请稍候...")
    # 设置环境变量指定GPU
    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        os.environ["CUDA_LAUNCH_BLOCKING"] = "1"  # 帮助调试GPU相关问题
    else:
        # 如果不使用GPU，强制使用CPU
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    
    try:
        model = AutoModel(
            model="paraformer-zh",
            model_revision="v2.0.4",
            vad_model="fsmn-vad",
            vad_model_revision="v2.0.4",
            punc_model="ct-punc-c",
            punc_model_revision="v2.0.4",
            spk_model="cam++",
            spk_model_revision="v2.0.2",
        )
        print(f"✅ 模型加载完成 (GPU: {gpu_id})")
        
        # 在当前进程中缓存模型
        with _model_init_lock:
            _process_model = model
            _process_gpu_id = gpu_id
        
        return model
    except Exception as e:
        print(f"❌ 加载模型时出错: {str(e)}")
        # 如果GPU加载失败，尝试使用CPU
        if gpu_id is not None:
            print("🔄 尝试使用CPU加载模型...")
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
            return init_model(gpu_id=None)
        raise

# ==============================================================
# 处理单个视频文件的主函数
# ==============================================================
def process_single_video(video_path, args, gpu_id=None):
    """处理单个视频文件，包括音频提取、ASR识别和视频切分"""
    try:
        # 确保路径是绝对路径
        video_path = os.path.abspath(video_path)
        base_name = os.path.splitext(os.path.basename(video_path))[0]
        
        # 创建对应的输出目录结构
        if args.preserve_structure:
            # 保留输入文件夹的结构
            if os.path.isdir(args.input_path):
                # 如果输入是文件夹，保持相对目录结构
                input_path = os.path.abspath(args.input_path)
                relative_path = os.path.dirname(os.path.relpath(video_path, input_path))
                if relative_path == '.':
                    relative_path = ''
            else:
                # 如果输入是文件，直接放在根目录
                relative_path = ''
        else:
            # 不保留结构，所有文件放在同一目录
            relative_path = ''
        
        # 创建视频输出目录
        video_output_dir = os.path.join(args.output_dir, relative_path)
        
        # 安全地创建目录
        try:
            os.makedirs(video_output_dir, exist_ok=True)
        except Exception as e:
            raise RuntimeError(f"❌ 无法创建输出目录: {str(e)}")
        
        print(f"🔄 开始处理视频: {os.path.relpath(video_path)} (GPU: {gpu_id})")
        
        # 初始化模型（每个进程独立初始化，使用指定的GPU）
        model = init_model(gpu_id)
        
        # Step 1: 准备音频处理
        
        # 降噪音频路径（优先使用直接在降噪结果目录下的文件）
        denoised_audio_path = os.path.join(args.denoised_dir, f"{base_name}_vocals.mp3")
        
        # 如果找不到直接文件，尝试htdemucs子目录
        if not os.path.exists(denoised_audio_path):
            htdemucs_path = os.path.join(args.denoised_dir, "htdemucs", base_name, "vocals.mp3")
            # 尝试使用相对路径结构查找
            if args.preserve_structure and os.path.isdir(args.input_path):
                # 尝试使用相同的相对路径结构查找降噪文件
                input_path = os.path.abspath(args.input_path)
                htdemucs_rel_path = os.path.join(args.denoised_dir, "htdemucs", 
                                              os.path.relpath(video_path, input_path).replace('.mp4', '').replace('.avi', ''), 
                                              "vocals.mp3")
                if os.path.exists(htdemucs_rel_path):
                    denoised_audio_path = htdemucs_rel_path
                else:
                    denoised_audio_path = htdemucs_path
            else:
                denoised_audio_path = htdemucs_path
        
        # 再次检查降噪文件是否存在
        if not os.path.exists(denoised_audio_path):
            # 尝试直接查找原始文件名的降噪版本
            original_noext = base_name
            for ext in ['.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv']:
                original_noext = original_noext.replace(ext, '')
            
            # 尝试其他可能的路径格式
            alt_paths = [
                os.path.join(args.denoised_dir, f"{original_noext}_vocals.mp3"),
                os.path.join(args.denoised_dir, "htdemucs", original_noext, "vocals.mp3")
            ]
            
            for alt_path in alt_paths:
                if os.path.exists(alt_path):
                    denoised_audio_path = alt_path
                    break
        
        # 创建临时目录用于存储音频文件
        temp_dir = os.path.join(video_output_dir, "temp")
        os.makedirs(temp_dir, exist_ok=True)
        audio_path = os.path.join(temp_dir, f"{base_name}_denoised.wav")
        
        print(f"🎧 使用降噪音频: {denoised_audio_path}")
        
        # 检查降噪音频是否存在
        if not os.path.exists(denoised_audio_path) or os.path.getsize(denoised_audio_path) == 0:
            raise RuntimeError(f"❌ 找不到降噪音频文件: {denoised_audio_path}")
        
        # 将降噪音频转换为wav格式（单声道，16kHz采样率）
        subprocess.run([
            "ffmpeg", "-i", denoised_audio_path,
            "-ac", "1", "-ar", "16000", "-y", audio_path
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        
        if not os.path.exists(audio_path) or os.path.getsize(audio_path) == 0:
            raise RuntimeError("❌ 音频转换失败")
        
        # Step 2: ASR识别
        print(f"🧠 运行 ASR 模型识别中 (GPU: {gpu_id})...")
        try:
            res = model.generate(input=audio_path, batch_size_s=300, timestamp=True, spk=True)
            sentence_info = res[0].get("sentence_info", [])
            print(f"✅ 识别完成，共 {len(sentence_info)} 段。")
        except Exception as e:
            raise RuntimeError(f"❌ ASR识别失败: {str(e)}")
        
        # Step 3: 切分视频
        print(f"✂️  开始切分视频 {base_name}...")
        split_video_by_asr(sentence_info, video_path, video_output_dir)
        print(f"🏆 视频 {base_name} 处理完成！")
        
        # 清理临时文件和目录
        if os.path.exists(audio_path):
            os.remove(audio_path)
        if os.path.exists(temp_dir):
            try:
                os.rmdir(temp_dir)
            except OSError:
                # 如果目录不为空，则保留
                pass
            
        return True, video_path
    except Exception as e:
        error_msg = f"❌ 处理视频 {video_path} 失败: {str(e)}"
        print(error_msg)
        return False, error_msg

# ==============================================================
# Step 3. 根据 sentence_info 切分视频
# ==============================================================
def split_video_by_asr(sentence_info, video_path, output_dir):
    """
    根据ASR的sentence_info自动分割视频，使用FFmpeg直接切分确保音画同步
    """
    # 获取视频文件名（不含扩展名）
    base_name = os.path.splitext(os.path.basename(video_path))[0]
    
    # Step 1: 提取片段（秒）
    segments = []
    for s in sentence_info:
        start_s = s.get("start", 0) / 1000.0
        end_s = s.get("end", 0) / 1000.0
        if end_s - start_s > 0.05:
            segments.append({
                "start": start_s,
                "end": end_s,
                "text": s.get("text", ""),
                "spk": s.get("spk", "spk0"),
            })
    if not segments:
        print("❌ 未检测到有效语音段。")
        return

    # Step 2: 合并相邻短间隔
    merged_segments = []
    current = segments[0]
    short_segment_threshold = 2  # 定义短片段阈值（秒）
    
    for next_seg in segments[1:]:
        gap = next_seg["start"] - current["end"]
        current_len = current["end"] - current["start"]
        
        # 只有当当前片段较短且间隔较小时才考虑合并，不再限制合并后的总长度
        if current_len < short_segment_threshold and gap < 2:
            current["end"] = next_seg["end"]
            current["text"] += " " + next_seg["text"]
        else:
            merged_segments.append(current)
            current = next_seg
    merged_segments.append(current)

    # Step 3: 加缓冲和片段扩充
    final_segments = []
    min_segment_duration = 1  # 定义最短片段持续时间（秒）
    max_segment_duration = 15  # 定义最长片段持续时间（秒）
    
    for seg in merged_segments:
        segment_duration = seg["end"] - seg["start"]
        video_duration = get_video_duration(video_path)
        
        # 计算初始的缓冲时间
        start = max(0, seg["start"] - 0.5)
        end = min(video_duration, seg["end"] + 0.5)
        
        # 对过短的片段进行扩充，但确保扩充后不超过15秒
        if segment_duration < min_segment_duration:
            # 计算需要扩充的时间
            needed_duration = max(min_segment_duration, segment_duration)
            if end - start < max_segment_duration:
                # 计算可以扩充的额外时间
                available_expand = max_segment_duration - (end - start)
                
                # 平均分配扩充时间到前后
                expand_forward = available_expand / 2
                expand_backward = available_expand / 2
                
                # 更新开始和结束时间
                new_start = max(0, start - expand_backward)
                new_end = min(video_duration, end + expand_forward)
                
                # 再次检查是否超过最大限制
                if new_end - new_start <= max_segment_duration:
                    start, end = new_start, new_end
        
        final_segments.append({"start": start, "end": end, "text": seg["text"], "spk": seg["spk"]})

    # Step 4: 使用FFmpeg导出视频
    for i, seg in enumerate(final_segments, start=1):
        clip_path = os.path.join(output_dir, f"{base_name}_segment_{i:03d}_{seg['start']:.2f}-{seg['end']:.2f}.mp4")
        try:
            # 使用FFmpeg直接切分，确保音画同步
            cmd = [
                '/usr/bin/ffmpeg',
                '-ss', str(seg["start"]),        # 精确的开始时间
                '-to', str(seg["end"]),          # 精确的结束时间
                '-i', video_path,                # 输入文件
                '-c:v', 'libx264',               # 视频编码器
                '-crf', '23',                    # 恒定质量因子
                '-c:a', 'aac',                   # 音频编码器
                '-b:a', '192k',                  # 音频比特率
                '-y',                            # 覆盖现有文件
                clip_path                        # 输出文件
            ]
            
            # 运行FFmpeg命令
            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
            
            if result.returncode != 0:
                print(f"❌ FFmpeg错误: {result.stderr}")
                continue
            
            print(f"✅ 导出片段 {i}: {seg['start']:.2f}s - {seg['end']:.2f}s | {seg['text'][:30]}...")
        except Exception as e:
            print(f"❌ 片段导出失败 {i}: {e}")

def get_video_duration(video_path):
    """获取视频时长"""
    try:
        cmd = [
            'ffprobe',
            '-v', 'quiet',
            '-show_entries', 'format=duration',
            '-of', 'default=noprint_wrappers=1:nokey=1',
            video_path
        ]
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if result.returncode == 0:
            return float(result.stdout.strip())
        else:
            print(f"❌ 获取视频时长失败: {result.stderr}")
            return 0
    except Exception as e:
        print(f"❌ 获取视频时长错误: {e}")
        return 0

# ==============================================================
# 估计视频文件大小或复杂度，用于GPU分配
# ==============================================================
def estimate_video_complexity(video_path):
    """估计视频文件的复杂度，用于更合理地分配GPU资源"""
    try:
        # 获取文件大小作为复杂度的初步估计
        file_size = os.path.getsize(video_path)
        return file_size
    except Exception as e:
        print(f"⚠️  无法获取视频文件大小: {str(e)}")
        return 0

# ==============================================================
# 优化的GPU分配策略
# ==============================================================
def assign_gpus(video_files, available_gpus):
    """根据视频复杂度优化分配GPU资源"""
    if not available_gpus:
        # 没有GPU可用，全部使用CPU
        return {video: None for video in video_files}
    
    # 计算每个视频的估计复杂度
    video_complexity = [(video, estimate_video_complexity(video)) for video in video_files]
    
    # 按复杂度排序
    video_complexity.sort(key=lambda x: x[1], reverse=True)
    
    # 初始化GPU负载
    gpu_loads = {gpu: 0 for gpu in available_gpus}
    gpu_assignments = {}
    
    # 贪心分配策略：将最复杂的视频分配给当前负载最小的GPU
    for video, complexity in video_complexity:
        # 找到当前负载最小的GPU
        min_load_gpu = min(gpu_loads.items(), key=lambda x: x[1])[0]
        gpu_assignments[video] = min_load_gpu
        gpu_loads[min_load_gpu] += complexity
    
    # 打印分配情况
    print("📊 GPU资源分配情况:")
    for gpu, load in gpu_loads.items():
        gpu_videos = [v for v, g in gpu_assignments.items() if g == gpu]
        print(f"  GPU {gpu}: {len(gpu_videos)} 个视频 ({sum(1 for v in gpu_videos)} 个文件)")
    
    return gpu_assignments

# ==============================================================
# 主函数 - 批量处理和GPU并行
# ==============================================================
def main():
    # 解析命令行参数
    args = parse_args()
    
    # 获取视频文件列表
    video_files = get_video_files(args.input_path)
    
    if not video_files:
        print(f"❌ 未找到视频文件: {args.input_path}")
        return
    
    print(f"📋 找到 {len(video_files)} 个视频文件待处理")
    
    # 检测可用GPU
    available_gpus = get_available_gpus()
    
    # 优化GPU分配策略
    gpu_assignments = assign_gpus(video_files, available_gpus)
    
    # 确定最大工作线程数
    # 如果有GPU，使用可用GPU数量作为默认工作线程数，最多不超过视频文件数
    if available_gpus and args.max_workers > len(available_gpus):
        actual_workers = min(len(available_gpus), len(video_files))
        print(f"⚙️  根据可用GPU数量调整工作线程数为: {actual_workers}")
    else:
        actual_workers = min(args.max_workers, len(video_files))
    
    # 使用ProcessPoolExecutor进行并行处理
    print(f"🚀 开始并行处理 {len(video_files)} 个视频文件，使用 {actual_workers} 个工作线程")
    print(f"💡 优化：每个GPU进程将只加载一次模型，多个视频共享同一个模型实例")
    
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=actual_workers) as executor:
        # 提交所有任务
        # 注意：在ProcessPoolExecutor中，每个进程会有自己独立的内存空间，
        # 所以init_model中的_process_model缓存会在每个进程中独立工作
        future_to_video = {
            executor.submit(process_single_video, video_file, args, gpu_assignments[video_file]): video_file
            for video_file in video_files
        }
        
        # 使用tqdm显示进度
        with tqdm(total=len(video_files), desc="处理进度") as pbar:
            for future in concurrent.futures.as_completed(future_to_video):
                video_file = future_to_video[future]
                try:
                    success, result = future.result()
                    results.append((success, result))
                except Exception as e:
                    results.append((False, f"❌ 提交任务时发生异常: {str(e)}"))
                finally:
                    pbar.update(1)
    
    # 统计结果
    success_count = sum(1 for success, _ in results if success)
    failed_count = len(results) - success_count
    
    print(f"\n📊 处理统计:")
    print(f"✅ 成功: {success_count} 个视频")
    print(f"❌ 失败: {failed_count} 个视频")
    
    # 打印失败的视频信息
    if failed_count > 0:
        print("\n❌ 失败详情:")
        for success, result in results:
            if not success:
                print(f"  - {result}")
    
    print(f"\n🏁 全部任务完成！")

# 执行主函数
if __name__ == "__main__":
    main()