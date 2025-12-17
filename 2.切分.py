"""
高精度语音检测 + 自动视频切分 (Silero VAD, GPU 加速)
带智能合并功能：合并相邻语音段，避免切得太碎
直接使用视频内置音频进行语音检测
支持双GPU并行处理，优化性能
解决音画同步问题
依赖:
pip install torch torchaudio tqdm soundfile moviepy
"""

import torch
import torchaudio
from tqdm import tqdm
import json
from pathlib import Path
import subprocess
import tempfile
import os
import concurrent.futures
import queue
import threading

# ===== 配置 ===== - 使用相对路径，基于脚本所在位置
import os
script_dir = os.path.dirname(os.path.abspath(__file__))

# 文件夹路径配置
videos_dir = Path(os.path.join(script_dir, "原始视频"))  # 原始视频文件夹
output_dir = Path(os.path.join(script_dir, "中间结果/切分结果"))  # 输出目录
vocals_dir = Path(os.path.join(script_dir, "中间结果/降噪结果"))  # 降噪后的音频文件夹
# 确保所有目录都存在
output_dir.mkdir(parents=True, exist_ok=True)
vocals_dir.mkdir(parents=True, exist_ok=True)

# GPU配置
NUM_GPUS = torch.cuda.device_count() if torch.cuda.is_available() else 0
print(f"检测到 {NUM_GPUS} 个GPU")

# GPU分配器类
class GPUAllocator:
    def __init__(self, num_gpus):
        self.num_gpus = num_gpus
        self.gpu_queue = queue.Queue()
        for i in range(num_gpus):
            self.gpu_queue.put(i)
    
    def get_gpu(self):
        if self.num_gpus == 0:
            return None
        return self.gpu_queue.get()
    
    def release_gpu(self, gpu_id):
        if self.num_gpus > 0 and gpu_id is not None:
            self.gpu_queue.put(gpu_id)

# 初始化GPU分配器
gpu_allocator = GPUAllocator(NUM_GPUS)
MAX_WORKERS = NUM_GPUS * 4 if NUM_GPUS > 0 else 4

# 获取所有视频文件
def get_video_files(video_dir):
    """获取指定目录下所有MP4视频文件"""
    video_files = []
    for ext in ['.mp4', '.MP4', '.avi', '.AVI', '.mov', '.MOV', '.mkv', '.MKV']:
        video_files.extend(video_dir.glob(f'*{ext}'))
    # 按文件名排序
    video_files.sort(key=lambda x: x.name)
    return video_files

# 检查文件夹是否存在
if not videos_dir.exists():
    print(f"错误: 找不到视频文件夹 {videos_dir}")
    exit(1)

# 获取所有视频文件
video_files = get_video_files(videos_dir)
if not video_files:
    print(f"错误: 在 {videos_dir} 中未找到视频文件")
    exit(1)

def extract_audio_from_video(video_path, output_audio_path):
    """
    从视频文件中提取音频
    """
    try:
        cmd = [
            'ffmpeg', '-i', str(video_path),
            '-vn', '-acodec', 'pcm_s16le', '-ar', '16000', '-ac', '1',
            '-y', str(output_audio_path)
        ]
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        return True
    except Exception as e:
        print(f"❌ 提取音频失败: {str(e)}")
        return False

print(f"找到 {len(video_files)} 个视频文件")
for i, video_file in enumerate(video_files, 1):
    print(f"{i}. {video_file.name}")

# 预加载模型到每个GPU
models = {}
utils_dict = {}

print("正在加载 Silero VAD 模型...")
if NUM_GPUS > 0:
    for gpu_id in range(NUM_GPUS):
        device = f'cuda:{gpu_id}'
        # 加载模型到特定GPU
        model, utils = torch.hub.load(repo_or_dir='snakers4/silero-vad', model='silero_vad', force_reload=False)
        model.to(device)
        models[device] = model
        utils_dict[device] = utils
        print(f"✅ 模型已加载到 {device}")
else:
    # 单CPU模式
    device = 'cpu'
    model, utils = torch.hub.load(repo_or_dir='snakers4/silero-vad', model='silero_vad', force_reload=False)
    models[device] = model
    utils_dict[device] = utils
    print(f"✅ 模型已加载到 CPU")

# ===== 合并策略参数 =====
merge_gap = 2       # 相邻段间隔小于 1 秒则合并
max_length = 18.0     # 合并后最长不超过 15 秒

# 已在上方预加载模型到每个GPU或CPU

# ===== 处理单个视频文件的函数 =====
def process_video(video_file, output_dir):
    """处理单个视频文件，使用降噪后的音频进行语音检测和视频切分，使用GPU分配器"""
    # 获取GPU
    gpu_id = gpu_allocator.get_gpu()
    device = f'cuda:{gpu_id}' if gpu_id is not None else 'cpu'
    model = models[device]
    utils = utils_dict[device]
    
    video_name = video_file.stem
    print(f"\n=== 处理视频: {video_file.name} (使用 {device}) ===")
    
    try:
        # 生成输出JSON文件名
        output_json = output_dir / f"{video_name}_silero_vad.json"
        
        # 获取VAD工具函数
        (get_speech_timestamps, _, _, _, _) = utils
        
        # 查找对应的降噪音频文件（优先使用中间结果/降噪结果目录）
        # 尝试多种可能的文件格式和命名方式
        possible_formats = [
            f"{video_name}_vocals.mp3",
            f"{video_name}_vocals.wav",
            f"{video_name}.wav",
            f"htdemucs/{video_name}/vocals.wav",
            f"htdemucs/{video_name}/vocals.mp3"
        ]
        
        vocal_file = None
        for format_path in possible_formats:
            test_path = vocals_dir / format_path
            if test_path.exists():
                vocal_file = test_path
                break
        
        use_vocal_file = vocal_file.exists()
        temp_audio_path = None
        
        if use_vocal_file:
            print(f"使用降噪音频文件: {vocal_file.name}")
            audio_path = vocal_file
        else:
            print("未找到降噪音频，从视频中提取音频...")
            print(f"警告: 在 {vocals_dir} 目录下未找到 {video_name} 的降噪音频文件，尝试的格式: {', '.join(possible_formats)}")
            # 从视频中临时提取音频（优化版本，确保采样率正确）
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_audio:
                temp_audio_path = temp_audio.name
            
            if not extract_audio_from_video(video_file, temp_audio_path):
                print(f"❌ 无法从视频提取音频: {video_file.name}")
                return False
            
            audio_path = temp_audio_path
        
        try:
            print("读取音频数据中...")
            # 确保音频加载与处理正确
            wav, sr = torchaudio.load(audio_path)
            
            # 确保单声道
            if wav.shape[0] > 1:
                wav = wav.mean(dim=0, keepdim=True)
            
            # 确保采样率为16kHz
            if sr != 16000:
                resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=16000)
                wav = resampler(wav)
                sr = 16000
            
            # 将音频移动到 GPU（如可用）
            wav = wav.to(device)
            
            print(f"音频时长 {wav.shape[1]/sr/60:.1f} 分钟，开始检测语音片段...")
            speech_timestamps = get_speech_timestamps(
                wav[0],
                model,
                sampling_rate=sr,
                threshold=0.1,                # 检测阈值（0.1 更宽松 / 0.5 更严格）
                min_speech_duration_ms=150,   # 最短语音长度
            )
        finally:
            # 清理临时文件
            if temp_audio_path and os.path.exists(temp_audio_path):
                try:
                    os.remove(temp_audio_path)
                except:
                    pass
        
        # 生成时间戳 JSON
        segments = []
        for s in tqdm(speech_timestamps, desc="生成时间戳"):
            start = round(s['start'] / sr, 3)
            end = round(s['end'] / sr, 3)
            segments.append({"start": start, "end": end, "duration": round(end - start, 3)})
        
        print(f"初始检测到 {len(segments)} 段语音。")
    
        # 合并相邻片段
        merged_segments = merge_segments(segments, merge_gap, max_length)
        print(f"合并后剩余 {len(merged_segments)} 段。")
        
        # 输出 JSON
        result = {"file": str(video_file), "segments": merged_segments}
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        
        print(f"✅ 已输出时间戳文件: {output_json.name}")
        
        # 按时间戳切分 MP4 视频（使用FFmpeg直接切分确保音画同步）
        if not merged_segments:
            print("⚠️ 未检测到语音，请检查音频或降低 threshold。")
            return False
        
        print(f"开始切分视频: {video_file.name}")
        
        # 记录成功切分的片段数
        success_count = 0
        
        for i, seg in enumerate(tqdm(merged_segments, desc="切分视频")):
            start, end, dur = seg["start"], seg["end"], seg["duration"]
            if dur < 0.3:
                continue  # 跳过太短片段
            
            # 修改输出文件名格式，包含原始视频名称
            out_file = output_dir / f"{video_name}_segment_{i+1:03d}_{start:.2f}-{end:.2f}.mp4"
            
            try:
                # 使用FFmpeg直接切分，确保音画同步
                cmd = [
                    'ffmpeg',
                    '-ss', str(start-0.5),      # 精确的开始时间
                    '-to', str(end+0.5),        # 精确的结束时间
                    '-i', str(video_file),  # 输入文件
                    '-c:v', 'libx264',      # 视频编码器
                    '-preset', 'medium',    # 编码速度预设
                    '-crf', '23',           # 恒定质量因子
                    '-c:a', 'aac',          # 音频编码器
                    '-b:a', '192k',         # 音频比特率
                    '-y',                   # 覆盖现有文件
                    '-avoid_negative_ts', 'make_zero',  # 确保时间戳正确
                    '-fflags', '+genpts',   # 生成新的时间戳
                    str(out_file)           # 输出文件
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
                
                success_count += 1
            except Exception as e:
                print(f"❌ 切分片段 {i+1} 失败: {str(e)}")
        
        print(f"🎉 {video_file.name} 处理完成！成功切分 {success_count} 个片段")
        return True
    finally:
        # 释放GPU资源
        gpu_allocator.release_gpu(gpu_id)

# ===== 🔧 合并相邻片段函数 =====
def merge_segments(segs, gap=1.0, max_len=30.0):
    if not segs:
        return []
    merged = [segs[0]]
    for seg in segs[1:]:
        prev = merged[-1]
        gap_len = seg["start"] - prev["end"]
        new_duration = seg["end"] - merged[-1]["start"]
        if gap_len <= gap and new_duration <= max_len:
            merged[-1]["end"] = seg["end"]
            merged[-1]["duration"] = round(merged[-1]["end"] - merged[-1]["start"], 3)
        else:
            merged.append(seg)
    return merged

# ===== 批量处理所有视频文件 =====
print("\n" + "="*60)
print("开始批量处理视频文件")
print("="*60)

processed_count = 0
success_count = 0
failed_files = []

# 使用线程池进行并行处理
with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
    # 提交所有任务
    future_to_video = {executor.submit(process_video, video_file, output_dir): video_file for video_file in video_files}
    
    # 处理完成的任务
    for i, future in enumerate(concurrent.futures.as_completed(future_to_video), 1):
        video_file = future_to_video[future]
        print(f"\n[{i}/{len(video_files)}] 完成处理: {video_file.name}")
        
        try:
            success = future.result()
            processed_count += 1
            if success:
                success_count += 1
            else:
                failed_files.append((video_file.name, "处理失败"))
        except Exception as e:
            print(f"❌ 处理失败: {str(e)}")
            failed_files.append((video_file.name, str(e)))

# 输出处理摘要
print("\n" + "="*60)
print("处理摘要")
print("="*60)
print(f"总视频数: {len(video_files)}")
print(f"成功处理: {success_count}")
print(f"处理失败: {len(failed_files)}")
print(f"输出目录: {output_dir}")

if failed_files:
    print("\n失败文件列表:")
    for file_name, reason in failed_files:
        print(f"- {file_name}: {reason}")

print("\n🎉 批量处理完成！")
