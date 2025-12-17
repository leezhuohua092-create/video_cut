import os
import sys
import argparse
import csv
import shutil
import multiprocessing
from typing import List, Dict, Tuple
from models import MaskedBert
from contextlib import redirect_stdout
import re
import io
import torch
import librosa
import numpy as np
from funasr import AutoModel
from functools import partial
import time
import queue
import threading

# 设置multiprocessing启动方法为spawn以避免CUDA问题
multiprocessing.set_start_method('spawn', force=True)


# =============================
# 工具函数：获取文件夹中所有音视频文件
# =============================
def get_audio_video_files(folder_path: str) -> List[str]:
    """获取文件夹中所有支持的音视频文件路径"""
    supported_extensions = ('.mp3', '.wav', '.flac', '.mp4', '.avi', '.mkv', '.mov')
    file_list = []
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        if os.path.isfile(file_path) and filename.lower().endswith(supported_extensions):
            file_list.append(file_path)
    return sorted(file_list)  # 按文件名排序


# =============================
# 工具函数：创建文件夹（如果不存在）
# =============================
def create_folder_if_not_exists(folder_path: str) -> None:
    """如果文件夹不存在则创建"""
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)


# =============================
# FunASR 核心识别（仅用内置VAD）
# =============================
def model_builtin_vad_recog(model: AutoModel, y: np.ndarray, sr: int) -> List[Dict]:
    """仅使用模型内置VAD进行识别，返回带时间戳的句子列表"""
    sentences: List[Dict] = []

    try:
        rec_result = model.generate(
            y,
            return_raw_text=True,
            is_final=True,
            batch_size_s=60,
            minlen_ratio=0.0,
            maxlen_ratio=0.8
        )

        if isinstance(rec_result, (list, tuple)) and rec_result:
            # 情况1：直接返回句子列表
            if len(rec_result) > 1 and all(isinstance(item, dict) for item in rec_result):
                if all(key in rec_result[0] for key in ['text', 'start', 'end']):
                    return [item for item in rec_result if item.get("text").strip()]

            # 情况2：含 sentence_info 字段
            first_item = rec_result[0]
            if isinstance(first_item.get("sentence_info"), list) and first_item["sentence_info"]:
                return [s for s in first_item["sentence_info"] if s.get("text").strip()]

            # 情况3：整段文本+时间戳
            full_text = first_item.get("text", "") or first_item.get("raw_text", "")
            if full_text.strip() and isinstance(first_item.get("timestamp"), list) and first_item["timestamp"]:
                start_ms = first_item["timestamp"][0][0] if first_item["timestamp"][0] else 0
                end_ms = first_item["timestamp"][-1][1] if first_item["timestamp"][-1] else 0
                sentences.append({
                    "start": start_ms / 1000.0,
                    "end": end_ms / 1000.0,
                    "text": full_text.strip(),
                    "spk": first_item.get("spk", 0)
                })
                return sentences

        # 无有效结果
        dur_seconds = len(y) / sr
        return [{"start": 0.0, "end": dur_seconds, "text": ""}]

    except Exception as e:
        dur_seconds = len(y) / sr
        return [{"start": 0.0, "end": dur_seconds, "text": f"[识别出错：{str(e)[:50]}...]"}]


# =============================
# 单文件处理：返回句子指标和纯文本
# =============================
def process_single_file(
    file_path: str, 
    asr_model: AutoModel, 
    fluency_model: MaskedBert
) -> Tuple[List[Tuple[str, float, float]], str, str]:
    """处理单个文件，返回所有句子的指标和纯文本内容"""
    results = []
    full_text = []  # 存储完整文本内容
    
    try:
        # 加载音频/视频中的音频
        y, sr = None, 16000
        try:
            y, sr = librosa.load(file_path, sr=sr, mono=True)
        except Exception as audio_err:
            print(f"  音频加载失败，尝试提取视频音频：{str(audio_err)[:30]}...")
            try:
                import moviepy.editor as mpy
                with mpy.VideoFileClip(file_path) as video:
                    temp_wav = f"_temp_{os.getpid()}.wav"
                    video.audio.write_audiofile(temp_wav, codec="pcm_s16le")
                    y, sr = librosa.load(temp_wav, sr=sr, mono=True)
                    os.remove(temp_wav)
            except Exception as video_err:
                print(f"  视频音频提取失败，跳过文件：{str(video_err)[:30]}...")
                return results, "", os.path.basename(file_path)

        # 识别句子
        if y is not None:
            recog_sentences = model_builtin_vad_recog(asr_model, y, sr)
            # 计算每个句子的流畅度指标
            for sent in recog_sentences:
                text = sent["text"].strip()
                if not text:
                    continue  # 跳过空文本
                    
                full_text.append(text)  # 收集文本内容
                # 捕获模型输出，提取l score和perplexity
                f = io.StringIO()
                with redirect_stdout(f):
                    ppl = fluency_model.perplexity(
                        x=" ".join(text),  # 字间加空格
                        verbose=True,
                        temperature=1.0,
                        batch_size=100,
                    )
                output = f.getvalue()
                # 提取l score
                l_score = None
                match = re.search(r'l score: (\-?\d+\.\d+)', output)
                if match:
                    l_score = float(match.group(1))
                # 记录结果
                results.append((text, l_score, ppl))
        
        # 合并所有文本，用换行分隔
        full_text_str = "\n".join(full_text)
        return results, full_text_str, os.path.basename(file_path)

    except Exception as e:
        print(f"  文件处理异常，跳过：{str(e)[:50]}...")
        return results, "", os.path.basename(file_path)


# =============================
# 每个进程的处理函数
# =============================
def process_file_wrapper(
    file_path: str, 
    high_score_folder: str,
    low_score_folder: str,
    gpu_id: int
) -> Tuple[List[Tuple[str, float, float]], str, str, str]:
    """在子进程中处理单个文件，返回结果和文件信息"""
    # 设置CUDA可见设备
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    # 当设置了CUDA_VISIBLE_DEVICES后，进程内部应该使用cuda:0
    device = "cuda:0"
    
    # 清理CUDA缓存，释放内存
    import torch
    torch.cuda.empty_cache()
    
    # 延迟加载模型，仅在需要时加载一次
    try:
        # 使用模块级缓存避免重复加载
        if not hasattr(process_file_wrapper, 'asr_models'):
            process_file_wrapper.asr_models = {}
        if not hasattr(process_file_wrapper, 'fluency_models'):
            process_file_wrapper.fluency_models = {}
            
        # 检查当前GPU ID的模型是否已加载
        if gpu_id not in process_file_wrapper.asr_models:
            print(f"进程 {os.getpid()} (GPU {gpu_id}) 正在加载模型...")
            # 加载ASR模型
            asr_model = AutoModel(
                model="paraformer-zh",
                model_revision="v2.0.4",
                vad_model="fsmn-vad",
                vad_model_revision="v2.0.4",
                punc_model="ct-punc-c",
                punc_model_revision="v2.0.4",
                device=device,
                batch_size=1  # 减少批处理大小以降低内存使用
            )
            process_file_wrapper.asr_models[gpu_id] = asr_model
            
            # 加载流畅度模型
            fluency_model = MaskedBert.from_pretrained(
                path="./chinese_bert_wwm_ext_pytorch",
                device=device,
                sentence_length=50,
            )
            process_file_wrapper.fluency_models[gpu_id] = fluency_model
            print(f"进程 {os.getpid()} (GPU {gpu_id}) 模型加载完成")
        else:
            # 复用已加载的模型
            asr_model = process_file_wrapper.asr_models[gpu_id]
            fluency_model = process_file_wrapper.fluency_models[gpu_id]
            print(f"进程 {os.getpid()} (GPU {gpu_id}) 复用已加载的模型")
        
        # 处理文件
        results, full_text, filename = process_single_file(file_path, asr_model, fluency_model)
        file_basename = os.path.splitext(filename)[0]
        
        # 计算平均l score用于分类
        target_folder = None
        avg_l_score = None
        
        if results and any(res[1] is not None for res in results):
            valid_scores = [res[1] for res in results if res[1] is not None]
            if valid_scores:
                avg_l_score = sum(valid_scores) / len(valid_scores)
                # 确定目标文件夹
                if avg_l_score >= -5:
                    target_folder = high_score_folder
                else:
                    target_folder = low_score_folder
            else:
                target_folder = os.path.dirname(file_path)  # 保持原目录
        else:
            target_folder = os.path.dirname(file_path)  # 保持原目录
        
        # 生成TXT文件
        if full_text and target_folder:
            txt_filename = f"{file_basename}.txt"
            txt_path = os.path.join(target_folder, txt_filename)
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(full_text)
        
        # 移动视频文件（如果需要）
        if target_folder and target_folder not in [os.path.dirname(file_path), None]:
            dest_path = os.path.join(target_folder, filename)
            if not os.path.exists(dest_path):
                shutil.copy(file_path, dest_path)
        
        return results, filename, target_folder, avg_l_score
    except RuntimeError as e:
        error_msg = str(e)
        if "CUDA out of memory" in error_msg:
            print(f"处理文件 {os.path.basename(file_path)} 时出错: CUDA内存不足 - {error_msg[:100]}")
            # 强制释放内存
            import torch
            import gc
            torch.cuda.empty_cache()
            gc.collect()
            # 记录错误信息
            error_log_path = os.path.join(os.path.dirname(file_path), "error_log.txt")
            with open(error_log_path, "a", encoding="utf-8") as f:
                from datetime import datetime
                f.write(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - {file_path} - CUDA OOM - {error_msg}\n")
        else:
            print(f"处理文件 {os.path.basename(file_path)} 时出错: {error_msg[:100]}")
    except Exception as e:
        print(f"处理文件 {os.path.basename(file_path)} 时出错: {str(e)[:100]}")
    finally:
        # 确保资源释放
        import torch
        import gc
        torch.cuda.empty_cache()
        gc.collect()
    return [], os.path.basename(file_path), os.path.dirname(file_path), None


# =============================
# 批量处理文件夹并输出结果
# =============================
def batch_process_folder(
    folder_path: str, 
    output_csv: str, 
    asr_model: AutoModel = None,  # 现在是可选参数
    fluency_model: MaskedBert = None,  # 现在是可选参数
    high_score_folder: str = "high_score_videos",
    low_score_folder: str = "low_score_videos",
    num_processes: int = None
) -> None:
    """批量处理文件夹中所有音视频文件，分类文件并生成同目录TXT（支持并行）"""
    # 创建分类文件夹
    create_folder_if_not_exists(high_score_folder)
    create_folder_if_not_exists(low_score_folder)
    
    # 获取所有待处理文件
    file_list = get_audio_video_files(folder_path)
    if not file_list:
        print(f"文件夹 {folder_path} 中未找到支持的音视频文件！")
        return

    # 汇总所有结果
    all_results = []
    total_files = len(file_list)
    print(f"\n发现 {total_files} 个文件，开始批量处理...")
    
    # 确定进程数
    if num_processes is None:
        # 从环境变量读取最大工作进程数
        import os
        env_max_workers = os.environ.get('MAX_WORKERS')
        if env_max_workers is not None:
            try:
                num_processes = int(env_max_workers)
                print(f"从环境变量读取MAX_WORKERS: {num_processes}")
            except ValueError:
                print(f"环境变量MAX_WORKERS值无效: {env_max_workers}，使用默认值")
        
        # 如果环境变量未设置或无效，使用默认逻辑
        if num_processes is None:
            # 默认使用较少的进程数，避免内存溢出
            available_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
            gpu_factor = min(available_gpus, 4)  # 最多使用4个GPU相关进程
            cpu_factor = max(1, multiprocessing.cpu_count() // 4)  # 使用CPU核心数的1/4
            num_processes = min(gpu_factor if available_gpus > 0 else cpu_factor, total_files)
    else:
        # 限制最大进程数
        available_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        num_processes = min(num_processes, available_gpus * 2 if available_gpus > 0 else 4, total_files)
    print(f"将使用 {num_processes} 个进程进行并行处理")
    
    # 获取可用GPU数量
    available_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    print(f"可用GPU数量: {available_gpus}")
    
    # 为每个文件分配GPU ID（轮询方式）
    gpu_assignments = [i % max(1, available_gpus) for i in range(total_files)]
    
    # 准备处理函数参数
    process_args = []
    for i, file_path in enumerate(file_list):
        gpu_id = gpu_assignments[i]
        process_args.append((file_path, high_score_folder, low_score_folder, gpu_id))
    
    # 使用进程池并行处理
    with multiprocessing.Pool(processes=num_processes) as pool:
        # 创建进度显示线程
        processed_count = multiprocessing.Value('i', 0)
        lock = multiprocessing.Lock()
        
        def update_progress():
            while processed_count.value < total_files:
                with lock:
                    current = processed_count.value
                print(f"\r进度: {current}/{total_files} ({current/total_files*100:.1f}%)", end="", flush=True)
                time.sleep(0.5)
        
        # 启动进度线程
        progress_thread = threading.Thread(target=update_progress)
        progress_thread.daemon = True
        progress_thread.start()
        
        # 提交所有任务
        results = []
        for args in process_args:
            results.append(pool.apply_async(process_file_wrapper, args=args))
        
        # 收集结果
        for i, result in enumerate(results):
            try:
                file_results, filename, target_folder, avg_l_score = result.get()
                all_results.extend(file_results)
                
                # 更新进度
                with lock:
                    processed_count.value += 1
                
                # 输出处理信息
                folder_name = os.path.basename(target_folder) if target_folder else "原目录"
                score_info = f"  平均l score：{avg_l_score:.4f}" if avg_l_score is not None else "  无有效l score"
                print(f"\n处理完成：{filename} -> {folder_name}{score_info}")
            except Exception as e:
                print(f"获取结果时出错: {str(e)}")
        
        # 等待进度线程结束
        progress_thread.join()
    
    # 写入CSV结果
    with open(output_csv, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(["文本", "l score", "perplexity"])
        for text, l_score, ppl in all_results:
            writer.writerow([text, l_score if l_score is not None else "", round(ppl, 6)])
    print(f"\n批量处理完成！结果已保存至：{os.path.abspath(output_csv)}")


# =============================
# 程序入口
# =============================
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    parser = argparse.ArgumentParser(description="批量处理音视频文件，分类并在同目录生成TXT")
    # 使用相对路径，基于脚本所在位置
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parser.add_argument("-f", "--folder", dest="folder_path", required=False,
                        default=os.path.join(script_dir, "中间结果/切分结果"),
                        help="待处理的文件夹路径")
    parser.add_argument("-o", "--output", dest="output_csv", required=False,
                        default=os.path.join(script_dir, "中间结果/字幕分析结果/fluency_results.csv"),
                        help="输出的CSV文件路径")
    parser.add_argument("-high", "--high_folder", dest="high_folder", required=False,
                        default=os.path.join(script_dir, "中间结果/字幕分析结果/high_score_videos"),
                        help="l score >= -5的文件存放文件夹")
    parser.add_argument("-low", "--low_folder", dest="low_folder", required=False,
                        default=os.path.join(script_dir, "中间结果/字幕分析结果/low_score_videos"),
                        help="l score < -5的文件存放文件夹")
    parser.add_argument("-p", "--processes", dest="num_processes", type=int, default=None,
                        help="并行处理的进程数量（默认使用CPU核心数的一半）")
    args = parser.parse_args()
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)
    os.makedirs(args.high_folder, exist_ok=True)
    os.makedirs(args.low_folder, exist_ok=True)

    # 验证文件夹路径
    if not os.path.isdir(args.folder_path):
        print(f"错误：文件夹 {args.folder_path} 不存在！")
        sys.exit(1)

    # 不再在主进程加载模型，改为在子进程中按需加载
    print("模型将在子进程中按需加载，避免重复加载提高效率")

    # 执行批量处理
    # 注意：模型现在在子进程中按需加载，这里传入的模型参数不会被使用
    batch_process_folder(
        args.folder_path, 
        args.output_csv, 
        None,  # 不再使用主进程中的模型
        None,  # 不再使用主进程中的模型
        args.high_folder,
        args.low_folder,
        args.num_processes
    )
    print("\n所有操作完成！")
    sys.exit(0)