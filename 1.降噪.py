import os
import sys
import subprocess
import shutil
import soundfile as sf
import platform
import concurrent.futures
from queue import Queue
import threading


# -------------------------- 配置参数（修改这里） --------------------------
import os
script_dir = os.path.dirname(os.path.abspath(__file__))
# 获取原始视频目录中的视频文件
video_dir = os.path.join(script_dir, "原始视频")
video_files = [f for f in os.listdir(video_dir) if f.endswith(('.mp4', '.avi', '.mov', '.mkv', '.wmv'))]
if video_files:
    # 修改：默认使用整个目录作为输入，这样会处理所有视频文件
    INPUT_PATH = video_dir
    print(f"找到 {len(video_files)} 个视频文件，将处理整个目录: {INPUT_PATH}")
else:
    # 如果没有找到视频文件，使用目录作为输入（处理所有文件）
    INPUT_PATH = video_dir
    print("未找到特定视频文件，将处理目录中的所有视频")
OUTPUT_DIR = os.path.join(script_dir, "中间结果/降噪结果")      # 结果保存目录
USE_GPU = True              # ✅ 是否启用GPU（CUDA）
NUM_GPUS = 2                # GPU数量，根据实际情况修改
MAX_WORKERS = NUM_GPUS * 8  # 工作线程数，每个GPU分配2个线程
VIDEO_EXTENSIONS = ['.mp4', '.avi', '.mov', '.mkv', '.wmv']  # 支持的视频格式
ADJUST_AUDIO_LENGTH = True # 是否调整音频时长以匹配原始视频，默认不调整
# --------------------------------------------------------------------------


def create_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)
    return path


def is_in_conda_env():
    """检查是否在conda环境中运行"""
    return 'CONDA_PREFIX' in os.environ or 'CONDA_DEFAULT_ENV' in os.environ

def find_demucs_path():
    """尝试找到demucs的可执行文件路径"""
    try:
        # 首先尝试直接运行which命令
        result = subprocess.run(['which', 'demucs'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if result.returncode == 0:
            return result.stdout.strip()
        
        # 如果在conda环境中，尝试在环境目录中查找
        if is_in_conda_env():
            conda_env_path = os.environ.get('CONDA_PREFIX', '')
            possible_paths = [
                os.path.join(conda_env_path, 'bin', 'demucs'),
                os.path.join(conda_env_path, 'Scripts', 'demucs')  # Windows路径
            ]
            for path in possible_paths:
                if os.path.exists(path):
                    return path
    except:
        pass
    
    return None

# 创建GPU队列用于分配GPU
class GPUAllocator:
    def __init__(self, num_gpus):
        self.gpu_queue = Queue()
        for i in range(num_gpus):
            self.gpu_queue.put(i)
    
    def get_gpu(self):
        return self.gpu_queue.get()
    
    def release_gpu(self, gpu_id):
        self.gpu_queue.put(gpu_id)

# 全局GPU分配器
gpu_allocator = GPUAllocator(NUM_GPUS)

def get_media_duration(file_path):
    """使用ffprobe获取媒体文件的精确时长"""
    try:
        cmd = [
            'ffprobe',
            '-v', 'error',
            '-show_entries', 'format=duration',
            '-of', 'default=noprint_wrappers=1:nokey=1',
            file_path
        ]
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if result.returncode == 0:
            return float(result.stdout.strip())
        return None
    except Exception as e:
        print(f"获取媒体时长失败: {e}")
        return None

def normalize_audio_length(input_audio_path, reference_file_path, output_path, adjust_length=True):
    """确保音频文件与参考文件时长一致
    
    Args:
        input_audio_path: 输入音频文件路径
        reference_file_path: 参考文件路径（原始视频）
        output_path: 输出音频文件路径
        adjust_length: 是否调整音频时长以匹配参考文件，默认为True
    """
    # 如果不需要调整时长，直接复制文件并返回
    if not adjust_length:
        print(f"不执行音频时长调整，直接使用原始音频长度")
        shutil.copy2(input_audio_path, output_path)
        return output_path
    
    # 获取参考文件时长
    ref_duration = get_media_duration(reference_file_path)
    if ref_duration is None:
        print(f"无法获取参考文件时长: {reference_file_path}")
        # 如果无法获取参考时长，至少复制文件
        shutil.copy2(input_audio_path, output_path)
        return output_path
    
    # 获取输入音频时长
    input_duration = get_media_duration(input_audio_path)
    if input_duration is None:
        print(f"无法获取输入音频时长: {input_audio_path}")
        shutil.copy2(input_audio_path, output_path)
        return output_path
    
    # 如果时长差异超过0.1秒，则进行调整
    if abs(input_duration - ref_duration) > 0.1:
        print(f"调整音频时长: {input_duration:.3f}s → {ref_duration:.3f}s")
        try:
            # 使用FFmpeg精确调整音频时长，保持音质
            cmd = [
                'ffmpeg', '-i', input_audio_path,
                '-af', f'atempo={input_duration/ref_duration}',
                '-acodec', 'libmp3lame', '-q:a', '2',  # 高质量MP3编码
                '-map_metadata', '0',  # 保留元数据
                '-y', output_path
            ]
            result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if result.returncode != 0:
                print(f"音频时长调整失败: {result.stderr}")
                shutil.copy2(input_audio_path, output_path)
        except Exception as e:
            print(f"音频时长调整异常: {e}")
            shutil.copy2(input_audio_path, output_path)
    else:
        print(f"音频时长匹配，无需调整: {input_duration:.3f}s")
        shutil.copy2(input_audio_path, output_path)
    
    return output_path

def extract_vocal_from_file(input_file, output_dir, gpu_id=None):
    """使用命令行调用demucs从单个文件提取人声，并确保输出音频与原始视频时长一致"""
    print(f"[1/3] 开始从文件提取人声: {os.path.basename(input_file)} (GPU: {gpu_id if gpu_id is not None else 'Auto'})")
    
    # 检查是否在conda环境中
    if not is_in_conda_env():
        print("⚠️  警告: 未检测到conda环境。demucs可能未安装或无法访问。")
    
    # 查找demucs路径
    demucs_path = find_demucs_path()
    if not demucs_path:
        print("⚠️  警告: 未找到demucs可执行文件，将使用原始音频作为后备。")
        # 直接返回后备处理结果
        filename = os.path.splitext(os.path.basename(input_file))[0]
        fallback_path = os.path.join(output_dir, f"{filename}_original.wav")
        final_output_path = os.path.join(output_dir, f"{filename}_vocals.mp3")
        try:
            # 先提取原始音频
            subprocess.run(
                ['ffmpeg', '-i', input_file, '-vn',  '-acodec', 'copy', fallback_path],
                check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
            # 确保音频时长与原始视频一致
            normalize_audio_length(fallback_path, input_file, final_output_path)
            print(f"  已使用原始音频作为后备并确保时长一致: {final_output_path}")
            return final_output_path
        except Exception as e:
            print(f"  后备处理也失败: {e}")
            raise e

    try:
        # ------------------ ✅ 构建命令 ------------------
        command = [
            demucs_path,
            '--mp3',
            input_file,
            '-o', output_dir,
            '--two-stems', 'vocals'
        ]

        # ✅ 如果启用GPU，则添加 -d cuda:gpu_id
        if USE_GPU:
            if gpu_id is not None:
                command.extend(['-d', f'cuda:{gpu_id}'])
            else:
                command.extend(['-d', 'cuda'])
        else:
            command.extend(['-d', 'cpu'])

        print(f"  执行命令: {' '.join(command)}")

        # --------------------------------------------------
        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )

        if result.returncode != 0:
            error_msg = result.stderr if result.stderr else "未知错误"
            print(f"  错误输出: {error_msg}")
            raise Exception(f"demucs执行失败: {error_msg}")

        filename = os.path.splitext(os.path.basename(input_file))[0]
        expected_vocal_path = os.path.join(output_dir, 'htdemucs', filename, 'vocals.mp3')

        if not os.path.exists(expected_vocal_path):
            print(f"  未找到预期路径: {expected_vocal_path}")
            print(f"  开始搜索可能的人声文件...")

            vocal_files = []
            for root, dirs, files in os.walk(output_dir):
                if 'vocals.mp3' in files:
                    vocal_files.append(os.path.join(root, 'vocals.mp3'))

            if not vocal_files:
                raise Exception("未找到任何人声文件")

            expected_vocal_path = max(vocal_files, key=os.path.getctime)
            print(f"  找到人声文件: {expected_vocal_path}")

        # 创建最终输出路径
        final_output_path = os.path.join(output_dir, f"{filename}_vocals.mp3")
            
        # 确保输出的人声音频与原始视频时长一致（根据配置决定是否调整）
        print("  处理音频文件...")
        normalize_audio_length(expected_vocal_path, input_file, final_output_path, adjust_length=ADJUST_AUDIO_LENGTH)
        
        print(f"人声提取完成：{final_output_path}")
        return final_output_path

    except Exception as e:
        print(f"人声提取失败: {e}")

        # 创建后备音频文件
        filename = os.path.splitext(os.path.basename(input_file))[0]
        fallback_path = os.path.join(output_dir, f"{filename}_original.wav")
        final_output_path = os.path.join(output_dir, f"{filename}_vocals.mp3")

        try:
            subprocess.run(
                # ['ffmpeg', '-i', input_file, '-acodec', 'pcm_s16le', '-ar', '44100', fallback_path],
                ['ffmpeg', '-i', input_file, '-vn',  '-acodec', 'copy', fallback_path],
                check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
            # 确保后备音频时长与原始视频一致（根据配置决定是否调整）
            normalize_audio_length(fallback_path, input_file, final_output_path, adjust_length=ADJUST_AUDIO_LENGTH)
            print(f"  已使用原始音频作为后备并确保时长一致: {final_output_path}")
            return final_output_path
        except Exception as fallback_e:
            print(f"  后备处理也失败: {fallback_e}")
            raise e


def process_single_file(file_info):
    """处理单个文件的函数，用于并行执行"""
    video_file, output_dir = file_info
    gpu_id = None
    
    try:
        # 如果启用GPU，从分配器获取GPU ID
        if USE_GPU and NUM_GPUS > 0:
            gpu_id = gpu_allocator.get_gpu()
        
        result_path = extract_vocal_from_file(video_file, output_dir, gpu_id)
        return (video_file, result_path), None
    except Exception as e:
        error_msg = f"处理文件 {os.path.basename(video_file)} 时出错: {e}"
        print(error_msg)
        return None, (video_file, error_msg)
    finally:
        # 释放GPU资源
        if USE_GPU and NUM_GPUS > 0 and gpu_id is not None:
            gpu_allocator.release_gpu(gpu_id)

def extract_vocals(input_path, output_dir):
    """处理单个文件或目录中的所有视频文件，支持并行处理"""
    create_dir(output_dir)
    
    processed_files = []
    failed_files = []
    
    # 检查输入是文件还是目录
    if os.path.isfile(input_path):
        # 处理单个文件
        if any(input_path.lower().endswith(ext) for ext in VIDEO_EXTENSIONS) or input_path.lower().endswith('.wav') or input_path.lower().endswith('.mp3'):
            result, error = process_single_file((input_path, output_dir))
            if result:
                processed_files.append(result)
            else:
                failed_files.append(error[0])  # 添加失败的文件路径
        else:
            print(f"跳过文件 {input_path}，不支持的文件格式")
            failed_files.append(input_path)
    else:
        # 处理目录中的所有视频文件
        print(f"开始处理目录: {input_path}")
        video_files = []
        
        for file in os.listdir(input_path):
            file_path = os.path.join(input_path, file)
            if os.path.isfile(file_path) and any(file.lower().endswith(ext) for ext in VIDEO_EXTENSIONS):
                video_files.append(file_path)
        
        if not video_files:
            print(f"在目录 {input_path} 中未找到任何视频文件")
            return [], []
        
        print(f"找到 {len(video_files)} 个视频文件，开始并行处理...")
        print(f"使用 {NUM_GPUS} 个GPU，最大工作线程数: {MAX_WORKERS}")
        
        # 准备任务参数
        task_args = [(video_file, output_dir) for video_file in video_files]
        
        # 使用线程池并行处理
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            # 提交所有任务
            future_to_file = {executor.submit(process_single_file, args): args[0] for args in task_args}
            
            # 处理完成的任务
            for future in concurrent.futures.as_completed(future_to_file):
                video_file = future_to_file[future]
                try:
                    result, error = future.result()
                    if result:
                        print(f"✅ 完成: {os.path.basename(video_file)}")
                        processed_files.append(result)
                    else:
                        failed_files.append(error[0])  # 添加失败的文件路径
                except Exception as e:
                    print(f"处理文件时发生意外错误 {os.path.basename(video_file)}: {e}")
                    failed_files.append(video_file)
    
    return processed_files, failed_files

def main():
    # 显示当前环境信息
    print(f"当前Python: {sys.executable}")
    print(f"操作系统: {platform.system()} {platform.release()}")
    print(f"是否在conda环境: {'是' if is_in_conda_env() else '否'}")
    if is_in_conda_env():
        print(f"当前conda环境: {os.environ.get('CONDA_DEFAULT_ENV', '未知')}")
    
    demucs_path = find_demucs_path()
    print(f"找到的demucs路径: {demucs_path or '未找到'}")
    
    if not os.path.exists(INPUT_PATH):
        print(f"错误：文件不存在 - {INPUT_PATH}")
        return

    try:
        print(f"\n开始处理输入: {INPUT_PATH}")
        processed_files, failed_files = extract_vocals(INPUT_PATH, OUTPUT_DIR)
        
        print("\n===== 处理完成！ =====")
        print(f"成功处理: {len(processed_files)} 个文件")
        print(f"处理失败: {len(failed_files)} 个文件")
        
        if failed_files:
            print("\n失败的文件:")
            for file in failed_files:
                print(f"  - {os.path.basename(file)}")
        
    except Exception as e:
        print(f"处理失败：{e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
