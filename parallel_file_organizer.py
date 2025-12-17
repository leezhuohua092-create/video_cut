import os
import csv
import shutil
from pathlib import Path
import concurrent.futures

# 设置正确的路径 - 使用绝对路径以确保一致性
script_dir = Path(os.path.abspath(__file__)).parent
print(f"脚本目录: {script_dir}")

# 直接设置绝对路径以避免路径解析错误
base_dir = script_dir
print(f"基础目录: {base_dir}")

target_root_dir = base_dir / "最终输出"
print(f"目标根目录: {target_root_dir}")

# 源文件夹（视频所在位置）
source_dir = base_dir / "中间结果" / "切分结果"
print(f"源文件夹: {source_dir}")
print(f"源文件夹存在: {source_dir.exists()}")

# 验证源目录存在
if not source_dir.exists():
    print(f"错误: 源文件夹不存在: {source_dir}")
    print("请检查路径是否正确，或是否已执行切分步骤")
    exit(1)
if not source_dir.is_dir():
    print(f"错误: {source_dir} 不是一个目录")
    exit(1)

# CSV文件路径
csv_file = target_root_dir / "results" / "results.csv"
print(f"CSV文件路径: {csv_file}")
print(f"CSV文件存在: {csv_file.exists()}")

# 验证CSV文件存在
if not csv_file.exists():
    print(f"错误: CSV文件不存在: {csv_file}")
    print("请检查路径是否正确，或是否已生成结果CSV文件")
    exit(1)
if not csv_file.is_file():
    print(f"错误: {csv_file} 不是一个文件")
    exit(1)

# 创建目标文件夹
folder_structure = {
    "0": lambda x: x == 0,
    "0-25%": lambda x: 0 < x < 25,
    "25-50%": lambda x: 25 <= x < 50,
    "50-70%": lambda x: 50 <= x < 70,
    "70-100%": lambda x: 70 <= x < 100,
    "100%+": lambda x: x >= 100,
    "1s": lambda x, duration: duration < 1
}

# 创建文件夹 - 在最终输出目录下创建分类文件夹
for folder_name in folder_structure.keys():
    if folder_name != "1s":  # 单独处理小于1秒的文件夹
        folder_path = target_root_dir / folder_name
        folder_path.mkdir(exist_ok=True)

# 创建小于1秒的文件夹
less_than_1s_folder = target_root_dir / "1s"
less_than_1s_folder.mkdir(exist_ok=True)

# 由于现在是从源文件夹复制到最终输出的分组中，不再需要移回函数
# 保留此函数但注释掉具体实现，以便将来如果需要可以恢复
def move_files_back():
    print("此功能当前不需要，因为我们正在从源文件夹复制到最终输出的分组中")
    # files_to_move = []
    # 
    # # 收集所有子文件夹中的文件
    # for folder_name in folder_structure.keys():
    #     if folder_name != "1s":
    #         folder_path = target_root_dir / folder_name
    #         if folder_path.exists():
    #             for file in folder_path.iterdir():
    #                 if file.is_file():
    #                     files_to_move.append((file, target_root_dir))
    # 
    # # 收集小于1秒文件夹中的文件
    # less_than_1s_folder = target_root_dir / "1s"
    # if less_than_1s_folder.exists():
    #     for file in less_than_1s_folder.iterdir():
    #         if file.is_file():
    #             files_to_move.append((file, target_root_dir))
    
    # 并行移回文件
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        futures = [executor.submit(move_single_file, src, dst) for src, dst in files_to_move]
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except Exception as e:
                print(f"移回文件出错: {str(e)}")

def move_single_file(src, dst):
    try:
        dst_path = dst / src.name
        shutil.move(str(src), str(dst_path))  # 使用移动操作
        print(f"移动文件: {src.name} -> {dst.name}")
    except Exception as e:
        print(f"移动文件出错: {src.name}, 错误: {str(e)}")

# 移动单个文件对（视频和文本）
def move_file_pair(video_file, text_file, target_folder):
    try:
        # 确保目标文件夹存在
        if not target_folder.exists():
            print(f"警告: 目标文件夹不存在: {target_folder}，尝试创建")
            try:
                target_folder.mkdir(parents=True, exist_ok=True)
                print(f"已创建目标文件夹: {target_folder}")
            except Exception as mkdir_error:
                print(f"错误: 无法创建目标文件夹 {target_folder}: {str(mkdir_error)}")
                return
        
        # 跟踪成功和失败的文件
        video_success = False
        text_success = False
        
        # 检查视频文件名是否为空
        if video_file:
            try:
                src_video = source_dir / video_file
                print(f"尝试复制视频: {src_video}")
                
                # 确保源路径是文件而不是目录
                if src_video.exists():
                    if src_video.is_file():
                        dst_video = target_folder / video_file
                                # 使用move操作
                        shutil.move(str(src_video), str(dst_video))
                        print(f"成功移动视频文件: {video_file} -> {target_folder.name}")
                        video_success = True
                    else:
                        print(f"警告: {video_file} 是一个目录，不是文件，跳过")
                else:
                    print(f"错误: 源视频文件不存在: {src_video}")
            except Exception as video_error:
                print(f"移动视频文件出错: {video_file}, 错误: {str(video_error)}")
        
        # 检查文本文件名是否为空
        if text_file:
            try:
                src_text = source_dir / text_file
                print(f"尝试复制文本文件: {src_text}")
                
                # 确保源路径是文件而不是目录
                if src_text.exists():
                    if src_text.is_file():
                        dst_text = target_folder / text_file
                        shutil.move(str(src_text), str(dst_text))
                        print(f"成功移动文本文件: {text_file} -> {target_folder.name}")
                        text_success = True
                    else:
                        print(f"警告: {text_file} 是一个目录，不是文件，跳过")
                else:
                    print(f"文本文件不存在: {src_text}，跳过")
            except Exception as text_error:
                print(f"移动文本文件出错: {text_file}, 错误: {str(text_error)}")
        
        # 返回处理结果
        return video_success or text_success
    except Exception as e:
        print(f"移动文件对出错: {video_file}, {text_file}, 错误: {str(e)}")
        return False

# 由于我们直接从源文件夹复制到目标文件夹，不再需要先移回操作
print("直接从源文件夹复制到最终输出的分组中...")

# 读取CSV文件并收集需要移动的文件
file_moves = []
print(f"开始读取CSV文件: {csv_file}")

# 记录缺失的文件
missing_files = []

with open(csv_file, 'r', encoding='utf-8') as f:
    reader = csv.reader(f)
    header = next(reader)  # 跳过表头
    print(f"CSV表头: {header}")
    
    # 找到相关列的索引
    try:
        positive_ratio_index = header.index("模型总活跃时长/VAD时长")
        video_name_index = header.index("文件名")
        video_duration_index = header.index("视频总时长(秒)")
        print(f"找到列索引 - 文件名: {video_name_index}, 视频总时长: {video_duration_index}, 模型总活跃时长/VAD时长: {positive_ratio_index}")
    except ValueError as e:
        print(f"错误: 在CSV中找不到列 - {str(e)}")
        # 尝试打印整个CSV的前几行以进行调试
        print("CSV前几行内容:")
        # 重新打开文件并读取前几行
        f.seek(0)
        for i, debug_row in enumerate(reader):
            if i < 3:  # 只打印前3行
                print(f"行 {i}: {debug_row}")
            else:
                break
        exit(1)
    
    # 统计处理的行数
    row_count = 0
    added_count = 0
    missing_count = 0
    
    for row in reader:
        row_count += 1
        try:
            video_file = row[video_name_index]
            # 确保视频文件名包含.mp4扩展名
            if not video_file.endswith('.mp4'):
                video_file += '.mp4'
            
            # 验证视频文件是否存在
            src_video_path = source_dir / video_file
            if not src_video_path.exists() or not src_video_path.is_file():
                print(f"警告: 视频文件不存在或不是文件: {src_video_path}")
                missing_files.append(str(src_video_path))
                missing_count += 1
                # 即使视频文件不存在，我们仍然继续处理其他行
                continue
            
            # 为文本文件创建对应的文件名
            text_file = video_file.replace('.mp4', '.txt')
            # 由于"模型总活跃时长/VAD时长"是比例值，乘以100转换为百分比
            positive_ratio = float(row[positive_ratio_index]) * 100
            video_duration = float(row[video_duration_index])
            
            # 确定目标文件夹
            target_folder = None
            
            # 首先检查是否小于1秒
            if video_duration < 1:
                target_folder = target_root_dir / "1s"
            else:
                # 根据正例段占比确定文件夹
                for folder_name, condition in folder_structure.items():
                    if folder_name != "1s" and condition(positive_ratio):
                        target_folder = target_root_dir / folder_name
                        break
            
            if target_folder:
                file_moves.append((video_file, text_file, target_folder))
                added_count += 1
                # 每10个文件打印一次进度
                if added_count % 10 == 0:
                    print(f"已处理 {added_count} 个文件")
                # 调试：打印第一个文件的信息
                if added_count == 1:
                    print(f"第一个文件: {video_file}, 比例: {positive_ratio}%, 时长: {video_duration}秒, 目标文件夹: {target_folder}")
            else:
                print(f"警告: 无法确定目标文件夹，比例值: {positive_ratio}%")
        
        except Exception as e:
            print(f"处理行时出错 (行 {row_count}): {row}, 错误: {str(e)}")
    
    print(f"CSV处理完成 - 共处理 {row_count} 行，添加 {added_count} 个文件移动任务")
    if missing_count > 0:
        print(f"警告: 检测到 {missing_count} 个缺失的视频文件")
        # 可以选择将缺失文件列表写入日志文件
        if missing_files:
            log_file = target_root_dir / "missing_files.log"
            try:
                with open(log_file, 'w', encoding='utf-8') as log:
                    for file_path in missing_files:
                        log.write(file_path + '\n')
                print(f"已将缺失文件列表写入: {log_file}")
            except Exception as log_error:
                print(f"无法写入缺失文件日志: {str(log_error)}")

# 并行移动文件
print(f"开始并行移动文件，共 {len(file_moves)} 个文件对")

# 导入系统模块以获取CPU核心数
import multiprocessing

def safe_move_file_pair_with_retry(video_file, text_file, folder, max_retries=2):
    """带重试机制的文件移动函数"""
    retries = 0
    while retries <= max_retries:
        try:
            result = move_file_pair(video_file, text_file, folder)
            if result:
                return True
            # 如果结果为False但没有抛出异常，可能是文件不存在，不再重试
            return False
        except Exception as e:
            retries += 1
            if retries <= max_retries:
                print(f"移动文件失败，正在重试 ({retries}/{max_retries}): {video_file}, 错误: {str(e)}")
                # 重试前短暂休眠
                import time
                time.sleep(0.5)
            else:
                print(f"移动文件失败，已达到最大重试次数: {video_file}, 错误: {str(e)}")
                return False

# 先检查文件移动列表是否为空
if not file_moves:
    print("警告: 文件移动列表为空，没有文件需要移动")
else:
    # 动态确定线程池大小
    cpu_count = multiprocessing.cpu_count()
    # 根据CPU核心数设置线程数，但不超过一个合理的最大值
    # 对于I/O密集型操作，可以使用稍多的线程
    max_workers = min(cpu_count * 2, 8)  # 最多8个线程
    print(f"系统CPU核心数: {cpu_count}, 线程池大小: {max_workers}")
    
    # 为了调试，先尝试移动第一个文件
    print("调试: 先尝试移动第一个文件")
    first_video, first_text, first_folder = file_moves[0]
    print(f"调试文件信息: 视频={first_video}, 文本={first_text}, 目标={first_folder}")
    success = safe_move_file_pair_with_retry(first_video, first_text, first_folder)
    print(f"第一个文件处理{'成功' if success else '失败'}")
    
    # 然后并行移动其余文件
    if len(file_moves) > 1:
        remaining_files = file_moves[1:]
        print(f"开始并行移动剩余 {len(remaining_files)} 个文件")
        
        # 批次处理，避免一次性提交过多任务
        batch_size = min(50, max_workers * 5)  # 每个批次的大小
        total_batches = (len(remaining_files) + batch_size - 1) // batch_size
        print(f"将文件分成 {total_batches} 个批次处理，每批最多 {batch_size} 个文件")
        
        completed = 0
        for batch_num in range(total_batches):
            start_idx = batch_num * batch_size
            end_idx = min(start_idx + batch_size, len(remaining_files))
            batch = remaining_files[start_idx:end_idx]
            
            print(f"处理批次 {batch_num + 1}/{total_batches}: {len(batch)} 个文件")
            
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {executor.submit(safe_move_file_pair_with_retry, video, text, folder): (video, text, folder) 
                          for video, text, folder in batch}
                
                for future in concurrent.futures.as_completed(futures):
                    video, text, folder = futures[future]
                    try:
                        success = future.result()
                        completed += 1
                        if completed % 10 == 0:
                            print(f"已完成 {completed} 个文件移动任务 (总进度: {completed}/{len(remaining_files)})")
                    except Exception as e:
                        print(f"并行移动出错: {video}, {text}, 错误: {str(e)}")
    
    print(f"文件移动完成，共处理 {len(file_moves)} 个文件对")

print("文件分类完成！")