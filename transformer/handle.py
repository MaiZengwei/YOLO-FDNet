
import os


def clean_yolo_annotations(input_file_path, output_file_path):
    try:
        with open(input_file_path, 'r') as input_file:
            lines = input_file.readlines()

        cleaned_lines = []
        for line in lines:
            parts = line.strip().split()
            # 只保留前5个值
            cleaned_line = ' '.join(parts[:5])
            cleaned_lines.append(cleaned_line)

        with open(output_file_path, 'w') as output_file:
            for line in cleaned_lines:
                output_file.write(line + '\n')

    except FileNotFoundError:
        print(f"错误: 未找到文件 {input_file_path}")
    except Exception as e:
        print(f"错误: 发生了一个未知错误: {e}")


def batch_clean_yolo_annotations(input_dir, output_dir):
    # 如果输出目录不存在，则创建
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 遍历输入目录下的所有文件
    for filename in os.listdir(input_dir):
        if filename.endswith('.txt'):
            input_file_path = os.path.join(input_dir, filename)
            output_file_path = os.path.join(output_dir, filename)
            clean_yolo_annotations(input_file_path, output_file_path)
            print(f"处理完成: {filename}")


if __name__ == "__main__":
    input_directory = 'F:/mai/feature_extract/YOLOV11/datasets/DOTAv1.0-obb/labels/val'  # 替换为你的输入目录路径
    output_directory = 'F:/mai/feature_extract/YOLOV11/datasets/DOTAv1.0-obb/labels/val-ok'  # 替换为你想要保存的输出目录路径
    batch_clean_yolo_annotations(input_directory, output_directory)
