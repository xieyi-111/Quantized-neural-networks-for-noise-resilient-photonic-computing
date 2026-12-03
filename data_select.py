import os
import shutil

# 输入和输出路径
input_txt = "original_data/VehicleInfo.txt"  # 替换为您的标注文件路径
img_dir = 'original_data/JPEGImages'
output_img_dir = "data/images/train"
output_lab_dir = 'data/labels/train'           # YOLO格式标注输出目录
os.makedirs(output_img_dir, exist_ok=True)
os.makedirs(output_lab_dir, exist_ok=True)

# 需要排除的类别
exclude_classes = {"Bus", "Truck", "Minivan"}

# 新的合并类别
new_class = "car"
new_class_id = 0

def convert_to_yolo(line):
    parts = line.strip().split()
    img_name = parts[0]
    img_w, img_h = int(parts[2]), int(parts[1])
    num_objects = int(parts[3])

    # 去除目标数量大于5的图片
    if num_objects > 5:
        return None, None

    objects = []
    current_pos = 4  # 第一个类别开始的位置
    
    for _ in range(num_objects):
        class_name = parts[current_pos]
        x1 = int(parts[current_pos + 1])
        y1 = int(parts[current_pos + 2])
        x2 = int(parts[current_pos + 3])
        y2 = int(parts[current_pos + 4])
        current_pos += 5
        
        # 如果类别在排除列表中，跳过这个目标
        if class_name in exclude_classes:
            return None, None
        
        # 归一化坐标 (YOLO格式)
        x_center = (x1 + x2) / 2 / img_w
        y_center = (y1 + y2) / 2 / img_h
        width = (x2 - x1) / img_w
        height = (y2 - y1) / img_h

        # 去除太小和太大的目标
        if width < 0.1 or height < 0.1 or width > 0.5 or height > 0.6:
            return None, None

        # 检查是否越界（确保在[0,1]之间）
        x_center = max(0, min(1, x_center))
        y_center = max(0, min(1, y_center))
        width = max(0, min(1, width))
        height = max(0, min(1, height))
        
        objects.append(f"{new_class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
    
    return img_name, "\n".join(objects)

# 处理输入文件
with open(input_txt, "r") as f:
    lines = f.readlines()

# 统计信息
total_images = 0
filtered_images = 0
kept_images = 0

for line in lines:
    total_images += 1
    img_name, yolo_annotations = convert_to_yolo(line)
    
    if yolo_annotations is None:
        filtered_images += 1
        continue
    
    # 写入YOLO格式的标注文件
    output_txt = os.path.join(output_lab_dir, os.path.splitext(img_name)[0] + ".txt")
    with open(output_txt, "w") as f:
        f.write(yolo_annotations)

    shutil.copy(os.path.join(img_dir,img_name),os.path.join(output_img_dir,img_name))
    kept_images += 1

print(f"处理完成！")
print(f"总图片数: {total_images}")
print(f"过滤掉的图片数（含Bus/Truck）: {filtered_images}")
print(f"保留的图片数: {kept_images}")