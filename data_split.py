import os
import random
import shutil

# 将数据进行分割，80%训练集，20%验证集

train_path = 'data/images/train/'
valid_path = 'data/images/valid/'

os.makedirs(train_path, exist_ok=True)
os.makedirs(valid_path, exist_ok=True)
os.makedirs(train_path.replace('images','labels'), exist_ok=True)
os.makedirs(valid_path.replace('images','labels'), exist_ok=True)

image_list = os.listdir(train_path)
train_size = int(0.8*len(image_list))
valid_size = len(image_list) - train_size
print(image_list[:10],train_size,valid_size)
random.shuffle(image_list)
print(image_list[:10])
files_to_move = image_list[:valid_size]
for file in files_to_move:
    source_path = os.path.join(train_path, file)
    destination_path = os.path.join(valid_path, file)
    
    shutil.move(source_path, destination_path)

    source_label_path = source_path.replace('images','labels').replace('jpg','txt')
    destination_label_path = destination_path.replace('images','labels').replace('jpg','txt')

    shutil.move(source_label_path, destination_label_path)