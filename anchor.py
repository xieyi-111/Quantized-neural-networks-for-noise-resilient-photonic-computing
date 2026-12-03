import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from dataset import YOLODataset, yolo_collate_fn
from torch.utils.data import DataLoader




batch_size = 128
img_size = 320
img_dir = 'data/images/train/'
dataset = YOLODataset(img_dir, quantize=False, img_size=img_size)
dataloader = DataLoader(dataset,batch_size,shuffle=True,collate_fn=yolo_collate_fn)

boxes = []
for imgs, labels in dataloader:
    for label in labels:
        boxes.append(label[:,3:])


boxes = np.vstack(boxes) * img_size
print(boxes.shape)

# K-means 聚类，设定 K 为锚框的个数
k = 2

# 使用 KMeans 聚类算法，获取 K 个簇的中心点
kmeans = KMeans(n_clusters=k, random_state=5)
kmeans.fit(boxes)

# 获取聚类的中心点，这些中心点就是我们要选择的 anchor
anchors = kmeans.cluster_centers_

# 打印结果
print("选择的 anchors（锚框尺寸）:")
print(anchors)

# 保存结果
np.savetxt('data/anchor.txt',anchors.flatten())

# 可视化数据点和 anchor 框
plt.scatter(boxes[:, 0], boxes[:, 1], c='blue', label='Ground Truth Boxes')
plt.scatter(anchors[:, 0], anchors[:, 1], c='red', marker='x', label='Anchor Boxes')
plt.xlabel('Width')
plt.ylabel('Height')
plt.legend()
plt.savefig('anchor.png')