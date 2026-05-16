import json

# 原始文件路径
input_file = 'vrp_10_70_100.json'
# 输出文件路径
output_file = 'vrp_10_70_100_8+9.json'

# 读取原始数据
with open(input_file, 'r', encoding='utf-8') as f:
    data = json.load(f)

# 提取最后两个样本
last_two_samples = data[-2:]

# 写入新文件
with open(output_file, 'w', encoding='utf-8') as f:
    json.dump(last_two_samples, f, indent=2)

print(f"已成功提取最后两个样本并保存到 {output_file}")
