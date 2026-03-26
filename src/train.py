import torch
from torch import nn, optim

from tqdm import tqdm   # 进度条工具

from config import *
from dataset import get_dataloader  # 获取数据加载器
from model import InputMethodModel  # 模型

# 定义训练引擎函数：训练一个epoch，返回平均损失
def train_one_epoch(model, train_loader, loss, optimizer, device):
    model.train()

    total_loss = 0

    # 按批次进行迭代
    for input, target in tqdm(train_loader, desc='训练：'):
        input, target = input.to(device), target.to(device)
        # 前向传播
        output = model(input)
        # 计算损失
        loss_value = loss(output, target)
        # 反向传播
        loss_value.backward()
        # 更新参数
        optimizer.step()
        # 梯度清零
        optimizer.zero_grad()
        # 累加损失
        total_loss += loss_value.item()
    return total_loss / len(train_loader)

# 训练整体流程
def train():
    # 1. 定义设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 2. 创建数据加载器
    train_loader = get_dataloader()

    # 3. 获取词表
    with open( MODEL_DIR/VOCAB_FILE, 'r', encoding='utf-8') as f:
        # 读取每一行
        vocab_list = [ token.strip() for token in f.readlines() ]

    # 4. 定义模型
    model = InputMethodModel(vocab_size=len(vocab_list)).to(device)

    # 5. 定义损失函数
    loss = nn.CrossEntropyLoss()

    # 6. 定义优化器
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 7. 核心训练流程，按epoch进行迭代
    min_loss = float('inf')     # 记录最小训练损失
    for epoch in range(EPOCHS):
        print("="*10, f"EPOCH:{epoch+1}", "="*10)
        this_loss = train_one_epoch(model, train_loader, loss, optimizer, device)
        print("本轮训练损失:", this_loss)

        # 判断损失是否下降，保存最优模型
        if this_loss < min_loss:
            min_loss = this_loss
            torch.save( model.state_dict(), MODEL_DIR / BEST_MODEL )
            print("模型保存成功！")

if __name__ == '__main__':
    train()