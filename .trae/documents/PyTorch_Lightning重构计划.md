# PyTorch Lightning 重构计划

## 项目概述

本项目是一个基于PyTorch的图像字幕生成模型，采用Encoder-Decoder架构（ResNet101 + LSTM with Attention）。现需要使用PyTorch Lightning进行重构，实现模块化、标准化的深度学习训练流程。

---

## 一、现有代码架构分析

### 1.1 当前模块结构

| 文件 | 职责 |
|------|------|
| `models.py` | 定义Encoder（ResNet101）和DecoderWithAttention（LSTM + Attention）模型 |
| `datasets.py` | CaptionDataset类，继承PyTorch Dataset，处理HDF5图像数据和JSON字幕数据 |
| `train.py` | 训练循环，包含train()和validate()函数，手动管理数据加载、优化器、学习率调度 |
| `utils.py` | 工具函数：create_input_files、save_checkpoint、AverageMeter、clip_gradient等 |
| `eval.py` | Beam Search推理和BLEU-4评估 |

### 1.2 现有问题

1. **训练逻辑与模型耦合**：训练循环、验证逻辑与模型定义混在一起
2. **数据加载分散**：数据预处理、DataLoader创建在train.py中硬编码
3. **缺乏统一配置管理**：超参数分散在全局变量中
4. **日志记录简陋**：仅使用print输出，没有统一的日志系统
5. **Checkpoint管理原始**：手动实现保存和加载逻辑
6. **缺少早停机制**：使用自定义的epochs_since_improvement计数

---

## 二、重构目标

使用PyTorch Lightning实现以下目标：

1. **DataModule标准化**：封装数据加载、预处理、数据分割
2. **LitModule模块化**：封装模型、前向传播、训练/验证/测试步骤
3. **日志集成**：集成TensorBoard/WandB
4. **断点续训**：ModelCheckpoint回调
5. **回调功能**：早停(EarlyStopping)、学习率调度(ReduceLROnPlateau)、梯度裁剪
6. **代码规范**：符合PEP 8，添加文档字符串
7. **性能保持**：保留原有模型功能，确保测试集性能不下降

---

## 三、重构详细计划

### 3.1 创建数据模块 (data_module.py)

**目标**：实现LightningDataModule封装数据加载

**任务**：
- [ ] 创建CaptionDataModule类，继承LightningDataModule
- [ ] 实现__init__：接收data_folder、data_name、batch_size、num_workers等参数
- [ ] 实现setup(stage)：根据stage加载训练/验证/测试数据集
- [ ] 实现train_dataloader、val_dataloader、test_dataloader
- [ ] 迁移数据预处理transforms逻辑
- [ ] 添加word_map加载和管理

### 3.2 创建LitModule模块 (lit_model.py)

**目标**：实现LightningModule封装模型和训练逻辑

**任务**：
- [ ] 创建ImageCaptioningLitModule类，继承LightningModule
- [ ] 实现__init__：初始化Encoder、Decoder、配置参数
- [ ] 实现forward()：封装前向传播逻辑
- [ ] 实现training_step()：训练步骤，包含loss计算
- [ ] 实现validation_step()：验证步骤，计算BLEU-4
- [ ] 实现test_step()：测试步骤
- [ ] 配置configure_optimizers()：设置优化器和学习率调度
- [ ] 添加grad_clip逻辑
- [ ] 迁移pack_padded_sequence处理逻辑

### 3.3 重构训练脚本 (train_pl.py)

**目标**：使用Trainer简化训练循环

**任务**：
- [ ] 创建新的训练脚本
- [ ] 配置Trainer：设置max_epochs、gpus、accelerator
- [ ] 配置ModelCheckpoint：保存最佳模型
- [ ] 配置EarlyStopping：基于validation BLEU-4早停
- [ ] 配置LearningRateMonitor：监控学习率
- [ ] 配置TensorBoardLogger或WandbLogger
- [ ] 实现断点续训功能（通过resume_from_checkpoint）
- [ ] 添加梯度裁剪配置

### 3.4 更新评估脚本 (eval_pl.py)

**目标**：使用重构后的模型进行推理

**任务**：
- [ ] 创建新的评估脚本
- [ ] 加载Lightning模型checkpoint
- [ ] 实现beam search推理
- [ ] 计算BLEU-4评分

### 3.5 回调功能实现

**任务**：
- [ ] EarlyStopping回调：监控validation BLEU-4
- [ ] LearningRateScheduler：实现ReduceLROnPlateau或StepLR
- [ ] GradientClipping：通过Trainer配置或training_step中实现
- [ ] ModelCheckpoint：保存最佳/最新checkpoint

### 3.6 日志集成

**任务**：
- [ ] 集成TensorBoardLogger：
  - 记录训练/验证loss
  - 记录Top-5准确率
  - 记录BLEU-4分数
  - 可选：记录注意力权重可视化

### 3.7 断点续训支持

**任务**：
- [ ] 确保模型state_dict正确保存
- [ ] 确保优化器state正确保存
- [ ] 确保训练状态（epoch、best_bleu4等）正确恢复
- [ ] 实现从checkpoint恢复训练

### 3.8 代码规范与文档

**任务**：
- [ ] 添加详细的docstrings
- [ ] 遵循PEP 8规范
- [ ] 添加类型提示（type hints）
- [ ] 创建配置类管理超参数

---

## 四、重构后的目录结构

```
project/
├── models.py              # 保持不变（模型架构）
├── datasets.py            # 保持不变（Dataset类）
├── utils.py               # 保持不变（工具函数）
├── data_module.py         # 新增：LightningDataModule
├── lit_model.py          # 新增：LightningModule
├── train_pl.py           # 新增：Lightning训练脚本
├── eval_pl.py            # 新增：Lightning评估脚本
├── config.py             # 新增：配置管理
└── requirements.txt       # 更新：添加pytorch-lightning
```

---

## 五、重构实现步骤

### 步骤1：准备阶段
1. 检查并安装pytorch-lightning依赖
2. 创建config.py统一管理超参数

### 步骤2：DataModule实现
1. 创建data_module.py
2. 实现CaptionDataModule类
3. 测试数据加载

### 步骤3：LitModule实现
1. 创建lit_model.py
2. 实现ImageCaptioningLitModule
3. 实现training/validation/test步骤

### 步骤4：训练脚本实现
1. 创建train_pl.py
2. 配置Trainer和Callbacks
3. 配置日志

### 步骤5：评估脚本实现
1. 创建eval_pl.py
2. 实现beam search推理
3. BLEU-4评估

### 步骤6：测试与验证
1. 运行训练测试
2. 验证模型性能
3. 对比重构前后性能

---

## 六、配置参数对照表

| 原参数 | 新参数位置 | 说明 |
|--------|-----------|------|
| data_folder | config.py / DataModule | 数据文件夹路径 |
| data_name | config.py / DataModule | 数据集名称 |
| emb_dim | config.py / LitModule | 词嵌入维度 |
| attention_dim | config.py / LitModule | 注意力维度 |
| decoder_dim | config.py / LitModule | 解码器维度 |
| dropout | config.py / LitModule | Dropout比例 |
| batch_size | config.py / DataModule | 批量大小 |
| encoder_lr | config.py / LitModule | Encoder学习率 |
| decoder_lr | config.py / LitModule | Decoder学习率 |
| grad_clip | Trainer | 梯度裁剪值 |
| epochs | Trainer | 训练轮数 |
| print_freq | Logger | 日志打印频率 |

---

## 七、性能对比评估指标

重构后需要对比以下指标：

1. **训练效率**：
   - 训练时间/epoch
   - GPU利用率
   - 内存占用

2. **代码质量**：
   - 代码行数
   - 模块化程度
   - 可维护性

3. **功能完整性**：
   - BLEU-4分数
   - 断点续训功能
   - 日志记录完整性

---

## 八、注意事项

1. **兼容性**：确保重构后模型可加载旧版本checkpoint
2. **数据路径**：使用配置文件管理路径，避免硬编码
3. **设备管理**：Lightning自动处理device placement
4. **分布式训练**：确保支持多GPU训练
5. **模型保存**：保存完整的Lightning checkpoint（包括hyperparameters）
