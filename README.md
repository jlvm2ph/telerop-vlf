# TeleROP-VLF: Federated Vision-Language Model on Wearable Devices for Explainable Retinopathy of Prematurity Vascular Geometrical Feature Screening

在项目目录安装依赖后，使用 `python -m telerop` 调用各子命令。下列命令中的大写参数代表文件路径。

```bash
python -m pip install -r requirements.txt
```

## 临床照片与教师影像

临床清单采用 CSV，每行一张照片。必填列为 `site`、`subject`、`photo`、`image`、`stage`、`zone`、`plus`。`image` 相对于清单所在目录。`partition` 在每个内部站点按婴儿划分训练集、验证集和测试集，同一婴儿的照片归入同一分区。输出清单与原清单放在同一目录。

```bash
python -m telerop partition MANIFEST SPLITS
python -m telerop cohort SPLITS --pixels
```

教师影像单独建索引。`prepare-teacher-index` 将 EyePACS 的 `trainLabels.csv` 与 JPEG 按图像名匹配，或根据 Messidor-2 配对表关联左右眼照片。`teacher-corpus` 按来源统计索引中的影像。

## 联邦训练

`train` 默认读取 `study/screening.yaml`，将图像缩放到 512×512，最多聚合 200 轮，每轮在各站点训练 5 个本地 epoch。`VOCAB` 是词表 JSON，`STUDENT` 是学生初始权重，`TEACHER` 是用于蒸馏的 TorchScript 教师适配器。

```bash
python -m telerop train SPLITS VOCAB --initial STUDENT --teacher TEACHER --output STATE
```

每轮结束后，训练程序将聚合权重、当前轮次和各站点的隐私账本写入 `STATE`。续训时在原命令末尾加 `--resume`。训练结束时，终端输出包含完成轮数和各站点隐私预算的 JSON 摘要。

## 转诊评估与血管测量

`assess` 使用训练时的清单、词表及权重参数，分别统计照片级与婴儿级转诊指标。有血管掩膜的照片还会计入分割指标。评估独立外院清单时，将 `--split test` 换成 `--split external --external-manifest EXTERNAL`。

```bash
python -m telerop assess SPLITS VOCAB STATE --initial STUDENT --teacher TEACHER --split test
```

`morphometry` 读取血管掩膜和解剖标志点，按视网膜分区计算血管密度与弯曲度。

```bash
python -m telerop morphometry MASK LANDMARKS
```
