# EffortGraph：方法、实验设置与复现说明

本文供队友撰写 CS224W final project 报告使用。结果表、图与编码器比较见 [实验结果 README](README.md)。当前最终方法为 **冻结 Qwen 编码器＋单层同模型消息传递＋线性质量／成本预测头**，使用 PyG 实现。

## 整体结构

```mermaid
flowchart TD
    Q["题目文本"] --> E["共享冻结 Qwen 编码器<br/>两段文本分别编码，各 1024 维"]
    T["任务类别文本"] --> E
    E --> X["拼接 2048 维 → Linear → 32 维<br/>同一道题的九个节点共享"]
    C["九个模型 × effort 配置<br/>配置、模型、effort 的 one-hot：15 维"] --> V["Linear → 32 维"]
    X --> H["相加 + SiLU<br/>每个配置节点的自身表示 h：32 维"]
    V --> H
    H --> M["PyG 同模型消息传递<br/>其余两个 effort 邻居取均值：32 维"]
    H --> Z["自身 32 维 + 邻居 32 维<br/>拼接为 64 维"]
    M --> Z
    Z --> P["共享 Linear 64 → 2<br/>每个配置的预测质量与 log-cost"]
    P --> R["按目标计算 α × 质量 − β × log-cost<br/>选择预测 reward 最高的配置"]
    classDef frozen fill:#edf2f7,stroke:#718096,color:#1a202c
    classDef trainable fill:#e3f3ef,stroke:#16836b,color:#163b32
    classDef operation fill:#fff4df,stroke:#c58a26,color:#533d17
    class E frozen
    class X,V,P trainable
    class H,M,Z,R operation
```

灰色为冻结编码器；绿色为可训练线性层；黄色为无可训练参数的运算。每道题对应九个节点，只连接同一模型的不同 effort。训练时，用九配置的真实质量与 log-cost 对预测值计算 MSE，更新三个线性层。

## 1. 问题定义与九个配置

给定一个新问题及其任务类别，router 从三个语言模型、三个 reasoning effort 的笛卡尔积中选择一个配置。

| 节点编号 | 模型 | effort |
|---:|---|---|
| 0–2 | GPT-5-nano | low / medium / high |
| 3–5 | GPT-5-mini | low / medium / high |
| 6–8 | GPT-5 | low / medium / high |

训练数据为每道题在九个配置下的真实任务得分和调用成本。推理时输入题目文本与已知任务类别，输出推荐配置；输入不包含新题答案、九配置真实得分或真实成本。

三个目标使用同一个 EffortGraph 预测模型，通过不同质量／成本权重完成路由。MLP baseline 则为每个目标单独训练一个分类模型。

## 2. 数据、划分与筛选过程

- 早期原始评测池：800题，每题九配置。经过outcome筛选保留480题。
- 当前使用原split 2：384题训练、96题测试。
- 新增评测中，从训练候选选择229道有完整九配置且存在“升级模型或effort后由错变对”的题；与原384题无重复，组成613题训练集。
- 新增差异题的判定阈值为任务得分0.5：源配置 < 0.5，目标配置 ≥ 0.5。同模型提高effort、同effort提高模型等级，满足任意一类即可。
- 229题中114题的关键配置对在一次复测后仍保留差异。训练使用全部229题的首次评测结果；复测结果用于记录稳定性，不替换训练标签。
- 当前测试仍为原96题：LiveBench 30、MMLU-Pro 30、SuperGPQA 36。新增预先固定的200题尚未用于这里的模型结果。
- 所有保留方法共享相同的训练／测试ID。输入文件：[训练题](../data/expanded613_split2_v1/train.jsonl)、[测试题](../data/expanded613_split2_v1/test.jsonl)、[九配置评分](../data/expanded613_split2_v1/scores.jsonl)、[划分与来源记录](../data/expanded613_split2_v1/manifest.json)。

本报告展示选定的一次运行；具体初始化、划分及案例选择过程见 [复现记录](reproducibility/run.json)。

## 3. 文本如何进入模型

### 3.1 输入文本

- MMLU-Pro、SuperGPQA：题干，再按A、B、C…拼接所有选项。
- LiveBench：问题的第一个turn。
- 任务描述：固定类别名称，例如 `SuperGPQA: Clinical Medicine`。同类别问题共享任务描述。
- 不拼接答案、评分、历史问题结果，也不添加额外检索instruction。
- 最长256个token。不同编码器使用各自tokenizer，因此相同token上限可能保留不同数量的原始字符。

文本格式代码见 [embed.py](../router/embed.py)。

### 3.2 最终编码器

使用 `Qwen/Qwen3-Embedding-0.6B`。

编码器冻结，采用左侧padding，取最后一个有效token的最后一层表示，并做L2归一化。问题与任务描述各生成1024维向量；拼接得到2048维输入。两类文本使用同一个编码器。编码在训练前完成并缓存，router训练不更新Qwen权重。

```text
题目文本 → 冻结Qwen → 1024维 ─┐
                              ├─ 拼接2048维 → Linear(2048,32) → 文本表示
任务名称 → 冻结Qwen → 1024维 ─┘
```

缓存位于 [embeddings.npz](../runs/router/strong_encoder613_qwen_v1/embeddings.npz)，其中`ids`固定样本顺序，`x`为709×2048矩阵：前613行为训练题，后96行为测试题。

## 4. 配置节点的初始表示

每个配置节点有15维身份特征：配置ID的9维one-hot、模型ID的3维one-hot、effort ID的3维one-hot，拼接后经过Linear(15,32)。这相当于学习配置、模型、effort三个身份项并求和，加上偏置。

令问题与任务的拼接向量为x，配置特征为a_i：

```text
u   = W_text x + b_text                 # 32维
v_i = W_config a_i + b_config           # 32维
h_i = SiLU(u + v_i)                     # 32维
```

同一道题的九个节点共享文本项u，各自有不同配置项v_i。模型为每道题构建一份九节点图；不同问题之间没有边。

## 5. 图、消息传递与预测头

### 5.1 当前图结构

只连接同一模型下的不同effort。例如，GPT-5-mini medium接收GPT-5-mini low和GPT-5-mini high的信息。

- 9个节点，3个互不连接的三节点完全图。
- 9条无向边，PyG中表示为18条有向边。
- 无自环，每个节点接收两个邻居。
- 无历史表示、无学习型邻居变换、无注意力权重。

### 5.2 一层等权消息传递

```text
m_i = mean({h_j : j是i的同模型邻居})     # 32维
z_i = concat(h_i, m_i)                  # 64维
[p_hat_i, c_hat_i] = W_out z_i + b_out  # Linear(64,2)
```

PyG使用`MessagePassing(aggr="mean", flow="source_to_target", node_dim=1)`，输入形状为`[batch,9,32]`，`edge_index[0]`为源节点、`edge_index[1]`为目标节点。批次中各问题独立聚合。

模型代码：[pyg_effortgraph.py](../router/pyg_effortgraph.py)。

### 5.3 学习的参数与结构大小

| 部分 | 维度 | 是否训练 |
|---|---|---|
| Qwen文本编码器 | 文本→1024 | 冻结 |
| 文本投影 | 2048→32 | 是 |
| 配置身份投影 | 15→32 | 是 |
| SiLU | 逐元素 | 无参数 |
| 邻居平均 | 2个32维邻居→32 | 无参数 |
| 输出头 | 64→2 | 是 |

最终router共有66,210个可训练参数，不含冻结Qwen。直接自身32→2对照为66,146个；自身复制拼接64→2对照与完整模型同为66,210个。

## 6. 训练目标与路由规则

### 6.1 监督量与归一化

每个配置提供两个监督量：任务得分s、成本的自然对数log(c)。分别做min-max归一化，使用训练数据计算边界：

```text
p = (s - s_min) / (s_max - s_min)
c_norm = (log(c) - log(c)_min) / (log(c)_max - log(c)_min)
loss = mean((prediction - [p, c_norm])²)
```

当前完整613题训练集边界：得分0到1；log-cost下界−10.612764115025957，跨度10.16694174814115。这与原384题训练集边界恰好一致。

继承实验中的训练配方：每个minibatch的归一化边界由本次训练池中除该batch以外的题目计算；验证／测试使用整个对应训练池的边界。此处训练池只用于归一化，模型不聚合其中的历史问题表示。

### 6.2 三个目标

| 目标 | α | β |
|---|---:|---:|
| 质量优先 | 1.0 | 0.0 |
| 均衡 | 0.5 | 0.5 |
| 省钱优先 | 0.2 | 0.8 |

推理时计算`predicted_reward = α * p_hat − β * c_hat`，选择预测reward最大的配置。并列时先选预测成本较低者，再选节点编号较小者。无手工切换阈值、固定动作回退或任务先验混合。

评价时，用所选配置的真实得分和真实成本计算reward。综合reward为三个目标的等权平均。跨benchmark复用同一套训练归一化边界，不在各测试子集内重新归一化。

## 7. 训练和选参设置

| 项目 | 设置 |
|---|---|
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.01 |
| Batch size | 32道题，每题9配置 |
| Loss | 两个回归通道上的MSE |
| 候选训练轮数 | 12、48、144 |
| 内部验证 | 613题内按task group分层的3折，划分seed=224 |
| 内部训练初始化 | seed 0、1 |
| 选择规则 | 汇总内部验证的综合reward；并列选较早轮数 |
| 最终训练初始化 | 固定初始化，见复现配置 |
| 最终EffortGraph轮数 | 12 |
| Qwen直接自身对照轮数 | 48 |

每个消融单独用相同的内部验证流程选轮数。固定训练集中的96道测试题不参与本轮epoch选择。图预测器使用单线程CPU、float32参数及确定性算法；标签边界计算使用float64。

PyG复现保持初始化顺序与原Qwen实验相同。代码中的临时768→32投影随后被2048→32投影替换，是为保留原随机数消耗顺序；实际模型只有最终2048→32投影。复现已经验证：初始参数、前向输出、梯度、重训后的预测和路由动作都与原实现完全一致。

## 8. Baseline 设置

### 8.1 固定LM配置

九个配置每个单独作为固定策略，所有题都选同一配置，直接用已保存的真实评分评价。没有router训练步骤。

### 8.2 MLP Frozen

冻结`sentence-transformers/all-MiniLM-L6-v2`。问题与任务各384维，使用attention-mask平均池化和L2归一化，最多256token。

问题和任务各经过独立`Linear(384,32)→ReLU→Linear(32,32)`；模型ID与effort ID各查表生成32维向量。拼接四个32维向量得到128维，经`Linear(128,32)→ReLU→Linear(32,1)`为九配置打分。

每个目标独立训练一个MLP。gold配置为训练集归一化后的真实reward最大者；平局按真实成本、配置编号排序。使用9维one-hot标签和BCEWithLogits loss，Adam、lr=0.001、batch=32、1000轮、固定初始化，使用最后一轮检查点。

### 8.3 MLP Two-Stage

从相应目标的Frozen检查点开始，同时微调MiniLM与MLP，50轮，最后一轮评价。

- AdamW；encoder lr=2e-5，MLP lr=1e-4；weight decay=0.01。
- 有效batch=32，microbatch=8，按实际样本数累积梯度。
- 梯度范数裁剪1.0，float32，固定初始化。
- 原结果在Apple MPS上训练；可选CPU／CUDA执行。跨硬件可能出现浮点差异。
- Frozen与Two-Stage每个目标使用相同训练和测试ID。

MLP是MiniLM分类router，EffortGraph是Qwen连续回归router。受控的图贡献比较应引用相同Qwen编码器、相同回归目标下的无消息传递对照。

代码：[mlp.py](../router/mlp.py)、[mlp_encoder.py](../router/mlp_encoder.py)、[mlp_expanded613.py](../router/mlp_expanded613.py)。

## 9. 报告保留的图消融

| 版本 | 与最终模型的差异 |
|---|---|
| 同模型邻居 | 最终方法，每节点2个邻居 |
| 同effort邻居 | 相同effort、不同模型，每节点2个邻居 |
| 两类边合并 | 同模型边与同effort边取并集，每节点4个邻居统一平均，预测头仍为64→2 |
| 随机连接 | 对同模型图做固定节点置换，保留度数和拓扑；置换seed为2241205、2241206、2241207 |
| 直接自身32→2 | 完全移除邻居输入，自身表示经单层头预测 |
| 自身复制拼接64→2 | 使用[h_i,h_i]替代[h_i,m_i]，保留输出头尺寸和参数量；两个输入块是同一表示 |

报告中的随机图一行对三个预先固定图取平均，每份图使用同一个训练初始化。文本消融已从报告展示移除，历史数据仍保留。

代码：[four_ablations613.py](../router/four_ablations613.py)。

## 10. 编码器实验

| 编码器 | Hugging Face模型ID | 单文本维度 | 池化 |
|---|---|---:|---|
| MiniLM | sentence-transformers/all-MiniLM-L6-v2 | 384 | 有效token平均＋L2 |
| Qwen | Qwen/Qwen3-Embedding-0.6B | 1024 | 最后有效token＋L2 |
| BERT | google-bert/bert-base-uncased | 768 | 有效token平均＋L2 |
| RoBERTa | FacebookAI/roberta-base | 768 | 有效token平均＋L2 |
| DistilBERT | distilbert/distilbert-base-uncased | 768 | 有效token平均＋L2 |

所有编码器冻结，输入相同的原始题目和任务名称，截断到各自tokenizer的256token；平均池化包含未被padding mask屏蔽的特殊token。每个编码器分别运行有／无消息传递版本，内部选参规则相同，报告同一初始化的结果。

BERT家族的问题与任务拼接为1536维，投影至32维；MiniLM为768→32，Qwen为2048→32。相应图router参数量为49,826、25,250、66,210；各编码器内部的有／无图比较共享相同文本投影尺寸。

结果见 [编码器结果](README.md#编码器比较)。原比较使用稠密邻接聚合；最终Qwen已经完成PyG精确等价复现。BERT家族权重、预训练目标、pooling和输入投影维度共同构成被比较的编码配置。

## 11. 复现入口与目录

TA 可直接使用 [Colab 主表 notebook](../Colab/README.md)，选择检查点评测或从头训练，运行全部单元格即可生成主表。

安装Git LFS，检出本报告所在分支，下载LFS数据，再安装依赖：

```bash
git lfs install
git clone --branch experiments/sol-3h-20261205 https://github.com/yanzhen4/cs224w_effortgraph.git
cd cs224w_effortgraph
git lfs pull
python -m pip install -r router/requirements.txt
```

`requirements.txt`记录本次实际环境的顶层版本。PyTorch安装需匹配CPU／CUDA运行环境，课程Colab需另外验证其Python与设备兼容性。

### 11.1 最终模型从头训练与测试

```bash
python router/reproduce_main.py --seed 1 --output runs/router/reproduction/main_seed1
```

使用已发布的冻结Qwen缓存、相同训练配方与锁定12轮。无需调用任何付费LLM API；运行会生成checkpoint、预测、配置选择和reward。预期综合reward：`0.2821101344001052`。输出目录已有结果时会停止，换新目录即可保留旧结果。

### 11.2 MLP baseline

先确保MiniLM模型文件已在Hugging Face缓存中。缓存根目录默认为仓库上级的`.cache/huggingface`，也可通过`HF_HOME`指定。

```bash
HF_HOME=../.cache/huggingface python -c "from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/all-MiniLM-L6-v2')"
python router/mlp_expanded613.py --device cpu --output runs/router/reproduction/mlp_seed1
```

支持`--device mps`或`--device cuda`。依次训练三个Frozen模型，再训练对应Two-Stage模型，记录各目标结果。CPU全量微调会比较慢；模型训练可保存进度并恢复。

### 11.3 图消融

```bash
EFFORTGRAPH_ABLATION_DIR=runs/router/reproduction/graph_ablations python router/four_ablations613.py
```

原始完整实验存于`runs/router/four_ablations613_v1/`。不同输出目录保留所有旧结果。原文件中的文本消融结果是历史记录，报告只采用第9节列出的图相关版本。

### 11.4 三个BERT家族编码器

```bash
mkdir -p runs/router/reproduction/bert_family
cp runs/router/bert_family613_v1/protocol.json runs/router/reproduction/bert_family/protocol.json
EFFORTGRAPH_BERT_RUN_DIR=runs/router/reproduction/bert_family python router/run_bert_family613.py
```

先复制实验配置，再运行。会下载所需模型、生成文本缓存、内部选参、训练两种结构的五个种子并汇总结果。日志和状态文件位于各模型输出目录。

### 11.5 只重建报告图表

```bash
python router/build_three_tables.py
python Report/scripts/plot_benchmarks.py
```

第二条命令仅依赖`Report/data/results.json`与NumPy、Matplotlib，不需要模型权重。第一条命令从评分和保存的动作重新计算表格，输出`Report/data/results.json`。

### 11.6 文件分工

| 路径 | 用途 |
|---|---|
| Report/README.md | 实验结果、表格、图、编码器比较 |
| Report/METHOD.md | 本文，方法与设置 |
| router/pyg_effortgraph.py | 最终PyG模型 |
| router/model_common.py | 检查点兼容的稠密参考模型 |
| router/experiment_utils.py | 归一化、路由、选参划分、训练与保存 |
| router/reproduce_main.py | 最终模型最短复现入口 |
| router/mlp_expanded613.py | Frozen／Two-Stage baseline |
| router/four_ablations613.py | 图消融及benchmark分析 |
| router/run_bert_family613.py | 三种BERT家族编码器实验入口 |
| router/strong_encoder613.py | 原Qwen编码、选参和五种子实验实现 |
| router/verify_*.py | 已保存实验的独立评分检查 |
| data/expanded613_split2_v1/ | 准备好的训练／测试题、评分、MiniLM缓存、manifest |
| runs/router/ | 实验protocol、选参、预测、缓存和结果 |

模型checkpoint通过 [GitHub Release](https://github.com/yanzhen4/cs224w_effortgraph/releases/tag/effortgraph-checkpoints-v1) 提供；下载与加载说明见 [检查点说明](reproducibility/CHECKPOINTS.md)。旧研究入口已从router目录移除，原始数据、必要评分工具和历史结果记录保留。当前代码清理后的主模型重训已与清理前逐项预测精确一致。
