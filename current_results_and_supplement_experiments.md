# FROST 当前实验结果、审稿问题回应与补充实验计划

更新时间：2026-06-03  
远端实验根目录：`/home/codexagent/Desktop/SADGN`  
主模型目录：`/home/codexagent/Desktop/SADGN/FROST`

## 1. 当前结论摘要

当前实验已经不再支持“FROST 是统一基准下 SOTA”这一叙述。完整官方结构基准补充后，STID 在 MAE、MAPE 和 IDMAPE 上优于 FROST。当前更稳妥的论文定位应调整为：

> FROST 是一个面向噪声动态运营网络的冻结谱拓扑建模框架。它不是通过堆叠更复杂的动态图传播结构追求通用 SOTA，而是把高维动态边关系转化为受控的低频谱拓扑先验，在较低参数量下取得接近最强 MLP/ID 基线的竞争性精度，并通过系统消融揭示静态拓扑、动态扰动、谱结构和冻结梯度的作用边界。

因此，后续论文叙述的核心不应是“最优预测精度”或“最快推理”，而应是：

- 噪声动态运营网络中的拓扑先验如何被稳定利用。
- 动态图是否一定需要端到端学习。
- 低频谱拓扑、静态图和动态图扰动对物流预测的机制贡献。
- 低容量/参数高效结构在小样本、高噪声动态图场景中的可解释折中。

## 2. 已完成实验目录

### 2.1 FROST 主模型

目录：`/home/codexagent/Desktop/SADGN/FROST`

关键文件：

- `results/frost_aggregated_final.json`
- `results/frost_eval_seed42.json`
- `results/frost_eval_seed123.json`
- `results/frost_eval_seed2026.json`
- `results/frost_eval_seed0.json`
- `results/frost_eval_seed999.json`
- `models/checkpoints/FROST_Main_seed*.pth`

主配置：

- `seq_x=14`
- `seq_y=7`
- `num_nodes=82`
- `embedding_dim=32`
- `nhid=32`
- `k=32`
- `alpha=10000`
- `batch_size=128`
- `epochs=300`
- `patience=30`
- seeds: `42, 123, 2026, 0, 999`

主结果：

| 指标 | mean | std |
|---|---:|---:|
| MAE | 7346.7953 | 100.4774 |
| RMSE | 59928.4250 | 323.0030 |
| MAPE | 0.231947 | 0.002950 |
| IDMAPE | 0.150365 | 0.002056 |

复杂度：

| 指标 | 数值 |
|---|---:|
| Params(M) | 0.025131 |
| Requires-grad Params(M) | 0.025131 |
| BS1 latency ms/request | 3.2355 |
| Throughput ms/sample, effective batch 118 | 2.7524 |
| Peak memory MB | 2949.16 |

注意：这里的 throughput 名称沿用测试脚本中的 `BS1024`，但 IPVFP test split 只有 118 个样本，因此实际 effective batch size 为 118。

### 2.2 超参数灵敏度实验

目录：`/home/codexagent/Desktop/SADGN/FROST_hyper_sensitivity`

关键文件：

- `results/hyper_sensitivity_summary.json`
- `results/hyper_sensitivity_summary.csv`
- `results/hyper_sensitivity_detailed.json`

规模：

- 90 个 JSON 结果
- 90 个 checkpoint
- 覆盖 `alpha`、`embedding_dim/hidden_dim`、`k` 等配置

关键结论：

- 当前主模型采用 `alpha=10000`，与最终 FROST 训练日志一致。
- 旧稿中的 `alpha=20000` 已不符合最终主实验，应修正。
- 灵敏度实验显示性能对容量和损失权重呈非单调关系，支持“容量堆叠不一定更好”的叙述，但不能用于声称主模型是所有配置中的绝对最优。

当前最优灵敏度组合之一：

- `Hyper_Alpha alpha_10000`
- MAE `7292.4443 ± 48.7776`
- IDMAPE `0.149253 ± 0.000998`

解释建议：

- 主模型配置来自最终统一 FROST 代码与主实验协议。
- 灵敏度结果用于说明超参数影响和非单调容量规律。
- 论文中不要把灵敏度中单个最优重复项直接当作主结果。

### 2.3 消融实验

目录：`/home/codexagent/Desktop/SADGN/FROST_ablation`

关键文件：

- `results/ablation_summary.csv`
- `results/ablation_summary.json`
- `results/ablation_detailed.json`
- `results/hfr_gradient_stats_summary.json`

规模：

- 22 个消融/机制变体
- 每个变体计划 5 seeds
- HFR full-gradient 组出现 NaN，保留失败记录作为谱分解反传不稳定证据

关键结论：

1. SGEF 是 FROST 中最稳定的结构收益来源之一。去除谱拓扑后误差上升，说明图信息不是装饰性输入。

2. 静态图贡献强于动态图单独贡献。动态图更适合解释为辅助拓扑扰动，而不是主预测通道。

3. HFR 当前不是端到端学习到的动态图生成器。H0/H1 中 HFR 梯度/更新基本为 0；H2 full-gradient 通过谱分解反传不稳定并出现 NaN；H3 partial-gradient 可以产生非零梯度，但性能没有形成决定性优势。

4. HFR Conv 相比 mean/SVD 等压缩方式在 MAE、IDMAPE 和代价之间更均衡，但不能说所有指标绝对最优。

5. Dual-path 和 Add 注入需要克制解释。它们体现轻量、结构化和部署友好的设计取向，但不是所有指标下的全局最优组件。

6. with TA 参数量大幅增加后性能下降，支持“复杂时间注意力/高容量模块不一定适合当前物流动态图数据”的反复杂化证据。

### 2.4 官方结构基准实验

目录：`/home/codexagent/Desktop/SADGN/FROST_baselines`

关键文件：

- `summary/baseline_summary.csv`
- `summary/baseline_summary.json`
- `summary/baseline_detailed.json`
- `summary/baseline_with_frost_summary.csv`
- `summary/baseline_with_frost_summary.json`
- `summary/baseline_sources.md`
- `summary/baseline_experiment_notes.md`
- `summary/lightweight_stid_audit.md`
- `summary/efficiency_with_frost_seed0.csv`

已纳入模型：

- Traditional/reference: HA, LastValue
- Local reference: DLinear, LSTM, Transformer
- Official architecture/code: GraphWaveNet, MTGNN, AGCRN, STID, STAEformer, PDFormer

基准统一协议：

- Same data split
- Same `seq_x=14`, `seq_y=7`
- Same target and metric mask rule
- Same five seeds
- Neural baselines mostly use `batch_size=128`, `lr=0.001`, `weight_decay=0.0001`, `alpha=10000`
- AGCRN uses `batch_size=64` after official initialization fix, because batch128 produced instability
- STID uses official architecture adapted to FROST unified protocol

当前 FROST + baseline 排名：

| Rank | Model | MAE mean | MAE std | IDMAPE mean | Params(M) |
|---:|---|---:|---:|---:|---:|
| 1 | STID | 7207.8838 | 63.7877 | 0.147522 | 0.028967 |
| 2 | FROST | 7346.7953 | 100.4774 | 0.150365 | 0.025131 |
| 3 | MTGNN | 7454.2646 | 239.8696 | 0.152565 | 0.226807 |
| 4 | STAEformer | 7550.5146 | 151.8134 | 0.154535 | 0.688335 |
| 5 | Transformer | 7648.1438 | 103.7606 | 0.156533 | 0.100615 |
| 6 | PDFormer | 8013.2406 | 157.5247 | 0.164005 | 0.025162 |
| 7 | DLinear | 8069.4424 | 19.9379 | 0.165156 | 0.000203 |
| 8 | LSTM | 8096.8818 | 82.8682 | 0.165717 | 0.017863 |
| 9 | AGCRN | 8996.3641 | 511.2041 | 0.184127 | 0.750075 |
| 10 | GraphWaveNet | 9238.1703 | 184.6154 | 0.189076 | 0.304335 |
| 11 | HA | 13838.6611 | 0.0000 | 0.283233 | 0.000000 |
| 12 | LastValue | 16761.5781 | 0.0000 | 0.343056 | 0.000000 |

结论：

- FROST 当前不是统一协议下的 SOTA，STID 更强。
- FROST 参数量低于大多数图/Transformer 类基线。
- FROST 与 STID、PDFormer 的参数量接近，因此不能把“参数量最小”作为主要贡献。
- FROST 的延迟不占优，尤其慢于 STID、Transformer、DLinear、LSTM 和 PDFormer。

## 3. STID 核查结论

当前 STID 主表结果使用的是：

- Official STID architecture
- `input_dim=2`
- 输入通道为 `[scaled flow, raw weekday]`
- `if_T_i_D=False`
- `if_D_i_W=False`
- `if_node=True`
- `node_dim=32`
- `embed_dim=32`
- `num_layer=3`
- `batch_size=128`
- `lr=0.001`
- `loss=MAE + 10000 * MAPE`

这与 FROST 主实验在输入通道、loss 和 batch size 上是统一的。FROST 主路径同样使用前两个输入通道：

```python
temporal_features = self.start_conv(input_tensor[:, :2, :, :])
```

但这不是 STID 官方训练 recipe。STID 官方 PEMS 风格配置通常为：

- `input_dim=3`
- `if_T_i_D=True`
- `if_D_i_W=True`
- temporal embeddings enabled
- `batch_size=64`
- `lr=0.002`
- `MultiStepLR(milestones=[1, 50, 80], gamma=0.5)`
- `loss=MAE`

因此论文中应写：

> STID was evaluated using its official architecture under the unified FROST protocol.

而不应写：

> STID was reproduced with the exact official training recipe.

## 4. 轻量化核查结论

FROST 的参数量为 `0.025131M`，与其他模型比较：

| Model | Params(M) | 相对 FROST |
|---|---:|---:|
| DLinear | 0.000203 | 0.0081x |
| LSTM | 0.017863 | 0.7108x |
| FROST | 0.025131 | 1.0000x |
| PDFormer | 0.025162 | 1.0012x |
| STID | 0.028967 | 1.1526x |
| Transformer | 0.100615 | 4.0036x |
| MTGNN | 0.226807 | 9.0250x |
| GraphWaveNet | 0.304335 | 12.1099x |
| STAEformer | 0.688335 | 27.3899x |
| AGCRN | 0.750075 | 29.8466x |

FROST 的参数量轻量化成立，但只能表述为“参数高效”“低容量”“远小于多数复杂图模型”。不能表述为“最轻量模型”。

seed0 推理效率核查：

| Model | Params(M) | BS1 latency ms/request | Throughput ms/sample | Peak memory MB |
|---|---:|---:|---:|---:|
| DLinear | 0.000203 | 0.0233 | 0.00018 | 2357.92 |
| LSTM | 0.017863 | 0.0634 | 0.00667 | 3124.80 |
| FROST | 0.025131 | 3.2355 | 2.75244 | 2949.16 |
| PDFormer | 0.025162 | 2.0637 | 0.03194 | 3423.73 |
| STID | 0.028967 | 0.1592 | 0.00131 | 3841.87 |
| Transformer | 0.100615 | 0.1942 | 0.02148 | 2625.41 |
| MTGNN | 0.226807 | 1.6383 | 0.01887 | 4410.91 |
| GraphWaveNet | 0.304335 | 1.9051 | 0.04093 | 22937.06 |
| STAEformer | 0.688335 | 0.8696 | 0.11348 | 2926.81 |
| AGCRN | 0.750075 | 6.4568 | 0.06038 | 2505.48 |

结论：

- FROST 不是延迟最优。
- FROST 的谱分解和动态图处理使其在线推理比 STID 慢。
- 如果要继续主张部署价值，需要改为“参数容量小、机制可解释、可通过谱缓存进一步优化”，而不是“推理最快”。

## 5. 统计显著性现有结果

基于当前 5 seeds，可直接做 FROST 与基线的配对 t 检验。差值定义为：

```text
diff = FROST - baseline
```

因此，diff > 0 表示 FROST 更差，diff < 0 表示 FROST 更好。

### 5.1 FROST vs STID

| 指标 | diff mean | p-value | 解释 |
|---|---:|---:|---|
| MAE | +138.9115 | 0.01785 | FROST 显著弱于 STID |
| IDMAPE | +0.002843 | 0.01785 | FROST 显著弱于 STID |
| MAPE | +0.015375 | 0.00095 | FROST 显著弱于 STID |
| RMSE | +66.5336 | 0.76146 | 二者 RMSE 无显著差异 |

### 5.2 FROST vs Transformer

| 指标 | diff mean | p-value | 解释 |
|---|---:|---:|---|
| MAE | -301.3485 | 0.00622 | FROST 显著优于 Transformer |
| IDMAPE | -0.006168 | 0.00622 | FROST 显著优于 Transformer |
| MAPE | +0.003785 | 0.08488 | FROST MAPE 略差但不显著 |
| RMSE | +106.6102 | 0.66881 | RMSE 无显著差异 |

### 5.3 FROST vs MTGNN

| 指标 | diff mean | p-value | 解释 |
|---|---:|---:|---|
| MAE | -107.4693 | 0.18531 | FROST 略优但不显著 |
| IDMAPE | -0.002200 | 0.18531 | FROST 略优但不显著 |
| MAPE | +0.006058 | 0.08608 | FROST MAPE 略差但不显著 |
| RMSE | +1127.1016 | 0.02094 | FROST RMSE 显著弱于 MTGNN |

统计结论：

- 当前结果不能支持“FROST 优于所有基线”。
- 当前结果可以支持“FROST 相比 Transformer、DLinear、LSTM、PDFormer 等在 MAE/IDMAPE 上具有显著优势”。
- 当前结果必须承认“STID 在统一协议下显著优于 FROST”。

## 6. 审稿问题对应关系

### 6.1 可以回答的问题

#### Q1：主配置到底是什么？

可以回答。最终主配置和五种子结果已固定。论文必须把旧的 `alpha=20000` 改为 `alpha=10000`。

#### Q2：HFR 是否真的参与反向传播？

可以回答。当前结果表明，原始 HFR 在预测损失下基本不更新；full-gradient 不稳定；partial-gradient 可更新但没有决定性收益。因此应把 HFR 解释为冻结/受控动态图压缩先验，而不是端到端学习动态图压缩器。

#### Q3：基准结果是否可追溯？

可以回答。当前已保存官方结构来源、训练脚本、每 seed JSON、checkpoint 和汇总 CSV/JSON。

#### Q4：消融是否覆盖核心模块？

大部分可以回答。已有 HFR、SGEF、静态/动态图、谱结构、随机谱、注入方式、解码器、HFR 梯度路径等变体。

#### Q5：参数量是否低估？

可以部分回答。当前官方结构基准修正了旧自写 baseline 参数偏低的问题。

### 6.2 只能部分回答的问题

#### Q6：FROST 是否 SOTA？

不能。STID 当前更强。必须改写论文贡献。

#### Q7：FROST 是否轻量化？

只能说参数量轻量/低容量。不能说推理延迟最优。

#### Q8：复杂动态图模型为什么差？

可以谨慎回答：在本文统一协议下复杂图模型并未更优。但不能扩大为“复杂动态图模型普遍不适合”。需要写成“本文复现实验中的这些复杂图模型在 IPVFP 上未形成优势”。

#### Q9：业务数据画像是否充分？

目前不足。现有实验不能直接回答节点类型、动态边含义、业务扰动、调度收益等问题，需要补文字、统计图或案例。

#### Q10：物流专用强基线是否充分？

仍不足。当前有强通用/交通/时序基线，但缺物流专用同协议基线。如果无法补齐，需要明确不可比原因。

## 7. 当前论文应采用的叙述角度

不建议继续写：

> FROST achieves SOTA on IPVFP and is the lightest/fastest model.

建议改为：

> FROST provides a topology-aware and parameter-efficient alternative for noisy dynamic operational-network forecasting. Although STID remains the strongest average-error baseline under the unified protocol, FROST achieves competitive accuracy with explicit use of static and dynamic topology, and its ablation results show that frozen low-frequency spectral topology can serve as a stable prior when end-to-end dynamic graph learning is unstable or unnecessary.

中文表述建议：

> 当前结果表明，FROST 并不是统一协议下的绝对最优预测器；STID 在平均误差和相对误差上仍更强。FROST 的主要价值在于提供了一种面向噪声动态运营网络的冻结谱拓扑建模范式：它将高维动态边关系压缩为低频拓扑扰动，并在谱分解前切断不稳定梯度，使动态图不再作为端到端主预测通道，而是作为受控拓扑先验注入轻量预测器。该设计在较低参数量下取得接近最强基线的结果，并通过消融显示静态拓扑、动态扰动和谱坐标的作用边界。

## 8. 即将运行的补充实验

### 8.1 STID-official-hparams 适配核查

目的：

- 回答“如果 STID 使用更接近官方训练 recipe 的设置，结果是否变化”。
- 不替换主表，只作为补充核查。

协议：

- 模型：official STID architecture
- 输入：保持当前数据的 `[scaled flow, raw weekday]`
- 不新增 time-of-day 或 day-of-week embedding
- `input_dim=2`
- `if_T_i_D=False`
- `if_D_i_W=False`
- `batch_size=64`
- `lr=0.002`
- `weight_decay=0.0001`
- `loss=MAE`
- `MultiStepLR(milestones=[1, 50, 80], gamma=0.5)`
- `epochs=100`
- seeds: `42, 123, 2026, 0, 999`

输出目录计划：

- `/home/codexagent/Desktop/SADGN/FROST_baselines/results/stid_official_hparams`
- `/home/codexagent/Desktop/SADGN/FROST_baselines/checkpoints/stid_official_hparams`
- `/home/codexagent/Desktop/SADGN/FROST_baselines/logs/stid_official_hparams`
- `/home/codexagent/Desktop/SADGN/FROST_baselines/summary/stid_official_hparams_summary.json`
- `/home/codexagent/Desktop/SADGN/FROST_baselines/summary/stid_official_hparams_summary.csv`

预期解释：

- 如果 STID 更强，则进一步证明 FROST 不是 SOTA，需要更克制叙述。
- 如果 STID 变弱，则说明统一协议中的 MAE+MAPE 更适合当前数据，主表保留统一协议仍合理。

### 8.2 动态扰动强度分组评估

目的：

- 不重训模型，直接用已有 checkpoints 比较 FROST 和 STID 在不同动态图波动强度样本上的误差。
- 检验 FROST 的拓扑分支是否在高动态扰动样本上更有解释价值。

动态扰动分数：

```text
score(sample) = mean(abs(diff(x_adj over time)))
```

即对每个 test sample 的动态边张量沿历史时间维做相邻差分，再对节点、边、动态特征求平均。

分组：

- Low dynamic volatility: bottom 1/3
- Mid dynamic volatility: middle 1/3
- High dynamic volatility: top 1/3

比较对象：

- FROST current 5 seeds
- STID unified-protocol 5 seeds
- STID-official-hparams 5 seeds, 如果该实验已完成

输出指标：

- 每组 MAE、RMSE、MAPE、IDMAPE
- 每组 FROST-STID 差异
- 每 seed 组内结果

输出目录计划：

- `/home/codexagent/Desktop/SADGN/FROST_baselines/summary/dynamic_volatility_group_eval.json`
- `/home/codexagent/Desktop/SADGN/FROST_baselines/summary/dynamic_volatility_group_eval.csv`

预期解释：

- 如果 FROST 在 high-volatility 组相对 STID 差距缩小或反超，则可以把 FROST 的价值限定到“动态拓扑扰动更强的样本”。
- 如果 FROST 在所有组都弱于 STID，则说明 FROST 的拓扑机制目前更多是解释性贡献，而非精度优势来源。

## 9. 论文修改底线

必须修改：

1. 删除或改写“FROST 在 MAE/MAPE/IDMAPE 上最低”的表述。
2. 删除或改写“轻量化/低延迟绝对优势”的表述。
3. 将主配置中的 `alpha=20000` 改为最终实验使用的 `alpha=10000`。
4. 明确 STID 是 official architecture under unified protocol，而不是 exact official training recipe。
5. 明确 HFR 在当前主模型中不是从预测损失端到端学习的动态图生成器。
6. 把贡献从 SOTA 改为“冻结谱拓扑机制、参数高效竞争模型和噪声动态运营网络证据”。

可以保留但要克制：

1. FROST 优于多数复杂图/Transformer 基线。
2. FROST 参数量低于大多数神经基线。
3. FROST 消融支持谱拓扑、静态图和动态扰动的作用。
4. FROST 对 PeMS 的弱结果作为边界，而不是失败。

## 10. 补充实验实际结果

本节为 2026-06-03 追加实验完成后的结果记录。

### 10.1 STID-official-hparams 适配核查结果

输出文件：

- `/home/codexagent/Desktop/SADGN/FROST_baselines/results/stid_official_hparams/seed*.json`
- `/home/codexagent/Desktop/SADGN/FROST_baselines/checkpoints/stid_official_hparams/STID_official_hparams_seed*.pth`
- `/home/codexagent/Desktop/SADGN/FROST_baselines/logs/stid_official_hparams/seed*_gpu*.log`
- `/home/codexagent/Desktop/SADGN/FROST_baselines/summary/stid_official_hparams_summary.csv`
- `/home/codexagent/Desktop/SADGN/FROST_baselines/summary/stid_official_hparams_summary.json`
- `/home/codexagent/Desktop/SADGN/FROST_baselines/summary/stid_official_hparams_detailed.json`

实际协议：

- official STID architecture
- 当前数据特征 `[scaled flow, raw weekday]`
- `input_dim=2`
- `if_T_i_D=False`
- `if_D_i_W=False`
- `if_node=True`
- `batch_size=64`
- `lr=0.002`
- `weight_decay=0.0001`
- `loss=MAE_on_inverse_transformed_scale`
- `MultiStepLR(milestones=[1,50,80], gamma=0.5)`
- `epochs=100`
- seeds: `42, 123, 2026, 0, 999`

汇总结果：

| Model | Seeds | MAE | RMSE | MAPE | IDMAPE | Params(M) |
|---|---:|---:|---:|---:|---:|---:|
| STID-official-hparams | 5 | 7091.3929 ± 80.8461 | 59573.7500 ± 296.6862 | 0.341298 ± 0.014680 | 0.145138 ± 0.001655 | 0.028967 |
| STID-unified-protocol | 5 | 7207.8838 ± 63.7877 | 59861.8914 ± 230.9340 | 0.216573 ± 0.002192 | 0.147522 ± 0.001306 | 0.028967 |
| FROST | 5 | 7346.7953 ± 100.4774 | 59928.4250 ± 323.0030 | 0.231947 ± 0.002950 | 0.150365 ± 0.002056 | 0.025131 |

解释：

1. STID 使用更接近官方训练 recipe 的适配版后，MAE、RMSE 和 IDMAPE 进一步优于 FROST。
2. STID-official-hparams 的 MAPE 明显变差，因为该补充实验只优化 MAE，不再使用 `MAE + 10000 * MAPE` 混合损失。
3. 该结果进一步排除了“FROST 是当前统一/官方基准下 SOTA”的叙述。
4. 主表仍建议保留统一协议结果，STID-official-hparams 放在补充表或附录中，用于说明强基线在官方风格训练下的上限。

补充后的更稳妥表述：

> Under the unified protocol, STID already outperforms FROST in average and relative errors. When STID is further trained with an official-style MAE-oriented recipe adapted to the available features, its MAE and IDMAPE improve further, although MAPE deteriorates. Therefore, FROST should not be positioned as a SOTA predictor; its contribution lies in topology-aware, parameter-efficient, and mechanistically interpretable forecasting for noisy dynamic operational networks.

### 10.2 动态扰动强度分组评估结果

输出文件：

- `/home/codexagent/Desktop/SADGN/FROST_baselines/summary/dynamic_volatility_group_eval.json`
- `/home/codexagent/Desktop/SADGN/FROST_baselines/summary/dynamic_volatility_group_eval.csv`
- `/home/codexagent/Desktop/SADGN/FROST_baselines/summary/dynamic_volatility_group_summary.csv`

动态扰动分数定义：

```text
score(sample) = mean(abs(diff(x_adj over historical time)))
```

即对每个 test sample 的动态边张量沿历史时间维做相邻差分，再对节点、边和动态边特征求平均。

分组统计：

| Group | N | score mean | score min | score max |
|---|---:|---:|---:|---:|
| low | 39 | 0.0002313 | 0.0002192 | 0.0002400 |
| mid | 39 | 0.0002486 | 0.0002405 | 0.0002581 |
| high | 40 | 0.0002896 | 0.0002581 | 0.0003332 |

各组 MAE / IDMAPE：

| Model | Group | MAE | IDMAPE |
|---|---|---:|---:|
| FROST | low | 9973.5589 ± 52.7898 | 0.183082 ± 0.000969 |
| FROST | mid | 6521.3755 ± 80.1085 | 0.131629 ± 0.001617 |
| FROST | high | 5682.9224 ± 212.6935 | 0.132225 ± 0.004949 |
| STID-unified | low | 10012.3967 ± 48.6568 | 0.183795 ± 0.000893 |
| STID-unified | mid | 6461.6796 ± 50.7190 | 0.130424 ± 0.001024 |
| STID-unified | high | 5303.4002 ± 146.9626 | 0.123395 ± 0.003419 |
| STID-official-hparams | low | 9937.2064 ± 50.1789 | 0.182414 ± 0.000921 |
| STID-official-hparams | mid | 6346.5333 ± 73.5820 | 0.128100 ± 0.001485 |
| STID-official-hparams | high | 5147.1629 ± 202.1114 | 0.119759 ± 0.004703 |

FROST - STID-unified 差值：

| Group | MAE diff | IDMAPE diff | 解释 |
|---|---:|---:|---|
| low | -38.8378 | -0.000713 | FROST 在低动态波动组略优 |
| mid | +59.6959 | +0.001205 | FROST 在中等动态波动组略弱 |
| high | +379.5222 | +0.008830 | FROST 在高动态波动组明显弱于 STID |

FROST - STID-official-hparams 差值：

| Group | MAE diff | IDMAPE diff | 解释 |
|---|---:|---:|---|
| low | +36.3524 | +0.000667 | FROST 在低动态波动组略弱 |
| mid | +174.8422 | +0.003529 | FROST 在中等动态波动组弱于 STID-official |
| high | +535.7595 | +0.012466 | FROST 在高动态波动组明显弱于 STID-official |

解释：

1. 这个补充实验没有支持“FROST 在高动态图波动样本上更强”的假设。
2. 与 STID-unified 相比，FROST 只在 low-volatility 组略优；随着动态边波动增强，FROST 的相对劣势变大。
3. 与 STID-official-hparams 相比，FROST 在三个组都不占优，高波动组差距最大。
4. 这说明当前 FROST 的动态图谱分支并没有把高动态扰动样本转化为精度优势；它的价值更适合被定位为机制解释和拓扑先验建模，而不是高扰动条件下的性能最优。

这也进一步约束论文叙述：

> FROST demonstrates that frozen spectral topology can be incorporated into a low-capacity forecasting pipeline and that static/dynamic topology has measurable effects through ablations. However, current grouped evaluation does not show that FROST outperforms strong ID-based MLP baselines under high dynamic volatility. The method should therefore be presented as a topology-aware mechanistic alternative rather than as a universally superior predictor for dynamic regimes.

### 10.3 补充实验后的最终判断

补充实验完成后，当前最稳妥的整体判断是：

1. FROST 不应被写成 SOTA。
2. FROST 不应被写成推理最轻量。
3. FROST 的参数量仍然低，低于多数复杂图模型和 Transformer/STAEformer/AGCRN/GraphWaveNet/MTGNN。
4. STID 是当前最强预测基线，并且在官方风格 MAE 训练下更强。
5. FROST 的主要贡献是提出并验证冻结谱拓扑作为一种可解释的动态图先验机制，而不是刷新精度榜。
6. 消融实验仍有价值，因为它解释了 FROST 内部静态图、动态图、谱结构、HFR 和梯度冻结的作用边界。
7. 如果继续投稿，需要按机制型论文重写摘要、贡献和实验讨论，而不是继续沿用“最低误差 + 轻量部署最优”的原叙述。

建议新的论文贡献写法：

> 本文不主张 FROST 是统一协议下的最优预测器，而是提出一种面向噪声动态运营网络的冻结谱拓扑建模范式。该范式将高维动态边关系压缩为低频谱拓扑扰动，并通过停止梯度避免动态图谱分解的不稳定反传。实验表明，FROST 能以较低参数量取得接近强 MLP/ID 基线的竞争性精度；消融和梯度诊断进一步揭示了静态拓扑、动态扰动和谱结构在该类任务中的作用边界。该结果为物流运营网络中“复杂动态图学习是否必要”提供了可复现的反事实证据。
# 2026-06-05 Main Model Update

The server-side `FROST` main model has been updated after validating the candidate variant `H1 HFR stop-gradient + no spectral projection`.

- Previous main model archive: `/home/codexagent/Desktop/SADGN/FROST/archive/main_model_before_h1_stopgrad_no_spectral_projection_20260605_124711`
- Candidate run: `/home/codexagent/Desktop/SADGN/FROST/candidate_runs/h1_stopgrad_no_spectral_projection_20260605_124813`
- Current main result file: `/home/codexagent/Desktop/SADGN/FROST/results/frost_aggregated_final.json`

Performance comparison:

| Metric | Previous main | Updated main | Relative improvement |
| --- | ---: | ---: | ---: |
| MAE | 7346.7953 | 7280.6524 | 0.90% |
| RMSE | 59928.4250 | 59580.0695 | 0.58% |
| MAPE | 0.231947 | 0.228381 | 1.54% |
| IDMAPE | 0.150365 | 0.149012 | 0.90% |

The updated main model uses explicit HFR output stop-gradient and removes the learned SGEF spectral projection layer. This means HFR should be described as a frozen/controlled dynamic-edge compression prior, while SGEF uses low-frequency spectral coordinates directly. The previous main checkpoints, logs, result JSONs, and model code are preserved in the archive above.
