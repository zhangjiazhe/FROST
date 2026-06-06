# IPVFP Dataset Description and Reviewer Response Draft

This note converts the processed-data profile in `ipvfp_data_profile.md` into manuscript-ready material. It should be used as a revision aid, not as a substitute for citing the original IPVFP data source.

## Revision Principle

The IPVFP files available in this project are already processed benchmark tensors from prior work. The original logistics transaction records, raw calendar dates, station names, and business names of dynamic edge channels are not available. Therefore, the manuscript should not invent raw business semantics. The defensible revision is to add a tensor-level data profile and explicitly state this limitation.

The revised dataset description should answer the reviewer by reporting:

- What the released benchmark contains: 82 anonymized operational nodes, 592 sliding-window samples, 14 historical steps, 7 prediction steps, train/validation/test split of 414/60/118 windows.
- What is visible in the processed node features: channel 0 is flow/package volume, channel 1 is weekday code with values 1--7.
- What is visible in the graph inputs: a static 82-by-82 weighted adjacency and dynamic edge tensors with 11 allocated anonymous channels.
- What should be qualified: only dynamic channels E1 and E2 contain nonzero values in both `x_adj` and `y_adj`; E3--E11 are all-zero reserved channels in the released tensors.
- Why the task is nontrivial: flow values are strongly long-tailed, nodes are highly heterogeneous, weekday effects are visible, and the observed dynamic graph signal is sparse and time-varying.

## Manuscript Dataset Subsection Draft

The following text can be inserted into the dataset or experimental setup section after adding the proper citation to the original dataset paper.

```text
We evaluate all models on the processed IPVFP benchmark used in prior work. Because the released files contain processed tensors rather than original logistics transaction records, raw station identifiers, exact calendar dates, order-level cleaning rules, and the semantic names of dynamic edge channels are not available. To avoid introducing unverifiable business assumptions, we profile the benchmark at the tensor level.

The processed IPVFP benchmark contains 82 anonymized operational nodes. Each sample is a sliding window with 14 historical time steps as input and 7 future time steps as the prediction target. The train, validation, and test splits contain 414, 60, and 118 windows, respectively. The node tensor has two visible channels: the first channel is the target flow/package-volume variable, and the second channel is a weekday code with values from 1 to 7.

The benchmark also provides graph information. The static adjacency is an 82 x 82 symmetric weighted graph without self-loops; in the processed file, all off-diagonal entries are nonzero. The dynamic edge tensors allocate 11 anonymous channels. However, in the released processed tensors, only E1 and E2 contain nonzero values in both historical and target dynamic edge tensors, while E3--E11 are all-zero reserved channels. We therefore report these dimensions as anonymous tensor channels instead of assigning unverified business meanings to them.

The target flow distribution is highly skewed. In the target tensor, the mean is 43,665.63, the median is 3,068.00, the 95th percentile is 26,917.00, the 99th percentile is 1,466,934.00, and the maximum is 5,654,144.00, with a zero ratio of 4.52%. This long-tailed distribution, together with strong node-level heterogeneity and visible weekday variation, makes IPVFP different from standard road-traffic benchmarks and motivates evaluating models under a noisy operational-network forecasting setting.
```

## Suggested Dataset Table

| Item | Value |
| --- | --- |
| Data source used in this study | Processed IPVFP benchmark tensors from prior work |
| Raw transaction records available | No |
| Node identity | 82 anonymized operational nodes |
| Train/validation/test windows | 414 / 60 / 118 |
| Historical input length | 14 time steps |
| Prediction horizon | 7 time steps |
| Node feature channels | 2: flow/package volume and weekday code |
| Static graph | 82 x 82 symmetric weighted adjacency, fully connected off-diagonal, no self-loops |
| Dynamic edge tensor shape | 11 allocated anonymous channels |
| Active dynamic edge channels | E1 and E2 only |
| All-zero dynamic edge channels | E3--E11 |
| Target mean / median | 43,665.63 / 3,068.00 |
| Target P95 / P99 / max | 26,917.00 / 1,466,934.00 / 5,654,144.00 |
| Target zero ratio | 4.52% |

## Reviewer Response Draft in Chinese

感谢审稿人指出数据集业务画像描述不足的问题。我们已在修订稿中补充 IPVFP 数据集的统计画像。需要说明的是，本文使用的是前人工作中已经处理好的 IPVFP benchmark 张量，而不是原始物流交易记录；因此原始站点名称、精确自然日期、订单级清洗规则以及动态边特征的业务语义名称无法从当前发布数据中恢复。为避免引入不可验证的业务假设，我们在修订稿中采用张量级画像进行说明。

具体而言，修订稿新增了数据集结构、节点特征、静态图、动态图和目标变量分布的统计描述。该 benchmark 包含 82 个匿名运营节点，共 592 个滑动窗口样本，输入历史长度为 14，预测步长为 7，训练/验证/测试窗口数分别为 414/60/118。节点特征包含流量/包裹量和星期编码两个通道。静态图为 82 x 82 的对称加权邻接矩阵，处理后文件中所有非对角边均非零。动态边张量预留 11 个匿名通道，但在当前发布的 `x_adj` 和 `y_adj` 中只有 E1/E2 两个通道包含非零值，E3--E11 为全零保留通道。因此我们在论文中将其描述为匿名动态边通道，而不赋予未经验证的业务名称。

此外，我们补充了目标变量分布画像：目标流量均值为 43,665.63，中位数为 3,068.00，P95 为 26,917.00，P99 为 1,466,934.00，最大值为 5,654,144.00，零值比例为 4.52%。这些结果表明 IPVFP 具有明显的长尾分布、节点异质性、星期周期性以及稀疏时变动态图信号，因此更接近噪声较强的运营网络预测任务，而不是标准道路交通流预测数据集。我们也在修订稿中明确声明了由于缺少原始记录而无法恢复业务字段语义的限制。

## Phrases to Avoid

- Do not claim that the static graph is sparse. The processed static adjacency is fully connected off-diagonal.
- Do not claim that all 11 dynamic edge channels are effective business attributes. Only E1 and E2 are nonzero in the released tensors.
- Do not claim exact calendar date ranges, station names, promotion labels, order categories, or raw preprocessing rules unless the original data source explicitly provides them.
- Do not overstate business interpretability. The safe framing is "processed benchmark tensor profile" and "anonymous operational nodes/channels".

## Generated Supporting Files

- `ipvfp_data_profile.md`
- `ipvfp_data_profile_stats.json`
- `ipvfp_data_profile_tables.csv`
- `ipvfp_node_stats.csv`
- `ipvfp_weekday_stats.csv`
- `ipvfp_static_node_graph_stats.csv`
- `ipvfp_dynamic_feature_stats.csv`
- `ipvfp_dynamic_channel_activity.csv`
- `ipvfp_dynamic_sample_stats.csv`
- `ipvfp_data_profile_figures/`
