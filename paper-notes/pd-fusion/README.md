# Prefill-Decode 融合与解耦：三篇论文总结

本文整理三篇围绕 LLM 推理中 Prefill/Decode（P/D）协同执行的论文，重点回答三个问题：

1. 为什么默认的 Mixed Batching 不一定最优？
2. 如何在单 GPU 内让 Prefill 和 Decode 真正并发？
3. 如何根据 GPU 带宽、运行时负载和 SLO 动态选择执行方式？

> 本文中的论文图表均从原始 PDF 裁切，仅用于学习与技术讨论；版权归论文作者所有。

## 总览

| 论文/系统 | 核心问题 | 基本路线 | P/D 是否真正并发 | 控制粒度 |
|---|---|---|---|---|
| Threshold-Based Exclusive Batching / EB+ | 什么时候 MB 好，什么时候 EB 好？ | 根据成本公式在线选择 Mixed Batching 或 Exclusive Batching | EB 模式不并发；MB 模式维持常规混部 | Batch/调度阶段 |
| Nexus | 能否在单 GPU 内获得类似跨 GPU P/D 分离的效果？ | P/D 独立队列、独立 CUDA stream，并动态划分 SM | 是 | SM 分区 + Batch 调度 |
| Bullet | 如何进一步兼顾吞吐、TTFT、TPOT 和 SLO？ | P/D 双引擎并发，结合层级调度和动态 SM mask | 是 | SM 分区 + Prefill layer + Decode step |

三篇工作的关系可以概括为：

```text
EB+：决定“该混合还是该分开”
  ↓
Nexus：在单 GPU 内把 P/D 真正分开并发
  ↓
Bullet：对并发的 P/D 做更细粒度的 SLO-aware 时空编排
```

---

## 1. Threshold-Based Exclusive Batching for LLM Inference

- 论文：[arXiv:2606.00516](https://arxiv.org/abs/2606.00516)
- 系统：EB、EB+，基于 vLLM 扩展

### 1.1 实现背景

LLM 推理的两个阶段具有不同的硬件特征：

- Prefill 以大矩阵运算为主，通常是 compute-bound。
- Decode 每生成一个 token 都要反复读取模型权重和历史 KV cache，通常是 memory-bandwidth-bound。
- Mixed Batching（MB）把 Prefill 和 Decode token 放入同一个 batch，理论上可以同时利用算力和带宽，因此成为 vLLM v1、SGLang 等系统的常见调度策略。

论文发现，MB 并不总能实现理想的资源互补。Prefill 与 Decode 混部后，Attention/KV 访问可能产生显著带宽竞争。

作者用线性模型描述一次 iteration 的时间：

$$
T_{\mathrm{iter}} = \alpha + \beta n_{\mathrm{tok}}
$$

其中 $\alpha$ 是一次 batch 的固定成本，$\beta$ 是每增加一个 token 的边际成本。$\beta$ 会随 GPU 带宽、模型规模和 batch 中 Decode 比例 $r$ 改变。

关键实验发现：

- RTX PRO 6000 的显存带宽为 1.792 TB/s，MB 边际成本在 Decode 比例约为 20% 时就超过纯 Decode。
- H200 的显存带宽为 4.8 TB/s，交叉点推迟到 Decode 比例约为 80%。
- GEMM 时间随 Decode 比例变化不大，主要是 Attention 时间随 Decode 比例上升。

![EB 与 MB 在不同 GPU 带宽下的成本交叉](./assets/threshold-eb-bandwidth-crossover.png)

图中黑线是 mixed-batch 总成本，红色虚线是 EB 成本，蓝色虚线是 EB/MB 选择阈值。在带宽受限的 RTX PRO 6000 上，MB 更早进入高成本区域；H200 上的干扰明显更弱。

### 1.2 关键实现方法

#### Threshold-Based Exclusive Batching：EB(k)

EB 不在同一次 forward 中混合 P/D，而是在时间上交替运行：

```text
N 个请求持续 Decode
    ↓
k 个请求完成，形成 k 个空闲 slot
    ↓
暂停 Decode，一次性 Prefill k 个新请求
    ↓
恢复满 batch Decode
```

阈值 $k$ 控制吞吐与延迟：

- $k$ 太小：Prefill 切换频繁，固定启动成本无法摊薄。
- $k$ 太大：空闲 slot 等待时间过长，新请求 TTFT 增大。

作者定义归一化阈值 $\theta=k/N$，在常数 hazard rate（CFR）假设下推导基础阈值 $\theta_0$：

$$
\frac{\theta_0}{1-\theta_0} + \ln(1-\theta_0)
= \frac{p_0\alpha_p}{\alpha_d}
$$

对于更符合真实 workload 的递增 hazard rate（IFR），作者再加入正向修正 $\Delta\theta$。如果请求运行得越久、越可能在近期结束，系统就可以等待更多 Decode 请求完成后再切换到 Prefill。

#### Memory-Safe Batch Sizing

作者根据 KV cache 容量、输入长度分布和可接受 OOM 概率推导安全 batch size $N^*$，并增加运行时 KV-aware gate：如果当前 KV 余量不足，就推迟 Decode→Prefill 切换。

#### EB+ 在线选择 MB/EB

EB+ 比较两个量：

```text
MB 混部产生的额外边际成本
        ?
MB 减少 kernel 启动次数带来的固定成本优势
```

核心判据可概括为：

$$
\hat{\beta}^{e}_{\mathrm{MB}}(\hat r) - \beta^{w}_{\mathrm{EB}}
>
\frac{
\dfrac{\alpha_p + \alpha_d\hat{\zeta}\hat{\mu}_O}{\hat{\theta}_0}
- \alpha_{\mathrm{MB}}(1 + \hat{\mu}_O)
}{
N_{\mathrm{obs}}(\hat{\mu}_L + \hat{\mu}_O)
}
$$

- 左侧：P/D 混部带来的边际成本差。
- 右侧：MB 减少 kernel 启动次数带来的固定成本摊销优势。

左侧更大时选择 EB，否则选择 MB：

- 低负载时 $N_{\mathrm{obs}}$ 小，MB 的固定成本优势明显，EB+ 倾向 MB。
- 高负载时右侧随 $1/N_{\mathrm{obs}}$ 缩小，带宽干扰占主导，EB+ 更可能切换到 EB。
- 控制器通过近期输入/输出长度的滑动窗口在线估计 workload 参数。

工程实现主要修改 vLLM 调度器、在线统计和内存安全控制，PagedAttention kernel 保持不变。

### 1.3 文章收益

- 带宽受限 GPU 上，优化后的 EB 最高提升 41.9% 吞吐。
- 非平稳 workload 下，EB+ 相对 MB 最高提升 36.4% 吞吐。
- RTX PRO 6000、Qwen3-8B 的真实 workload 中，EB 相对 vLLM v1 平均提升 7.9% RPS；H200 上平均仅提升 1.5%。
- RTX PRO 6000 上，ShareGPT 的 TPOT 从 268.97 ms 降到 93.68 ms，降低约 65%。
- 在 TTFT<10 s、TPOT<100 ms 的联合 SLO 下，EB+ goodput 为 80.3%，EB 为 77.3%，vLLM v1 为 5.8%。

![EB+ 在不同负载和非平稳 workload 下的结果](./assets/threshold-eb-online-results.png)

### 1.4 适用边界

- EB 优势主要集中在带宽受限 GPU 和中等 Decode 比例。
- GPU 带宽高、模型固定成本较大时，MB 可能更优。
- H200 上运行 Qwen3-30B-A3B 时，EB 相对 v1 的平均收益为 -2.9%。
- 这篇论文解决的是“是否混部”和“何时切换”，不是让 P/D 在不同 SM 上并发。

---

## 2. Nexus: Proactive Intra-GPU Disaggregation of Prefill and Decode in LLM Serving

- 论文：[arXiv:2507.06608](https://arxiv.org/abs/2507.06608)
- 系统：Nexus，基于 vLLM v0.8.1

### 2.1 实现背景

现有方案主要有两类：

1. Monolithic/Chunked Prefill：P/D 位于同一 engine 和 mixed batch，利用率高，但 Decode 会等待 Prefill，产生 phase interference。
2. 跨 GPU P/D disaggregation：不同 GPU 分别处理 Prefill 和 Decode，隔离效果好，但需要复制模型、传输 KV、增加 GPU，并可能出现 P/D 实例负载不均衡。

论文实验发现：

- token 数接近时，mixed batch 平均 iteration 约 250 ms，decode-only 约 15 ms。
- mixed batch 中 linear kernel 延迟最高达到 decode-only 的 10×。
- Decode 必须等待 Prefill kernel 完成，TBT 被放大超过 8×。

作者进一步发现 P/D 对 SM 数量都存在边际收益递减：

- Prefill 从 30% SM 增加到 40% SM，延迟降低超过 25%；从 70% 增加到 80% 时，收益约为 10%。
- Decode 在约 50% SM 后趋于饱和，每增加 10% SM，延迟改善不足 3%。

因此，一块 GPU 可以同时容纳 Prefill 和 Decode，给两个阶段分配“够用”的 SM，而不是让任一阶段独占全部 GPU。

固定 SM 比例仍然不够：当 Prefill KV 长度从 2,000 增加到 10,000 时，同一个 Decode batch 的延迟增加 36%，说明共享 HBM 带宽的竞争会随运行时 KV 状态变化。

### 2.2 关键实现方法

Nexus 在同一个 serving engine 中建立两个独立执行路径：

```text
Prefill queue → Prefill scheduler → Prefill coroutine/stream ┐
                                                            ├→ 同一 GPU
Decode queue  → Decode scheduler  → Decode coroutine/stream ┘
```

- P/D 分别维护 batch、queue、scheduler 和 CUDA stream。
- 两个阶段真正并发，而不是 mixed batch 中的 lockstep 执行。
- 模型权重和 KV cache 共享，不需要跨 GPU KV 传输。

![Nexus 系统架构](./assets/nexus-architecture.png)

#### 动态 SM Partition

Nexus 使用 CUDA Green Context 动态划分 SM：

- 初始化时预创建多种 SM partition layout。
- 运行时在已有 layout 之间切换。
- 只限制后续 kernel 可使用的 SM 集合，不修改模型计算 kernel。

#### Operator-Level Cost Model

Nexus 将每个阶段的时间建模为各 operator 的 compute/memory 瓶颈之和：

$$
T_{\mathrm{phase}} = \sum_i \max\left(T_i^{\mathrm{compute}}, T_i^{\mathrm{mem}}\right)
$$

- Compute latency 使用“反比例缩放 + 饱和后衰减”描述 SM scaling。
- Decode memory latency根据 P/D 并发时的内存流量比例估计有效带宽。
- 控制器根据 KV cache 使用率选择 Prefill-prioritized 或 Decode-prioritized。
- Greedy search 一般只需 2-4 次 cost-model evaluation。

#### 稳定控制与阶段专用调度器

- 只有当新旧 SM 比例差超过阈值 $\delta$ 时才重配置，避免频繁抖动。
- Prefill 使用带等待时间补偿的 Shortest Prompt First，减少 HoL blocking。
- Decode 使用 FCFS，保证公平和低调度开销。

#### 工程实现

- 基于 vLLM v0.8.1 修改约 6,000 行 Python/CUDA/C++。
- 两个 coroutine、两个 CUDA stream、两套 scheduler。
- 使用约 150 行 CUDA 扩展暴露 Green Context 的 SM 分区能力。
- KV 使用率切换阈值设为可用 KV cache 的 70%。

### 2.3 文章收益

论文摘要报告：

- 相对 vLLM：最高 2.2× 吞吐、20× 更低 TTFT、2.5× 更低 TBT。
- 相对 SGLang：最高 2× 吞吐、2× 更低 TTFT、1.7× 更低 TBT。
- 相对双 GPU vLLM P/D disaggregation：使用一半 GPU，仍达到最高 1.4× 吞吐。

具体实验中：

- 单 GPU Long Data Collections/ArXiv：吞吐比 vLLM 高 1.5-1.8×，比 SGLang 高 1.18-1.27×。
- Mixed workload：吞吐比 vLLM 高 1.9×，比 SGLang 高 1.8×，比双 GPU vLLM-P/D 高 1.4×。
- vLLM mixed batching 的 TBT 比 Nexus 高 1.24-1.48×。
- 排队时间相对 vLLM 降低约 4-5×。

![Nexus 单 GPU 端到端实验结果](./assets/nexus-single-gpu-results.png)

消融实验显示：

- 只做动态 SM 调整：TBT 改善 14%，但 TTFT 恶化 30%。
- 只做 Prefill SPF：TTFT 最多降低 90%，但 TBT 变差。
- 两者结合：相对 SPF-only，TTFT 再改善 23%，TBT 降低 26%。

### 2.4 适用边界

- 完全跨 GPU P/D 分离仍可提供更稳定的 TBT；Nexus 的主要价值是单 GPU 成本和整体利用率。
- 输入长度差异很大的 Mixed workload 中，P95 TTFT 可能受长 prompt 影响。
- 离线 Mixed workload 下，Nexus makespan 可能落后 SGLang 8-15%。
- 需要 Green Context 和独立 P/D stream，不是默认 mixed batch 的自然结果。

---

## 3. Boosting LLM Serving through Spatial-Temporal GPU Resource Sharing（Bullet）

- 论文：[arXiv:2504.19516](https://arxiv.org/abs/2504.19516)
- 系统：Bullet，基于 SGLang v0.4.6

### 3.1 实现背景

Bullet 认为 chunked prefill 的问题不仅是 P/D 干扰，还包括 Prefill 自身的利用率不足。

#### Wave Quantization

GPU kernel 的 thread block 数量通常不能整除 SM 数量，最后一轮只有部分 SM 工作，其余 SM 空闲。

- MLP 计算利用率最高可达到 92%。
- 完整 Transformer layer 只有约 70%-76%。
- 短序列 O-projection 的实测利用率可能只有 49%-70%。
- Attention 在长序列下仍占约 34% Prefill 时间，但利用率低于 GEMM。

#### Chunked Prefill 的重复 KV 访问

Mixed batch 通常先容纳 Decode token，再把剩余 token budget 分配给 Prefill。长 prompt 被拆成多个 chunk 后，后续 chunk 需要重新读取前面 chunk 的 KV。

若需要 $N$ 个 chunk 才能完成 Prefill，累积 KV reload 次数呈 $N(N+1)/2$ 增长：

- chunk 小：TPOT 较低，但 wave quantization 严重、Prefill 吞吐低、TTFT 高。
- chunk 大：Prefill 更快，但会阻塞 Decode，TPOT 上升。
- P/D 在 mixed batch 中 lockstep，无法独立推进。

Bullet 的目标是同时在空间维度划分 SM，在时间维度控制 Prefill layer 与 Decode step 的推进。

### 3.2 关键实现方法

Bullet 将 Prefill 和 Decode 放在两个进程/engine 中：

```text
Prefill Engine：独立 scheduler + CUDA stream + SM mask
Decode Engine ：独立 scheduler + CUDA stream + SM mask
```

- 两个进程通过 OS shared memory 交换系统状态。
- 模型权重和 KV cache 由初始化进程统一申请，再通过 CUDA IPC 映射到两个 engine。
- Prefill 完成后不传输 KV，只异步传输 request metadata。
- KV block 分配/释放使用原子锁保证正确性。

![Bullet 工作流](./assets/bullet-workflow.png)

#### SM-Scaling Roofline Model（SRM）

模型输入包括 Prefill sequence length、batch size、SM 数量，以及 Decode context length、batch size、SM 数量。

SRM 估计：

- 给定 SM 数量下的计算吞吐和显存带宽；
- 每个 kernel 的 arithmetic intensity；
- P/D 并发时的 memory-subsystem contention；
- 多 GPU 时的网络通信能力。

模型用少量离线样本校准，并通过运行时数据继续修正。论文报告 Prefill MAPE 为 5.3%-9.1%，Decode MAPE 为 7.7%-10.5%。

#### SLO-Aware Scheduler

- Prefill 通常优先，以减少排队并尽快扩大 Decode batch。
- Decode 只分配满足 TPOT SLO 所需的最小 SM 数量。
- TPOT 即将违约时，减少 Prefill SM、增加 Decode SM。
- 两类 SLO 都无法满足时，使用较均衡的 SM 比例控制最坏延迟。

#### Prefill Layer-Wise、Decode Step-Wise

- Prefill 每次只下发固定数量的 Transformer layer，然后重新检查状态。
- Decode 将一整个 step 的小 kernel 封装成 CUDA Graph。
- Prefill layer 和 Decode step 在不同 stream、不同 SM 子集上重叠。

因此 Bullet 不只决定“P/D 各使用多少 SM”，还决定“Prefill 允许向前推进多少层”。

#### Stream-Level SM Mask

Bullet 通过修改后的 `libsmctrl` 给 CUDA stream 设置 SM mask：

- 一个 stream 后续下发的 kernel 只能运行在指定 SM 子集上。
- 调度器可以在微秒级修改 mask。
- 不需要重启 engine，也不需要额外 GPU 显存保存大量 partition context。

工程上，Bullet 基于 SGLang v0.4.6 和 PyTorch 2.6.0，实现约 4,100 行 Python 代码，并启用 MPS 支持空间共享。

### 3.3 文章收益

论文摘要报告：

- 相对已有系统平均提升 1.26× 吞吐，最高 1.55×，同时持续满足延迟 SLO。

单 GPU、相对 SGLang-1024：

- 平均吞吐提升 1.09×，最高 1.20×。
- Prefill latency 平均改善 13.5×。
- 端到端速度提升 1.86×。
- 平均 TTFT 为 0.16 s，P90 TTFT 为 0.31 s，相对 SGLang-1024 分别改善 54.9× 和 78.5×。
- SLO attainment 提升 1.49×。

相对 SGLang-2048，Bullet 的 TTFT 改善 4.2×，TPOT 改善 1.20×。

![Bullet 端到端实验结果](./assets/bullet-end-to-end-results.png)

硬件利用率方面：

- Active SM cycle 达到 86.2%，比 SGLang 高 11.2%。
- Tensor Core 利用率提升 11.8%。
- 显存带宽利用率提升 19.3%。
- 平均端到端请求延迟从 25.8 s 降到 21.4 s。

控制面开销：

- Metadata 收发平均 0.21 ms。
- 性能预测平均 10.2 微秒。
- SM 重配置平均 4.1 微秒。

### 3.4 适用边界

- 低算力 GPU 运行 dense model 时，Decode 为了打满显存带宽可能需要较多 SM，P/D overlap 空间会缩小。
- 对 DeepSeek-MLA 等特殊架构，论文明确指出专用 P/D disaggregation 可能达到更高峰值性能。
- 新 Attention 变体需要扩展性能模型并重新校准。
- 系统依赖双进程、双 stream、CUDA IPC 和 stream-level SM mask，工程复杂度高于普通 mixed batching。

---

## 4. 三篇论文的核心差异

### 执行方式

```text
EB+：
  EB 模式：Prefill batch → Decode batch，时间上串行
  MB 模式：P/D 进入普通 mixed batch

Nexus：
  Prefill stream ──────────┐
                           ├→ 同一 GPU，不同 SM 子集
  Decode stream  ──────────┘

Bullet：
  Prefill layers ──────────┐
                           ├→ 动态 SM mask + SLO 控制
  Decode CUDA Graph steps ─┘
```

### 优化层次

| 维度 | EB+ | Nexus | Bullet |
|---|---|---|---|
| 主要优化对象 | Scheduler mode | P/D 空间隔离 | P/D 时空联合编排 |
| 是否修改 Attention kernel | 否 | 否 | 否 |
| 是否需要 P/D 独立 stream | 否 | 是 | 是 |
| 是否动态划分 SM | 否 | 是，Green Context | 是，stream SM mask |
| 是否层级控制 Prefill | 否 | 否 | 是 |
| 是否共享模型/KV | 是 | 是 | 是，通过 CUDA IPC |
| 主要决策信号 | 带宽 profile、Decode ratio、occupancy | KV 使用率、预测 P/D latency | TTFT/TPOT SLO、P/D progress、预测 latency |

---

## 5. 与当前 vLLM/vLLM-Ascend DeepSeek V4 的关系

当前默认 DeepSeek V4 mixed batch 更接近：

```text
同一个调度 batch
→ 切分 Prefill/Decode token
→ Prefill Attention
→ Decode Attention
→ 合并输出
```

也就是“调度层混合，Attention 层分段串行”。它与 Nexus/Bullet 的主要差别是：

- 没有为 P/D 建立两套持续独立的 execution context/stream。
- 没有为 P/D 分配不同 SM/AIC 子集并发运行。
- vLLM-Ascend 的可选多流主要重叠 Q/KV 投影、RoPE、Indexer、KV scatter 等单条路径内部子操作，不等同于 P/D 并发。

如果要在 vLLM-Ascend 上实现类似 Nexus/Bullet 的机制，核心改动不是单独拆分 Softmax，而是：

1. 将 Prefill、Decode 变成可独立推进的执行上下文。
2. 使用不同 NPU stream 分别下发 P/D 算子。
3. 为两条 stream 提供可控的 AIC/AIV 资源配额或算子并发约束。
4. 共享并同步 KV cache、block table、slot mapping 和请求状态。
5. 建立运行时 cost model/SLO controller，决定何时并发和如何分配资源。
6. 处理两条路径的汇合、输出顺序和下一层依赖。

## 一句话总结

- **EB+**：带宽干扰严重时不要强行 mixed batch，通过公式在线决定 MB/EB。
- **Nexus**：利用 P/D 的 SM 边际收益递减，在单 GPU 内把两者放入独立 stream 和独立 SM 子集并发执行。
- **Bullet**：进一步以 Prefill layer 和 Decode step 为时间粒度，用 SLO-aware 调度和 SM mask 实现动态时空编排。

三篇论文共同说明：

> Prefill compute-bound、Decode memory-bound 并不自动意味着把它们放进同一个 batch 就能高效互补。真正的收益取决于带宽竞争、执行依赖、资源分区能力以及运行时调度是否足够细粒度。
