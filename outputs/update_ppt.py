#!/usr/bin/env python3
"""
Update PD混部 PPT — v2: 从机制概念层面定性分析，去除代码级细节。
"""

from pptx import Presentation
from pptx.util import Pt

PPT_PATH = "/Users/hanxiang/Documents/PD_fusion/outputs/PD混部_四个专题深入调研.pptx"
OUTPUT_PATH = "/Users/hanxiang/Documents/PD_fusion/outputs/PD混部_四个专题深入调研_边端修订.pptx"

def replace_text_in_shape(shape, new_lines):
    if not shape.has_text_frame:
        return
    tf = shape.text_frame
    font_size = None
    font_bold = None
    font_name = None
    if tf.paragraphs and tf.paragraphs[0].runs:
        r = tf.paragraphs[0].runs[0]
        font_size = r.font.size
        font_bold = r.font.bold
        font_name = r.font.name
    tf.clear()
    for i, line in enumerate(new_lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        if p.runs:
            run = p.runs[0]
            if font_size: run.font.size = font_size
            if font_bold is not None: run.font.bold = font_bold
            if font_name: run.font.name = font_name

def find_shape(slide, name):
    for s in slide.shapes:
        if s.name == name:
            return s
    return None


def update_slide_1(slide):
    """POD-Attention — 异构核心融合"""
    s = find_shape(slide, "TextBox 7")
    if s:
        replace_text_in_shape(s, [
            "▸ Attention 盲区：chunked prefill 优化了线性层的混部，但 attention 仍串行——prefill 和 decode 各走独立流程，同一算核上交替执行而非并发。",
            "▸ 资源互补浪费：prefill 是计算密集型（大 Q 矩阵乘法），decode 是带宽密集型（读大块 KV cache）。串行执行时，prefill 阶段带宽空闲，decode 阶段算力空闲，两者交替闲置。",
            "▸ 边端放大：边端 NPU 算核数量有限，attention 串行的资源浪费占比更高。长上下文场景下 decode 读 KV 的带宽开销随上下文线性增长，算力空闲时间进一步放大。",
        ])

    s = find_shape(slide, "TextBox 6")
    if s:
        replace_text_in_shape(s, ["边端挑战：Attention 串行执行，算力与带宽交替空闲"])

    s = find_shape(slide, "TextBox 10")
    if s:
        replace_text_in_shape(s, ["实现原理：异构核心分工——计算密集给 cube，带宽密集给 vector"])

    s = find_shape(slide, "TextBox 11")
    if s:
        replace_text_in_shape(s, [
            "▸ 异构核心分工：NPU 的 cube core（计算单元）专做 prefill 的矩阵乘法，vector core（向量单元）专做 decode 的完整 attention。两者是独立硬件管道，天然可并发执行。",
            "▸ decode 走 vector 路径：decode 的 Q 长 1，矩阵乘法退化为向量点积和加权求和，计算量极小，可用向量指令完成。核心开销在读 KV cache 的带宽——正好打满 vector core 的内存通道。",
            "▸ prefill 走 cube 路径：prefill 的大 Q 矩阵乘法走 cube core 的矩阵乘单元，计算密集型，打满算力。两者处理不同 token，无数据依赖，无需流水线同步。",
            "▸ 单 kernel launch：prefill 和 decode 在同一次算子调用内并发执行，上层调度逻辑不变。现有 attention kernel 框架已支持异构核心协同（cube 做 matmul、vector 做 softmax），只需扩展为各自独立处理 prefill/decode token。",
        ])

    s = find_shape(slide, "TextBox 15")
    if s:
        replace_text_in_shape(s, [
            "▸ 双资源打满：cube core 做 prefill matmul 打满算力，vector core 做 decode 读 KV 打满带宽，两者同时工作——从串行的「算力+带宽交替空闲」变为并发的「算力+带宽同时打满」。",
            "▸ 应对长上下文：上下文增长时 decode 读 KV 的带宽开销线性增长，cube core 的 prefill matmul 与之并发可将 attention 总时间从「prefill+decode 串行」降到「两者并发的最大值」。",
            "▸ 透明替换：作为 attention backend 的新模式替换现有 kernel，上层 hybrid batching 调度无需改动，边端只需更新 kernel 库。",
        ])

    s = find_shape(slide, "TextBox 18")
    if s:
        replace_text_in_shape(s, [
            "判断  利用 NPU 异构核心的天然管道独立性——cube 做 prefill（计算密集），vector 做 decode（带宽密集），同一 kernel 内并发执行，消除 attention 串行的资源浪费。"
        ])


def update_slide_2(slide):
    """动态 MB/EB 切换"""
    s = find_shape(slide, "TextBox 7")
    if s:
        replace_text_in_shape(s, [
            "▸ 空间争抢：边端 HBM 容量固定，KV 无 SSD 后备全部驻留 HBM。MB 模式下 prefill 写新 KV 挤占 decode 已有 KV 空间，热 KV 被驱逐触发重算，打断 decode 流水线致 TPOT 飙升。",
            "▸ 长上下文加剧：超长上下文时 KV 总量远超 HBM 容量。MB 模式下 prefill 新 KV 增量进一步加剧驱逐，TPOT 随干扰强度线性恶化。",
            "▸ 权重不争抢：边端 MoE 权重走 SSD→HBM 流式过路不占 HBM 容量，HBM 几乎全给 KV。因此 MB/EB 切换的本质是 HBM 中 KV 配额在 prefill 和 decode 间的分配。",
        ])

    s = find_shape(slide, "TextBox 11")
    if s:
        replace_text_in_shape(s, [
            "▸ 单卡时间片切换：边端单卡版退化为时间片级 MB/EB——decode 时间片独占 HBM（KV 不增长=EB 模式），prefill 时间片单独写新 KV（MB 模式）。利用现有调度器的 attention 状态切换机制即可实现。",
            "▸ 多卡角色分化：边端多卡版用互联的不同卡承担 P-heavy（快 prefill，高干扰 decode）和 D-heavy（低干扰 decode，慢 prefill）角色。现有 TP 并行框架可按卡分配 prefill/decode 负载比例。",
            "▸ Flowing Decode：TPOT 接近 SLO 上限时 decode 流回 D-heavy 隔离，安全时流到 P-heavy 提速。边端资源有限，逐请求级精细分配比全局切换更高效。",
            "▸ EB 保护机制：EB 模式下 decode 独占执行→KV 不增长→不触发驱逐。KV 无 SSD 后备时，EB 是保护 HBM 中热 KV 不被 prefill 挤出的直接手段。切换时机由 KV 距 HBM 上限的距离驱动。",
        ])

    s = find_shape(slide, "TextBox 15")
    if s:
        replace_text_in_shape(s, [
            "▸ 缓解空间争抢：EB 模式在 KV 接近 HBM 上限时保护 decode 热 KV 不被 prefill 驱逐，消除驱逐导致的重算断流。",
            "▸ 应对长上下文：上下文超 HBM 时动态切换 MB/EB 分配 KV 配额，控制 prefill 对 decode KV 的干扰强度，维持 TPOT 目标。",
            "▸ 边端适配：单卡版时间片级切换，多卡版 P-heavy/D-heavy 卡分工。在调度器层实现，无需 kernel 改动。",
        ])


def update_slide_3(slide):
    """动态 Chunk 调度"""
    s = find_shape(slide, "TextBox 7")
    if s:
        replace_text_in_shape(s, [
            "▸ 边端挑战：边端 HBM 容量固定，KV 无 SSD 后备。静态 token budget 无法预判 KV 增长趋势，KV 可能突然冲满 HBM 触发大规模驱逐+重算断流，溢出代价远高于云端（云端可 offload 到 SSD）。",
            "▸ 延迟预测器：轻量预测器估算每轮 batch 执行时间，提前感知 HBM 剩余空间压力。边端权重走 SSD 流式加载开销固定，预测器可聚焦 KV 增长对 HBM 空间的影响，模型简单可靠。",
            "▸ 滑窗决策：联合当前与下一轮信息动态调整 chunk 大小——当前轮 KV 增量大则下轮缩 chunk，控制 KV 增速。KV 无 SSD 后备时控制增速直接等于控制驱逐频率，直接影响 TPOT 稳定性。",
            "▸ 长上下文作用：超长上下文 KV 可能已超 HBM，预测空间压力后提前缩 chunk，减少每轮 KV 增量，给驱逐策略更多决策时间。极端长上下文时几乎全靠驱逐+重算，动态 chunk 控制每轮驱逐量避免突发大规模重算。",
        ])

    s = find_shape(slide, "TextBox 11")
    if s:
        replace_text_in_shape(s, [
            "▸ 边端挑战：FCFS 下长 prompt 持续阻塞短请求，边端 HBM 紧张时 prefill 新 KV 可能驱逐 decode 热 KV，KV 无 SSD 后备使驱逐代价更高。现有调度器缺少公平性保障。",
            "▸ Aging 优先级：等待越久、剩余工作量越少则优先级越高，动态防饥饿。边端多请求并发时 aging 防止单一长请求独占 HBM KV 空间。",
            "▸ 时间约束：用目标 TPOT 替代固定的 max_num_batched_tokens，按 SLO 动态调节 prefill 粒度。边端权重流式加载开销固定，时间约束可聚焦于 KV 增长控制。",
            "▸ 并发控制：主动限制同时进行的 prefill 数量，控制 KV 写入峰值。边端 HBM 容量有限，并发控制直接限制每轮 KV 写入量，防止突发增长冲爆 HBM 触发大规模驱逐。",
        ])

    s = find_shape(slide, "TextBox 15")
    if s:
        replace_text_in_shape(s, [
            "▸ 延缓溢出：通过预测+动态缩 chunk 控制 KV 增速，延缓 KV 到达 HBM 上限的时间点——为大 batch 长上下文争取更多稳态运行时间。",
            "▸ 控制驱逐：溢出不可避免时（超长上下文），控制每轮驱逐量，避免突发大规模重算打断 decode 流水线——P99 尾延迟的主因就是突发驱逐导致的重算。",
            "▸ 兼容落地：兼容现有 chunked prefill 框架，替换调度策略模块即可，NPU 无需硬件或 kernel 改动。",
        ])


def update_slide_4(slide):
    """Prefix Cache + 重计算"""
    s = find_shape(slide, "TextBox 7")
    if s:
        replace_text_in_shape(s, [
            "▸ 容量缺口：超长上下文时 KV 总量远超 HBM 可用容量。KV 无 SSD 后备，溢出必须驱逐。",
            "▸ 驱逐代价：被驱逐的 KV 后续 decode 访问到时需重算（mini-prefill），打断 decode 流水线致 TPOT 飙升。随机驱逐时几乎每步都可能触发重算，TPOT 不可控。",
            "▸ 策略问题：驱逐哪些 KV？保留哪些？重算代价如何最小化？策略直接决定重算频率，进而决定 TPOT 能否守住目标。现有 LRU 驱逐策略缺少 attention 权重感知。",
        ])

    s = find_shape(slide, "TextBox 11")
    if s:
        replace_text_in_shape(s, [
            "▸ Prefix Cache 保留：公共前缀 KV（system prompt, few-shot, 多轮对话历史）优先保留——多请求共享，驱逐后重算代价最大。现有 prefix caching 机制可直接复用。",
            "▸ Heavy-hitter 保留：attention 权重高的 token 的 KV 优先保留——驱逐后大概率被访问，重算概率高。需在 attention 计算中记录 token 的注意力权重统计辅助判断。",
            "▸ Recent 保留：最近生成的 token 的 KV 优先保留——decode 下一轮大概率访问。边端 decode 流水线不可打断，recent KV 是维持 TPOT 稳定的基础。",
            "▸ 重算流水线化：预测下一 token 可能访问哪个被驱逐的 KV，提前触发重算。边端权重流式加载时 cube core 有空闲算力窗口，可用 cube 做重算与 vector 做 decode 重叠——利用异构核心的管道独立性将突发重算转化为流水线操作。",
            "▸ overlap 迁移：原方案针对 SSD offload 的 overlap 思路迁移到重算场景——cube core 做被驱逐 KV 的重算，vector core 做当前层 decode，将突发重算转化为可预测的并发操作。",
        ])

    s = find_shape(slide, "TextBox 15")
    if s:
        replace_text_in_shape(s, [
            "▸ 缓解容量缺口：三层保留策略（prefix + heavy-hitter + recent）在有限 HBM 内最大化有效 KV 命中率，从随机驱逐升级为 attention 权重感知的智能保留。",
            "▸ 降低驱逐代价：重算流水线化——异构核心做重算与 decode 并发执行，将突发重算转化为可预测的流水线操作，减少 decode 断流。",
            "▸ 守住 TPOT：保留策略质量 + 重算流水线化直接决定超长上下文的 TPOT 稳定性。",
        ])

    s = find_shape(slide, "TextBox 58")
    if s:
        replace_text_in_shape(s, [
            "判断  KV 无 SSD 后备时「保留 vs 重算」是唯一选择——保留策略质量（prefix + heavy-hitter + recent 三层）直接决定超长上下文的 TPOT 稳定性。重算流水线化利用异构核心并发将突发重算转化为可预测操作。"
        ])


def main():
    prs = Presentation(PPT_PATH)
    for i, slide in enumerate(prs.slides):
        if i == 0: update_slide_1(slide)
        elif i == 1: update_slide_2(slide)
        elif i == 2: update_slide_3(slide)
        elif i == 3: update_slide_4(slide)
    prs.save(OUTPUT_PATH)
    print(f"Saved to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
