#!/usr/bin/env python3
"""
Update Slide 3 — 融合 SlidingServe + FairChunk 为统一的边端动态 Chunk 调度方案。
重新组织布局：左侧挑战，中间融合方案（3层），右侧目标收益 + 判断。
"""

from pptx import Presentation
from pptx.util import Pt, Emu, Inches
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
import copy

PPT_PATH = "/Users/hanxiang/Documents/PD_fusion/outputs/PD混部_四个专题深入调研_边端修订.pptx"
OUTPUT_PATH = "/Users/hanxiang/Documents/PD_fusion/outputs/PD混部_四个专题深入调研_边端修订.pptx"

def replace_text_in_shape(slide, shape_name, new_lines):
    for shape in slide.shapes:
        if shape.name == shape_name:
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
            return

def main():
    prs = Presentation(PPT_PATH)
    slide = prs.slides[2]

    # 标题
    replace_text_in_shape(slide, "TextBox 1", [
        "动态 Chunk 调度：KV 增速感知 + SLO 约束 + 公平性保障的三层融合调度"
    ])

    # 副标题
    replace_text_in_shape(slide, "TextBox 2", [
        "融合 SlidingServe (arXiv:2606.05933) 滑窗预测 + FairChunk (arXiv:2606.09061) aging 公平性"
    ])

    # === 左栏：SlidingServe 改为「边端挑战」 ===
    replace_text_in_shape(slide, "TextBox 6", [
        "边端挑战：KV 增速不可控 + 调度不公平"
    ])
    replace_text_in_shape(slide, "TextBox 7", [
        "▸ KV 突涨风险：边端 HBM 容量固定，KV 无 SSD 后备。静态 token budget 无法预判 KV 增长趋势，一轮大 chunk prefill 可能突然冲满 HBM，触发大规模驱逐+重算断流。溢出代价远高于云端（云端可 offload 到 SSD）。",
        "▸ 公平性缺失：现有 FCFS 调度下长 prompt 持续阻塞短请求，边端 HBM 紧张时长 prefill 写入新 KV 可能驱逐其他请求的 decode 热 KV。缺少公平性保障导致饥饿和 P99 尾延迟抖动。",
        "▸ SLO 不可控：固定 max_num_batched_tokens 无法适配动态负载——大 batch 长上下文时一轮迭代就可能超 TPOT 目标，小 batch 时又浪费算力。需要按 SLO 在线调节 prefill 粒度。",
    ])

    # === 中栏：FairChunk 改为「融合方案」 ===
    replace_text_in_shape(slide, "TextBox 10", [
        "融合方案：三层调度——预测层 + 决策层 + 公平层"
    ])
    replace_text_in_shape(slide, "TextBox 11", [
        "▸ 预测层（KV 增速感知）：轻量延迟预测器估算每轮 batch 执行时间，同时跟踪 HBM 剩余 KV 空间。边端权重走 SSD 流式加载开销固定，预测器只需聚焦 KV 增长对 HBM 空间的影响——模型简单，输入特征少（prefill token 数、decode batch size、累计上下文长度），可靠性高。",
        "▸ 决策层（滑窗 chunk 调节）：联合当前轮和下一轮信息动态调整 chunk 大小。核心逻辑：当前轮 KV 增量大 → 下轮缩 chunk 控制增速；KV 接近 HBM 上限 → 提前缩 chunk 延缓溢出；极端长上下文时几乎全靠驱逐+重算，控制每轮驱逐量避免突发大规模重算。用目标 TPOT 替代固定 token budget 作为约束边界，按 SLO 在线调节 prefill 粒度。",
        "▸ 公平层（aging 优先级）：等待越久、剩余 prefill 工作量越少则优先级越高，动态防饥饿。长请求随着 chunk 逐步处理，剩余工作量下降，优先级自然上升——不依赖固定阈值，优先级随 chunk 进度持续演化。同时限制同时进行的 prefill 数量，控制 KV 写入峰值，防止多路 prefill 并发冲爆 HBM。",
        "▸ 三层协同：预测层提供 KV 增速和延迟预估 → 决策层在 SLO 约束下搜索最优 chunk 大小 → 公平层决定哪些请求进入 batch。三层闭环：状态感知 → 风险评估 → 预算控制 → 组合优化，每轮迭代形成完整决策周期。",
    ])

    # === 底部：目标收益 ===
    replace_text_in_shape(slide, "TextBox 14", [
        "目标收益"
    ])
    replace_text_in_shape(slide, "TextBox 15", [
        "▸ 延缓溢出：预测+动态缩 chunk 控制 KV 增速，延缓 KV 到达 HBM 上限的时间点——为大 batch 长上下文争取更多稳态运行时间。",
        "▸ 控制驱逐：溢出不可避免时（超长上下文），滑窗决策控制每轮驱逐量，避免突发大规模重算打断 decode 流水线——P99 尾延迟的主因就是突发驱逐。",
        "▸ 保障公平：aging 优先级 + 并发控制防止长请求独占 HBM KV 空间，短请求不被饥饿，多请求并发时 TPOT 波动可控。",
        "▸ 兼容落地：三层调度均在 scheduler 层实现，兼容现有 chunked prefill 框架，NPU 无需硬件或 kernel 改动。TPOT 目标作为时间约束的锚点。",
    ])

    # === 右下判断 ===
    replace_text_in_shape(slide, "TextBox 27", [
        "判断  边端 KV 无 SSD 后备时，动态 Chunk 调度的本质是「控制 KV 增速 = 控制驱逐频率 = 控制 TPOT 稳定性」。三层融合（预测+决策+公平）在 SLO 约束下闭环运行，从被动响应升级为主动预判。"
    ])

    # 引用
    replace_text_in_shape(slide, "TextBox 17", [
        "引用：[S] SlidingServe (arXiv:2606.05933) 滑窗预测 + 决策  ·  [F] FairChunk (arXiv:2606.09061) aging 公平性 + 并发控制"
    ])

    prs.save(OUTPUT_PATH)
    print(f"Saved to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
