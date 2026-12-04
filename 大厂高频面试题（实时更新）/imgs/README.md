# 机制配图

本页列出的 26 幅机制图使用 MatPool 备选渠道的 GPT-Image-2.6-Sunburst 路由生成，原始文件实际解码为 3840×2160；这些配图使用 2400×1350 的轻量 PNG。生成请求质量参数为 high。原始图与提示词留在本次构建工作区。

轻量处理采用缩放、调色板与无损 PNG 优化，并对必要的标签和关系作局部校正。已检查彩色和灰度可读性。图用于解释机制，精确公式和适用条件以正文为准。

| 配图 | 文件 |
|---|---|
| 注意力的数据流 | [01_attention.png](01_attention.png) |
| RoPE 的相对位置来源 | [02_rope.png](02_rope.png) |
| Prefill 与 Decode 的缓存读写 | [03_kv_cache.png](03_kv_cache.png) |
| PagedAttention 的逻辑块与物理块 | [04_paged_kv.png](04_paged_kv.png) |
| 连续批处理的调度边界 | [05_continuous_batch.png](05_continuous_batch.png) |
| 投机解码的提出、验证和校正 | [06_speculative.png](06_speculative.png) |
| MoE 的路由与专家通信 | [07_moe.png](07_moe.png) |
| LoRA 的冻结主干与低秩分支 | [08_lora.png](08_lora.png) |
| DPO 的偏好对训练链路 | [09_dpo.png](09_dpo.png) |
| GRPO 的组内比较与策略更新 | [10_grpo.png](10_grpo.png) |
| DDP 与全分片 FSDP | [11_ddp_fsdp.png](11_ddp_fsdp.png) |
| RAG 的离线与在线链路 | [12_rag.png](12_rag.png) |
| 父子检索分离匹配与阅读粒度 | [13_parent_child.png](13_parent_child.png) |
| 召回、重排与证据预算 | [14_rerank.png](14_rerank.png) |
| 带验收与停止条件的 Agent Loop | [15_agent_loop.png](15_agent_loop.png) |
| 长任务上下文的三层组织 | [16_context.png](16_context.png) |
| 长期记忆的写入、使用与撤销 | [17_memory.png](17_memory.png) |
| Function Calling、MCP、Skill 与 CLI | [18_tool_layers.png](18_tool_layers.png) |
| 未知外部动作的恢复判定 | [19_checkpoint.png](19_checkpoint.png) |
| 多 Agent 的任务契约与唯一提交者 | [20_multi_agent.png](20_multi_agent.png) |
| Agent 评测区分结果、过程与代价 | [21_agent_eval.png](21_agent_eval.png) |
| Computer Use 的观察与执行闭环 | [22_computer_use.png](22_computer_use.png) |
| VLA 从多模态输入到物理动作 | [23_vla.png](23_vla.png) |
| 动作块的预测长度与执行长度 | [24_action_chunk.png](24_action_chunk.png) |
| MVCC 的快照读取与当前读取 | [25_mvcc.png](25_mvcc.png) |
| 至少一次交付与业务幂等 | [26_message_delivery.png](26_message_delivery.png) |
