---
name: source-evidence
description: 在已连接的研究知识库中检索文档，围绕命中位置补读原文，为答案提供可核验的出处。
---
# 文档检索与补读

1. 用 list_knowledge_bases 找到当前可用库。从问题中提取主题和需要核实的条件，用 search_documents 检索。
2. 从相关命中中取出 evidence_id 或 source_id，传给同一服务器的 read_source，带上原 knowledge_base_id，阅读命中段落的上下文。若证据被截断且结论依赖后文，沿 next_cursor 继续读。
3. 按原文回答，标出文档名和实际返回的页码、章节或段落。注明限定条件及无法由原文确认的部分。
