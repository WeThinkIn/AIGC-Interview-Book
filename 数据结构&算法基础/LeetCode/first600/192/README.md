# 192. 统计词频

中等 · Shell · [原题](https://leetcode.cn/problems/word-frequency/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../191/README.md) · [下一题](../193/README.md)

读取 words.txt 中每个小写单词，输出单词及出现次数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Bash](solution.sh) | [官网通过](https://leetcode.cn/problems/word-frequency/submissions/764163346/) | 14/14 | 35 ms | 96.56% | 3.9 MB | 63.61% |

</div>

## 按空白分词，按频次降序排列

awk 按空白自动分列，逐字段更新关联数组。文件结束时输出每个键及其频次，随后用数值降序排列第二列。

### 为什么成立

每个有效字段恰好增加一次对应键的计数。排序只改变输出顺序，不改变统计结果。

时间复杂度为 `O(L+u log u)，L 为文本长度，u 为单词种数`，辅助空间为 `O(u) 个计数项，另计单词与排序存储`。

### 边界条件

连续空格不会产生空词。按数字排序才能让十次排在九次之前。

### Bash

```bash
awk '{for (i=1;i<=NF;i++) count[$i]++} END {for (w in count) print w, count[w]}' words.txt | sort -k2,2nr
```

## 本地复核

Bash 通过 1 + 3 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
