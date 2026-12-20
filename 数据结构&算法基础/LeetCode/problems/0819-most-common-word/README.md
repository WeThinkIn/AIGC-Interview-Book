# 819. 最常见的单词

[力扣中国站原题](https://leetcode.cn/problems/most-common-word/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

统计一段英文中出现最多且不在禁用列表中的单词。

## 先规范化单词再排除禁用项

统一转为小写，提取连续英文字母段，把禁用列表转为集合，仅对其余单词计数。

## 为什么成立

题目只把英文字母视为单词组成字符，连续段不会跨越空格或标点。归一化后同一个词的所有大小写写法都累加到同一项。

## Python 3 实现

```python
import re
from collections import Counter


class Solution:
    def mostCommonWord(self, paragraph, banned):
        skip = set(banned)
        counts = Counter(
            w for w in re.findall("[a-z]+", paragraph.lower()) if w not in skip
        )
        return max(counts, key=counts.get)
```

时间为 O(L+B) 期望，L 与 B 分别为正文和禁用词总长度，辅助空间为 O(L+B)。

## 边界与验证

标点两侧即使没有空格也要分词。题目保证答案存在且唯一。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
