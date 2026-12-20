# 2506. 统计相似字符串对的数目

[力扣中国站原题](https://leetcode.cn/problems/count-pairs-of-similar-strings/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

如果两个单词包含的字母种类完全相同就视为相似，求不同下标组成的相似对数。

## 按去重后的字母集合分组

将每个单词转换成不可变的字符集合，统计每种集合出现的次数，对每组计算任选两项的组合数。

## 为什么成立

不考虑字母顺序和重数时，集合是否相等就是相似性的完整判定。相似对仅会在同组内产生，每组所有不同下标对均符合要求。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def similarPairs(self, words):
        freq = Counter(map(frozenset, words))
        return sum(c * (c - 1) // 2 for c in freq.values())
```

时间为 O(L)，L 为所有字符串总长度，辅助空间为 O(L)。

## 边界与验证

内容完全相同的两个词也有不同下标，应分别统计。单元素组没有配对贡献。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
