# 1657. 确定两个字符串是否接近

[力扣中国站原题](https://leetcode.cn/problems/determine-if-two-strings-are-close/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

允许任意交换位置和整体交换两种已有字符，判断两串能否互相变换。

## 比较字母集合与频次多重集合

先比较出现过的字母集合，再比较排序后的全部频次。

## 为什么成立

交换位置不影响频次，整体交换已有字母只会置换频次。只要字母集合和频次多重集合一致，就能先用若干次字母交换配齐频次，再把各位置调整到目标顺序。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def closeStrings(self, word1, word2):
        a, b = Counter(word1), Counter(word2)
        return a.keys() == b.keys() and sorted(a.values()) == sorted(b.values())
```

时间为 O(m+n+u log u)，u 为不同字符数，辅助空间为 O(u)。

## 边界与验证

仅有相同频次但字母集合不同仍不行，操作无法创造未出现的字母。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串 · 计数 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
