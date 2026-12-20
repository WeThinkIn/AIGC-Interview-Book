# LCS 02. 完成一半题目

[力扣中国站原题](https://leetcode.cn/problems/WqXACV/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCS.md)

从给定题目中选出一半，使选中题目的知识点类型尽可能少。

## 优先选择覆盖题数最多的类型

按知识点统计题数，从出现最多的类型开始取，直到累计数量达到总题数的一半。

## 为什么成立

固定选 k 种时，频数最大的 k 种能覆盖最多题。若它们不够，任意 k 种都不够，首次达到目标时的类型数就是最小值。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def halfQuestions(self, questions):
        need = len(questions) // 2
        for kinds, count in enumerate(
            sorted(Counter(questions).values(), reverse=True), 1
        ):
            need -= count
            if need <= 0:
                return kinds
```

时间为 O(n + u log u)，u 为类型数，辅助空间为 O(u)。

## 边界与验证

最后一种只需选够剩余题目，因此累计数量可以超过一半。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 哈希表 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
