# 2363. 合并相似的物品

[力扣中国站原题](https://leetcode.cn/problems/merge-similar-items/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

合并两份物品表，值相同的物品重量相加，结果按值递增。

## 按物品值累计重量再升序输出

依次遍历两张表，用物品值作为键累加重量，再按键升序生成每个值及它的总重量。

## 为什么成立

同值物品都会写入同一份累计值，每个输入项仅加入一次。排序后的每个键只输出一次，恰好满足合并和顺序要求。

## Python 3 实现

```python
from collections import Counter
from itertools import chain


class Solution:
    def mergeSimilarItems(self, items1, items2):
        weights = Counter()
        for x, w in chain(items1, items2):
            weights[x] += w
        return [[x, weights[x]] for x in sorted(weights)]
```

时间为 O(n + m + d log(d+1))，d 为不同物品值个数，辅助空间为 O(d)。

## 边界与验证

仅在一张表出现的物品也要保留。排序依据是物品值，与累计重量无关。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 有序集合 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
