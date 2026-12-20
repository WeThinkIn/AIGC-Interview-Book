# 2453. 摧毁一系列目标

[力扣中国站原题](https://leetcode.cn/problems/destroy-sequential-targets/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

从给定目标位置中选一个起点，只能按固定步长向右命中目标，最大化命中数量并取最小起点。

## 按固定步长的余数分组

按位置除以步长的余数统计数量，找到最大的频数，再在所有达到这一数量的组中选择最小的原始位置。

## 为什么成立

同一条射线上所有位置必须同余。选择某个余数组内的最小位置出发，可以按非负整数步恰好命中该组全部目标，所以最大频数可以达到。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def destroyTargets(self, nums, space):
        freq = Counter(x % space for x in nums)
        top = max(freq.values())
        return min(x for x in nums if freq[x % space] == top)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

同一位置若有多个目标也要分别计入。不同余数组并列时比较其最小起点。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
