# 1865. 找出和为指定值的下标对

[力扣中国站原题](https://leetcode.cn/problems/finding-pairs-with-a-certain-sum/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

维护两个数组，支持增加第二数组中的指定值，并统计两个数组各选一项使和等于目标的下标对数。

## 固定短数组频次并动态更新长数组补数表

固定第一数组中不同值和出现次数，第二数组同时保存下标值和频次表。修改时先减少旧值频次再增加新值频次，查询按第一数组枚举补数。

## 为什么成立

对固定的第一数组取值 x，所有合法下标对数量就是它的频次乘以目标减 x 在第二数组中的频次。更新只影响一项，修改两个计数即可维持这一关系。

## Python 3 实现

```python
from collections import Counter


class FindSumPairs:
    def __init__(self, nums1, nums2):
        self.a = tuple(Counter(nums1).items())
        self.b = nums2.copy()
        self.counts = Counter(nums2)

    def add(self, index, val):
        x = self.b[index]
        self.counts[x] -= 1
        if not self.counts[x]:
            del self.counts[x]
        self.b[index] = x + val
        self.counts[x + val] += 1

    def count(self, tot):
        return sum(c * self.counts.get(tot - x, 0) for x, c in self.a if x < tot)
```

时间为 初始化 O(m+n)，更新 O(1)，查询 O(u)，均为期望时间，辅助空间为 O(m+n)。

## 边界与验证

相同值的多个位置要分别计数。第二数组中的值始终为正，第一项不小于目标时可跳过。

本地通过 1 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
