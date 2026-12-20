# 1621. 大小为 K 的不重叠线段的数目

[力扣中国站原题](https://leetcode.cn/problems/number-of-sets-of-k-non-overlapping-line-segments/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

从 n 个有序点中选择 k 条内部不交的非零长度线段，端点允许重合，求方案数。

## 将可共享端点的线段映射到严格递增序列

将按序排列的第 i 条线段的两个端点都向右平移 i−1 个单位。选取变成从 n+k−1 个点中选择 2k 个严格递增端点。

## 为什么成立

同一线段内的严格顺序保持不变，相邻线段边界多了一单位间距，原来的相等也变成严格小于。反向按对减去偏移可以唯一还原，构成双射。

## Python 3 实现

```python
from math import comb


class Solution:
    def numberOfSets(self, n, k):
        return comb(n + k - 1, 2 * k) % 1000000007
```

时间为 O(k) 次量级的组合数乘除，另有大整数开销，辅助空间为 O(n+k) 位量级的中间整数。

## 边界与验证

最紧密的 k=n−1 情况只有沿每对相邻点连线的一种方案。组合数取完再对给定模数取余。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 动态规划 · 组合数学 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
