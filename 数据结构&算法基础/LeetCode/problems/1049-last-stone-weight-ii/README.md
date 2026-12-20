# 1049. 最后一块石头的重量 II

[力扣中国站原题](https://leetcode.cn/problems/last-stone-weight-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

任意选择两块石头相互抵消并保留重量差，求最终可能的最小重量。

## 用位集合寻找最接近总重一半的子集

用整数中的第 s 位表示能否选出重量和为 s 的一组。每加入一块石头就左移并与旧集合合并，最后查找不超过总重一半的最大可行值。

## 为什么成立

每次碰撞都对应两部分取差，最后重量必是某种正负分组的绝对差。取差最小的一组，让异组石头不断碰撞并将残余留在较重一侧。若同组剩下多块正重石头，翻转其中一块的组别还能减小差值，与最优矛盾。

## Python 3 实现

```python
class Solution:
    def lastStoneWeightII(self, stones):
        bits = 1
        total = sum(stones)
        for x in stones:
            bits |= bits << x
        low = (bits & ((1 << (total // 2 + 1)) - 1)).bit_length() - 1
        return total - 2 * low
```

时间为 O(nS/w) 个机器字操作，辅助空间为 O(S/w) 个机器字。

## 边界与验证

S 为总重，w 为机器字位数。第零位表示空子集，恰好等分时最终可以完全抵消。

本地通过 2 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 背包问题 · 0-1 背包

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
