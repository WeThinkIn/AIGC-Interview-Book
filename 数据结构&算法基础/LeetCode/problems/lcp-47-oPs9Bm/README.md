# LCP 47. 入场安检

[力扣中国站原题](https://leetcode.cn/problems/oPs9Bm/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

为每个安检室选择先进先出或后进先出，使第 k 号观众最早通过全部安检室，统计配置数。

## 用定宽整数段同时更新背包方案数

先进先出的第 j 个离开者就是第 j 个进入者，后进先出则是第 j+c−1 个进入者。倒推首位离开者的编号，就是被选中的后进先出安检室的 c−1 之和。把每个和对应的计数存入相隔 n+1 位的整数段，左移后相加。

## 为什么成立

每一种安检室配置对应一个子集。每段至多有 2ⁿ 种方案，n+1 位足以避免跨段进位。取补集会将和 k 变成总权重减 k，计数相同，因此只计算较小的目标 k′。w 为整数实现的字长。

## Python 3 实现

```python
class Solution:
    def securityCheck(self, capacities, k):
        total = sum(capacities) - len(capacities)
        if k > total:
            return 0
        k = min(k, total - k)
        # 第 i 段保存权值和为 i 的方案数，各段之间不会产生进位。
        width = len(capacities) + 1
        mask = (1 << (width * (k + 1))) - 1
        ways = 1
        for c in capacities:
            if c - 1 <= k:
                ways = (ways + (ways << (width * (c - 1)))) & mask
        return (ways >> (width * k)) % 1000000007
```

时间为 O(n²(k′+1)/w + n) 字操作，辅助空间为 O(n(k′+1)) 位。

## 边界与验证

容量为 1 时两种方式效果相同，仍算两种配置。这里先精确计数，取出目标整数段后再对题目给定的模数取余。

本地通过 3 组公开输入和 120 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
