# LCR 104. 组合总和 Ⅳ

[力扣中国站原题](https://leetcode.cn/problems/D0F0SV/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

用可重复使用的不同正整数构成总和为目标 t 的有序序列，求序列个数。

## 枚举有序序列的最后一个数

先规定凑出零的空序列恰好有一种。按目标和由小到大计算，依次尝试末尾元素 x，把和为当前值减 x 的已有方案计入。

## 为什么成立

每个非空序列只有一个确定的末尾元素。移除它得到前面已统计的较小和的序列，追加它则恢复原方案。

## Python 3 实现

```python
class Solution:
    def combinationSum4(self, nums, target):
        dp = [1] + [0] * target
        for value in range(1, target + 1):
            dp[value] = sum(dp[value - x] for x in nums if x <= value)
        return dp[target]
```

时间为 O(nt)，辅助空间为 O(t)。

## 边界与验证

外层必须枚举总和。若外层枚举元素，会合并顺序不同的方案。

本地通过 2 组公开输入和 85 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
