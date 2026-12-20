# 377. 组合总和 Ⅳ

[力扣中国站原题](https://leetcode.cn/problems/combination-sum-iv/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0301-0400.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/combination-sum-iv/submissions/764146611/)已核对 18/18 个用例。运行时间 2 ms，击败 **97.32%**，内存 18.9 MB，击败 97.15%。 [查看同语言对比](../../官方判题.md)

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

## 对照实现 · 将候选排序并在超过目标时停止枚举

先去掉大于 T 的数，再按从小到大的顺序枚举末项，遇到超过当前总和的数就停止。把空序列计作凑成零的一种方案。

按末项划分得到互不相交的方案组。删去末项 x 后恰好是和为 total−x 的任意序列，反向追加也总是有效。

时间为 O(n log n + nT)，辅助空间为 O(n+T)。只在候选全为正数时成立。有零或负数时可能无限追加抵消项，需要先限制长度。

```python
class Solution:
    def combinationSum4(self, nums, target):
        parts = sorted(x for x in nums if x <= target)
        dp = [1] + [0] * target
        for total in range(1, target + 1):
            count = 0
            for x in parts:
                if x > total:
                    break
                count += dp[total - x]
            dp[total] = count
        return dp[target]
```

## 边界与验证

外层必须枚举总和。若外层枚举元素，会合并顺序不同的方案。

本地通过 2 组公开输入和 85 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
