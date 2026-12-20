# 1981. 最小化目标值与所选元素的差

[力扣中国站原题](https://leetcode.cn/problems/minimize-the-difference-between-target-and-chosen-elements/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

从矩阵每一行各选一个数，使总和与目标的绝对差最小。

## 逐行更新可达总和位集

以和零的位集开始。每一行都将上一行位集按不同的候选值左移，并用按位或合并。最终从目标两侧分别找到最近的可达和。

## 为什么成立

每次左移相当于为此前的所有方案加上本行一个元素，只从旧位集转移保证恰好选一个。合并全部选择后所有可达和都在位集中，取离目标最近者即可。

## Python 3 实现

```python
class Solution:
    def minimizeTheDifference(self, mat, target):
        sums = 1
        for row in mat:
            nxt = 0
            for x in set(row):
                nxt |= sums << x
            sums = nxt
        lower = sums & ((1 << (target + 1)) - 1)
        upper = sums >> target
        if not upper:
            return target + 1 - lower.bit_length()
        d = (upper & -upper).bit_length() - 1
        return min(d, target + 1 - lower.bit_length()) if lower else d
```

时间为 O(mn⌈S/w⌉) 期望，S 为最大可能总和，w 为机器字长，辅助空间为 O(n+⌈S/w⌉) 个机器字。

## 边界与验证

所有数字和可能全在目标同一侧。目标恰可达到时最小差为零。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
