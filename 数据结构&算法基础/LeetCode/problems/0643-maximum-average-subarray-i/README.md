# 643. 子数组最大平均数 I

[力扣中国站原题](https://leetcode.cn/problems/maximum-average-subarray-i/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/maximum-average-subarray-i/submissions/764150741/)已核对 128/128 个用例。运行时间 42 ms，击败 **97.60%**，内存 29.1 MB，击败 5.71%。 [查看同语言对比](../../官方判题.md)

求长度恰为 k 的连续子数组能达到的最大平均值。

## 固定长度窗口只比较整数和

先求前 k 项的和，窗口每次向右移动一格，只加新项、减旧项。最后对最大的和做一次除法。

## 为什么成立

全部候选分母相同，最大平均数对应最大窗口和。每次更新恰好替换两个边界，覆盖了每个合法窗口。

## Python 3 实现

```python
from itertools import islice


class Solution:
    def findMaxAverage(self, nums, k):
        total = best = sum(islice(nums, k))
        for i in range(k, len(nums)):
            total += nums[i] - nums[i - k]
            if total > best:
                best = total
        return best / k
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

用第一个窗口初始化，避免全负数组错误地返回零。初始求和也不需要复制切片。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
