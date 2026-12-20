# 813. 最大平均值和的分组

[力扣中国站原题](https://leetcode.cn/problems/largest-sum-of-averages/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

将正数数组切成至多 k 个非空连续分段，求各段平均值之和的最大值。

## 枚举最后分段的左端并原地更新

先用前缀和求一段时的平均值。逐渐增加分段数，枚举最后一段开始前的位置，把前面各段最优值与最后一段均值相加。

## 为什么成立

全部元素为正，将任一长段拆成两段会让两个均值之和大于原均值。因此最优解恰好分成 k 段。固定末段后，前缀可以独立取最优值。

## Python 3 实现

```python
from itertools import accumulate


class Solution:
    def largestSumOfAverages(self, nums, k):
        n = len(nums)
        pref = list(accumulate(nums, initial=0))
        dp = [0] + [pref[i] / i for i in range(1, n + 1)]
        for parts in range(2, k + 1):
            for i in range(n, parts - 1, -1):
                dp[i] = max(
                    dp[j] + (pref[i] - pref[j]) / (i - j) for j in range(parts - 1, i)
                )
        return dp[n]
```

时间为 O(kn²)，辅助空间为 O(n)。

## 边界与验证

前缀长度从大到小更新，使所有较短前缀仍然表示少一段的旧结果。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
