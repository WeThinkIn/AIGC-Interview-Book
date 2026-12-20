# 2478. 完美分割的方案数

[力扣中国站原题](https://leetcode.cn/problems/number-of-beautiful-partitions/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

把数字字符串恰好分为 k 段，每段长度不低于要求，且首字符为质数数字、尾字符为非质数数字，求方案数。

## 只保留合法切点，按段数滚动累加方案

筛出左侧为非质数、右侧为质数的内部切点，加入首尾边界。逐层增加一段，按结束位置递增，双指针累加与当前位置至少相隔最小段长的所有上一层方案。

## 为什么成立

两个合法切点之间自然满足首尾字符要求，只需再检查距离。按最后一段起点分类恰好覆盖所有方案。随着终点右移，可作为起点的集合只增不减，可以持续维护其计数和。

## Python 3 实现

```python
class Solution:
    def beautifulPartitions(self, s, k, minLength):
        n = len(s)
        prime = "2357"
        width = max(minLength, 2)
        if n < k * width or s[0] not in prime or s[-1] in prime:
            return 0
        cuts = (
            [0]
            + [i for i in range(1, n) if s[i - 1] not in prime and s[i] in prime]
            + [n]
        )
        if len(cuts) <= k:
            return 0
        dp = [1] + [0] * (len(cuts) - 1)
        for part in range(1, k + 1):
            nxt = [0] * len(cuts)
            j = total = 0
            for i, end in enumerate(cuts):
                while cuts[j] <= end - width:
                    total += dp[j]
                    j += 1
                nxt[i] = total % 1000000007
            dp = nxt
        return dp[-1]
```

时间为 O(n + kc)，c 为候选切点数，辅助空间为 O(c)。

## 边界与验证

单个字符无法同时满足首尾要求，段长至少为二。全串首尾不合法或候选切点不足时直接返回零。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 动态规划 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
