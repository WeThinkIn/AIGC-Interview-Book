# 2218. 从栈中取出 K 个硬币的最大面值和

[力扣中国站原题](https://leetcode.cn/problems/maximum-value-of-k-coins-from-piles/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

每次只能拿走某一栈顶部的一枚硬币，求恰好取 k 枚可以得到的最大面值和。

## 用栈顶前缀和做分组背包

一栈内取 x 枚的收益就是前 x 枚的和。按栈更新恰好拿 j 枚时的最大收益，倒序处理 j，并按之前栈已能提供的硬币数限制 x 的下界。

## 为什么成立

任一取法在当前栈中只能取连续前缀，剩余 j−x 枚来自旧状态。倒序更新确保较小下标仍代表只使用之前各栈的结果，所有合法分配均被考虑。

## Python 3 实现

```python
from itertools import accumulate


class Solution:
    def maxValueOfCoins(self, piles, k):
        dp = [0] * (k + 1)
        available = 0
        for pile in piles:
            limit = min(k, available + len(pile))
            prefix = list(accumulate(pile[:k], initial=0))
            for j in range(limit, 0, -1):
                low = max(0, j - available)
                high = min(j, len(prefix) - 1)
                dp[j] = max(dp[j - x] + prefix[x] for x in range(low, high + 1))
            available = limit
        return dp[k]
```

时间为 O(kS)，S 为硬币总数，辅助空间为 O(k)。

## 边界与验证

当前栈可以不取。转移只访问已能凑出的硬币数，避免把不足 j 枚的状态当作可用。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
