# 1000. 合并石头的最低成本

[力扣中国站原题](https://leetcode.cn/problems/minimum-cost-to-merge-stones/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

每次必须合并连续 k 堆石头，代价是本次石子总数，求合成一堆的最低代价。

## 按可合并的剩余堆数压缩区间动态规划

每个区间只保存合并到最少可达堆数的成本。枚举能合成一堆的左段，右段合到自身的最少堆数。若当前区间能合成一堆，再加本区间的总石子数。

## 为什么成立

一次合并减少 k−1 堆，长度 w 的区间最少剩下 1+(w−1) mod (k−1) 堆。最终各堆来自不相交的连续段，第一堆的长度必须是 k−1 的倍数加一，因此按这个步长枚举不会漏掉最优拆分。

## Python 3 实现

```python
from itertools import accumulate


class Solution:
    def mergeStones(self, stones, k):
        n = len(stones)
        if (n - 1) % (k - 1):
            return -1
        prefix = list(accumulate(stones, initial=0))
        dp = [[0] * n for _ in range(n)]
        for width in range(k, n + 1):
            for i in range(n - width + 1):
                j = i + width - 1
                score = min(dp[i][m] + dp[m + 1][j] for m in range(i, j, k - 1))
                if (width - 1) % (k - 1) == 0:
                    score += prefix[j + 1] - prefix[i]
                dp[i][j] = score
        return dp[0][-1]
```

时间为 O(n³/(k−1)+n²)，辅助空间为 O(n²)。

## 边界与验证

总堆数先检查可行性。区间不足 k 堆时无法操作，初始代价为零。原本就只有一堆也返回零。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
