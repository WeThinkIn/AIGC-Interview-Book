# 1690. 石子游戏 VII

[力扣中国站原题](https://leetcode.cn/problems/stone-game-vii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

每次从石子行任一端移走一块，获得剩余石子总和，求最优博弈下先手与后手最终分差。

## 按区间长度递推双方最优分差

用前缀和计算去掉左端或右端后的剩余总值，再分别减去对方在对应剩余区间可获得的最优分差。左端倒序，右端正序，原地滚动存储。

## 为什么成立

做出选择后剩余局面交换双方角色。旧 dp[j] 代表去掉左端的子问题，已更新的 dp[j−1] 代表去掉右端的子问题，选择更高净收益即可。

## Python 3 实现

```python
from itertools import accumulate


class Solution:
    def stoneGameVII(self, stones):
        n = len(stones)
        p = list(accumulate(stones, initial=0))
        dp = [0] * n
        for i in range(n - 2, -1, -1):
            for j in range(i + 1, n):
                dp[j] = max(p[j + 1] - p[i + 1] - dp[j], p[j] - p[i] - dp[j - 1])
        return dp[-1]
```

时间为 O(n²)，辅助空间为 O(n)。

## 边界与验证

只剩一个石子时移走后得分为零，这也是递推的初值。

本地通过 2 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

极小化极大 · 数组 · 数学 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
