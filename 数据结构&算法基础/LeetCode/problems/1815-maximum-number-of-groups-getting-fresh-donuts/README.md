# 1815. 得到新鲜甜甜圈的最多组数

[力扣中国站原题](https://leetcode.cn/problems/maximum-number-of-groups-getting-fresh-donuts/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

重排顾客组的服务顺序，使第一位顾客能吃到新一批甜甜圈的组数最大。

## 先消去整批和互补余数，再枚举最后一组

整批组可直接排在开头，互补的两个余数组也能组成一整批。对其余各类的数量向量记忆化搜索，枚举最后一组，并由之前各组余数总和判断它能否得分。

## 为什么成立

把序列在累计量整除批量的位置切开，每段的第一组得分。互补组若分处两段，移走它们后可把两段剩余部分合在一起，至多损失一段，单独排出的互补组能补回。若在同一段则损失更少。剩余问题中，任意最后一组的得分只由此前总量决定。

## Python 3 实现

```python
from functools import lru_cache


class Solution:
    def maxHappyGroups(self, batchSize, groups):
        freq = [0] * batchSize
        for g in groups:
            freq[g % batchSize] += 1
        ans = freq[0]
        for i in range(1, batchSize // 2 + 1):
            j = batchSize - i
            pairs = freq[i] // 2 if i == j else min(freq[i], freq[j])
            ans += pairs
            freq[i] -= pairs
            freq[j] -= pairs
        rest = [i for i in range(1, batchSize) if freq[i]]

        @lru_cache(None)
        def solve(state):
            total = sum(c * i for c, i in zip(state, rest))
            if not total:
                return 0
            best = 0
            for j, c in enumerate(state):
                if c:
                    prev = state[:j] + (c - 1,) + state[j + 1 :]
                    best = max(best, solve(prev) + ((total - rest[j]) % batchSize == 0))
            return best

        return ans + solve(tuple(freq[i] for i in rest))
```

时间为 O(r²S)，r 为剩余余数种类，S 为各类出现数加一的乘积，辅助空间为 O(rS+n)。

## 边界与验证

批量为一时所有组都会得分。批量为偶数时，正好一半的余数需要同类两两配对。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 记忆化 · 数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
