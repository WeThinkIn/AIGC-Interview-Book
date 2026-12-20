# 1595. 连通两组点的最小成本

[力扣中国站原题](https://leetcode.cn/problems/minimum-cost-to-connect-two-groups-of-points/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

在两组点之间选取最低成本的一批边，要求两侧每个点至少关联一条边。

## 先为左侧各选一条边，再补齐右侧未覆盖点

按行依次为第一组每个点选择一条边，用位集记录第二组已被覆盖的点。最后对每个未覆盖列补上该列代价最小的一条边。

## 为什么成立

从任意最优解中为每行留下一条边，它对应动态规划的一种状态。删去的其他边只需确保未覆盖的列至少出现一次。成本非负，逐列补最便宜的边不会更差。

## Python 3 实现

```python
class Solution:
    def connectTwoGroups(self, cost):
        n = len(cost[0])
        size = 1 << n
        inf = 10**9
        dp = [inf] * size
        dp[0] = 0
        for row in cost:
            nxt = [inf] * size
            options = [(1 << j, v) for j, v in enumerate(row)]
            for mask, base in enumerate(dp):
                if base == inf:
                    continue
                for bit, v in options:
                    key = mask | bit
                    if base + v < nxt[key]:
                        nxt[key] = base + v
            dp = nxt
        minimum = list(map(min, zip(*cost)))
        extra = [0] * size
        for mask in range(1, size):
            bit = mask & -mask
            extra[mask] = extra[mask ^ bit] + minimum[bit.bit_length() - 1]
        return min(v + extra[size - 1 - mask] for mask, v in enumerate(dp))
```

时间为 O(mn·2ⁿ)，n 为较小组大小，辅助空间为 O(2ⁿ+m)。

## 边界与验证

同一个右侧点可以被多条边连接，无需限制成完美匹配。零成本边合法。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 动态规划 · 位掩码

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
