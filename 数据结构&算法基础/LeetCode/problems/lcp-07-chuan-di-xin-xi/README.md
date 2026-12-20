# LCP 07. 传递信息

[力扣中国站原题](https://leetcode.cn/problems/chuan-di-xin-xi/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

在有向关系图中，从零号玩家出发恰好传递 k 轮，求到达最后一人的方案数。

## 按传递轮数逐层统计有向路径

初始化零轮时仅起点有一种方案。每一轮新建计数数组，沿每条有向边把源点旧方案数累加到终点。

## 为什么成立

任一完成本轮传递的方案都由此前的路径和最后一条边唯一确定。按照末边分类求和，既不会遗漏也不会重复。

## Python 3 实现

```python
class Solution:
    def numWays(self, n, relation, k):
        dp = [1] + [0] * (n - 1)
        for _ in range(k):
            nxt = [0] * n
            for a, b in relation:
                nxt[b] += dp[a]
            dp = nxt
        return dp[-1]
```

时间为 O(k(n+m))，m 为关系数，辅助空间为 O(n)。

## 边界与验证

允许反复经过同一玩家。不能原地更新，否则一轮内会出现多次传递。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 图 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
