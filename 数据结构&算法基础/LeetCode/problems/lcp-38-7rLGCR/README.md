# LCP 38. 守卫城堡

[力扣中国站原题](https://leetcode.cn/problems/7rLGCR/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

在两行网格的空地中增设最少障碍，使所有出生点都无法到达城堡。瞬移点之间可以互相到达。

## 把每格标记为阻断、出生侧或城堡侧

把连通区域分为出生侧和城堡侧，障碍用零表示。所有瞬移点必须同色，枚举两种颜色。逐列维护上下两个格子的状态，禁止同列或相邻列的两种非零颜色直接接触。

## 为什么成立

若合法染色存在，任何由出生侧到城堡侧的路径都必须跨过不同颜色之间的边，违反转移约束。反过来，任一成功阻断方案都可将出生点可达区域染为出生侧，其余可通行区域染为城堡侧。

## Python 3 实现

```python
class Solution:
    def guardCastle(self, grid: list[str]) -> int:
        inf = 10**9
        result = inf
        for portal in (1, 2):
            choices = {"S": (1,), "C": (2,), "#": (0,), "P": (portal,), ".": (0, 1, 2)}
            dp = {(0, 0): 0}
            for a, b in zip(*grid):
                nxt = {}
                for x in choices[a]:
                    for y in choices[b]:
                        if x * y == 2:
                            continue
                        cost = (x == 0 and a == ".") + (y == 0 and b == ".")
                        minimum = inf
                        for (u, v), old in dp.items():
                            if x * u != 2 and y * v != 2 and old + cost < minimum:
                                minimum = old + cost
                        if minimum < inf:
                            nxt[x, y] = minimum
                dp = nxt
                if not dp:
                    break
            if dp:
                result = min(result, min(dp.values()))
        return -1 if result == inf else result
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

只能在原本的空地上放障碍。若出生点与城堡直接相邻，任何染色都无法隔开它们，结果为 −1。

本地通过 3 组公开输入和 1021 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
