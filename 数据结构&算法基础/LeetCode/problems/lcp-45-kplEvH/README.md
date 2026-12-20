# LCP 45. 自行车炫技赛场

[力扣中国站原题](https://leetcode.cn/problems/kplEvH/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

自行车移动时速度受高度差和目标格阻力影响，求从起点出发，以速度 1 能到达的其他坐标。

## 用高度与速度之和限制搜索状态

记录能量 e 等于速度加当前高度。进入相邻格只需从 e 中减去目标阻力，结果大于该格高度时才能进入。每个格子用位集合标记访问过的能量，最后按行列顺序读取速度为 1 的状态。

## 为什么成立

所有阻力非负，能量不会增加，故每格最多有 H 个有效状态，其中 H 是起点高度加一且不超过 101。位置和能量相同时，所有后续可选动作都相同，去重不会丢掉可达解。

## Python 3 实现

```python
class Solution:
    def bicycleYard(self, position, terrain, obstacle):
        h, w = len(terrain), len(terrain[0])
        x, y = position
        total = 1 + terrain[x][y]
        seen = [[0] * w for _ in range(h)]
        seen[x][y] = 1 << total
        pending = [(x, y, total)]
        while pending:
            i, j, e = pending.pop()
            for u, v in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if 0 <= u < h and 0 <= v < w:
                    nxt = e - obstacle[u][v]
                    if nxt > terrain[u][v] and not seen[u][v] >> nxt & 1:
                        seen[u][v] |= 1 << nxt
                        pending.append((u, v, nxt))
        return [
            [i, j]
            for i in range(h)
            for j in range(w)
            if (i, j) != (x, y) and seen[i][j] >> (terrain[i][j] + 1) & 1
        ]
```

时间为 O(hwH)，辅助空间为 O(hwH)。

## 边界与验证

到过一个格子后还可能用不同速度再次到达。仅记录每格最大速度会漏掉恰好等于 1 的路径。

本地通过 2 组公开输入和 120 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 记忆化 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
