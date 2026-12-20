# LCP 79. 提取咒文

[力扣中国站原题](https://leetcode.cn/problems/kjpLFZ/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

从矩阵左上角出发，每步可移动一格或提取当前字母，求依次提取目标串的最少操作数。

## 两趟曼哈顿距离变换更新提取位置

为上次可停留的每个格子记录最少移动数。先从左上到右下用上、左邻居松弛，再反向用下、右邻居松弛。只保留当前字母的位置，最后统一加上提取次数。

## 为什么成立

任意起点到终点的曼哈顿最短路都可先完成向下和向右的步子，再走向上和向左的步子。两趟扫描分别涵盖这两段，故得到所有候选起点的最小代价。

## Python 3 实现

```python
class Solution:
    def extractMantra(self, matrix, mantra):
        m, n = len(matrix), len(matrix[0])
        if not set(mantra) <= set("".join(matrix)):
            return -1
        inf = 10**8
        cost = [inf] * (m * n)
        cost[0] = 0
        letters = "".join(matrix)
        prev = None
        for c in mantra:
            if c == prev:
                continue
            prev = c
            for i in range(m * n):
                value = cost[i]
                if i >= n and cost[i - n] + 1 < value:
                    value = cost[i - n] + 1
                if i % n and cost[i - 1] + 1 < value:
                    value = cost[i - 1] + 1
                cost[i] = value
            for i in range(m * n - 1, -1, -1):
                value = cost[i]
                if i + n < m * n and cost[i + n] + 1 < value:
                    value = cost[i + n] + 1
                if i % n < n - 1 and cost[i + 1] + 1 < value:
                    value = cost[i + 1] + 1
                cost[i] = value
            for i, ch in enumerate(letters):
                if c != ch:
                    cost[i] = inf
        return min(cost) + len(mantra)
```

时间为 O(mnL)，L 为目标串长度，辅助空间为 O(mn)。

## 边界与验证

连续相同字母可在同一格提取，跳过重复的距离更新即可，但提取次数不能少。缺少任一目标字母就无解。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)



[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
