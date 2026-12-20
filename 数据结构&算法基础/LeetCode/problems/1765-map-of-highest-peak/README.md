# 1765. 地图中的最高点

[力扣中国站原题](https://leetcode.cn/problems/map-of-highest-peak/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

水域高度为零，相邻格高度差至多一，构造一张最高点尽量高的地图。

## 两遍扫描原地求最近水域距离

第一遍从左上到右下，用上方和左侧的已知距离更新。第二遍倒序扫描，用下方和右侧距离补足。返回每格到最近水域的曼哈顿距离。

## 为什么成立

沿最短路每步最多升高一，因此到最近水域的距离是逐点上界，这些距离本身也满足相邻差限制。无障碍网格中可把最短路重排成先向右下、再向左上的两段，正好由两次扫描传播。

## Python 3 实现

```python
class Solution:
    def highestPeak(self, isWater):
        a = isWater
        m, n = len(a), len(a[0])
        inf = m + n
        for i, row in enumerate(a):
            for j, x in enumerate(row):
                row[j] = (
                    0
                    if x
                    else 1 + min(a[i - 1][j] if i else inf, row[j - 1] if j else inf)
                )
        for i in range(m - 1, -1, -1):
            row = a[i]
            for j in range(n - 1, -1, -1):
                if row[j]:
                    row[j] = min(
                        row[j],
                        1 + (a[i + 1][j] if i + 1 < m else inf),
                        1 + (row[j + 1] if j + 1 < n else inf),
                    )
        return a
```

时间为 O(mn)，辅助空间为 O(1)，复用输入网格。

## 边界与验证

水域始终保持零。结果直接写入原网格，题目保证至少有一个水域格。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

广度优先搜索 · 数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
