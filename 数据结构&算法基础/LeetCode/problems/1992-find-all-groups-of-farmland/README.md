# 1992. 找到所有的农场组

[力扣中国站原题](https://leetcode.cn/problems/find-all-groups-of-farmland/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

网格中的每块连通农田都是矩形，求每块农场左上角和右下角坐标。

## 只从农场左上角沿两条边确定矩形

一个农田格若上方和左方都没有农田，就以它为起点沿第一列和第一行延伸，确定底边行号与右边列号。

## 为什么成立

完整矩形内只有左上角同时缺少上方和左侧的同块邻居。不同块不会共边，所以沿边扫描恰在本块边界停止。各块边长之和受总格数的常数倍限制。

## Python 3 实现

```python
class Solution:
    def findFarmland(self, land):
        m, n = len(land), len(land[0])
        ans = []
        for i in range(m):
            for j in range(n):
                if not land[i][j] or i and land[i - 1][j] or j and land[i][j - 1]:
                    continue
                r, c = i, j
                while r + 1 < m and land[r + 1][j]:
                    r += 1
                while c + 1 < n and land[i][c + 1]:
                    c += 1
                ans.append([i, j, r, c])
        return ans
```

时间为 O(mn)，辅助空间为 O(1)，不计输出。

## 边界与验证

单行、单列或单格农田均可处理。网格边界外视作没有农田。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
