# 2132. 用邮票贴满网格图

[力扣中国站原题](https://leetcode.cn/problems/stamping-the-grid/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

邮票可重叠、不可旋转，判断能否在避开所有障碍的同时覆盖每个空格。

## 用矩形前缀和筛选位置，再用差分统计覆盖

先用二维前缀和判断每个可能的邮票矩形内有无障碍。对合法矩形的四角做差分标记，最后沿行列还原每格的覆盖次数。

## 为什么成立

合法邮票之间允许重叠，添加一张不会破坏其他位置。把全部合法邮票都贴上能得到最大覆盖范围，因此仍未覆盖的空格不可能被任何方案覆盖。

## Python 3 实现

```python
class Solution:
    def possibleToStamp(self, grid, stampHeight, stampWidth):
        m, n = len(grid), len(grid[0])
        h, w = stampHeight, stampWidth
        if h > m or w > n:
            return all(0 not in row for row in grid)
        prefix = [[0] * (n + 1) for _ in range(m + 1)]
        for i, row in enumerate(grid):
            top, cur = prefix[i], prefix[i + 1]
            s = 0
            for j, x in enumerate(row, 1):
                s += x
                cur[j] = top[j] + s
        diff = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(m - h + 1):
            top, bottom = prefix[i], prefix[i + h]
            a, b = diff[i], diff[i + h]
            for j in range(n - w + 1):
                if bottom[j + w] - bottom[j] == top[j + w] - top[j]:
                    a[j] += 1
                    a[j + w] -= 1
                    b[j] -= 1
                    b[j + w] += 1
        above = [0] * n
        for i, row in enumerate(grid):
            s = 0
            for j, x in enumerate(row):
                s += diff[i][j]
                above[j] += s
                if not x and not above[j]:
                    return False
        return True
```

时间为 O(mn)，辅助空间为 O(mn)。

## 边界与验证

邮票任一维超过网格时只能在没有空格的情况下成功。差分表多留一行一列接收边界标记。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 矩阵 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
