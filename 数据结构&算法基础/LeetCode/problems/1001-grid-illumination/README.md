# 1001. 网格照明

[力扣中国站原题](https://leetcode.cn/problems/grid-illumination/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

网格中的灯照亮所在行列及两条对角线。每次先查询亮度，再关闭该格及周围八格的灯。

## 分别维护四个方向的亮灯计数

用集合记录 L 条输入中真正点亮的不同坐标，按行、列、横纵坐标差和坐标和计数。查询后只检查九个可能需要关灯的位置。

## 为什么成立

同一方向能照到查询点当且仅当对应的编号相同。每盏被关闭的灯只会让四条经过它的直线计数减少一，因而后续查询仍准确。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def gridIllumination(self, n, lamps, queries):
        on = set(map(tuple, lamps))
        rows = Counter()
        cols = Counter()
        diag = Counter()
        anti = Counter()
        for x, y in on:
            rows[x] += 1
            cols[y] += 1
            diag[x - y] += 1
            anti[x + y] += 1
        ans = []
        for x, y in queries:
            ans.append(int(bool(rows[x] or cols[y] or diag[x - y] or anti[x + y])))
            for i in (x - 1, x, x + 1):
                for j in (y - 1, y, y + 1):
                    if (i, j) in on:
                        on.remove((i, j))
                        rows[i] -= 1
                        cols[j] -= 1
                        diag[i - j] -= 1
                        anti[i + j] -= 1
        return ans
```

时间为 期望 O(L+Q)，辅助空间为 O(L)，不含输出。

## 边界与验证

重复输入同一坐标只算一盏灯。越界坐标不会出现在集合中，无需开辟整张棋盘。Q 为查询次数。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
