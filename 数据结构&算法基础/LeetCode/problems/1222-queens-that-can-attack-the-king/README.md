# 1222. 可以攻击国王的皇后

[力扣中国站原题](https://leetcode.cn/problems/queens-that-can-attack-the-king/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

在国际象棋棋盘上，返回与王处在同一行、列或斜线且中间没有其他皇后的皇后坐标。

## 沿棋盘八个方向寻找最近皇后

把皇后位置放入集合，从王的位置沿八个方向逐格检查，每个方向找到第一个皇后后停止。

## 为什么成立

每条直线方向都只有最近的皇后与王之间没有阻挡。八个方向互不重叠，所有满足条件的坐标都会出现一次。

## Python 3 实现

```python
class Solution:
    def queensAttacktheKing(self, queens, king):
        q = set(map(tuple, queens))
        out = []
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                if not i and not j:
                    continue
                x, y = king
                x += i
                y += j
                while 0 <= x < 8 and 0 <= y < 8:
                    if (x, y) in q:
                        out.append([x, y])
                        break
                    x += i
                    y += j
        return out
```

时间为 固定棋盘 O(1)，辅助空间为 固定棋盘 O(1)。

## 边界与验证

棋盘最多八行八列。横纵方向均为零的情况不构成移动方向。

本地通过 2 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 矩阵 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
