# 1958. 检查操作是否合法

[力扣中国站原题](https://leetcode.cn/problems/check-if-move-is-legal/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

判断在给定空格落子后，能否与同色棋子夹住至少一个连续异色棋子。

## 沿八个方向检查连续异色格与同色端点

分别沿水平、竖直和对角线的八个方向扫描。先跨过连续的异色棋子，再检查是否至少跨过一个且下个位置恰为同色。

## 为什么成立

合法线段从新位置出发，内部只能是连续的另一种颜色，另一端必须与新位置同色。逐方向寻找首个不同于内部颜色的格子即可覆盖所有可能线段。

## Python 3 实现

```python
class Solution:
    def checkMove(self, board, rMove, cMove, color):
        opposite = "B" if color == "W" else "W"
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if not dx and not dy:
                    continue
                i, j = rMove + dx, cMove + dy
                steps = 0
                while 0 <= i < 8 and 0 <= j < 8 and board[i][j] == opposite:
                    i += dx
                    j += dy
                    steps += 1
                if steps and 0 <= i < 8 and 0 <= j < 8 and board[i][j] == color:
                    return True
        return False
```

时间为 O(1)，棋盘固定为 8×8，辅助空间为 O(1)。

## 边界与验证

空格和边界都会终止一条线。紧邻同色棋子时中间没有异色格，不成立。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 枚举 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
