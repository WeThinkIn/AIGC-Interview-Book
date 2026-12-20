# 1812. 判断国际象棋棋盘中一个格子的颜色

[力扣中国站原题](https://leetcode.cn/problems/determine-color-of-a-chessboard-square/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

给定国际象棋棋盘的列字母和行数字，判断该格是不是白色。

## 按棋盘横纵坐标和判断奇偶

将两个字符的编码相加，检查其奇偶性。左下角 a1 的和为偶数，颜色为黑。

## 为什么成立

向上或向右每移一格，编码和增加一，格子颜色也翻转一次。因此所有奇数和对应白格。

## Python 3 实现

```python
class Solution:
    def squareIsWhite(self, coordinates):
        return (ord(coordinates[0]) + ord(coordinates[1])) % 2 == 1
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

行数字直接使用字符编码，其相邻差仍为一。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
