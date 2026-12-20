# 885. 螺旋矩阵 III

[力扣中国站原题](https://leetcode.cn/problems/spiral-matrix-iii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

从指定格向东出发，顺时针走螺旋，依次输出矩阵内经过的位置。

## 按成对增长的边长模拟螺旋

方向按东南西北循环，每走完两个方向就把步长加一。坐标越界时继续模拟，只是不把越界位置写入答案。

## 为什么成立

长度一、一、二、二依次增长，每完成一圈就覆盖原方形外围的一层且不会回到已访问位置。矩形有限，螺旋扩大后必经过其中所有格子。

## Python 3 实现

```python
class Solution:
    def spiralMatrixIII(self, rows, cols, rStart, cStart):
        i, j = rStart, cStart
        out = [[i, j]]
        length = 1
        directions = ((0, 1), (1, 0), (0, -1), (-1, 0))
        d = 0
        while len(out) < rows * cols:
            for _ in range(2):
                u, v = directions[d % 4]
                for _ in range(length):
                    i += u
                    j += v
                    if 0 <= i < rows and 0 <= j < cols:
                        out.append([i, j])
                d += 1
            length += 1
        return out
```

时间为 O(max(m,n)²)，辅助空间为 O(1)，不计输出。

## 边界与验证

起点先记录。不能在第一次越界时转向，真正的拐点只由走过的边长决定。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 矩阵 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
