# 2536. 子矩阵元素加 1

[力扣中国站原题](https://leetcode.cn/problems/increment-submatrices-by-one/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

每次给一个闭合子矩形内的值加一，求所有操作后的矩阵。

## 在输出矩阵上累加二维差分

在矩形左上角加一，在下方和右方边界各减一，右下角外侧再补一。逐行累加后加上上一行同列的值。

## 为什么成立

一个差分点影响它右下方的整块区域。四个差分点的贡献相抵后，恰好只剩指定矩形，所有操作可以相加。

## Python 3 实现

```python
class Solution:
    def rangeAddQueries(self, n, queries):
        d = [[0] * n for _ in range(n)]
        for a, b, c, e in queries:
            d[a][b] += 1
            if e + 1 < n:
                d[a][e + 1] -= 1
            if c + 1 < n:
                d[c + 1][b] -= 1
                if e + 1 < n:
                    d[c + 1][e + 1] += 1
        for i, row in enumerate(d):
            v = 0
            for j, x in enumerate(row):
                v += x
                row[j] = v + (d[i - 1][j] if i else 0)
        return d
```

时间为 O(n²+q)，q 为操作数，辅助空间为 O(1)，不计返回矩阵。

## 边界与验证

右端或下端抵达矩阵边缘时，省去落在矩阵外的标记。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 矩阵 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
