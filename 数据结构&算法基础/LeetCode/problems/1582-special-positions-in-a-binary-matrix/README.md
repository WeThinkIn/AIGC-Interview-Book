# 1582. 二进制矩阵中的特殊位置

[力扣中国站原题](https://leetcode.cn/problems/special-positions-in-a-binary-matrix/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

统计矩阵中值为一且所在行和列的其他元素均为零的位置个数。

## 从只有一个一的行中检查对应列

先计算各列的一的数量。只考察恰有一个一的行，定位该元素后查看列计数是否也等于一。

## 为什么成立

满足条件的格子一定是所在行唯一的一。逐行只检查这个唯一候选，列计数为一时也就排除了列内所有其他一。

## Python 3 实现

```python
class Solution:
    def numSpecial(self, mat):
        cols = list(map(sum, zip(*mat)))
        return sum(cols[row.index(1)] == 1 for row in mat if sum(row) == 1)
```

时间为 O(mn)，辅助空间为 O(m+n)，包括转置迭代时的列元组。

## 边界与验证

全零行跳过，不应直接调用查找函数。每行最多贡献一个位置。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
