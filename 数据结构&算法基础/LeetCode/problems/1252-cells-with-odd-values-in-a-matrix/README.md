# 1252. 奇数值单元格的数目

[力扣中国站原题](https://leetcode.cn/problems/cells-with-odd-values-in-a-matrix/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

给定若干整行和整列加一的操作，求零矩阵最终有多少个奇数元素。

## 只保留行列操作次数的奇偶性

分别记录每行、每列操作次数的奇偶性，统计出现奇数次的行数 a 和列数 b。把奇行偶列与偶行奇列两类格子数相加。

## 为什么成立

一个格子最终的值是所在行与所在列被选中的总次数，只有两者奇偶性不同时总数为奇数。

## Python 3 实现

```python
class Solution:
    def oddCells(self, m, n, indices):
        rows = bytearray(m)
        cols = bytearray(n)
        for i, j in indices:
            rows[i] ^= 1
            cols[j] ^= 1
        a, b = sum(rows), sum(cols)
        return a * (n - b) + (m - a) * b
```

时间为 O(m+n+q)，辅助空间为 O(m+n)。

## 边界与验证

被选中行列的交点会增加二，奇偶性不变。重复操作自然通过异或抵消。

本地通过 2 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
