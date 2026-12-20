# 2022. 将一维数组转变成二维数组

[力扣中国站原题](https://leetcode.cn/problems/convert-1d-array-into-2d-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

按给定行数和列数将一维数组变成保持原顺序的二维数组。

## 按行宽分割一维数组

先核对元素总数，再从下标零开始以列数为步长切片，每片恰为一行。

## 为什么成立

行优先顺序下第 i 行对应下标从 in 到 (i+1)n−1 的连续一段。长度匹配时这些段恰好分割整个数组。

## Python 3 实现

```python
class Solution:
    def construct2DArray(self, original, m, n):
        if m * n != len(original):
            return []
        return [original[i : i + n] for i in range(0, len(original), n)]
```

时间为 O(L)，L 为原数组长度，辅助空间为 O(1)，不计返回的行列表。

## 边界与验证

元素数不等于行列数乘积时直接返回空列表。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 矩阵 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
