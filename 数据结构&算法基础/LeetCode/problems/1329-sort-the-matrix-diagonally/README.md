# 1329. 将矩阵按对角线排序

[力扣中国站原题](https://leetcode.cn/problems/sort-the-matrix-diagonally/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

使每条从左上到右下的对角线独立按升序排列。

## 按行列差分组排序

把行号减列号相同的元素放进同一组。每组逆序排序后按行遍历，从组末端取值。

## 为什么成立

沿指定方向移动时行列差保持不变，反之差值相同的格子也在同一条对角线上。逐行回填时每组位置从左上到右下依次出现。

## Python 3 实现

```python
from collections import defaultdict


class Solution:
    def diagonalSort(self, mat):
        groups = defaultdict(list)
        for i, row in enumerate(mat):
            for j, x in enumerate(row):
                groups[i - j].append(x)
        for g in groups.values():
            g.sort(reverse=True)
        return [
            [groups[i - j].pop() for j in range(len(row))] for i, row in enumerate(mat)
        ]
```

时间为 O(mn log(1+min(m,n)))，辅助空间为 O(mn)。

## 边界与验证

矩阵不必为方阵，行列差允许为负。单元素对角线保持原值。

本地通过 2 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 矩阵 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
