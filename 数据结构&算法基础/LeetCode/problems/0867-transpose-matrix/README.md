# 867. 转置矩阵

[力扣中国站原题](https://leetcode.cn/problems/transpose-matrix/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

将原矩阵的第 i 行第 j 列放到新矩阵的第 j 行第 i 列。

## 平行读取各行的同一列

让每一行各提供一个迭代器，同时取下一项，就能按行序组成原矩阵的一列。把该列转成列表后追加到结果。

## 为什么成立

每次并行读取的列下标相同，行下标按原顺序变化，恰好是转置后该行需要的排列。

## Python 3 实现

```python
class Solution:
    def transpose(self, matrix):
        return [list(column) for column in zip(*matrix)]
```

时间为 O(mn)，辅助空间为 O(m)，不计结果。

## 边界与验证

输出每行是列表而非元组。原矩阵可以不是方阵。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 矩阵 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
