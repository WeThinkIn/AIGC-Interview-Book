# 2352. 相等行列对

[力扣中国站原题](https://leetcode.cn/problems/equal-row-and-column-pairs/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

统计方阵中按原顺序逐项相等的行列配对数量。

## 将行向量的重数映射到每一列

把每行转换为可哈希的元组，统计每种行的出现次数。按列得到对应的元组，直接把它匹配的行数加到答案中。

## 为什么成立

一列可以与所有完全相同的行分别配成一对，行频数恰好给出其贡献。列逐一处理，因此即使重复列也会分别计入。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def equalPairs(self, grid):
        rows = Counter(map(tuple, grid))
        return sum(rows[column] for column in zip(*grid))
```

时间为 O(n²)，辅助空间为 O(n²)。

## 边界与验证

顺序必须一致。不能只比较元素集合，也不能忽略重复行的次数。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 矩阵 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
