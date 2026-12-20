# 2397. 被列覆盖的最多行数

[力扣中国站原题](https://leetcode.cn/problems/maximum-rows-covered-by-columns/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

必须选择恰好 k 列，若一行中所有的一都位于所选列内就算覆盖，求最多能覆盖几行。

## 枚举指定数量的列并用位集判断覆盖

预先将每行编码成二进制掩码。枚举 k 列的所有组合并生成选择掩码，比较行掩码与它按位与后是否保持不变。

## 为什么成立

覆盖等价于行内所有置位都是选择掩码的子集。每组选择都被枚举一次，统计通过子集条件的行数并取最大值即为最优。

## Python 3 实现

```python
from itertools import combinations


class Solution:
    def maximumRows(self, matrix, numSelect):
        n = len(matrix[0])
        rows = [sum(bit << j for j, bit in enumerate(row)) for row in matrix]
        best = 0
        for cols in combinations(range(n), numSelect):
            mask = sum(1 << j for j in cols)
            count = sum(x & mask == x for x in rows)
            if count > best:
                best = count
        return best
```

时间为 O(mn + C(n,k)(m+k))，辅助空间为 O(m + k)。

## 边界与验证

全零行在任意选择下都能覆盖。相同的多行应按原有数量分别计入。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 回溯 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
