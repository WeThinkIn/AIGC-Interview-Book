# 1253. 重构 2 行二进制矩阵

[力扣中国站原题](https://leetcode.cn/problems/reconstruct-a-2-row-binary-matrix/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

重建一个两行二元矩阵，满足给定的每列和与上下行总和，无解返回空数组。

## 先锁定列和为二的强制位置

列和为二时两行都必须写一，列和为零则都写零。先核对强制用量和总量，再把列和为一的位置优先分给上行直到满足。

## 为什么成立

扣掉强制列后，两行需求均非负且总数恰好等于待分配的列数，因此上行取足后剩余的列正好满足下行。

## Python 3 实现

```python
class Solution:
    def reconstructMatrix(self, upper, lower, colsum):
        twos = colsum.count(2)
        ones = colsum.count(1)
        if upper < twos or lower < twos or upper + lower != 2 * twos + ones:
            return []
        quota = upper - twos
        a = []
        b = []
        for v in colsum:
            x = int(v == 2 or v == 1 and quota > 0)
            a.append(x)
            b.append(v - x)
            if v == 1 and x:
                quota -= 1
        return [a, b]
```

时间为 O(n)，辅助空间为 O(1)，不含输出。

## 边界与验证

只有一列时也按相同条件处理。无解返回空列表，而合法的全零结果仍需要两行。

本地通过 3 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
