# 1074. 元素和为目标值的子矩阵数量

[力扣中国站原题](https://leetcode.cn/problems/number-of-submatrices-that-sum-to-target/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

求矩阵中元素总和恰为目标的非空矩形个数。

## 压缩较短维度并按前缀和计数

选择较短的维度枚举上下边界，逐行加入每列的累积值。在当前列和数组上，使用前缀和频次统计目标和连续段。

## 为什么成立

每个矩形都能唯一确定一对行边界和一段连续列。固定行边界后，矩形和等价于列和数组的一个子数组和。

## Python 3 实现

```python
class Solution:
    def numSubmatrixSumTarget(self, matrix, target):
        if len(matrix) > len(matrix[0]):
            matrix = list(zip(*matrix))
        m, n = len(matrix), len(matrix[0])
        answer = 0
        for i in range(m):
            sums = [0] * n
            for j in range(i, m):
                hist = {0: 1}
                prefix = 0
                for k, x in enumerate(matrix[j]):
                    sums[k] += x
                    prefix += sums[k]
                    answer += hist.get(prefix - target, 0)
                    hist[prefix] = hist.get(prefix, 0) + 1
        return answer
```

时间为 期望 O(mn·min(m,n))，辅助空间为 不转置时 O(n)，转置时 O(mn)。

## 边界与验证

同一前缀和可能多次出现，必须保存频次。矩阵中允许负数，不能假设窗口扩大后总和变大。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 矩阵 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
