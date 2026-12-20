# 766. 托普利茨矩阵

[力扣中国站原题](https://leetcode.cn/problems/toeplitz-matrix/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

判断每条从左上到右下的对角线是否都由相同元素组成。

## 逐项核对左上邻居

从第二行第二列开始，将每个值与左上方值比较，出现一次不等立即返回假。

## 为什么成立

同一对角线上的相邻项全部相等，就能由传递性推出整条对角线相等。每对相邻项在扫描中恰好检查一次。

## Python 3 实现

```python
class Solution:
    def isToeplitzMatrix(self, matrix):
        for i in range(1, len(matrix)):
            row, prev = matrix[i], matrix[i - 1]
            for j in range(1, len(row)):
                if row[j] != prev[j - 1]:
                    return False
        return True
```

时间为 O(mn)，辅助空间为 O(1)。

## 边界与验证

单行或单列自动成立。按行流式读取时可保留上一行，分块读取时还需保留块边界上一列的对应值。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
