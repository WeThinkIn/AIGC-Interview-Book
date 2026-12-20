# 1672. 最富有客户的资产总量

[力扣中国站原题](https://leetcode.cn/problems/richest-customer-wealth/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

把每位客户在各家银行中的余额相加，返回最大的客户总资产。

## 逐行求和后取最大值

一行代表同一位客户的全部账户，依次产生该行总额并在所有行中取最大。

## 为什么成立

每笔余额恰好归入它所在客户的总和，所有候选总额都参与最大值比较。

## Python 3 实现

```python
class Solution:
    def maximumWealth(self, accounts):
        return max(map(sum, accounts))
```

时间为 O(mn)，辅助空间为 O(1)。

## 边界与验证

多位客户并列时只需返回总额，不需要保留下标。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
