# 2396. 严格回文的数字

[力扣中国站原题](https://leetcode.cn/problems/strictly-palindromic-number/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

判断一个不小于四的整数在从二到自身减二的所有进制中是否都为回文。

## 直接构造一个破坏回文性的进制

对大于等于五的整数，直接考察以 n−2 为底的表示。对四单独观察二进制表示。这两种情况均能找到反例，因此恒返回假。

## 为什么成立

当 n 至少为五时，底数 n−2 大于二，n 在该进制中恰好写成两位数字一和二，它们不同。四的二进制是一零零，也不回文。

## Python 3 实现

```python
class Solution:
    def isStrictlyPalindromic(self, n):
        return False
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

该结论依赖 n 不小于四的题面范围。没有必要逐个转换所有进制。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

脑筋急转弯 · 数学 · 双指针

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
