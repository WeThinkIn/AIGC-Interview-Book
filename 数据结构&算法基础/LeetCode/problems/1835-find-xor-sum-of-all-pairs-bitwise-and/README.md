# 1835. 所有数对按位与结果的异或和

[力扣中国站原题](https://leetcode.cn/problems/find-xor-sum-of-all-pairs-bitwise-and/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

两数组各取一项做按位与，求所有数对结果的异或和。

## 利用按位与对异或的分配律

分别将两个数组内部的所有元素异或，再对两个结果做一次按位与。

## 为什么成立

逐位看，某位结果为一的数对数量等于两数组该位为一的元素数之积。乘积为奇数恰好要求两个计数都为奇数，与两个异或和做按位与的结果一致。

## Python 3 实现

```python
from functools import reduce
from operator import xor


class Solution:
    def getXORSum(self, arr1, arr2):
        return reduce(xor, arr1) & reduce(xor, arr2)
```

时间为 O(m+n)，辅助空间为 O(1)。

## 边界与验证

数组非空。某一侧某位出现偶数次时，该位的全部贡献抵消。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
