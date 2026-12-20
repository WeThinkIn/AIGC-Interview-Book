# 1979. 找出数组的最大公约数

[力扣中国站原题](https://leetcode.cn/problems/find-greatest-common-divisor-of-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

返回数组最小值和最大值的最大公约数。

## 只提取最小值和最大值求最大公约数

分别取得数组中的两个极值，对这两个数应用欧几里得算法。

## 为什么成立

题目只要求两个极值的公共因数。除法取余保持两数的公因数集合，直至余数为零，最后一个非零数即最大公约数。

## Python 3 实现

```python
from math import gcd


class Solution:
    def findGCD(self, nums):
        return gcd(min(nums), max(nums))
```

时间为 O(n+log U)，U 为最大值，辅助空间为 O(1)。

## 边界与验证

所有值相等时直接得到这个值，其他中间数不会改变答案。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 最大公约数 · 数论

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
