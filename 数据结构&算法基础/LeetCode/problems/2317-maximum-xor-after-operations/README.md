# 2317. 操作后的最大异或和

[力扣中国站原题](https://leetcode.cn/problems/maximum-xor-after-operations/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

每次可将某个数更新为它与自身异或指定数后的按位与，求所有元素异或值的最大可能结果。

## 将每个出现过的二进制位保留一次

把数组中所有值按位或起来，直接返回结果。

## 为什么成立

更新操作等价于保留原数在指定掩码为零的位置，所以能独立清除任意已有的一，不能产生新的一。每个出现过的位只保留一个一就能使最终异或包含它，所有位同时达到按位或上界。

## Python 3 实现

```python
from functools import reduce
from operator import or_


class Solution:
    def maximumXOR(self, nums):
        return reduce(or_, nums, 0)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

允许不执行操作。若同一位出现偶数次，可以清掉其中一部分使剩余次数为奇数。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
