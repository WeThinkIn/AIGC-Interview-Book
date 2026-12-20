# 762. 二进制表示中质数个计算置位

[力扣中国站原题](https://leetcode.cn/problems/prime-number-of-set-bits-in-binary-representation/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

统计闭区间内二进制一的数量是质数的整数个数。

## 对题设位宽内的质数查表

上限一百万小于二的二十次方，置位数最多二十。把可能的质数放入固定集合，每个整数统计置位数后查表。

## 为什么成立

候选置位数覆盖零到二十的全部范围，集合包含其中所有质数，枚举又恰好覆盖区间内每个整数。

## Python 3 实现

```python
class Solution:
    def countPrimeSetBits(self, left, right):
        primes = {2, 3, 5, 7, 11, 13, 17, 19}
        return sum(i.bit_count() in primes for i in range(left, right + 1))
```

时间为 O(r−l+1)，按题设字长，辅助空间为 O(1)。

## 边界与验证

一不是质数。若扩大整数上界，质数表也要随之扩充。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数学 · 素性测试

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
