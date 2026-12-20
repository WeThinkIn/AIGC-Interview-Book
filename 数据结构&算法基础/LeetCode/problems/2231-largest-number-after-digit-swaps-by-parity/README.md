# 2231. 按奇偶性交换后的最大数字

[力扣中国站原题](https://leetcode.cn/problems/largest-number-after-digit-swaps-by-parity/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

每次只能交换奇偶性相同的两个数字，求能得到的最大整数。

## 按原位置奇偶性填入剩余最大数字

把数位排序后按奇偶放入两个数组。按原始位序，每次弹出对应奇偶数组中最大的数字。

## 为什么成立

同一奇偶组内可以任意交换，每个位置的奇偶性始终不变。高位的影响大于其后所有低位，因此应始终在可用的同组数字里优先使用最大值。

## Python 3 实现

```python
class Solution:
    def largestInteger(self, num):
        digits = list(map(int, str(num)))
        buckets = [[], []]
        for d in sorted(digits):
            buckets[d % 2].append(d)
        result = 0
        for d in digits:
            result = result * 10 + buckets[d % 2].pop()
        return result
```

时间为 O(d log d)，d 为数位数，辅助空间为 O(d)。

## 边界与验证

零属于偶数组。某个组为空时原数中也没有这一类位置，不会发生空栈弹出。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

排序 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
