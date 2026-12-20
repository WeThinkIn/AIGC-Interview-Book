# 1803. 统计异或值在范围内的数对有多少

[力扣中国站原题](https://leetcode.cn/problems/count-pairs-with-xor-in-a-range/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

统计异或结果落在闭区间内的不同下标对数。

## 按低位折叠两个异或上界的计数

将两个严格小于的计数相减。若上界为奇数，先统计异或值恰好为上界减一的有序对，把上界降为偶数。然后统一右移一位，合并相同前缀的频次。

## 为什么成立

与偶数上界比较时，异或结果最低位不影响是否严格小于它。奇数上界多出的唯一一层值可用异或补数查频次。下界为正使自身配对在相减时抵消，每对再除以二。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def countPairs(self, nums, low, high):
        freq = Counter(nums)
        a, b = low, high + 1
        result = 0
        while b:
            if b & 1:
                result += sum(c * freq[x ^ (b - 1)] for x, c in freq.items())
            if a & 1:
                result -= sum(c * freq[x ^ (a - 1)] for x, c in freq.items())
            nxt = Counter()
            for x, c in freq.items():
                nxt[x >> 1] += c
            a >>= 1
            b >>= 1
            freq = nxt
        return result // 2
```

时间为 O(n log U) 期望，U 为数值及上界的最大值加一，辅助空间为 O(n)。

## 边界与验证

上界 high 要先加一。频次表保留相同数值的不同下标，右移后要合并它们的计数。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 字典树 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
