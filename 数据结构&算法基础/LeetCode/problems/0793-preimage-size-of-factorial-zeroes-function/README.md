# 793. 阶乘函数后 K 个零

[力扣中国站原题](https://leetcode.cn/problems/preimage-size-of-factorial-zeroes-function/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

求阶乘十进制末尾恰好有 k 个零的非负整数个数。

## 二分首次达到指定末尾零数的阶乘

反复整除五并累加，得到阶乘所含因子五的总数。二分首个总数不小于 k 的位置，检查是否恰好命中。

## 为什么成立

阶乘里因子二数量不少于五，末尾零数由五决定。每五个连续整数从五的倍数开始共用同一零数，下一组至少增加一，所以每个可达的 k 恰好出现五次。

## Python 3 实现

```python
class Solution:
    def preimageSizeFZF(self, k):
        def zeros(x):
            total = 0
            while x:
                x //= 5
                total += x
            return total

        lo, hi = 0, 5 * k
        while lo < hi:
            mid = (lo + hi) // 2
            if zeros(mid) < k:
                lo = mid + 1
            else:
                hi = mid
        return 5 if zeros(lo) == k else 0
```

时间为 O(log²(k+2))，辅助空间为 O(1)。

## 边界与验证

跨过含多个因子五的数时可能跳过某个 k。k 等于零时从零到四正好有五个解。

本地通过 3 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
