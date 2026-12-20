# 1283. 使结果不超过阈值的最小除数

[力扣中国站原题](https://leetcode.cn/problems/find-the-smallest-divisor-given-a-threshold/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

把每个数除以同一个正整数后向上取整，求使结果总和不超过阈值的最小除数。

## 按向上取整总和的单调性二分

总和除以阈值向上取整是必要下界，最大输入值 M 一定可行。在这个范围内二分，累计取整结果超过阈值就提前停止。

## 为什么成立

除数越大，每个向上取整的商都不会增加，满足要求的除数因此构成一个后缀。下界二分能找到首个满足条件的除数。

## Python 3 实现

```python
class Solution:
    def smallestDivisor(self, nums, threshold):
        lo = max(1, (sum(nums) + threshold - 1) // threshold)
        hi = max(nums)
        while lo < hi:
            d = (lo + hi) // 2
            total = 0
            for x in nums:
                total += (x - 1) // d + 1
                if total > threshold:
                    break
            if total <= threshold:
                hi = d
            else:
                lo = d + 1
        return lo
```

时间为 O(n log(M+1))，辅助空间为 O(1)。

## 边界与验证

x 是正数时 (x−1)//d+1 就是精确上取整，避免浮点误差。阈值不小于元素数。

本地通过 2 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
