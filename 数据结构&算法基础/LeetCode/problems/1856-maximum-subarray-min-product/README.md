# 1856. 子数组最小乘积的最大值

[力扣中国站原题](https://leetcode.cn/problems/maximum-subarray-min-product/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

求所有非空子数组的最小元素与区间和之积的最大值，再按要求取模。

## 在递增栈中保存区间起点前的累积和

栈中保存严格递增的候选最小值，以及对应最早左界之前的累积和。遇到更小或相同的数时弹栈结算，并把可延伸的左界传给新值。

## 为什么成立

元素全为正，固定最小值时区间越长越好。弹出较大值时当前数首次阻断向右延伸，相等值可接管更早边界。扫描结束后仍在栈中的值都能延伸到数组末端。

## Python 3 实现

```python
class Solution:
    def maxSumMinProduct(self, nums):
        stack = []
        best = total = 0
        for x in nums:
            start = total
            while stack and stack[-1][0] >= x:
                v, start = stack.pop()
                best = max(best, v * (total - start))
            stack.append((x, start))
            total += x
        for v, start in stack:
            best = max(best, v * (total - start))
        return best % 1000000007
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

比较乘积大小之前不能取模。相等最小值合并时要沿用最早的左界。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 数组 · Cartesian Tree · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
