# 1508. 子数组和排序后的区间和

[力扣中国站原题](https://leetcode.cn/problems/range-sum-of-sorted-subarray-sums/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

把所有非空子数组和按升序排列，求指定排名闭区间内的总和。

## 二分第 k 小区间和并累加阈值内总和

固定上限后用正数窗口统计有多少个区间和不超过它，同时维护以当前右端结束的所有有效区间和之和。二分出第 k 小值后扣除多计的等值项。

## 为什么成立

右端加入新数时所有旧候选加上该数并新增单元素段，左侧收缩一次就删除当前最长区间的完整和。正数保证其余后缀均有效。最小达标上限处超出的项只能等于上限。

## Python 3 实现

```python
class Solution:
    def rangeSum(self, nums, n, left, right):
        def stats(bound):
            curr = weight = cnt = total = l = 0
            for r, v in enumerate(nums):
                curr += v
                weight += (r - l + 1) * v
                while curr > bound:
                    weight -= curr
                    curr -= nums[l]
                    l += 1
                cnt += r - l + 1
                total += weight
            return cnt, total

        def prefix(k):
            if not k:
                return 0
            lo, hi = min(nums), sum(nums)
            while lo < hi:
                mid = (lo + hi) // 2
                if stats(mid)[0] >= k:
                    hi = mid
                else:
                    lo = mid + 1
            count, total = stats(lo)
            return total - lo * (count - k)

        return (prefix(right) - prefix(left - 1)) % 1000000007
```

时间为 O(n log(S+1))，S 为数组和，辅助空间为 O(1)。

## 边界与验证

排名从一开始。计算前零项时直接返回零，重复区间和按出现次数分别处理。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 二分查找 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
