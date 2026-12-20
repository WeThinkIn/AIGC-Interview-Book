# 1695. 删除子数组的最大得分

[力扣中国站原题](https://leetcode.cn/problems/maximum-erasure-value/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

选一个元素互不重复的非空连续子数组，使其元素和最大。

## 维护无重复窗口的最大元素和

右端加入一个数前，若窗口中已有它，就从左面依次删除直到旧副本移走。同步维护窗口的元素和。

## 为什么成立

得到的窗口是以当前右端结束的最长无重复区间。题目所有值均为正，进一步删去左端只会减小收益，所以每个右端的最优解都被检查。

## Python 3 实现

```python
class Solution:
    def maximumUniqueSubarray(self, nums):
        seen = set()
        left = total = best = 0
        for x in nums:
            while x in seen:
                y = nums[left]
                left += 1
                total -= y
                seen.remove(y)
            seen.add(x)
            total += x
            best = max(best, total)
        return best
```

时间为 O(n) 期望，辅助空间为 O(u)，u 为不同值数量。

## 边界与验证

从窗口移除元素时必须同时扣除其数值。若允许负数，最长无重复窗口就不一定有最大和。

本地通过 2 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
