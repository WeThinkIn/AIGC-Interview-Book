# 2407. 最长递增子序列 II

[力扣中国站原题](https://leetcode.cn/problems/longest-increasing-subsequence-ii/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

找严格递增且相邻两项差不超过 k 的最长子序列。

## 在值域线段树上查询合法前驱的最大长度

对所有值做坐标压缩，叶节点维护该值结尾的最长长度。处理 x 时查询从 x−k 到严格小于 x 的区间最大值，加一后沿叶节点向上更新最大值。

## 为什么成立

任何以 x 结尾且长度大于一的合法子序列，其前一项恰好落在查询范围内。扫描原数组确保前驱位置也在当前项之前。按末值保留最大长度不会丢掉后续可行方案。

## Python 3 实现

```python
from bisect import bisect_left


class Solution:
    def lengthOfLIS(self, nums, k):
        values = sorted(set(nums))
        n = len(values)
        tree = [0] * (2 * n)
        for x in nums:
            l = bisect_left(values, x - k) + n
            p = bisect_left(values, x) + n
            r = p
            best = 0
            while l < r:
                if l & 1:
                    best = max(best, tree[l])
                    l += 1
                if r & 1:
                    r -= 1
                    best = max(best, tree[r])
                l //= 2
                r //= 2
            value = best + 1
            while p and tree[p] < value:
                tree[p] = value
                p //= 2
        return tree[1]
```

时间为 O(n log(d+1))，d 为不同值个数，辅助空间为 O(d)。

## 边界与验证

相等值不能相接。压缩后要用原始数值计算范围再二分，不能把排名差当作实际差值。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树状数组 · 线段树 · 队列 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
