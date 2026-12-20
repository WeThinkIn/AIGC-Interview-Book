# 1477. 找两个和为目标值且不重叠的子数组

[力扣中国站原题](https://leetcode.cn/problems/find-two-non-overlapping-sub-arrays-each-with-target-sum/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

找两个互不重叠且各自和为目标值的连续子数组，最小化总长度。

## 滑动窗口配合前缀最短区间

利用正数性质按右端点找到和为目标值的窗口。维护每个前缀中已经出现的最短合法区间，用当前窗口左侧的记录组成一对。

## 为什么成立

所有数为正，左端点右移只会减小窗口和，因此每个右端点至多对应一个合法窗口。更早的区间必须完全位于当前左端点之前，取其中最短者不会影响当前区间。

## Python 3 实现

```python
class Solution:
    def minSumOfLengths(self, arr, target):
        n = len(arr)
        shortest = [n + 1] * (n + 1)
        left = total = 0
        ans = n + 1
        for right, x in enumerate(arr):
            total += x
            while total > target:
                total -= arr[left]
                left += 1
            shortest[right + 1] = shortest[right]
            if total == target:
                length = right - left + 1
                ans = min(ans, length + shortest[left])
                shortest[right + 1] = min(shortest[right], length)
        return ans if ans <= n else -1
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

两个区间可以紧邻。仅找到一个合法区间时仍应返回负一。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 二分查找 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
