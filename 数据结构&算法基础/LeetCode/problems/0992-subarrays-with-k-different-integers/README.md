# 992. K 个不同整数的子数组

[力扣中国站原题](https://leetcode.cn/problems/subarrays-with-k-different-integers/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

统计恰好包含 k 种不同整数的连续子数组数。

## 用两个至多计数之差得到恰好 k 种

分别求至多包含 k 种和至多包含 k−1 种的子数组个数。每次向右加入一个元素，种类超限就收缩左端。

## 为什么成立

固定右端时，最靠左的合法起点及其右边所有位置都是合法起点。两组至多计数相减只会保留恰好包含 k 种的子数组。

## Python 3 实现

```python
class Solution:
    def subarraysWithKDistinct(self, nums, k):
        def most(limit):
            freq = [0] * (len(nums) + 1)
            left = total = 0
            for right, v in enumerate(nums):
                if not freq[v]:
                    limit -= 1
                freq[v] += 1
                while limit < 0:
                    x = nums[left]
                    freq[x] -= 1
                    if not freq[x]:
                        limit += 1
                    left += 1
                total += right - left + 1
            return total

        return most(k) - most(k - 1)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

值域是一到 n，可直接用数组计频。允许种数为零时只剩空窗口，贡献为零。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 计数 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
