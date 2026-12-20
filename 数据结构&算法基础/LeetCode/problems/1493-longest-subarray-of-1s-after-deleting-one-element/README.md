# 1493. 删掉一个元素以后全为 1 的最长子数组

[力扣中国站原题](https://leetcode.cn/problems/longest-subarray-of-1s-after-deleting-one-element/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

必须删除一个元素，求删除后最长的连续全一段长度。

## 连接最近一个零两侧的连续一

维护当前连续一的长度以及最近一个零之前连续一的长度。当前能跨过一个零得到的长度就是两者之和。

## 为什么成立

一次删除最多连接相邻的两个一段，而每对可连接的段都将在扫描到右段末尾时被统计。若没有零则必须删掉一个一。

## Python 3 实现

```python
class Solution:
    def longestSubarray(self, nums):
        prev = cur = ans = 0
        for x in nums:
            if x:
                cur += 1
            else:
                prev, cur = cur, 0
            ans = max(ans, prev + cur)
        return min(ans, len(nums) - 1)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

全一数组的答案最多为 n−1。两个零连续出现会使前段长度归零，不能跨越两个零。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
