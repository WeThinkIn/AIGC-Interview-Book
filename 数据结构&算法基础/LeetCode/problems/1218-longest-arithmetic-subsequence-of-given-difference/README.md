# 1218. 最长定差子序列

[力扣中国站原题](https://leetcode.cn/problems/longest-arithmetic-subsequence-of-given-difference/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

求原数组中公差恰好等于给定值的最长等差子序列长度。

## 以子序列末值查找唯一前驱

按原顺序扫描。末项为 x 时，前一项一定为 x 减去指定差值，用对应状态加一得到新的末项长度。

## 为什么成立

每个位置只需考虑对应前驱之前能实现的最长序列。前驱最优长度只增不减，所以再次遇见同一个末值时直接写回不会损失旧解。

## Python 3 实现

```python
class Solution:
    def longestSubsequence(self, arr, difference):
        dp = {}
        for x in arr:
            dp[x] = dp.get(x - difference, 0) + 1
        return max(dp.values())
```

时间为 期望 O(n)，辅助空间为 O(u)。

## 边界与验证

u 为不同值数。公差为零时更新的是当前值原来的计数，负公差无需特殊处理。

本地通过 3 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
