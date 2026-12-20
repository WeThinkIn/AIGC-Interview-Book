# 2466. 统计构造好字符串的方案数

[力扣中国站原题](https://leetcode.cn/problems/count-ways-to-build-good-strings/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

每次可以追加固定长度的全零串或全一串，统计最终长度落在给定区间内的不同字符串数。

## 按最后一段是零还是一递推字符串数量

把长度零的方案记为一。每个长度分别从去掉末尾零段和去掉末尾一段后的长度获得方案数，最后汇总所需区间。

## 为什么成立

最后一个字符唯一决定最后追加的片段类型，其长度也已确定，所以两种来源互不重复。删去末片段后剩余部分仍然是合法构造，所有可能性都能通过递推得到。

## Python 3 实现

```python
class Solution:
    def countGoodStrings(self, low, high, zero, one):
        mod = 1000000007
        dp = [0] * (high + 1)
        dp[0] = 1
        for i in range(1, high + 1):
            if i >= zero:
                dp[i] = dp[i - zero]
            if i >= one:
                dp[i] = (dp[i] + dp[i - one]) % mod
        return sum(dp[low:]) % mod
```

时间为 O(high)，辅助空间为 O(high)。

## 边界与验证

两个片段长度相同时仍是两种不同字符串。要先检查长度足够，避免负下标访问。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
