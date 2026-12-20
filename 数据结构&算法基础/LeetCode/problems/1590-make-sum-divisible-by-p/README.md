# 1590. 使数组和能被 P 整除

[力扣中国站原题](https://leetcode.cn/problems/make-sum-divisible-by-p/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

删除一段尽量短的子数组，让剩余元素和能被 p 整除，但不能删掉整个数组。

## 用最新前缀余数缩短待删除区间

设原总和的余数为 r。扫描每个右端点，查询此前余数等于当前前缀余数减 r 的最近下标。

## 为什么成立

被删区间的和必须与总和模 p 同余。前缀相减正好给出该条件，相同余数下取最新下标会让删除长度最短。

## Python 3 实现

```python
class Solution:
    def minSubarray(self, nums, p):
        r = sum(nums) % p
        if not r:
            return 0
        latest = {0: -1}
        ans = len(nums)
        s = 0
        for i, x in enumerate(nums):
            s = (s + x) % p
            prev = latest.get((s - r) % p)
            if prev is not None:
                ans = min(ans, i - prev)
            latest[s] = i
        return -1 if ans == len(nums) else ans
```

时间为 O(n) 期望，辅助空间为 O(min(n,p))。

## 边界与验证

总和本来可整除就返回零。唯一合法段若是整个数组，要返回负一。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
