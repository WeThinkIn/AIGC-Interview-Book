# 2588. 统计美丽子数组数目

[力扣中国站原题](https://leetcode.cn/problems/count-the-number-of-beautiful-subarrays/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

每次可以同时清掉两个数的同一置位，求能全部清零的连续子数组个数。

## 用相同前缀异或值匹配偶数次置位

维护前缀异或值和它此前出现的次数。每读一个数，先把当前异或值的历史次数加进答案，再登记当前前缀。

## 为什么成立

每个位必须且只需有偶数个一才能成对清完，等价于区间异或为零。相同的两个前缀异或值唯一确定这样的区间。

## Python 3 实现

```python
class Solution:
    def beautifulSubarrays(self, nums):
        freq = {0: 1}
        s = ans = 0
        for x in nums:
            s ^= x
            c = freq.get(s, 0)
            ans += c
            freq[s] = c + 1
        return ans
```

时间为 O(n) 期望时间，辅助空间为 O(n)。

## 边界与验证

先登记一次空前缀，确保从首项开始的有效子数组也被统计。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 哈希表 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
