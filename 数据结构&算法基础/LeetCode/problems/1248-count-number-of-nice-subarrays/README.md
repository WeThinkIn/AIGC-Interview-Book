# 1248. 统计「优美子数组」

[力扣中国站原题](https://leetcode.cn/problems/count-number-of-nice-subarrays/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

求恰好包含 k 个奇数的连续非空子数组数量。

## 统计奇数个数相差 k 的前缀对

将每个奇数看成一，偶数看成零，按前缀中奇数的个数计频。扫描到当前右端时，累加比当前前缀少 k 个奇数的历史频次。

## 为什么成立

两个前缀中奇数数量的差正好是对应子数组的奇数个数。按右端点累加不会重复也不会漏掉不同起点。

## Python 3 实现

```python
class Solution:
    def numberOfSubarrays(self, nums, k):
        count = [0] * (len(nums) + 1)
        count[0] = 1
        odd = total = 0
        for x in nums:
            odd += x & 1
            if odd >= k:
                total += count[odd - k]
            count[odd] += 1
        return total
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

初始空前缀包含零个奇数，连续遇到偶数时同一前缀计数会增加。

本地通过 3 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 数学 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
