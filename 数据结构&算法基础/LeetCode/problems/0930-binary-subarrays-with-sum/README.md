# 930. 和相同的二元子数组

[力扣中国站原题](https://leetcode.cn/problems/binary-subarrays-with-sum/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

求二元数组中元素和等于目标值的非空子数组个数。

## 用稠密前缀和表统计子数组

前缀和只在零到数组长度之间，用数组记录每种和已出现的次数。逐项加入，并累加能够与当前前缀形成指定差值的历史前缀数。

## 为什么成立

子数组和等于两端前缀之差，固定右端后，每个匹配的历史前缀恰好对应一个合法起点。

## Python 3 实现

```python
class Solution:
    def numSubarraysWithSum(self, nums, goal):
        count = [0] * (len(nums) + 1)
        count[0] = 1
        prefix = answer = 0
        for x in nums:
            prefix += x
            if prefix >= goal:
                answer += count[prefix - goal]
            count[prefix] += 1
        return answer
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

先查询再更新，目标为零时不会计入空段。前缀小于目标时避免负下标。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 前缀和 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
