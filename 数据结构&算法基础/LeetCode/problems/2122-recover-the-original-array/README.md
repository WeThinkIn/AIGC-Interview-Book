# 2122. 还原原数组

[力扣中国站原题](https://leetcode.cn/problems/recover-the-original-array/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

原数组每个数分别减去和加上同一个正整数后混在一起，求任一可能的原数组。

## 枚举最小值的配对并按频数还原

排序后枚举最小值的搭档，保留正偶数差。对固定差值，从小到大把每个剩余最小值和比它大该差值的数配成一对，取中点。

## 为什么成立

当前最小值不可能是较大端，否则它的较小端也应当还在。因此每一步都被强制确定。最小值的搭档是所有较大端中最小的一个，前面最多只有 n 个较小端。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def recoverArray(self, nums):
        nums.sort()
        base = Counter(nums)
        prev = 0
        for i in range(1, len(nums) // 2 + 1):
            gap = nums[i] - nums[0]
            if gap == prev or gap % 2:
                continue
            prev = gap
            remaining = base.copy()
            ans = []
            for x in nums:
                if remaining[x] == 0:
                    continue
                if not remaining[x + gap]:
                    break
                remaining[x] -= 1
                remaining[x + gap] -= 1
                ans.append(x + gap // 2)
            else:
                return ans
```

时间为 O(n²)，辅助空间为 O(n)。

## 边界与验证

重复出现的数需要按次数扣减，两个相等的端点会令偏移为零，应当跳过。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 双指针 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
