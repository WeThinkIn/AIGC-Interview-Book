# 2537. 统计好子数组的数目

[力扣中国站原题](https://leetcode.cn/problems/count-the-number-of-good-subarrays/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

统计含至少 k 对相等元素的连续子数组。

## 滑动窗口统计相等数对

新数加入时增加原有同值元素的个数。满足要求时不断移走左端，直到数对数刚好低于门槛。

## 为什么成立

对同一右端，左端越靠左，数对数越大或相同。收缩结束后，所有位于当前左端之前的起点都合格，其他起点都不合格。

## Python 3 实现

```python
class Solution:
    def countGood(self, nums, k):
        counts = {}
        pairs = left = ans = 0
        for x in nums:
            c = counts.get(x, 0)
            pairs += c
            counts[x] = c + 1
            while pairs >= k:
                y = nums[left]
                left += 1
                counts[y] -= 1
                pairs -= counts[y]
            ans += left
        return ans
```

时间为 O(n) 期望时间，辅助空间为 O(u)，u 为不同数的个数。

## 边界与验证

移走元素时先减频次，再扣除它与窗口内剩余同值元素组成的对数。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
