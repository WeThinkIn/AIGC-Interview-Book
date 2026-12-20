# 2342. 数位和相等数对的最大和

[力扣中国站原题](https://leetcode.cn/problems/max-sum-of-a-pair-with-equal-sum-of-digits/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

寻找下标不同且十进制数位和相等的两个数，使它们的和最大。

## 按数位和只保留已见最大值

以数位和作桶号。遍历到每个数时，先与同桶已见的最大值配对，再把桶内记录更新为两者中更大的一个。

## 为什么成立

固定右端点后，选择同数位和的最大左端值必然最优。先查询后更新保证下标不同，对所有右端点取最大就得到全局最优配对。

## Python 3 实现

```python
class Solution:
    def maximumSum(self, nums):
        best = [0] * 82
        ans = -1
        for x in nums:
            key = sum(map(int, str(x)))
            y = best[key]
            if y and y + x > ans:
                ans = x + y
            if x > y:
                best[key] = x
        return ans
```

时间为 O(nL)，L 为最大十进制位数，辅助空间为 O(L)。

## 边界与验证

输入至多十亿，最大的数位和为八十一。正整数条件允许用零表示空桶，没有配对时保留负一。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 排序 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
