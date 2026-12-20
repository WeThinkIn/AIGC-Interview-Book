# 1679. K 和数对的最大数目

[力扣中国站原题](https://leetcode.cn/problems/max-number-of-k-sum-pairs/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

每次移除两个和为 k 的元素，求最多可操作多少次。

## 计算尚未配对的补数库存

顺序扫描，若此前有未用的补数就立刻配成一对并扣减次数，否则登记当前值等待。

## 为什么成立

每个值仅有一种合法补数。现在用掉一对不会妨碍其他数值组合，同类副本之间也可以任意交换，最终每一类匹配数都达到最大。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def maxOperations(self, nums, k):
        waiting = Counter()
        pairs = 0
        for x in nums:
            y = k - x
            if waiting[y]:
                waiting[y] -= 1
                pairs += 1
            else:
                waiting[x] += 1
        return pairs
```

时间为 O(n) 期望，辅助空间为 O(u)，u 为不同值个数。

## 边界与验证

数值等于 k 的一半时，需要等到另一份副本到达才能配对。

本地通过 2 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 双指针 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
