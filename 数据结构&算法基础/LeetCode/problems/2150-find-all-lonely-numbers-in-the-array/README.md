# 2150. 找出数组中的所有孤独数字

[力扣中国站原题](https://leetcode.cn/problems/find-all-lonely-numbers-in-the-array/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

找出恰好出现一次且相邻两个整数都没有出现的数字。

## 同时检查出现次数与相邻整数

先建立频数表，再遍历其中的键，保留频数为一且左右相邻整数都不在表里的键。

## 为什么成立

频数过滤排除重复数字，两次成员查询分别排除存在更小或更大相邻整数的情况。剩余数字恰好满足全部条件。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def findLonely(self, nums):
        freq = Counter(nums)
        return [
            x
            for x, v in freq.items()
            if v == 1 and x - 1 not in freq and x + 1 not in freq
        ]
```

时间为 O(n)，辅助空间为 O(d)，d 为不同值个数。

## 边界与验证

值为零时仍可直接查询负一。结果不要求特定顺序。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
