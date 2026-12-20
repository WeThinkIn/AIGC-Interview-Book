# 825. 适龄的朋友

[力扣中国站原题](https://leetcode.cn/problems/friends-of-appropriate-ages/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

按年龄条件统计所有有方向的好友请求数。

## 用年龄前缀频次统计可选对象

发送者年龄为 x 时，对方必须大于 x 的一半加七，且不超过 x。统计这个开闭区间中的人数，再排除自己，乘上同龄发送者数。

## 为什么成立

上界已经排除了对方超过一百而自己不足一百的情况。整数年龄使下界可以向下取整，按前缀频次相减便得到所有合法对象。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def numFriendRequests(self, ages):
        frequency = Counter(ages)
        prefix = [0] * 121
        for i in range(1, 121):
            prefix[i] = prefix[i - 1] + frequency[i]
        return sum(
            cnt * (prefix[x] - prefix[x // 2 + 7] - 1)
            for x, cnt in frequency.items()
            if x >= 15
        )
```

时间为 O(n+U)，U 为年龄上界 120，辅助空间为 O(U)。

## 边界与验证

年龄十四及以下没有合法对象，不能机械地扣掉自己。同龄人之间的两个方向分别计数。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 二分查找 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
