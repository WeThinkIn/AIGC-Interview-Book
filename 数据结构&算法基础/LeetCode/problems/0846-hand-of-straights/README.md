# 846. 一手顺子

[力扣中国站原题](https://leetcode.cn/problems/hand-of-straights/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

判断所有数字能否划成大小相等的连续整数分组。

## 从剩余最小值成批开组

先按值计数，升序查看每种数。剩余最小值出现多少次，就要同时扣除这么多组从该值开始的连续数字。

## 为什么成立

剩余最小数不可能出现在某一组的中间，因为它前面的更小值已全部用完。所有开组需求都是被迫的，任一后继不足都表示无解。每次成功扣减至少消耗一张牌。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def isNStraightHand(self, hand, groupSize):
        if len(hand) % groupSize:
            return False
        count = Counter(hand)
        for start in sorted(count):
            many = count[start]
            if not many:
                continue
            for x in range(start, start + groupSize):
                if count[x] < many:
                    return False
                count[x] -= many
        return True
```

时间为 O(n+d log d)，d 为不同值个数，辅助空间为 O(d)。

## 边界与验证

总长度必须能被组长整除。处理过的计数可能为零，应直接跳过。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 哈希表 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
