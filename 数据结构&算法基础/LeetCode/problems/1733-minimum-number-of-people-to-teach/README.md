# 1733. 需要教语言的最少人数

[力扣中国站原题](https://leetcode.cn/problems/minimum-number-of-people-to-teach/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

只能选一种语言教学，求使所有好友对都能交流的最少学习人数。

## 在无法交流的好友端点中找最普及的语言

先找出没有共同语言的好友，把他们涉及的用户去重。统计这批人已有语言的频次，选择覆盖人数最多的语言。

## 为什么成立

对原先不能交流的好友，教学后唯一可能新增的共同语言就是所选语言，所以这些端点人人都得掌握它。已会的人越多，需要教学的人越少，已能交流的好友不受影响。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def minimumTeachings(self, n, languages, friendships):
        known = [set(row) for row in languages]
        need = set()
        for u, v in friendships:
            if known[u - 1].isdisjoint(known[v - 1]):
                need.update((u - 1, v - 1))
        freq = Counter(x for i in need for x in languages[i])
        return len(need) - max(freq.values(), default=0)
```

时间为 O(L+fn) 期望，L 为语言记录数，f 为好友对数，辅助空间为 O(L+n)。

## 边界与验证

同一用户出现多次也只需学一次。所有好友都能交流时答案为零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
