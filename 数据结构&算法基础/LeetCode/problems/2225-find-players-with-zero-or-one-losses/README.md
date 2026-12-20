# 2225. 找出输掉零场或一场比赛的玩家

[力扣中国站原题](https://leetcode.cn/problems/find-players-with-zero-or-one-losses/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

根据比赛胜负记录，分别找出没有输过和只输过一场的选手并升序排列。

## 从胜者集合和败场计数筛选选手

保存所有赢过的选手，另用频数表统计每个输家出现的次数。从胜者中去掉所有有败场的人，再提取恰好输过一次的键。

## 为什么成立

没有输过的人必须赢过至少一场才能出现在记录中，故零败集合等于胜者集合减去输家集合。败场表准确累计了每人的失败次数，计数为一者正好属于第二组。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def findWinners(self, matches):
        losses = Counter()
        players = set()
        for winner, loser in matches:
            players.add(winner)
            losses[loser] += 1
        return [
            sorted(players - losses.keys()),
            sorted(x for x, c in losses.items() if c == 1),
        ]
```

时间为 O(n + p log p)，p 为参赛人数，辅助空间为 O(p)。

## 边界与验证

从未获胜但只输一场的人也要列入。只统计参加了比赛的选手。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 计数 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
