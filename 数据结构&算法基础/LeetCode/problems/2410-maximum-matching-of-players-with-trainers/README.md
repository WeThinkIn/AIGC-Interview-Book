# 2410. 运动员和训练师的最大匹配数

[力扣中国站原题](https://leetcode.cn/problems/maximum-matching-of-players-with-trainers/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

每名训练师只能指导一名能力不超过其上限的选手，求最多匹配对数。

## 让最弱的待匹配选手使用第一位合格训练师

双方分别排序，按能力上限从小到大处理训练师。若能指导当前最弱的未匹配选手，就立即组成一对。

## 为什么成立

当前训练师若连最弱选手也带不了就可以直接跳过。若能匹配，将最弱选手从更强的训练师换给当前训练师，腾出的训练师至少同样强，不会减少其他匹配。

## Python 3 实现

```python
class Solution:
    def matchPlayersAndTrainers(self, players, trainers):
        players.sort()
        trainers.sort()
        i = 0
        for cap in trainers:
            if cap >= players[i]:
                i += 1
                if i == len(players):
                    break
        return i
```

时间为 O(n log n + m log m)，辅助空间为 O(n + m)，来自排序。

## 边界与验证

能力等于上限也能匹配。所有选手都已分配时应立即结束，数组排序会改变原顺序。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 双指针 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
