# 1125. 最小的必要团队

[力扣中国站原题](https://leetcode.cn/problems/smallest-sufficient-team/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

从人员列表选出人数最少的团队，让团队成员共同拥有全部所需技能。

## 按技能覆盖集合保存人数最少的团队

给技能和人员分别编码成位集合。先去掉技能被他人包含的人，完全相同时保留编号较小者。遍历剩余人员，对每种已有技能状态尝试加入当前人。

## 为什么成立

被包含者可以替换成覆盖更多技能的人而不增加人数。对同一覆盖状态，团队人数更少的方案在后续扩展中始终不会更差。p 为人数，s 为技能数，位集合在题目范围内视为常数个机器字。

## Python 3 实现

```python
class Solution:
    def smallestSufficientTeam(self, req_skills, people):
        bits = {s: 1 << i for i, s in enumerate(req_skills)}
        masks = [sum(bits[s] for s in skills) for skills in people]
        keep = [
            i
            for i, x in enumerate(masks)
            if x
            and not any(
                i != j and x | y == y and (x != y or j < i) for j, y in enumerate(masks)
            )
        ]
        teams = {0: 0}
        goal = (1 << len(bits)) - 1
        for i in keep:
            x = masks[i]
            for prev, team in list(teams.items()):
                nxt = prev | x
                if nxt == prev:
                    continue
                if nxt not in teams or teams[nxt].bit_count() > team.bit_count() + 1:
                    teams[nxt] = team | (1 << i)
        best = teams[goal]
        return [i for i in keep if best >> i & 1]
```

时间为 O(p²+p·2ˢ)，辅助空间为 O(p+2ˢ)。

## 边界与验证

用每轮开始时的状态快照做转移。返回原始人员编号，不能使用筛选后的顺序重新编号。

本地通过 2 组公开输入和 42 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 动态规划 · 位掩码

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
