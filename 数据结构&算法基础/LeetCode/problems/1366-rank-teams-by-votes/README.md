# 1366. 通过投票对团队排名

[力扣中国站原题](https://leetcode.cn/problems/rank-teams-by-votes/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

按第一名票数、第二名票数等依次比较团队，完全相同按字母顺序排列。

## 用各名次的负票数向量比较团队

为每个团队维护从第一名到末名的负票数向量。把向量与名称组成排序键进行升序排列。

## 为什么成立

列表按第一个不同的分量比较。负号使较多的选票排在较小的键上，向量相等时名称决定先后。

## Python 3 实现

```python
class Solution:
    def rankTeams(self, votes):
        counts = {c: [0] * len(votes[0]) for c in votes[0]}
        for vote in votes:
            for i, c in enumerate(vote):
                counts[c][i] -= 1
        return "".join(sorted(counts, key=lambda c: (counts[c], c)))
```

时间为 O(nm+m² log m)，n 为票数，m 为团队数，辅助空间为 O(m²)。

## 边界与验证

所有票都包含相同的队伍。一支队伍也能直接按相同规则处理。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
