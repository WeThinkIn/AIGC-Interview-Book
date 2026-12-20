# 1345. 跳跃游戏 IV

[力扣中国站原题](https://leetcode.cn/problems/jump-game-iv/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

从首项出发，可以跳到相邻位置或任一同值位置，求到达末项的最少跳数。

## 同值分组只扩展一次的分层搜索

预先给各值建立下标列表，连续相同段只保留两端作为同值跳转目标。第一次访问某个值时取出并删除整组，随相邻边一起扩展。

## 为什么成立

按层搜索保证第一次到达某个值的步数最少，再次展开同值组不会更优。相同段内部只能走向同值点，直接跳到段端点至少同样快。

## Python 3 实现

```python
from collections import defaultdict


class Solution:
    def minJumps(self, arr):
        n = len(arr)
        at = defaultdict(list)
        for i, x in enumerate(arr):
            if 0 < i < n - 1 and arr[i - 1] == x == arr[i + 1]:
                continue
            at[x].append(i)
        seen = bytearray(n)
        seen[0] = 1
        q = [0]
        steps = 0
        while q:
            nxt = []
            for i in q:
                if i == n - 1:
                    return steps
                candidates = at.pop(arr[i], [])
                candidates.extend((i - 1, i + 1))
                for j in candidates:
                    if 0 <= j < n and not seen[j]:
                        seen[j] = 1
                        nxt.append(j)
            q = nxt
            steps += 1
        return -1
```

时间为 O(n) 期望，辅助空间为 O(n)。

## 边界与验证

只有一个位置时答案为零。终点即使处于很长的等值段中，也会作为段末端被保留。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

广度优先搜索 · 数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
