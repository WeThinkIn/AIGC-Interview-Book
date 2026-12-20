# 2092. 找出知晓秘密的所有专家

[力扣中国站原题](https://leetcode.cn/problems/find-all-people-with-secret/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

会议参与者会即时交换消息，同一时刻可以连续传递，求最后知道消息的所有人。

## 按时刻建临时图并从知情者同步扩散

按时间分组并排序，每一组只用当时的会议构建无向图。把参会者中已知情的人作为多源起点，遍历所有可以在该时刻到达的人。

## 为什么成立

同一时刻中，只要一个连通块包含知情者，消息就可沿该块任一路径瞬时传递。处理完一组后只保留知情名单，不保留过时的边，防止后来才知情的人向过去传播。

## Python 3 实现

```python
from collections import defaultdict


class Solution:
    def findAllPeople(self, n, meetings, firstPerson):
        known = {0, firstPerson}
        schedule = defaultdict(list)
        for x, y, t in meetings:
            schedule[t].append((x, y))
        for t in sorted(schedule):
            graph = defaultdict(list)
            for x, y in schedule[t]:
                graph[x].append(y)
                graph[y].append(x)
            q = [x for x in graph if x in known]
            for x in q:
                for y in graph[x]:
                    if y not in known:
                        known.add(y)
                        q.append(y)
        return list(known)
```

时间为 O(m log(m+1)+n) 期望，辅助空间为 O(n+m)。

## 边界与验证

零号与指定的人起初都知情。相同时间的会议输入次序不影响结果。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 并查集 · 图

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
