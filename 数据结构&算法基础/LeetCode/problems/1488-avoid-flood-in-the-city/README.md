# 1488. 避免洪水泛滥

[力扣中国站原题](https://leetcode.cn/problems/avoid-flood-in-the-city/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

每个晴天能抽干一座湖。安排操作使每座湖在相邻两次降雨之间都被抽干。

## 按再次降雨顺序分配最早可用晴天

顺序扫描，遇到某湖再次下雨时用二分找到上次下雨后的首个晴天，再用并查集跳过已被占用的日期。选择最早空闲的一天。

## 为什么成立

每次需求的截止日按扫描顺序递增。若可行计划把当前湖安排在更晚的日期，可以和最早可用日的安排交换，后续任务的截止日不早于当前日期，因此仍可行。

## Python 3 实现

```python
from bisect import bisect_right


class Solution:
    def avoidFlood(self, rains):
        dry = []
        parent = [0]
        last = {}
        answer = [-1] * len(rains)

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i, lake in enumerate(rains):
            if not lake:
                dry.append(i)
                parent.append(len(dry))
                answer[i] = 1
            else:
                if lake in last:
                    slot = find(bisect_right(dry, last[lake]))
                    if slot == len(dry):
                        return []
                    answer[dry[slot]] = lake
                    parent[slot] = find(slot + 1)
                last[lake] = i
        return answer
```

时间为 O(n log n) 均摊，辅助空间为 O(n)。

## 边界与验证

晴天还没到就不能使用。没有必须抽干任务的晴天也要给出一个正湖号，雨天固定写负一。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 哈希表 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
