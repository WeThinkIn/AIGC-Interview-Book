# 1817. 查找用户活跃分钟数

[力扣中国站原题](https://leetcode.cn/problems/finding-the-users-active-minutes/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

统计分别有多少用户在一到 k 个不同分钟内操作过。

## 按用户去重分钟再做频数统计

每个用户维护一个分钟集合。扫描日志后，将集合大小为 j 的用户计入结果下标 j−1 的桶。

## 为什么成立

同一用户在同一分钟产生多次记录只会增加一个集合元素，不同用户的集合互不影响。集合大小因此恰为各自活跃分钟数。

## Python 3 实现

```python
from collections import defaultdict


class Solution:
    def findingUsersActiveMinutes(self, logs, k):
        minutes = defaultdict(set)
        for u, t in logs:
            minutes[u].add(t)
        ans = [0] * k
        for times in minutes.values():
            ans[len(times) - 1] += 1
        return ans
```

时间为 O(n+k) 期望，辅助空间为 O(n)，不计输出。

## 边界与验证

分钟无需按顺序出现，题目保证 k 足以容纳最大活跃分钟数。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
