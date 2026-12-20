# 997. 找到小镇的法官

[力扣中国站原题](https://leetcode.cn/problems/find-the-town-judge/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

找出被其他所有人信任且不信任任何人的唯一居民。

## 累积信任关系的入度与出度之差

每条信任记录给发出者减一，给接收者加一，检查是否有人总分达到 n−1。

## 为什么成立

不存在自环和重复关系，每个人的入度最多是 n−1。差值达到上界要求入度恰为 n−1 且出度为零，正好满足条件。

## Python 3 实现

```python
class Solution:
    def findJudge(self, n, trust):
        delta = [0] * (n + 1)
        for a, b in trust:
            delta[a] -= 1
            delta[b] += 1
        for i in range(1, n + 1):
            if delta[i] == n - 1:
                return i
        return -1
```

时间为 O(n+m)，辅助空间为 O(n)。

## 边界与验证

只有一名居民且无关系时得分为零，符合条件。m 为信任记录数。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

图 · 数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
