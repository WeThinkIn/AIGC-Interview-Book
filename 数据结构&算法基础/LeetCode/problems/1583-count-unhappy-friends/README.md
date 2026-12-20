# 1583. 统计不开心的朋友

[力扣中国站原题](https://leetcode.cn/problems/count-unhappy-friends/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

给定朋友的偏好顺序和固定配对，统计能找到互相更偏好对方的新对象的人数。

## 建立优于当前搭档的偏好集合

记录每个人当前的搭档，再取偏好列表中排在搭档前面的所有人。检查其中是否有人也把当前人放在自己的优先集合。

## 为什么成立

两个人互相出现在对方的集合中，恰好说明双方都比起当前搭档更喜欢对方。每个人只需找到一位即可被计数。

## Python 3 实现

```python
class Solution:
    def unhappyFriends(self, n, preferences, pairs):
        partner = [0] * n
        better = [set() for _ in range(n)]
        for a, b in pairs:
            partner[a] = b
            partner[b] = a
        for i, row in enumerate(preferences):
            for x in row:
                if x == partner[i]:
                    break
                better[i].add(x)
        return sum(any(i in better[j] for j in better[i]) for i in range(n))
```

时间为 O(n²) 期望，辅助空间为 O(n²)。

## 边界与验证

不能按满足条件的关系条数统计，一个人可能有多个符合条件的对象。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
