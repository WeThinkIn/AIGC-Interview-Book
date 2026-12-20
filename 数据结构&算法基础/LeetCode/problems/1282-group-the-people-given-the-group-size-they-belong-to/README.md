# 1282. 用户分组

[力扣中国站原题](https://leetcode.cn/problems/group-the-people-given-the-group-size-they-belong-to/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

根据每个人要求的组大小划分所有人，每人只能出现一次，允许任意可行分组。

## 按期望组大小收集成员，满组立即输出

为每种组大小维护一份尚未成组的编号列表，加入新编号后若列表恰好达到指定人数就取出，并清空该大小的等待位置。

## 为什么成立

要求不同组大小的人不可能同组。同一大小内部任意选择足量成员都有效，题目保证可行，所以每个桶最终都能完整划分。

## Python 3 实现

```python
class Solution:
    def groupThePeople(self, groupSizes):
        pending = {}
        out = []
        for i, size in enumerate(groupSizes):
            group = pending.setdefault(size, [])
            group.append(i)
            if len(group) == size:
                out.append(pending.pop(size))
        return out
```

时间为 期望 O(n)，辅助空间为 O(n) 上界。

## 边界与验证

同一大小可能对应多个小组。完成后取出列表本身，不要清空已经加入结果的那个对象。

本地通过 2 组公开输入和 42 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
