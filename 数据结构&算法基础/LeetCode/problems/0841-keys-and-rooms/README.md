# 841. 钥匙和房间

[力扣中国站原题](https://leetcode.cn/problems/keys-and-rooms/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

从零号房间出发，判断能否依次进入全部房间。

## 把可进入关系转成有向图可达性

用栈保存已经发现但还未处理的房间。访问时枚举它能指向的房间，将尚未见过的编号标记并压栈。

## 为什么成立

每个被发现的房间都有从零出发的可行路径；沿任一可行路径，当前节点出栈时必发现下一个节点。栈耗尽时集合恰好是所有可达房间。

## Python 3 实现

```python
class Solution:
    def canVisitAllRooms(self, rooms):
        seen = {0}
        todo = [0]
        while todo:
            for x in rooms[todo.pop()]:
                if x not in seen:
                    seen.add(x)
                    todo.append(x)
        return len(seen) == len(rooms)
```

时间为 O(V+E) 期望，辅助空间为 O(V)。

## 边界与验证

标记应在加入栈时完成，以免多个来源把同一个编号反复压入。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 图

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
