# 863. 二叉树中所有距离为 K 的结点

[力扣中国站原题](https://leetcode.cn/problems/all-nodes-distance-k-in-binary-tree/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

找出二叉树中与指定节点相距恰好 k 条边的所有节点值。

## 补上父指针后从目标节点向外逐层扩展

先遍历一次记录每个节点的父亲。再从目标出发，一步可以去左孩子、右孩子或父节点，只排除刚刚走来的方向。

## 为什么成立

树中任意两点间的简单路径唯一。不沿刚来的边返回，就不可能走环或重复遇到同一节点。第 k 次扩展得到的恰好是距离为 k 的节点。

## Python 3 实现

```python
class Solution:
    def distanceK(self, root, target, k):
        parent = {root: None}
        stack = [root]
        while stack:
            x = stack.pop()
            for y in (x.left, x.right):
                if y:
                    stack.append(y)
                    parent[y] = x
        layer = [(target, None)]
        for _ in range(k):
            if not layer:
                return []
            layer = [
                (y, x)
                for x, prev in layer
                for y in (x.left, x.right, parent[x])
                if y and y is not prev
            ]
        return [x.val for x, _ in layer]
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

k 为零时返回目标本人。搜索必须以传入对象为起点，不能重新构造一个同值节点。

本地通过 2 组公开输入和 42 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
