# 1379. 找出克隆二叉树中的相同节点

[力扣中国站原题](https://leetcode.cn/problems/find-a-corresponding-node-of-a-binary-tree-in-a-clone-of-that-tree/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

给出二叉树、其克隆树与原树中的目标节点，返回克隆树中对应节点的引用。

## 同时遍历原树和副本，按对象身份匹配

将同一位置的原节点和副本节点成对压栈。每次取出一对时，先判断原节点是否就是目标对象，再同步加入左右孩子。

## 为什么成立

两棵树结构一致，从根出发沿相同方向序列到达的节点必然对应。栈中始终保存同一位置的一对节点，因此命中即可返回副本。

## Python 3 实现

```python
class Solution:
    def getTargetCopy(self, original, cloned, target):
        stack = [(original, cloned)]
        while stack:
            a, b = stack.pop()
            if a is target:
                return b
            if a.left:
                stack.append((a.left, b.left))
            if a.right:
                stack.append((a.right, b.right))
```

时间为 O(n)，辅助空间为 O(h)。

## 边界与验证

使用对象身份而非值判等，重复值也能正确定位。不能新建同值节点，不能改动两棵输入树。

本地通过 3 组公开输入和 42 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
