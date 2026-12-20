# 1448. 统计二叉树中好节点的数目

[力扣中国站原题](https://leetcode.cn/problems/count-good-nodes-in-binary-tree/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

统计树中从根走到该节点时没有遇到更大键值的节点数。

## 把根路径上的最大值传给孩子

栈里同时保存待访问节点和路径最大值。当前键不小于历史最大值时计数，并把更新后的最大值沿两条子边传递。

## 为什么成立

对每个节点而言，条件只依赖祖先路径的最大值。父节点向下传递已经合并自身的最大值，恰好包含孩子的所有祖先。

## Python 3 实现

```python
class Solution:
    def goodNodes(self, root):
        stack = [(root, root.val)]
        total = 0
        while stack:
            x, peak = stack.pop()
            if x.val >= peak:
                total += 1
                peak = x.val
            if x.left:
                stack.append((x.left, peak))
            if x.right:
                stack.append((x.right, peak))
        return total
```

时间为 O(n)，辅助空间为 O(h)，h 为树高。

## 边界与验证

相等也符合条件。根自然计入，不能以零初始化而漏掉负值节点。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
