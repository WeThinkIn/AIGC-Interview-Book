# 965. 单值二叉树

[力扣中国站原题](https://leetcode.cn/problems/univalued-binary-tree/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

判断二叉树中所有节点的值是否相同。

## 用根值作为统一比较基准

显式栈逐个访问节点，每到一个节点就与根值比较，遇到不同值立即结束。

## 为什么成立

所有值相同必然都等于根值，反过来每个节点都等于根值也能推出任意两者相等。

## Python 3 实现

```python
class Solution:
    def isUnivalTree(self, root):
        stack = [root]
        while stack:
            p = stack.pop()
            if p.val != root.val:
                return False
            if p.left:
                stack.append(p.left)
            if p.right:
                stack.append(p.right)
        return True
```

时间为 O(n)，辅助空间为 O(h)。

## 边界与验证

输入树非空。单节点总是满足条件。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
