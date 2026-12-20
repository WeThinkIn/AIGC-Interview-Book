# 1080. 根到叶路径上的不足节点

[力扣中国站原题](https://leetcode.cn/problems/insufficient-nodes-in-root-to-leaf-paths/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

同时删除二叉树上所有不足节点，也就是经过它的每条原始根叶路径和都小于给定阈值的节点。

## 后序检查是否存在达标的原始根叶路径

从根开始把还差的数值传给孩子，原始叶子根据自己的值判断是否达标。回退时剪去没有达标路径的子树，记录左右两侧是否至少保留一条路径。

## 为什么成立

内部节点存在达标路径等价于至少一个孩子能延续达标路径。只在初次访问时检查叶子，避免把剪枝后形成的叶子误当原始路径终点。

## Python 3 实现

```python
class Solution:
    def sufficientSubset(self, root, limit):
        todo = [(root, limit, False)]
        ok = {}
        while todo:
            p, need, done = todo.pop()
            if done:
                left = ok.pop(p.left, False)
                right = ok.pop(p.right, False)
                if not left:
                    p.left = None
                if not right:
                    p.right = None
                ok[p] = left or right
            elif not p.left and not p.right:
                ok[p] = p.val >= need
            else:
                todo.append((p, need, True))
                if p.right:
                    todo.append((p.right, need - p.val, False))
                if p.left:
                    todo.append((p.left, need - p.val, False))
        return root if ok[root] else None
```

时间为 O(n)，辅助空间为 O(h)。

## 边界与验证

允许负权，不能在中途只凭当前和判断。若根也无达标路径就返回空树。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
