# 617. 合并二叉树

[力扣中国站原题](https://leetcode.cn/problems/merge-two-binary-trees/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/merge-two-binary-trees/submissions/764149580/)已核对 182/182 个用例。运行时间 6 ms，击败 **10.50%**，内存 19.3 MB，击败 46.10%。 [查看同语言对比](../../官方判题.md)

将两棵树的重合位置相加，非重合位置保留已有节点。

## 仅遍历重合部分并复用单边子树

把第一棵树作为合并结果，成对处理同一位置的两个节点。只有第二棵树有孩子时，直接挂上对应子树。

## 为什么成立

两边都存在时按要求相加，并分别处理左右位置。某一边缺失时，其下所有后代也都缺失，另一边整棵子树就是对应结果。

## Python 3 实现

```python
class Solution:
    def mergeTrees(self, root1, root2):
        if not root1 or not root2:
            return root1 or root2
        todo = [(root1, root2)]
        while todo:
            p, q = todo.pop()
            p.val += q.val
            if p.left and q.left:
                todo.append((p.left, q.left))
            elif q.left:
                p.left = q.left
            if p.right and q.right:
                todo.append((p.right, q.right))
            elif q.right:
                p.right = q.right
        return root1
```

时间为 O(min(m,n)+1)，辅助空间为 O(h)，h 为重合部分高度。

## 边界与验证

会改动第一棵树，并与第二棵树共享部分节点。若调用方需要完全独立的副本，须额外复制。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
