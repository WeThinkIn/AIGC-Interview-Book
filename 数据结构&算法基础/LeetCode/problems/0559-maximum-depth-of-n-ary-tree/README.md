# 559. N 叉树的最大深度

[力扣中国站原题](https://leetcode.cn/problems/maximum-depth-of-n-ary-tree/) · 简单 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0501-0600.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/maximum-depth-of-n-ary-tree/submissions/764161565/)已核对 38/38 个用例。运行时间 56 ms，击败 **70.82%**，内存 20.4 MB，击败 95.23%。 [查看同语言对比](../../官方判题.md)

求 N 叉树中从根到最深叶节点的路径所含节点数量。

## 显式携带节点所在的深度

从根节点深度一开始，将每个孩子连同父节点深度加一放入栈中，保存访问到的最大深度。

## 为什么成立

每个非根节点都有唯一的父节点，深度由父节点唯一确定。所有节点均被访问一次，最大深度必在某个叶节点取得。

## Python 3 实现

```python
class Solution:
    def maxDepth(self, root):
        if not root:
            return 0
        stack = [(root, 1)]
        height = 0
        while stack:
            node, depth = stack.pop()
            if depth > height:
                height = depth
            node_depth = depth + 1
            stack.extend((v, node_depth) for v in node.children)
        return height
```

时间为 O(n)，辅助空间为 O(n) 最坏情况。

## 对照实现 · 按整层批量扩展孩子列表

只保存本层节点和下一层节点。每个节点一次性加入全部孩子，每处理完一个非空层就把深度加一。

初始层只含根，当前层所有节点的孩子恰好组成下一层。非空层的数目等于从根到最深叶子的节点数。

时间为 O(n)，辅助空间为 O(w)，w 为最大层宽。空树没有非空层，返回零。显式分层不受递归深度限制。

```python
class Solution:
    def maxDepth(self, root):
        level = [root] if root else []
        depth = 0
        while level:
            nxt = []
            for x in level:
                if x.children:
                    nxt.extend(x.children)
            depth += 1
            level = nxt
        return depth
```

## 边界与验证

空树深度为零，只有根的树深度为一。显式栈可以处理很深的单链。

本地通过 2 组公开输入和 47 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
