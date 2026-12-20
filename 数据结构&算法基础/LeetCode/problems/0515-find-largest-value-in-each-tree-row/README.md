# 515. 在每个树行中找最大值

[力扣中国站原题](https://leetcode.cn/problems/find-largest-value-in-each-tree-row/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0501-0600.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/find-largest-value-in-each-tree-row/submissions/764160943/)已核对 78/78 个用例。运行时间 0 ms，击败 **100.00%**，内存 20.8 MB，击败 23.73%。 [查看同语言对比](../../官方判题.md)

在二叉树每一层找出节点值的最大值。

## 按层展开并记录最大值

以列表保存同一层的节点，计算这一层的最大值，再顺次取出其非空孩子形成下一层。

## 为什么成立

从根所在的第零层开始，深度相同的所有节点恰好生成下一层的全部节点。每个节点只在其所在层参与一次最大值比较。

## Python 3 实现

```python
class Solution:
    def largestValues(self, root):
        layer = [root] if root else []
        answer = []
        while layer:
            answer.append(max(node.val for node in layer))
            layer = [
                child for node in layer for child in (node.left, node.right) if child
            ]
        return answer
```

时间为 O(n)，辅助空间为 O(w)。

## 对照实现 · 一次遍历同时取层最大值并收集孩子

当前层的首个值作为初始最大值，逐个比较的同时把非空孩子收集到下一层。

每个非根节点都只会由自己的父节点加入一次。每次循环处理同一深度的全部节点，比较结果就是该层最大值。

时间为 O(n)，辅助空间为 O(w)，w 为最大层宽。全负数层不能用零初始化，空树返回空列表。

```python
class Solution:
    def largestValues(self, root):
        if not root:
            return []
        out = []
        level = [root]
        while level:
            best = level[0].val
            nxt = []
            for x in level:
                if x.val > best:
                    best = x.val
                if x.left:
                    nxt.append(x.left)
                if x.right:
                    nxt.append(x.right)
            out.append(best)
            level = nxt
        return out
```

## 边界与验证

空树返回空列表。层内可能全为负数，不能从零开始比较。w 表示最大层宽。

本地通过 2 组公开输入和 90 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
