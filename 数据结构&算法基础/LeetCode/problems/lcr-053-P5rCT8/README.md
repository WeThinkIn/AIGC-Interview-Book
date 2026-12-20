# LCR 053. 二叉搜索树中的中序后继

[力扣中国站原题](https://leetcode.cn/problems/P5rCT8/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

给定二叉搜索树和其中一个节点，查找它在中序遍历中的后继。

## 沿搜索路径保留严格大于目标的最小节点

遇到大于目标的节点时先记录它，再往左侧寻找更小的可行值。遇到不大于目标的节点则直接走右侧。

## 为什么成立

树中节点值互异，中序后继等价于所有严格较大节点中的最小者。每次丢弃的子树要么都不大于目标，要么都比当前候选更大。h 为树高。

## Python 3 实现

```python
class Solution:
    def inorderSuccessor(self, root, p):
        answer = None
        while root:
            if root.val > p.val:
                answer = root
                root = root.left
            else:
                root = root.right
        return answer
```

时间为 O(h)，辅助空间为 O(1)。

## 边界与验证

应返回树中的节点对象。最大节点没有后继，应返回空指针。

本地通过 1 组公开输入和 90 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉搜索树 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
