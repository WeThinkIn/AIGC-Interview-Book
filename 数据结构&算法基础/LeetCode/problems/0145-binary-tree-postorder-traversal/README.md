# 145. 二叉树的后序遍历

[力扣中国站原题](https://leetcode.cn/problems/binary-tree-postorder-traversal/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0101-0200.md)

[本题判题记录](https://leetcode.cn/problems/binary-tree-postorder-traversal/submissions/764038265/)已核对 71/71 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 47.92%。 [查看同语言对比](../../官方判题.md)

按左、右、根的次序返回二叉树节点值。

## 逆转根右左的访问序列

先用栈得到根、右、左次序的整段序列，再原地翻转结果。

## 为什么成立

翻转后最先出现的根会移到末尾，左右子树的先后关系也会对调。每棵子树内部同样满足这一关系，得到后序遍历。

## Python 3 实现

```python
class Solution:
    def postorderTraversal(self, root):
        if not root:
            return []
        stack, ans = [root], []
        while stack:
            node = stack.pop()
            ans.append(node.val)
            if node.left:
                stack.append(node.left)
            if node.right:
                stack.append(node.right)
        ans.reverse()
        return ans
```

时间为 O(n)，辅助空间为 O(h)，h 为树高。

## 边界与验证

栈中先压左再压右。若直接翻转普通先序遍历，左右子树的顺序会相反。

本地通过 4 组公开输入和 101 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

栈 · 树 · 深度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
