# 105. 从前序与中序遍历序列构造二叉树

[中国站原题](https://leetcode.cn/problems/construct-binary-tree-from-preorder-and-inorder-traversal/) · 二叉树 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/construct-binary-tree-from-preorder-and-inorder-traversal/submissions/764028877/)已核对 203/203 个用例。运行时间 2 ms，击败 **90.52%**，内存 20.1 MB，击败 98.81%。 [查看同语言对比](../../官方判题.md)

根据前序和中序遍历重建二叉树，题目保证值互不重复且两序列相容。

## 用中序游标判断何时从左子树返回

前序依次创建节点，栈记录尚未匹配中序位置的祖先。栈顶若不等于中序当前值，下个前序节点属于它的左侧。若相等，连续弹出已完成左子树的祖先，再把新节点接到最后弹出的祖先右侧。

## 为什么成立

中序访问根之前必须完成左子树，因而游标首次指向栈顶值就标志着该节点的左侧已经结束。每个节点只压栈一次且最多弹出一次。

## Python 3

```python
class Solution:
    def buildTree(self, preorder, inorder):
        if not preorder:
            return None
        root = TreeNode(preorder[0])
        stack = [root]
        pos = 0
        for i in range(1, len(preorder)):
            node = TreeNode(preorder[i])
            if stack[-1].val != inorder[pos]:
                stack[-1].left = node
            else:
                while stack and stack[-1].val == inorder[pos]:
                    parent = stack.pop()
                    pos += 1
                parent.right = node
            stack.append(node)
        return root
```

时间为 O(n)，辅助空间为 O(h) 不含输出。

## 边界与验证

重复值会使游标无法唯一识别祖先。对于单链形状，用迭代重建可以避免 Python 递归深度限制。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 二叉树展开为链表](../0114-flatten-binary-tree-to-linked-list/README.md) · [下一题 · 路径总和 III](../0437-path-sum-iii/README.md)
