# LCR 124. 推理二叉树

[力扣中国站原题](https://leetcode.cn/problems/zhong-jian-er-cha-shu-lcof/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

根据前序和中序遍历重建二叉树，题目保证值互不重复且两序列相容。

## 用中序游标判断何时从左子树返回

前序依次创建节点，栈记录尚未匹配中序位置的祖先。栈顶若不等于中序当前值，下个前序节点属于它的左侧。若相等，连续弹出已完成左子树的祖先，再把新节点接到最后弹出的祖先右侧。

## 为什么成立

中序访问根之前必须完成左子树，因而游标首次指向栈顶值就标志着该节点的左侧已经结束。每个节点只压栈一次且最多弹出一次。

## Python 3 实现

```python
class Solution:
    def deduceTree(self, preorder, inorder):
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

本地通过 1 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 数组 · 哈希表 · 分治

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
