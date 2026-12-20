# 94. 二叉树的中序遍历

[中国站原题](https://leetcode.cn/problems/binary-tree-inorder-traversal/) · 二叉树 · 简单 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/binary-tree-inorder-traversal/submissions/764028347/)已核对 71/71 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 46.91%。 [查看同语言对比](../../官方判题.md)

按左子树、根节点、右子树的顺序返回二叉树节点值。

## 用中序前驱的空右指针保存回程

当前节点没有左子树时直接访问。否则找左子树最右节点。第一次到达时借用它的空右指针指向当前节点，再进入左子树。沿这条临时边回来时删除它并访问根。

## 为什么成立

临时边只在原本为空的右指针上建立，第二次遇到同一前驱时必然已经走完左子树。每条原始边只被扫描常数次，所有临时边最终都会拆除。

## Python 3

```python
class Solution:
    def inorderTraversal(self, root):
        result = []
        node = root
        while node:
            if node.left is None:
                result.append(node.val)
                node = node.right
                continue
            prev = node.left
            while prev.right and prev.right is not node:
                prev = prev.right
            if prev.right is None:
                prev.right = node
                node = node.left
            else:
                prev.right = None
                result.append(node.val)
                node = node.right
        return result
```

时间为 O(n)，辅助空间为 O(1) 不含输出。

## 边界与验证

遍历过程中树会暂时形成回路。若需要提前返回或并发读树，显式栈通常更合适。

本地已核对 4 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · LRU 缓存](../0146-lru-cache/README.md) · [下一题 · 二叉树的最大深度](../0104-maximum-depth-of-binary-tree/README.md)
