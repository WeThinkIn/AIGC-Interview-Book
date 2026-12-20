# 199. 二叉树的右视图

[中国站原题](https://leetcode.cn/problems/binary-tree-right-side-view/) · 二叉树 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/binary-tree-right-side-view/submissions/764028780/)已核对 217/217 个用例。运行时间 0 ms，击败 **100.00%**，内存 18.9 MB，击败 99.62%。 [查看同语言对比](../../官方判题.md)

从右侧观察二叉树，按深度返回每层最靠右的一个节点值。

## 每层保留右侧优先遍历时的第一个节点

栈中先压左孩子再压右孩子，保证右孩子先被弹出。若当前深度等于已保存的层数，说明第一次来到这一层，把节点值加入结果。

## 为什么成立

在相同深度上，右侧优先的深度遍历会先访问路径上第一个分歧处选择右分支的节点，因此首个访问节点正是这一层的最右节点。

## Python 3

```python
class Solution:
    def rightSideView(self, root):
        stack = [(root, 0)] if root else []
        result = []
        while stack:
            node, d = stack.pop()
            if len(result) == d:
                result.append(node.val)
            if node.left:
                stack.append((node.left, d + 1))
            if node.right:
                stack.append((node.right, d + 1))
        return result
```

时间为 O(n)，辅助空间为 O(h) 不含输出。

## 边界与验证

不能只沿根的右孩子走到底。较深一层可能只有左子树里还有节点。

本地已核对 4 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 二叉搜索树中第 K 小的元素](../0230-kth-smallest-element-in-a-bst/README.md) · [下一题 · 二叉树展开为链表](../0114-flatten-binary-tree-to-linked-list/README.md)
