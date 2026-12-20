# 114. 二叉树展开为链表

[中国站原题](https://leetcode.cn/problems/flatten-binary-tree-to-linked-list/) · 二叉树 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/flatten-binary-tree-to-linked-list/submissions/764028827/)已核对 225/225 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.2 MB，击败 88.50%。 [查看同语言对比](../../官方判题.md)

按照先序遍历的节点次序，把二叉树原地改成仅使用右指针的单链。

## 把旧右子树接到左子树的最右端

若当前节点有左子树，找到左子树沿右指针走到的末端，把原右子树接在那里。然后把左子树移到右边并清空左引用，沿新的右边继续。

## 为什么成立

先序要求先完整访问左子树，再访问原右子树。把后者挂在左子树右侧末端的空位上，可以让原左子树中的节点都先出现。寻找前驱时，每条被扫描的原右边只属于一段这样的右链。

## Python 3

```python
class Solution:
    def flatten(self, root) -> None:
        node = root
        while node:
            if node.left:
                tail = node.left
                while tail.right:
                    tail = tail.right
                tail.right = node.right
                node.right, node.left = node.left, None
            node = node.right
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

先覆盖右指针会丢失原右子树。测试要检查所有左指针都为空且节点对象顺序与原先序一致。

本地已核对 3 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 二叉树的右视图](../0199-binary-tree-right-side-view/README.md) · [下一题 · 从前序与中序遍历序列构造二叉树](../0105-construct-binary-tree-from-preorder-and-inorder-traversal/README.md)
