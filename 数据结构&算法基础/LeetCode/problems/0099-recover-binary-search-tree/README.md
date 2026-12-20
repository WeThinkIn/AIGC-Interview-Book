# 99. 恢复二叉搜索树

[力扣中国站原题](https://leetcode.cn/problems/recover-binary-search-tree/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/recover-binary-search-tree/submissions/764036427/)已核对 1919/1919 个用例。运行时间 2 ms，击败 **71.82%**，内存 19.2 MB，击败 93.18%。 [查看同语言对比](../../官方判题.md)

一棵二叉搜索树中两个节点的值被交换，要求恢复原来的值并保留树结构。

## 用 Morris 中序遍历找错位的两个值

借助左子树最右节点的空右指针返回父节点。中序扫描时，首次出现降序对就记录较大的前项，每次出现降序对都更新较小的后项。最后交换这两个值。

## 为什么成立

原中序序列严格升序。交换相邻位置只产生一处降序，交换不相邻位置则在两端各产生一处降序。首次降序的前项和末次降序的后项正好是被交换的值。

## Python 3 实现

```python
class Solution:
    def recoverTree(self, root) -> None:
        first = second = previous = None
        node = root
        while node:
            if node.left:
                pred = node.left
                while pred.right and pred.right is not node:
                    pred = pred.right
                if pred.right is None:
                    pred.right = node
                    node = node.left
                    continue
                pred.right = None
            if previous and previous.val > node.val:
                if first is None:
                    first = previous
                second = node
            previous = node
            node = node.right
        first.val, second.val = second.val, first.val
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

不能在找到第二处降序后立即返回。必须完成遍历并拆除所有临时指针，才能保证树结构不变。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉搜索树 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
