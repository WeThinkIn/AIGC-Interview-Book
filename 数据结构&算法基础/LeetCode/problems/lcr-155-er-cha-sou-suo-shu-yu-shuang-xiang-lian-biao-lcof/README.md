# LCR 155. 将二叉搜索树转化为排序的双向链表

[力扣中国站原题](https://leetcode.cn/problems/er-cha-sou-suo-shu-yu-shuang-xiang-lian-biao-lcof/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

将二叉搜索树原地改为循环有序双向链表，返回最小节点。

## 中序访问时把当前节点接到双向链表尾部

用栈执行中序遍历，记住第一个节点和刚访问过的前驱。访问新节点时把前驱的右指针和当前节点的左指针互相连接。遍历结束后连接首尾。

## 为什么成立

中序访问顺序正是严格升序，前驱连接保证相邻节点双向可达。每次只改写已经不再需要的树边，因此没有遗漏原节点。

## Python 3 实现

```python
class Solution:
    def treeToDoublyList(self, root):
        if not root:
            return None
        stack = []
        prev = first = None
        while stack or root:
            while root:
                stack.append(root)
                root = root.left
            node = stack.pop()
            if prev:
                prev.right = node
                node.left = prev
            else:
                first = node
            prev = node
            root = node.right
        first.left = prev
        prev.right = first
        return first
```

时间为 O(n)，辅助空间为 O(h)。

## 边界与验证

单个节点的左右指针都应指向自身，空树则返回空指针。

本地通过 4 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 树 · 深度优先搜索 · 二叉搜索树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
