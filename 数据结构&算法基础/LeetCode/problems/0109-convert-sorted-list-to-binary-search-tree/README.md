# 109. 有序链表转换二叉搜索树

[力扣中国站原题](https://leetcode.cn/problems/convert-sorted-list-to-binary-search-tree/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0101-0200.md)

[本题判题记录](https://leetcode.cn/problems/convert-sorted-list-to-binary-search-tree/submissions/764036710/)已核对 32/32 个用例。运行时间 5 ms，击败 **83.54%**，内存 23.5 MB，击败 66.77%。 [查看同语言对比](../../官方判题.md)

将升序链表转为高度平衡的二叉搜索树。

## 按中序顺序消费链表

先统计长度，递归时给左子树分配一半节点。左子树建好后链表指针正好到达根，再向右移动并建右子树。

## 为什么成立

每次取出的链表值在中序序列中恰好排在左子树之后，因而中序有序。两边节点数最多相差一，等分下去得到高度平衡的树。

## Python 3 实现

```python
class Solution:
    def sortedListToBST(self, head):
        cur, length = head, 0
        while cur:
            length += 1
            cur = cur.next

        def build(size):
            nonlocal head
            if not size:
                return None
            half = size // 2
            left = build(half)
            node = TreeNode(head.val)
            head = head.next
            node.left = left
            node.right = build(size - half - 1)
            return node

        return build(length)
```

时间为 O(n)，辅助空间为 O(log n)，不计输出树。

## 边界与验证

递归共享同一个表头游标。反复从表头寻找中点会多走很多步。

本地通过 2 组公开输入和 101 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 二叉搜索树 · 链表 · 分治

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
