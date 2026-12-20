# 1367. 二叉树中的链表

[力扣中国站原题](https://leetcode.cn/problems/linked-list-in-binary-tree/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

判断链表中的值能否在二叉树某条从上向下的连续路径上依次出现。

## 用位集同时推进多个链表前缀

给每个值标记它在链表中出现的位。遍历树时把父节点匹配到的所有前缀左移一位，并允许从当前节点重新起步，然后按当前值过滤。

## 为什么成立

第 j 位为一代表存在以当前节点结束、长度 j+1 的匹配。它要么由前一位从父节点延伸而来，要么是新起点。末位出现就说明完整链表已匹配。

## Python 3 实现

```python
class Solution:
    def isSubPath(self, head, root):
        masks = {}
        end = 1
        while head:
            masks[head.val] = masks.get(head.val, 0) | end
            end <<= 1
            head = head.next
        target = end >> 1
        stack = [(root, 0)]
        while stack:
            p, bits = stack.pop()
            bits = ((bits << 1) | 1) & masks.get(p.val, 0)
            if bits & target:
                return True
            if p.left:
                stack.append((p.left, bits))
            if p.right:
                stack.append((p.right, bits))
        return False
```

时间为 O((n+m)⌈m/w⌉)，链表长 m，树有 n 个节点，辅助空间为 O((h+u)⌈m/w⌉)，u 为不同链表值数。

## 边界与验证

相同值形成的重叠开头需要同时保留。左右子树分别继承父节点状态，路径不能横跨两个孩子。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 链表 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
