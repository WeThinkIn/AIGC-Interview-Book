# 1019. 链表中的下一个更大节点

[力扣中国站原题](https://leetcode.cn/problems/next-greater-node-in-linked-list/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

对链表中的每个节点找出右侧第一个严格更大的节点值，没有则返回零。

## 用单调栈记录尚未找到更大值的节点

按链表顺序访问节点，把待确定节点的下标和值放入非递增栈。当前值大于栈顶值时连续弹出并写入答案。

## 为什么成立

某节点留在栈内说明此前尚未遇见更大的值。将其弹出的第一个更大值正是最近满足条件的后继。

## Python 3 实现

```python
class Solution:
    def nextLargerNodes(self, head):
        ans = []
        stack = []
        while head:
            v = head.val
            while stack and stack[-1][1] < v:
                i, _ = stack.pop()
                ans[i] = v
            stack.append((len(ans), v))
            ans.append(0)
            head = head.next
        return ans
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

相等的值不能弹栈。未匹配位置保留初始零，不修改链表。

本地通过 2 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 数组 · 链表 · 单调栈

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
