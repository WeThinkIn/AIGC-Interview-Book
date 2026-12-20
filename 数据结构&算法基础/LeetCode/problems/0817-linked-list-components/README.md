# 817. 链表组件

[力扣中国站原题](https://leetcode.cn/problems/linked-list-components/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

求链表中选中节点按原有相邻关系组成多少个连通部分。

## 只统计连通段的结束节点

把选中的值放进集合。扫描链表时，选中节点的下一个位置若未选或不存在，就增加一次计数。

## 为什么成立

由链表边连接起来的每个分量都是一段连续节点。每段恰好有一个符合条件的末节点，因此计数不多不少。

## Python 3 实现

```python
class Solution:
    def numComponents(self, head, nums):
        selected = set(nums)
        count = 0
        while head:
            if head.val in selected and (
                not head.next or head.next.val not in selected
            ):
                count += 1
            head = head.next
        return count
```

时间为 O(n+m) 期望，辅助空间为 O(m)，m 为给定子集大小。

## 边界与验证

链表尾也能成为连通段的结尾，读取后继值前要先判断指针。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 链表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
