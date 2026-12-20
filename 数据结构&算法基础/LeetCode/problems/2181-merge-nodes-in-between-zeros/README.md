# 2181. 合并零之间的节点

[力扣中国站原题](https://leetcode.cn/problems/merge-nodes-in-between-zeros/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

链表首尾为零，用两个相邻零之间的数字之和替换这一段，去掉所有分隔零。

## 复用分隔节点保存区间和

保留当前段开头的零节点作写入位置，依次累加非零节点。遇到下一个零就把和写回，若后面还有数据就直接把该零连为下一段的写入位置。

## 为什么成立

每遇到分隔节点，累计值恰好覆盖上一个零之后的所有非零节点。重连后的链只保留每段开头的一个节点，已写好的部分和未扫描的后缀互不干扰。

## Python 3 实现

```python
class Solution:
    def mergeNodes(self, head):
        write = head
        node = head.next
        total = 0
        while node:
            if node.val:
                total += node.val
            else:
                write.val = total
                total = 0
                if node.next:
                    write.next = node
                    write = node
                else:
                    write.next = None
            node = node.next
        return head
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

输入没有连续的零，末尾的零不对应新段。该做法修改原链表且不会分配新节点。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

链表 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
