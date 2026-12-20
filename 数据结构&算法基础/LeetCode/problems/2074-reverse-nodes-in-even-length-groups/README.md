# 2074. 反转偶数长度组的节点

[力扣中国站原题](https://leetcode.cn/problems/reverse-nodes-in-even-length-groups/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

按一、二、三等依次递增的目标长度给链表分组，反转实际节点数为偶数的各组。

## 先探测每组实际长度，再就地反转偶数组

保留上一组末节点。从第二组开始先向后数出实际长度并定位组尾。若长度为偶数，以后一组首节点为初始前驱反转本段，再接回前段。

## 为什么成立

探测得到的尾节点和数量确定了本组的真实边界。反转时原首节点直接指向下一组开头，最后让前段指向新首节点，组间次序保持不变。每个节点至多扫描两次。

## Python 3 实现

```python
class Solution:
    def reverseEvenLengthGroups(self, head):
        before = head
        size = 2
        while before.next:
            last = before
            count = 0
            while last.next and count < size:
                last = last.next
                count += 1
            if count & 1:
                before = last
            else:
                tail = cur = before.next
                prev = last.next
                for _ in range(count):
                    p = cur.next
                    cur.next = prev
                    prev, cur = cur, p
                before.next = prev
                before = tail
            size += 1
        return head
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

末组可能不足目标长度，须按实际数量判断奇偶。首组只有头节点，不需要反转。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

链表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
