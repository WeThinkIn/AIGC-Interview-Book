# 328. 奇偶链表

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/328/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 逐对拆出奇偶位置

每轮将下一对节点直接分别接到奇、偶链尾部，同时暂存下一对的开头。剩下一个节点时它一定处在奇数位。将偶链尾部断开后再拼接两条链，避免形成环。整个过程保持节点身份和组内顺序，时间 O(n)，辅助空间 O(1)。

该 Python 3 版本已通过 2 组公开样例和 75 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def oddEvenList(self, head):
        if not head or not head.next:
            return head
        odd = head
        even = begin = head.next
        p = even.next
        while p and p.next:
            q = p.next
            odd.next, even.next = p, q
            odd, even = p, q
            p = q.next
        if p:
            odd.next = p
            odd = p
        even.next = None
        odd.next = begin
        return head
```
