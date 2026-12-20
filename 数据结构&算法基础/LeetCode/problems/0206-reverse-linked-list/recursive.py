class Solution:
    def reverseList(self, head):
        # 递归教学版。Python 默认栈深度不足以容纳最长合法输入。
        if head is None or head.next is None:
            return head
        tail = self.reverseList(head.next)
        head.next.next = head
        head.next = None
        return tail
