class Solution:
    def reverseList(self, head):
        previous = None
        while head is not None:
            # 右侧先全部求值，左侧依次改写旧节点的后继、前缀和扫描位置。
            head.next, previous, head = previous, head, head.next
        return previous
