class Solution:
    def trainingPlan(self, head, cnt):
        ahead = head
        for _ in range(cnt):
            ahead = ahead.next
        while ahead:
            head, ahead = head.next, ahead.next
        return head
