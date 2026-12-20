class Solution:
    def mergeTwoLists(self, list1, list2):
        tail = dummy = ListNode(0)
        while list1 and list2:
            if list1.val <= list2.val:
                tail.next = list1
                while list1 and list1.val <= list2.val:
                    tail = list1
                    list1 = list1.next
            else:
                tail.next = list2
                while list2 and list2.val < list1.val:
                    tail = list2
                    list2 = list2.next
        tail.next = list1 or list2
        return dummy.next
