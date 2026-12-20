class Solution {
    public ListNode mergeTwoLists(ListNode list1, ListNode list2) {
        ListNode dummy = new ListNode(0), tail = dummy;
        while (list1 != null && list2 != null) {
            if (list1.val <= list2.val) {
                tail.next = list1;
                do {
                    tail = list1;
                    list1 = list1.next;
                } while (list1 != null && list1.val <= list2.val);
            } else {
                tail.next = list2;
                do {
                    tail = list2;
                    list2 = list2.next;
                } while (list2 != null && list2.val < list1.val);
            }
        }
        tail.next = list1 != null ? list1 : list2;
        return dummy.next;
    }
}
