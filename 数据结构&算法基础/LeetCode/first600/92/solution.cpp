class Solution {
public:
    ListNode* reverseBetween(ListNode* head, int left, int right) {
        ListNode dummy(0, head);
        auto before = &dummy;
        for (int i = 1; i < left; i++) before = before->next;
        ListNode* tail = before->next;
        for (int i = left; i < right; i++) {
            ListNode* node = tail->next;
            tail->next = node->next;
            node->next = before->next;
            before->next = node;
        }
        return dummy.next;
    }
};
