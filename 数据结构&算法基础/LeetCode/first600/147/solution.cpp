class Solution {
public:
    ListNode* insertionSortList(ListNode* head) {
        if (head == nullptr) return head;
        ListNode dummy(0, head);
        ListNode* last = head;
        while (last->next != nullptr) {
            ListNode* node = last->next;
            if (last->val <= node->val) {
                last = node;
                continue;
            }
            ListNode* p = &dummy;
            while (p->next->val <= node->val) p = p->next;
            last->next = node->next;
            node->next = p->next;
            p->next = node;
        }
        return dummy.next;
    }
};
