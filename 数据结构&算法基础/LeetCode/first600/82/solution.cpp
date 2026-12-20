class Solution {
public:
    ListNode* deleteDuplicates(ListNode* head) {
        ListNode dummy(0, head);
        ListNode* prev = &dummy;
        while (head != nullptr) {
            ListNode* p = head->next;
            while (p != nullptr && p->val == head->val) p = p->next;
            if (p == head->next)
                prev = head;
            else
                prev->next = p;
            head = p;
        }
        return dummy.next;
    }
};
