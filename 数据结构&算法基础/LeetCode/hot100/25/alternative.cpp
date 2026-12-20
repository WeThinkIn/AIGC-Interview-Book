class Solution {
public:
    ListNode* reverseKGroup(ListNode* head, int k) {
        if (k == 1) return head;
        int length = 0;
        for (ListNode* p = head; p; p = p->next)
            ++length;
        ListNode dummy(0, head);
        auto prev = &dummy;
        for (int g = length / k; g > 0; --g) {
            auto tail = prev->next;
            for (int i = 1; i < k; i++) {
                auto x = tail->next;
                tail->next = x->next;
                x->next = prev->next;
                prev->next = x;
            }
            prev = tail;
        }
        return dummy.next;
    }
};
