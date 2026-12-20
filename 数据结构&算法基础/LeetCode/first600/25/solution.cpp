class Solution {
public:
    ListNode* reverseKGroup(ListNode* head, int k) {
        ListNode dummy(0, head);
        auto before = &dummy;
        while (true) {
            auto end = before;
            for (int i = 0; i < k && end; i++) end = end->next;
            if (!end) break;
            auto after = end->next, prev = after, p = before->next;
            while (p != after) {
                auto next = p->next;
                p->next = prev;
                prev = p;
                p = next;
            }
            auto tail = before->next;
            before->next = end;
            before = tail;
        }
        return dummy.next;
    }
};
