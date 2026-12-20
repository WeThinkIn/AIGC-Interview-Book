class Solution {
public:
    ListNode* sortList(ListNode* head) {
        if (!head || !head->next) return head;
        for (int shift = 0; shift < 18; shift += 6) {
            ListNode* first[64]{};
            ListNode* last[64]{};
            while (head) {
                ListNode* p = head;
                head = head->next;
                int slot = ((p->val + 100000) >> shift) & 63;
                if (last[slot])
                    last[slot]->next = p;
                else
                    first[slot] = p;
                last[slot] = p;
            }
            ListNode** next = &head;
            for (int i = 0; i < 64; ++i) {
                if (!first[i]) continue;
                *next = first[i];
                next = &last[i]->next;
            }
            *next = nullptr;
        }
        return head;
    }
};
