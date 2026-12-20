class Solution {
    ListNode* cut(ListNode* p, int k) {
        if (p == nullptr) return nullptr;
        while (--k > 0 && p->next != nullptr) p = p->next;
        ListNode* next = p->next;
        p->next = nullptr;
        return next;
    }

public:
    ListNode* sortList(ListNode* head) {
        int n = 0;
        for (ListNode* p = head; p != nullptr; p = p->next) n++;
        ListNode dummy(0, head);
        for (int step = 1; step < n; step *= 2) {
            ListNode* tail = &dummy;
            ListNode* cur = tail->next;
            while (cur != nullptr) {
                ListNode* a = cur;
                ListNode* b = cut(a, step);
                cur = cut(b, step);
                while (a != nullptr && b != nullptr) {
                    if (a->val <= b->val) {
                        tail->next = a;
                        a = a->next;
                    } else {
                        tail->next = b;
                        b = b->next;
                    }
                    tail = tail->next;
                }
                tail->next = a != nullptr ? a : b;
                while (tail->next != nullptr) tail = tail->next;
            }
        }
        return dummy.next;
    }
};
