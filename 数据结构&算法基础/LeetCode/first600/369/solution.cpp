class Solution {
public:
    ListNode* plusOne(ListNode* head) {
        ListNode* p = nullptr;
        for (ListNode* q = head; q != nullptr; q = q->next)
            if (q->val != 9) p = q;
        if (p == nullptr) {
            p = new ListNode(0);
            p->next = head;
            head = p;
        }
        p->val++;
        for (p = p->next; p != nullptr; p = p->next)
            p->val = 0;
        return head;
    }
};
