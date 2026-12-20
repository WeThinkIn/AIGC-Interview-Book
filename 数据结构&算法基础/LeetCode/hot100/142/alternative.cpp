class Solution {
public:
    ListNode* detectCycle(ListNode* head) {
        ListNode* a = head;
        ListNode* b = head;
        do {
            if (!b || !b->next) return nullptr;
            a = a->next;
            b = b->next->next;
        } while (a != b);
        b = head;
        ListNode* walk = a;
        do {
            walk = walk->next;
            b = b->next;
        } while (walk != a);
        while (b != head) {
            b = b->next;
            head = head->next;
        }
        return b;
    }
};
