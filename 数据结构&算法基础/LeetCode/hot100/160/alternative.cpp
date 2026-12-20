class Solution {
public:
    ListNode* getIntersectionNode(ListNode* headA, ListNode* headB) {
        int delta = 0;
        for (auto p = headA; p; p = p->next)
            ++delta;
        for (auto p = headB; p; p = p->next)
            --delta;
        while (delta > 0) {
            headA = headA->next;
            --delta;
        }
        while (delta < 0) {
            headB = headB->next;
            ++delta;
        }
        while (headA != headB) {
            headA = headA->next;
            headB = headB->next;
        }
        return headA;
    }
};
