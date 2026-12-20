class Solution {
public:
    ListNode* getIntersectionNode(ListNode* headA, ListNode* headB) {
        ListNode* a = headA;
        ListNode* b = headB;
        ListNode* tailA = nullptr;
        ListNode* tailB = nullptr;
        while (a && b) {
            if (a == b) return a;
            tailA = a;
            tailB = b;
            a = a->next;
            b = b->next;
        }
        if (a == b) return nullptr;
        if (b) {
            swap(a, b);
            swap(headA, headB);
            swap(tailA, tailB);
        }
        while (a) {
            tailA = a;
            a = a->next;
            headA = headA->next;
        }
        if (tailA != tailB) return nullptr;
        while (headA != headB) {
            headA = headA->next;
            headB = headB->next;
        }
        return headA;
    }
};
