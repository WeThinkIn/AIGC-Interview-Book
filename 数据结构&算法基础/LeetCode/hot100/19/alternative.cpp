class Solution {
public:
    ListNode* removeNthFromEnd(ListNode* head, int n) {
        int length = 0;
        for (ListNode* p = head; p != nullptr; p = p->next)
            ++length;
        if (length == n) return head->next;
        ListNode* p = head;
        for (int i = 1; i < length - n; i++)
            p = p->next;
        p->next = p->next->next;
        return head;
    }
};
