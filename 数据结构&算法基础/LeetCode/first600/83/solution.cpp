class Solution {
public:
    ListNode* deleteDuplicates(ListNode* head) {
        ListNode* p = head;
        while (p != nullptr) {
            while (p->next != nullptr && p->next->val == p->val) p->next = p->next->next;
            p = p->next;
        }
        return head;
    }
};
