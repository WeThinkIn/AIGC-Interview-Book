class Solution {
public:
    ListNode* partition(ListNode* head, int x) {
        ListNode small, large;
        ListNode *a = &small, *b = &large;
        while (head != nullptr) {
            if (head->val < x) {
                a->next = head;
                a = head;
            } else {
                b->next = head;
                b = head;
            }
            head = head->next;
        }
        b->next = nullptr;
        a->next = large.next;
        return small.next;
    }
};
