class Solution {
public:
    ListNode* sortList(ListNode* head) {
        if (!head || !head->next) return head;
        ListNode* middle = head;
        ListNode* fast = head->next;
        while (fast && fast->next) {
            middle = middle->next;
            fast = fast->next->next;
        }
        ListNode* rest = middle->next;
        middle->next = nullptr;
        ListNode* a = sortList(head);
        ListNode* b = sortList(rest);
        ListNode dummy(0);
        auto tail = &dummy;
        while (a && b) {
            auto& source = a->val <= b->val ? a : b;
            tail->next = source;
            source = source->next;
            tail = tail->next;
        }
        tail->next = a ? a : b;
        return dummy.next;
    }
};
