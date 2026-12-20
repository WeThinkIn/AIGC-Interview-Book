class Solution {
public:
    void reorderList(ListNode* head) {
        if (head == nullptr) return;
        ListNode* slow = head;
        ListNode* fast = head;
        while (fast->next != nullptr && fast->next->next != nullptr) {
            slow = slow->next;
            fast = fast->next->next;
        }
        ListNode* back = nullptr;
        ListNode* cur = slow->next;
        slow->next = nullptr;
        while (cur != nullptr) {
            ListNode* p = cur->next;
            cur->next = back;
            back = cur;
            cur = p;
        }
        while (back != nullptr) {
            ListNode* a = head->next;
            ListNode* b = back->next;
            head->next = back;
            back->next = a;
            head = a;
            back = b;
        }
    }
};
