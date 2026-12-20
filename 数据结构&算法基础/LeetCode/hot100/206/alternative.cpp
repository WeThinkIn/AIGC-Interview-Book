class Solution {
public:
    ListNode* reverseList(ListNode* head) {
        if (head == nullptr) return head;
        ListNode* first = head;
        while (head->next != nullptr) {
            ListNode* move = head->next;
            head->next = move->next;
            move->next = first;
            first = move;
        }
        return first;
    }
};
