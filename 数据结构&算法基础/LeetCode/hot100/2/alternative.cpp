class Solution {
public:
    ListNode* addTwoNumbers(ListNode* l1, ListNode* l2) {
        ListNode dummy(0);
        ListNode* tail = &dummy;
        int carry = 0;
        while (l1 != nullptr && l2 != nullptr) {
            int sum = l1->val + l2->val + carry;
            carry = sum >= 10 ? 1 : 0;
            tail->next = new ListNode(sum - 10 * carry);
            tail = tail->next;
            l1 = l1->next;
            l2 = l2->next;
        }
        ListNode* p = l1 != nullptr ? l1 : l2;
        while (p != nullptr) {
            int sum = p->val + carry;
            carry = sum >= 10 ? 1 : 0;
            tail->next = new ListNode(sum - 10 * carry);
            tail = tail->next;
            p = p->next;
        }
        if (carry != 0) tail->next = new ListNode(carry);
        return dummy.next;
    }
};
