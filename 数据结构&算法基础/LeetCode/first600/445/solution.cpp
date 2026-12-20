class Solution {
public:
    ListNode* addTwoNumbers(ListNode* l1, ListNode* l2) {
        vector<int> a, b;
        for (; l1; l1 = l1->next)
            a.push_back(l1->val);
        for (; l2; l2 = l2->next)
            b.push_back(l2->val);
        ListNode* ans = nullptr;
        int carry = 0;
        while (!a.empty() || !b.empty() || carry) {
            if (!a.empty()) {
                carry += a.back();
                a.pop_back();
            }
            if (!b.empty()) {
                carry += b.back();
                b.pop_back();
            }
            auto p = new ListNode(carry % 10);
            p->next = ans;
            ans = p;
            carry /= 10;
        }
        return ans;
    }
};
