class Solution {
public:
    ListNode* rotateRight(ListNode* head, int k) {
        if (head == nullptr || k == 0) return head;
        int n = 1;
        ListNode* last = head;
        while (last->next != nullptr) {
            last = last->next;
            n++;
        }
        k %= n;
        if (k == 0) return head;
        last->next = head;
        int steps = n - k;
        while (steps-- > 0) last = last->next;
        head = last->next;
        last->next = nullptr;
        return head;
    }
};
