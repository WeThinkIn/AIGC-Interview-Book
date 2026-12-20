class Solution {
public:
    bool hasCycle(ListNode* head) {
        if (!head) return false;
        ListNode* fixed = head;
        ListNode* probe = head->next;
        size_t span = 1, steps = 1;
        while (probe) {
            if (probe == fixed) return true;
            if (steps == span) {
                fixed = probe;
                span *= 2;
                steps = 0;
            }
            probe = probe->next;
            ++steps;
        }
        return false;
    }
};
