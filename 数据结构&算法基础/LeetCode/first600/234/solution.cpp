class Solution {
    ListNode* reversePart(ListNode* p) {
        ListNode* last = nullptr;
        while (p != nullptr) {
            ListNode* next = p->next;
            p->next = last;
            last = p;
            p = next;
        }
        return last;
    }

public:
    bool isPalindrome(ListNode* head) {
        if (head == nullptr) return true;
        ListNode* slow = head;
        ListNode* fast = head;
        while (fast->next != nullptr && fast->next->next != nullptr) {
            slow = slow->next;
            fast = fast->next->next;
        }
        ListNode* right = reversePart(slow->next);
        ListNode* p = right;
        bool ok = true;
        while (p != nullptr) {
            if (p->val != head->val) {
                ok = false;
                break;
            }
            p = p->next;
            head = head->next;
        }
        slow->next = reversePart(right);
        return ok;
    }
};
