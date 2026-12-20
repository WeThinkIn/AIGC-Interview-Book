class Solution {
public:
    ListNode* mergeTwoLists(ListNode* list1, ListNode* list2) {
        ListNode dummy;
        auto p = &dummy;
        while (list1 && list2) {
            auto& take = list1->val <= list2->val ? list1 : list2;
            p->next = take;
            take = take->next;
            p = p->next;
        }
        p->next = list1 ? list1 : list2;
        return dummy.next;
    }
};
