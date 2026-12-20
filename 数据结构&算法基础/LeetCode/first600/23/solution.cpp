class Solution {
public:
    ListNode* mergeKLists(vector<ListNode*>& lists) {
        if (lists.empty()) return nullptr;
        for (int d = 1; d < lists.size(); d *= 2)
            for (int i = 0; i + d < lists.size(); i += 2 * d) {
                ListNode dummy;
                auto p = &dummy, a = lists[i], b = lists[i + d];
                while (a && b) {
                    auto& take = a->val <= b->val ? a : b;
                    p->next = take;
                    take = take->next;
                    p = p->next;
                }
                p->next = a ? a : b;
                lists[i] = dummy.next;
            }
        return lists[0];
    }
};
