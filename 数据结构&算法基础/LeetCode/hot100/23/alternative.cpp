class Solution {
public:
    ListNode* mergeKLists(vector<ListNode*>& lists) {
        auto later = [](ListNode* a, ListNode* b) { return a->val > b->val; };
        priority_queue<ListNode*, vector<ListNode*>, decltype(later)> heads(later);
        for (auto h : lists)
            if (h) heads.push(h);
        ListNode dummy(0);
        ListNode* tail = &dummy;
        while (!heads.empty()) {
            auto p = heads.top();
            heads.pop();
            if (p->next) heads.push(p->next);
            tail->next = p;
            tail = p;
        }
        return dummy.next;
    }
};
