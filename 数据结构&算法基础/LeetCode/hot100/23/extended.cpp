class Solution {
public:
    ListNode* mergeKLists(vector<ListNode*>& lists) {
        ListNode* only = nullptr;
        int used = 0;
        for (auto p : lists)
            if (p) {
                only = p;
                ++used;
            }
        if (used < 2) return only;
        vector<ListNode*> head(20001, nullptr);
        int lo = 20000, hi = 0;
        for (auto p : lists)
            while (p) {
                int v = p->val + 10000;
                lo = min(lo, v);
                hi = max(hi, v);
                auto next = p->next;
                p->next = head[v];
                head[v] = p;
                p = next;
            }
        ListNode dummy(0);
        auto tail = &dummy;
        for (int v = lo; v <= hi; ++v) {
            if (!head[v]) continue;
            tail->next = head[v];
            while (tail->next)
                tail = tail->next;
        }
        return dummy.next;
    }
};
