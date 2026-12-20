class Solution {
public:
    int largestBSTSubtree(TreeNode* root) {
        struct State {
            long long lo, hi;
            int size;
        };
        int best = 0;
        auto dfs = [&](auto&& self, TreeNode* p) -> State {
            if (!p) return {LLONG_MAX, LLONG_MIN, 0};
            State l = self(self, p->left), r = self(self, p->right);
            if (l.size < 0 || r.size < 0 || l.hi >= p->val || r.lo <= p->val) return {0, 0, -1};
            int count = 1 + l.size + r.size;
            best = max(count, best);
            return {min(l.lo, (long long)p->val), max(r.hi, (long long)p->val), count};
        };
        dfs(dfs, root);
        return best;
    }
};
