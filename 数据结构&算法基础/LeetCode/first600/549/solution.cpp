class Solution {
public:
    int longestConsecutive(TreeNode* root) {
        if (!root) return 0;
        vector<pair<TreeNode*, bool>> st{{root, false}};
        unordered_map<TreeNode*, pair<int, int>> dp;
        int best = 1;
        while (!st.empty()) {
            auto [p, done] = st.back();
            st.pop_back();
            if (!done) {
                st.emplace_back(p, true);
                if (p->left) st.emplace_back(p->left, false);
                if (p->right) st.emplace_back(p->right, false);
                continue;
            }
            int up = 1, down = 1;
            for (auto child : {p->left, p->right})
                if (child) {
                    auto [a, b] = dp.at(child);
                    dp.erase(child);
                    long long d = (long long)child->val - p->val;
                    if (d == 1)
                        up = max(up, a + 1);
                    else if (d == -1)
                        down = max(down, b + 1);
                }
            best = max(best, up + down - 1);
            dp[p] = {up, down};
        }
        return best;
    }
};
