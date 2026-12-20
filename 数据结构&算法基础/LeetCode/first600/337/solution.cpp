class Solution {
public:
    int rob(TreeNode* root) {
        auto dfs = [&](auto&& self, TreeNode* p) -> pair<int, int> {
            if (!p) return {0, 0};
            auto [l0, l1] = self(self, p->left);
            auto [r0, r1] = self(self, p->right);
            return {max(l0, l1) + max(r0, r1), p->val + l0 + r0};
        };
        auto [skip, take] = dfs(dfs, root);
        return max(skip, take);
    }
};
