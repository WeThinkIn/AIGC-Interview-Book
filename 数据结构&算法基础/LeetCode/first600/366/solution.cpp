class Solution {
public:
    vector<vector<int>> findLeaves(TreeNode* root) {
        vector<vector<int>> out;
        auto dfs = [&](auto&& self, TreeNode* p) -> int {
            if (!p) return -1;
            int a = self(self, p->left), b = self(self, p->right), i = max(a, b) + 1;
            if (out.size() == i) out.emplace_back();
            out[i].push_back(p->val);
            return i;
        };
        dfs(dfs, root);
        return out;
    }
};
