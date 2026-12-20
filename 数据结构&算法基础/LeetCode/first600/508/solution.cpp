class Solution {
public:
    vector<int> findFrequentTreeSum(TreeNode* root) {
        unordered_map<int, int> count;
        int best = 0;
        auto dfs = [&](auto&& self, TreeNode* p) -> int {
            if (!p) return 0;
            int left = self(self, p->left), right = self(self, p->right);
            int s = left + right + p->val;
            best = max(best, ++count[s]);
            return s;
        };
        dfs(dfs, root);
        vector<int> out;
        for (auto [sum, num] : count)
            if (num == best) out.push_back(sum);
        return out;
    }
};
