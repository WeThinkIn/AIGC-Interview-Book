class Solution {
    vector<TreeNode*> build(int l, int r) {
        if (l > r) return {nullptr};
        vector<TreeNode*> ans;
        for (int i = l; i <= r; i++) {
            auto left = build(l, i - 1), right = build(i + 1, r);
            for (auto a : left)
                for (auto b : right) ans.push_back(new TreeNode(i, a, b));
        }
        return ans;
    }

public:
    vector<TreeNode*> generateTrees(int n) { return build(1, n); }
};
