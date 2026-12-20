class Solution {
public:
    vector<vector<int>> pathSum(TreeNode* root, int targetSum) {
        vector<vector<int>> out;
        vector<int> path;
        auto visit = [&](auto&& self, TreeNode* p, int left) -> void {
            if (!p) return;
            left -= p->val;
            path.push_back(p->val);
            if (!p->left && !p->right) {
                if (left == 0) out.push_back(path);
            } else {
                self(self, p->left, left);
                self(self, p->right, left);
            }
            path.pop_back();
        };
        visit(visit, root, targetSum);
        return out;
    }
};
