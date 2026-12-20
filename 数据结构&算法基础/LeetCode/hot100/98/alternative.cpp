class Solution {
public:
    bool isValidBST(TreeNode* root) {
        if (!root) return true;
        struct Range {
            TreeNode* p;
            long long lo, hi;
        };
        vector<Range> todo{{root, LLONG_MIN, LLONG_MAX}};
        while (!todo.empty()) {
            auto [p, lo, hi] = todo.back();
            todo.pop_back();
            if (p->val <= lo || p->val >= hi) return false;
            if (p->left) todo.push_back({p->left, lo, p->val});
            if (p->right) todo.push_back({p->right, p->val, hi});
        }
        return true;
    }
};
