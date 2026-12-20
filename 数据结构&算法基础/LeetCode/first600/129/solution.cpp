class Solution {
    int visit(TreeNode* p, int value) {
        if (p == nullptr) return 0;
        value = value * 10 + p->val;
        if (p->left == nullptr && p->right == nullptr) return value;
        return visit(p->left, value) + visit(p->right, value);
    }

public:
    int sumNumbers(TreeNode* root) { return visit(root, 0); }
};
