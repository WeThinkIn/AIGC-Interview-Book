class Solution {
    int depth(TreeNode* p) {
        if (p == nullptr) return 0;
        int a = depth(p->left);
        if (a < 0) return -1;
        int b = depth(p->right);
        if (b < 0 || abs(a - b) > 1) return -1;
        return 1 + max(a, b);
    }

public:
    bool isBalanced(TreeNode* root) { return depth(root) >= 0; }
};
