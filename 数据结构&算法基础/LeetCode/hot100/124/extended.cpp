class Solution {
    int gain(TreeNode* x, int& best) {
        int total = 0, prefix = 0, suffix = 0;
        while ((x->left == nullptr) != (x->right == nullptr)) {
            total += x->val;
            prefix = max(prefix, total);
            suffix += x->val;
            best = max(best, suffix);
            suffix = max(0, suffix);
            x = x->left ? x->left : x->right;
        }
        int left = 0, right = 0;
        if (x->left) {
            left = gain(x->left, best);
            right = gain(x->right, best);
        }
        int down = x->val + max(left, right);
        best = max(best, x->val + left + right);
        best = max(best, suffix + down);
        return max(prefix, total + down);
    }

public:
    int maxPathSum(TreeNode* root) {
        int best = root->val;
        gain(root, best);
        return best;
    }
};
