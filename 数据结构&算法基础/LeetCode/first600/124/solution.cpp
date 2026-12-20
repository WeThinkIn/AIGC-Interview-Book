class Solution {
    int gain(TreeNode* p, int& best) {
        if (!p) return 0;
        int a = max(0, gain(p->left, best)), b = max(0, gain(p->right, best));
        best = max(best, p->val + a + b);
        return p->val + max(a, b);
    }

public:
    int maxPathSum(TreeNode* root) {
        int best = INT_MIN;
        gain(root, best);
        return best;
    }
};
