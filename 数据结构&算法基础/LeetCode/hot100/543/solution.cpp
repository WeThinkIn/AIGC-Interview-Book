class Solution {
    int depth(TreeNode* p, int& best) {
        if (!p) return 0;
        int l = depth(p->left, best), r = depth(p->right, best);
        best = max(best, l + r);
        return 1 + max(l, r);
    }

public:
    int diameterOfBinaryTree(TreeNode* root) {
        int best = 0;
        depth(root, best);
        return best;
    }
};
