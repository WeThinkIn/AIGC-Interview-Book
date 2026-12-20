class Solution {
    int descend(TreeNode* node, int& best) {
        auto branch = [&](TreeNode* child) {
            if (!child) return 0;
            int a = child->left ? descend(child->left, best) : 0;
            int b = child->right ? descend(child->right, best) : 0;
            best = max(best, child->val + a + b);
            return max(0, child->val + max(a, b));
        };
        int left = branch(node->left), right = branch(node->right);
        best = max(best, node->val + left + right);
        return max(0, node->val + max(left, right));
    }

public:
    int maxPathSum(TreeNode* root) {
        int best = root->val;
        descend(root, best);
        return best;
    }
};
