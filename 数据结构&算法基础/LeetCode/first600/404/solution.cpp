class Solution {
public:
    int sumOfLeftLeaves(TreeNode* root) {
        if (root == nullptr) return 0;
        TreeNode* p = root->left;
        int left =
            p != nullptr && p->left == nullptr && p->right == nullptr ? p->val : sumOfLeftLeaves(p);
        return left + sumOfLeftLeaves(root->right);
    }
};
