class Solution {
public:
    TreeNode* inorderSuccessor(TreeNode* root, TreeNode* p) {
        TreeNode* best = nullptr;
        while (root != nullptr) {
            if (root->val > p->val) {
                best = root;
                root = root->left;
            } else
                root = root->right;
        }
        return best;
    }
};
