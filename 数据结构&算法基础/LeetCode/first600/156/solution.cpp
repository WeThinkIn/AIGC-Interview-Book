class Solution {
public:
    TreeNode* upsideDownBinaryTree(TreeNode* root) {
        TreeNode* parent = nullptr;
        TreeNode* sibling = nullptr;
        while (root != nullptr) {
            TreeNode* next = root->left;
            root->left = sibling;
            sibling = root->right;
            root->right = parent;
            parent = root;
            root = next;
        }
        return parent;
    }
};
