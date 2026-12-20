class Solution {
public:
    TreeNode* deleteNode(TreeNode* root, int key) {
        TreeNode* prev = nullptr;
        TreeNode* p = root;
        while (p != nullptr && p->val != key) {
            prev = p;
            p = key < p->val ? p->left : p->right;
        }
        if (p == nullptr) return root;
        if (p->left != nullptr && p->right != nullptr) {
            TreeNode* target = p;
            prev = p;
            p = p->right;
            while (p->left != nullptr) {
                prev = p;
                p = p->left;
            }
            target->val = p->val;
        }
        TreeNode* child = p->left != nullptr ? p->left : p->right;
        if (prev == nullptr) return child;
        if (prev->left == p)
            prev->left = child;
        else
            prev->right = child;
        return root;
    }
};
