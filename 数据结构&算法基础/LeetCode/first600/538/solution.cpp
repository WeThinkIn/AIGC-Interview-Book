class Solution {
public:
    TreeNode* convertBST(TreeNode* root) {
        TreeNode* cur = root;
        int total = 0;
        while (cur != nullptr) {
            if (cur->right != nullptr) {
                TreeNode* p = cur->right;
                while (p->left != nullptr && p->left != cur)
                    p = p->left;
                if (p->left == nullptr) {
                    p->left = cur;
                    cur = cur->right;
                    continue;
                }
                p->left = nullptr;
            }
            total += cur->val;
            cur->val = total;
            cur = cur->left;
        }
        return root;
    }
};
