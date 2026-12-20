class Solution {
public:
    vector<int> inorderTraversal(TreeNode* root) {
        vector<int> out;
        while (root != nullptr) {
            if (root->left == nullptr) {
                out.push_back(root->val);
                root = root->right;
            } else {
                TreeNode* p = root->left;
                while (p->right != nullptr && p->right != root) p = p->right;
                if (p->right == nullptr) {
                    p->right = root;
                    root = root->left;
                } else {
                    p->right = nullptr;
                    out.push_back(root->val);
                    root = root->right;
                }
            }
        }
        return out;
    }
};
