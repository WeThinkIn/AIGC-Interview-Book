class Solution {
public:
    void recoverTree(TreeNode* root) {
        TreeNode *first = nullptr, *last = nullptr, *prev = nullptr;
        auto visit = [&](TreeNode* p) {
            if (prev && prev->val > p->val) {
                if (!first) first = prev;
                last = p;
            }
            prev = p;
        };
        while (root) {
            if (!root->left) {
                visit(root);
                root = root->right;
            } else {
                auto tail = root->left;
                while (tail->right && tail->right != root) tail = tail->right;
                if (!tail->right) {
                    tail->right = root;
                    root = root->left;
                } else {
                    tail->right = nullptr;
                    visit(root);
                    root = root->right;
                }
            }
        }
        if (first) swap(first->val, last->val);
    }
};
